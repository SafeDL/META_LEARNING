"""Audit pinned sources and replay an interface-check episode in fresh processes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

from controllers.metadrive.published import (
    CACHE,
    MANIFEST,
    checked_file,
    load_visible_policy,
    retained_manifest,
)

SEED = 19
REPORT = MANIFEST.parents[2] / "results/metadrive_transfer/qualification/interface_audit.json"


def initialize_runtime():
    import metadrive
    import torch
    from metadrive.version import VERSION, asset_version
    from panda3d.core import PandaSystem

    if Path(metadrive.__file__).resolve().parents[1] != CACHE / "metadrive":
        raise RuntimeError("Expected the pinned simulator checkout")
    if VERSION != "0.4.3" or asset_version() != VERSION:
        raise RuntimeError("Simulator and assets must both be 0.4.3")
    if PandaSystem.getVersionString() != "1.10.13":
        raise RuntimeError("MetaDrive 0.4.3 pins Panda3D 1.10.13")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    return {
        "metadrive": VERSION,
        "panda3d": PandaSystem.getVersionString(),
        "numpy": np.__version__,
    }


def road_config(map_spec, horizon, official=False):
    return dict(
        map=map_spec,
        start_seed=SEED,
        num_scenarios=1,
        horizon=horizon,
        traffic_density=0,
        physics_world_step_size=0.02,
        decision_repeat=5,
        use_render=False,
        random_agent_model=False,
        random_lane_width=False,
        random_lane_num=False,
        vehicle_config=dict(lidar=dict(num_others=4 if official else 0, add_others_navi=False)),
        log_level=50,
    )


def episode(
    profile_id, policy_factory=load_visible_policy, map_spec="SC", horizon=120, on_frame=None
):
    import metadrive

    versions = initialize_runtime()
    policy = policy_factory(profile_id)
    official = profile_id == "md_ppo_expert"
    env = metadrive.MetaDriveEnv(road_config(map_spec, horizon, official))
    digest = hashlib.sha256()
    steps = 0
    collision = False
    left_road = False
    try:
        obs, info = env.reset(seed=SEED)
        if on_frame is not None:
            on_frame(env, 0, info)
        while True:
            action = policy(obs)
            if action.shape != (2,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
                raise ValueError("Action outside the continuous driving interface")
            if official:
                from metadrive.examples.ppo_expert.numpy_expert import expert

                reference = np.clip(expert(env.agent, deterministic=True), -1, 1)
                np.testing.assert_array_equal(action, reference)
            digest.update(obs.tobytes())
            digest.update(action.tobytes())
            obs, _, terminated, truncated, info = env.step(action)
            collision |= bool(info["crash"])
            left_road |= bool(info["out_of_road"])
            steps += 1
            if on_frame is not None:
                on_frame(env, steps, info)
            if terminated or truncated:
                break
            if steps >= horizon:
                raise RuntimeError("Simulator exceeded the episode horizon")
        digest.update(obs.tobytes())
    finally:
        env.close()
    return {
        "visible_dimensions": len(obs),
        "steps": steps,
        "route_completion": float(info["route_completion"]),
        "arrive_dest": bool(info["arrive_dest"]),
        "out_of_road": left_road,
        "collision": collision,
        "trace_sha256": digest.hexdigest(),
        **versions,
    }


def source_revision(name, expected):
    repo = CACHE / name
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--"]).returncode
    if commit != expected or dirty:
        raise ValueError(f"Source mismatch for {name} (HEAD {commit}, diff status {dirty})")
    return commit


def independent_run(profile_id, module="experiments.collection.metadrive.gate_zero", *options):
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONHASHSEED=str(SEED),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join(
            str(CACHE / k) for k in ("physics_runtime", "metadrive", "stable-baselines3", "OSRL")
        ),
    )
    command = [
        sys.executable,
        "-m",
        module,
        "--episode",
        profile_id,
        *options,
    ]
    run = subprocess.run(
        command,
        cwd=MANIFEST.parents[2],
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=240,
    )
    if run.returncode:
        raise RuntimeError((run.stderr or run.stdout)[-1600:])
    return json.loads(run.stdout.strip().splitlines()[-1])


def audit():
    manifest = retained_manifest()
    report = {
        "gate": 0,
        "scope": "retained driving roster",
        "seed": SEED,
        "map": "SC",
        "sources": {},
        "profiles": {},
    }
    unavailable = set()
    for name, source in manifest["repositories"].items():
        try:
            report["sources"][name] = source_revision(name, source["commit"])
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            report["sources"][name] = {"error": str(error)}
            unavailable.add(name)
    for name, profile in manifest["profiles"].items():
        row = {"role": profile["role"], "status": "checkpoint_missing"}
        report["profiles"][name] = row
        if unavailable.intersection(["metadrive", *profile["sources"]]):
            row["status"] = "source_unverified"
            continue
        if profile["checkpoint"] is None:
            continue
        try:
            checked_file(profile["checkpoint"])
            row["checkpoint_sha256"] = profile["checkpoint"]["sha256"]
            if "config" in profile:
                checked_file(profile["config"])
            runs = [independent_run(name) for _ in range(2)]
            if runs[0] != runs[1]:
                raise ValueError(f"Replays differ: {runs}")
            row.update(status="replayed", runs=runs)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            row.update(status="failed", error=str(error))
    report["passed"] = not unavailable and all(
        row["status"] == "replayed" for row in report["profiles"].values()
    )
    output = REPORT.with_name("retained_interfaces.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(output)
    for name, row in report["profiles"].items():
        print(name, row["status"], row.get("error", ""))
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.episode:
        print(json.dumps(episode(args.episode)))
    else:
        sys.exit(0 if audit() else 1)
