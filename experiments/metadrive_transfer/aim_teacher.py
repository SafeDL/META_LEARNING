"""Extend the three sealed MetaDrive banks with the unshielded AIM PPO target."""

import argparse
import io
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from zipfile import ZipFile

import numpy as np
import torch
from filelock import FileLock

from controllers.metadrive.published import checked_file
from experiments.metadrive_transfer.idm_extension import admitted_profiles, digest, tally
from experiments.metadrive_transfer.physical import (
    BLOCK_SIZE,
    DESIGN,
    check_block,
    collect_block,
    worker_runtime,
)
from experiments.metadrive_transfer.qualification import REPORT, ROOT
from experiments.metadrive_transfer.scene_design import PILOT_COUNT, PILOT_REPORT, validate_design
from experiments.parallel import prepare_processes
from experiments.storage import read_json, write_json

PROFILE = "aim_ppo_teacher"
OUT = ROOT.parent / "unified_ablation/metadrive_extension"
PILOT = OUT / "scene_design/aim_development_audit.json"
FREEZE = OUT / "scene_design/aim_teacher.json"
AUDIT = OUT / "physical/aim_audit.json"
WORKERS = 12


def qualification(design, fingerprint):
    record = read_json(REPORT)
    history = design["roster"]["history"]
    artifacts = record["published_artifacts"]
    checkpoints = {name: artifacts[name]["checkpoint"] for name in (*history, "md_ppo_hist")}
    paths = {name: checked_file(artifact) for name, artifact in checkpoints.items()}
    if ("md_ppo_expert" not in history or "md_ppo_hist" in history
            or checkpoints["md_ppo_hist"]["sha256"] in {checkpoints[h]["sha256"] for h in history}):
        raise ValueError("The AIM teacher must be independent of the frozen historical weights")
    with np.load(paths["md_ppo_expert"]) as expert, ZipFile(paths["md_ppo_hist"]) as aim:
        official_shapes = [list(expert[f"default_policy/{layer}/kernel"].shape)
                           for layer in ("fc_1", "fc_2", "fc_out")]
        params = torch.load(io.BytesIO(aim.read("policy.pth")), map_location="cpu", weights_only=True)
        aim_shapes = [list(params[name].T.shape) for name in (
            "mlp_extractor.policy_net.0.weight", "mlp_extractor.policy_net.2.weight", "action_net.weight")]
        training = json.loads(aim.read("data"))
    if official_shapes != [[275, 256], [256, 256], [256, 4]] or aim_shapes != [[259, 64], [64, 64], [64, 2]]:
        raise ValueError("Unrecognized actor weight layout")
    gate = {}
    for row in record["results"]:
        if row["profile"] == PROFILE:
            if not row["passed"] or row["independent_replay_sha256"] != [row["trace_sha256"]] * 2:
                raise ValueError(f"Failed qualification in {row['scene']}")
            gate[row["scene"]] = {"pairs": len(row["pairs"]), "replay_sha256": row["trace_sha256"]}
    if set(gate) != set(design["maps"]):
        raise ValueError("Incomplete Gate 1 evidence")
    targets = [*admitted_profiles(design, fingerprint), PROFILE]
    if len(set(targets)) != 6 or set(targets) & set(history):
        raise ValueError("Expected six distinct targets disjoint from the source roster")
    return {"profile": PROFILE, "design_sha256": fingerprint, "qualification_sha256": digest(REPORT),
            "history": history, "targets": targets, "gate_1": gate,
            "lineage": {"checkpoints": checkpoints, "aim_actor_shapes": aim_shapes,
                        "metadrive_actor_shapes": official_shapes, "source_revisions": record["source_revisions"],
                        "aim_saved_num_timesteps": training["num_timesteps"], "aim_seed": training["seed"],
                        "shared_target_weights": ["shielded_policy", PROFILE]}}


def collect_jobs(jobs, fingerprint, workers):
    pending = []
    for job in jobs:
        if job[3].is_file():
            check_block(*job, fingerprint)
        else:
            pending.append(job)
    if pending:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=worker_runtime) as pool:
            launched = {pool.submit(collect_block, *job, fingerprint): job for job in pending}
            for future in as_completed(launched):
                job = launched[future]
                print(job[0], job[3].name, future.result(), flush=True)


def pilot(design, identity):
    registered = read_json(PILOT_REPORT)
    fingerprint = identity["design_sha256"]
    jobs = []
    for scene, points in registered["coordinates"].items():
        development = set(map(tuple, design["coordinates"][scene]["development"]))
        if len(points) != PILOT_COUNT or not set(map(tuple, points)) <= development:
            raise ValueError("Pilot points must remain in the frozen development split")
        path = OUT / "scene_design/aim_development" / f"{scene}.json.gz"
        jobs.append((scene, PROFILE, points, path))
    started = time.perf_counter()
    collect_jobs(jobs, fingerprint, len(jobs))
    elapsed = time.perf_counter() - started
    metrics = {}
    for job in jobs:
        saved = check_block(*job, fingerprint)
        metrics[job[0]] = {**tally(saved["records"]), "resources": saved["resources"],
                           "block_sha256": digest(job[3])}
    if not PILOT.exists():
        write_json(PILOT, {"seed": registered["seed"], "design_sha256": fingerprint,
                           "pilot_wall_s_including_spawn": elapsed, "topologies": metrics})
    previous = read_json(PILOT)
    if (previous["design_sha256"] != fingerprint or previous["topologies"] != metrics
            or previous["seed"] != registered["seed"]):
        raise ValueError("Development audit does not match its saved measurements")
    if any(r["out_of_road"] * 2 >= r["records"] or r["traffic_route_errors"] or r["rss_maximum_error"] > 1e-12
           for r in metrics.values()):
        raise ValueError("AIM development executions failed feedback quality checks")
    freeze = {**identity, "development_audit_sha256": digest(PILOT)}
    if FREEZE.exists():
        if read_json(FREEZE) != freeze:
            raise ValueError("AIM target freeze changed")
    else:
        write_json(FREEZE, freeze)
    print(json.dumps(previous), flush=True)


def collect(design, identity):
    freeze = read_json(FREEZE)
    if freeze != {**identity, "development_audit_sha256": digest(PILOT)}:
        raise ValueError("The current AIM inputs differ from the frozen target")
    fingerprint = identity["design_sha256"]
    jobs = []
    for scene, splits in design["coordinates"].items():
        points = splits["target"]
        for start in range(0, len(points), BLOCK_SIZE):
            path = OUT / "physical/target" / scene / PROFILE / f"block_{start // BLOCK_SIZE:02d}.json.gz"
            jobs.append((scene, PROFILE, points[start:start + BLOCK_SIZE], path))
    collect_jobs(jobs, fingerprint, WORKERS)
    metrics = {}
    for scene in design["maps"]:
        rows, hashes = [], {}
        for job in (item for item in jobs if item[0] == scene):
            rows.extend(check_block(*job, fingerprint)["records"])
            hashes[job[3].relative_to(OUT).as_posix()] = digest(job[3])
        metrics[scene] = {**tally(rows), "block_sha256": hashes}
    write_json(AUDIT, {"profile": PROFILE, "design_sha256": fingerprint,
                       "freeze_sha256": digest(FREEZE), "topologies": metrics})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot", "collect"))
    args = parser.parse_args()
    prepare_processes()
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUT / "aim_teacher.lock", timeout=0):
        design = read_json(DESIGN)
        validate_design(design)
        identity = qualification(design, digest(DESIGN))
        (pilot if args.action == "pilot" else collect)(design, identity)
