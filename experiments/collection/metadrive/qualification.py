"""Run reproducible paired development episodes for the planned ADS roster."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np

from controllers.metadrive.macro_dqn import DI_ENGINE_SOURCE
from controllers.metadrive.macro_dqn import SOURCE as DI_DRIVE_SOURCE
from controllers.metadrive.macro_dqn import WEIGHT as DI_DRIVE_WEIGHT
from controllers.metadrive.published import MANIFEST, checked_file
from experiments.collection.metadrive.audit_feedback import recompute
from experiments.collection.metadrive.feedback import minimum_envelope_clearance, rss_margin
from experiments.collection.metadrive.gate_zero import (
    independent_run,
    initialize_runtime,
    source_revision,
)
from experiments.collection.metadrive.rollout import (
    EXTRA_CANDIDATES,
    HISTORIES,
    TARGET_CANDIDATES,
    Rollout,
)
from experiments.collection.metadrive.scenes import DOMAIN, HORIZON, MAPS
from experiments.collection.metadrive.verify_candidates import CATALOG

MODULE = "experiments.collection.metadrive.qualification"
ROOT = MANIFEST.parents[2] / "results/metadrive_transfer"
REPORT = ROOT / "qualification/paired_interactions.json.gz"
PROFILES = (*HISTORIES, *TARGET_CANDIDATES, *EXTRA_CANDIDATES)


def development_coordinates(scene):
    variants, ego_distance, traffic_distance, ego_speed, traffic_speed = DOMAIN[scene]
    indices = ((2, 4, 1, 1), (6, 6, 3, 3), (9, 15, 4, 2))
    return [
        (variant, ego_distance[ego_pos], traffic_distance[traffic_pos],
         ego_speed[ego_vel], traffic_speed[traffic_vel])
        for variant, (ego_pos, traffic_pos, ego_vel, traffic_vel) in product(variants, indices)
    ]


def describe_pair(empty, occupied):
    ticks = min(empty["steps"], occupied["steps"])
    deviation = np.abs(np.asarray(empty["actions"][:ticks]) - np.asarray(occupied["actions"][:ticks]))
    visibility = occupied["first_visible_tick"]
    seen = visibility is not None
    return {
        "maximum_steering_delta": float(deviation[:, 0].max()),
        "maximum_longitudinal_action_delta": float(deviation[:, 1].max()),
        "visible_before_termination": seen,
        "minimum_signed_body_envelope_m": minimum_envelope_clearance(occupied["trajectory"]),
        "collision_in_interaction": occupied["crash_vehicle"],
    }


def qualify(profile, scene):
    versions = initialize_runtime()
    trial = Rollout(scene, profile)
    pairs = []
    try:
        for coordinate in development_coordinates(scene):
            empty, occupied = (trial.run(coordinate, traffic) for traffic in (False, True))
            for row in (empty, occupied):
                del row["wall_s"]
                route = trial.routes[coordinate[0]].ego
                row["rss_margin"] = rss_margin(row["trajectory"], route)
                row["rss_recompute_error"] = abs(row["rss_margin"] - recompute(row["trajectory"], route))
            pairs.append({"empty": empty, "occupied": occupied, "comparison": describe_pair(empty, occupied)})
    finally:
        trial.close()
    baseline = sum(p["empty"]["progress_m"] >= p["empty"]["coordinate"][1] + 5 for p in pairs)
    offroad = sum(p["empty"]["out_of_road"] for p in pairs)
    early_offroad = sum(p["empty"]["out_of_road"] and
                        p["empty"]["progress_m"] < p["empty"]["coordinate"][1] + 5 for p in pairs)
    evidence = sum(
        p["comparison"]["visible_before_termination"] and not p["occupied"]["traffic_left_road"]
        and (p["occupied"]["crash_vehicle"] or p["occupied"]["passed_conflict"]
             or p["comparison"]["maximum_longitudinal_action_delta"] > 0.1)
        for p in pairs
    )
    max_rss_error = max(row[key]["rss_recompute_error"] for row in pairs for key in ("empty", "occupied"))
    passed = (baseline * 2 >= len(pairs) and not early_offroad and
              evidence * 2 >= len(pairs) and max_rss_error <= 1e-12)
    digest = hashlib.sha256(json.dumps(pairs, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return {
        "profile": profile, "scene": scene, "window_steps": HORIZON, "versions": versions,
        "pairs": pairs, "baseline_crossings": baseline, "baseline_offroad": offroad,
        "baseline_early_offroad": early_offroad, "maximum_rss_recompute_error": max_rss_error,
        "interaction_evidence": evidence, "passed": passed, "trace_sha256": digest,
    }


def provenance():
    manifest = json.loads(MANIFEST.read_text())
    records = manifest["profiles"] | manifest["candidates"] | json.loads(CATALOG.read_text())
    profiles = (set(PROFILES) - {"aim_ppo_teacher", "shielded_policy", "target_linear_mpc",
                                "md_idm_policy", "di_drive_macro_dqn"}) | {"md_ppo_hist"}
    repos = {"metadrive", "OSRL", "DSRL"}
    artifacts = {"di_drive_macro_dqn": {"checkpoint": DI_DRIVE_WEIGHT}}
    checked_file(DI_DRIVE_WEIGHT)
    for name in sorted(profiles):
        row = records[name]
        repos.update(row.get("sources", ()))
        artifacts[name] = {kind: row[kind] for kind in ("checkpoint", "config") if kind in row}
        for artifact in artifacts[name].values():
            checked_file(artifact)
    revisions = {name: source_revision(name, manifest["repositories"][name]["commit"])
                 for name in sorted(repos)}
    revisions["DI-drive"] = source_revision("DI-drive", DI_DRIVE_SOURCE["commit"])
    revisions["DI-engine"] = source_revision("DI-engine", DI_ENGINE_SOURCE["commit"])
    return {"source_revisions": revisions, "published_artifacts": artifacts}


def replay_pair(job):
    profile, scene = job
    runs = [independent_run(profile, MODULE, "--scene", scene) for _ in range(2)]
    if runs[0] != runs[1]:
        raise ValueError(f"Independent replays differ for {profile} / {scene}")
    return {**runs[0], "independent_replay_sha256": [run["trace_sha256"] for run in runs]}


def run_matrix():
    provenance_report = provenance()
    jobs = list(product(PROFILES, MAPS))
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {job: pool.submit(replay_pair, job) for job in jobs}
        results = []
        for job, future in pending.items():
            try:
                row = future.result()
                results.append(row)
                print(*job, row["passed"], row["baseline_crossings"], row["baseline_offroad"],
                      row["interaction_evidence"], flush=True)
            except (ValueError, RuntimeError) as error:
                results.append({"profile": job[0], "scene": job[1], "error": str(error), "passed": False})
                print(*job, error, flush=True)
    report = {**provenance_report, "coordinates": {s: development_coordinates(s) for s in MAPS},
              "results": results}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORT.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as file:
        json.dump(report, file, allow_nan=False, separators=(",", ":"))
    temporary.replace(REPORT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", choices=PROFILES, help=argparse.SUPPRESS)
    parser.add_argument("--scene", choices=MAPS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.episode:
        print(json.dumps(qualify(args.episode, args.scene), allow_nan=False, separators=(",", ":")))
    else:
        run_matrix()
