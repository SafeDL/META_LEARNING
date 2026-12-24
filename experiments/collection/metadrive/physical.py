"""Collect evaluator-owned trajectories with resumable, independently audited blocks."""

import argparse
import hashlib
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from experiments.costs import PeakMemory
from experiments.collection.metadrive.audit_feedback import recompute
from experiments.collection.metadrive.feedback import minimum_envelope_clearance, rss_margin
from experiments.collection.metadrive.gate_zero import initialize_runtime
from experiments.collection.metadrive.qualification import ROOT
from experiments.collection.metadrive.rollout import Rollout
from experiments.collection.metadrive.scenes import MAPS
from experiments.parallel import prepare_processes
from experiments.storage import read_json, write_json

BLOCK_SIZE = 50
DESIGN = ROOT / "scene_design/frozen_coordinates.json"


def worker_runtime():
    initialize_runtime()


def run_block(scene, profile, coordinates):
    trial = Rollout(scene, profile)
    try:
        rows = []
        for point in coordinates:
            row = trial.run(point)
            route = trial.routes[point[0]].ego
            row["rss_margin"] = rss_margin(row["trajectory"], route)
            row["rss_recompute_error"] = abs(row["rss_margin"] - recompute(row["trajectory"], route))
            row["minimum_envelope_clearance_m"] = minimum_envelope_clearance(row["trajectory"])
            validate_row(row)
            rows.append(row)
        return rows
    finally:
        trial.close()


def validate_row(row):
    from math import isfinite

    native = {event for _, events in row["events_by_tick"] for event in events}
    if (
        not (row["terminated"] or row["truncated"])
        or row["steps"] != len(row["actions"])
        or row["steps"] + 1 != len(row["trajectory"])
        or ("crash_vehicle" in native) != row["crash_vehicle"]
        or ("out_of_road" in native) != row["out_of_road"]
        or not isfinite(row["rss_margin"])
        or not 0 <= row["rss_recompute_error"] <= 1e-12
    ):
        raise ValueError(f"Physical record failed audit at {row['coordinate']}")


def collect_block(scene, profile, coordinates, filename, fingerprint):
    with PeakMemory() as resource:
        rows = run_block(scene, profile, coordinates)
    payload = {"design_sha256": fingerprint, "scene": scene, "profile": profile,
               "records": rows, "resources": resource.result}
    write_json(filename, payload)
    return len(rows)


def physical_jobs(freeze):
    for scene in MAPS:
        for split in ("history", "target"):
            coordinates = freeze["coordinates"][scene][split]
            for profile in freeze["roster"][split]:
                for start in range(0, len(coordinates), BLOCK_SIZE):
                    path = ROOT / "physical" / split / scene / profile / f"block_{start // BLOCK_SIZE:02d}.json.gz"
                    yield scene, profile, coordinates[start:start + BLOCK_SIZE], path


def check_block(scene, profile, coordinates, path, fingerprint):
    saved = read_json(path)
    if (saved["design_sha256"] != fingerprint or saved["scene"] != scene or saved["profile"] != profile
            or [r["coordinate"] for r in saved["records"]] != coordinates):
        raise ValueError(f"Unexpected physical block: {path}")
    for row in saved["records"]:
        validate_row(row)
    return saved


def collect(workers):
    from experiments.collection.metadrive.scene_design import validate_design

    prepare_processes()
    freeze = read_json(DESIGN)
    validate_design(freeze)
    fingerprint = hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    jobs = list(physical_jobs(freeze))
    remaining = []
    completed = 0
    for job in jobs:
        if job[3].is_file():
            check_block(*job, fingerprint)
            completed += len(job[2])
        else:
            remaining.append(job)
    total = sum(len(job[2]) for job in jobs)
    print(f"Physical executions present: {completed}/{total}", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=worker_runtime) as pool:
        pending = {pool.submit(collect_block, *job, fingerprint): job for job in remaining}
        for future in as_completed(pending):
            completed += future.result()
            scene, profile, _, path = pending[future]
            print(f"{completed}/{total} {scene} {profile} {path.name}", flush=True)
    if completed != total:
        raise RuntimeError(f"Expected {total} records, got {completed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 12))
    args = parser.parse_args()
    collect(args.workers)
