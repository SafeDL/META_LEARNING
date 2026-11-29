"""Audit and collect the IDM target on the existing development and target coordinates."""

import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

from experiments.metadrive_transfer.physical import (
    BLOCK_SIZE, DESIGN, check_block, collect_block, physical_jobs, run_block, worker_runtime,
)
from experiments.metadrive_transfer.qualification import REPORT, ROOT
from experiments.metadrive_transfer.scene_design import PILOT_COUNT, PILOT_REPORT, validate_design
from experiments.metadrive_transfer.scenes import MAPS
from experiments.parallel import prepare_processes
from experiments.storage import read_json, write_json

PROFILE = "md_idm_policy"
PILOT = ROOT / "scene_design/idm_development_audit.json.gz"
AUDIT = ROOT / "physical/idm_audit.json"
SEAL = ROOT / "reports/baseline_inputs.json"
WORKERS = 12


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal_baseline(design):
    from experiments.metadrive_transfer.evaluate import DISCOVERY, PREDICTION

    paths = [
        DESIGN, REPORT, PILOT_REPORT, ROOT / "physical/audit.json",
        ROOT / "scene_design/physical_provenance.json", ROOT / "reports/summary.json",
        *ROOT.glob("reports/*_prior.json"),
        *(job[3] for job in physical_jobs(design)),
        *(path for scene in MAPS for path in (ROOT / "models" / scene).glob("*.*")),
        *(ROOT / "reports/paid" / experiment / scene / profile / f"{method}.json.gz"
          for experiment, methods in (("prediction", PREDICTION), ("discovery", DISCOVERY))
          for scene in MAPS for profile in design["roster"]["target"] for method in methods),
    ]
    hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(paths)}
    if SEAL.exists():
        if read_json(SEAL) != hashes:
            raise ValueError("Sealed MetaDrive baseline inputs have changed")
    else:
        write_json(SEAL, hashes)
    return hashes


def tally(rows):
    return {
        "records": len(rows),
        "collisions": sum(row["crash_vehicle"] for row in rows),
        "out_of_road": sum(row["out_of_road"] for row in rows),
        "traffic_route_errors": sum(row["traffic_left_road"] for row in rows),
        "rss_maximum_error": max(row["rss_recompute_error"] for row in rows),
    }


def pilot(design, fingerprint, pool):
    qualifications = [row for row in read_json(REPORT)["results"] if row["profile"] == PROFILE]
    if {row["scene"] for row in qualifications if row["passed"]} != set(MAPS):
        raise ValueError("IDM has not qualified on all three topologies")
    registered = read_json(PILOT_REPORT)
    coordinates = registered["coordinates"]
    for scene, points in coordinates.items():
        splits = design["coordinates"][scene]
        if len(points) != PILOT_COUNT or not set(map(tuple, points)) <= set(map(tuple, splits["development"])):
            raise ValueError(f"IDM pilot points must belong to the frozen development split: {scene}")
    identity = {"profile": PROFILE, "design_sha256": fingerprint, "seed": registered["seed"],
                "coordinates": coordinates}
    if PILOT.exists():
        saved = read_json(PILOT)
        if any(saved[key] != value for key, value in identity.items()):
            raise ValueError("IDM pilot uses another frozen coordinate split")
        profiles = saved["topologies"]
    else:
        futures = {pool.submit(run_block, scene, PROFILE, points): scene for scene, points in coordinates.items()}
        profiles = {}
        for future in as_completed(futures):
            scene = futures[future]
            rows = future.result()
            profiles[scene] = {**tally(rows), "executions": rows}
        write_json(PILOT, {**identity, "topologies": profiles})
    for scene, row in profiles.items():
        metrics = tally(row["executions"])
        if ([execution["coordinate"] for execution in row["executions"]] != coordinates[scene]
                or any(row[key] != value for key, value in metrics.items())
                or row["out_of_road"] * 2 >= PILOT_COUNT or row["traffic_route_errors"]
                or row["rss_maximum_error"] > 1e-12):
            raise ValueError(f"IDM Gate 2 pilot failed on {scene}: {metrics}")
        print("IDM pilot", scene, metrics, flush=True)


def collect():
    prepare_processes()
    design = read_json(DESIGN)
    validate_design(design)
    baseline = seal_baseline(design)
    fingerprint = baseline[DESIGN.relative_to(ROOT).as_posix()]
    jobs = {}
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"),
                             initializer=worker_runtime) as pool:
        pilot(design, fingerprint, pool)
        pending = {}
        for scene in MAPS:
            coordinates = design["coordinates"][scene]["target"]
            jobs[scene] = []
            for start in range(0, len(coordinates), BLOCK_SIZE):
                path = ROOT / "physical/target" / scene / PROFILE / f"block_{start // BLOCK_SIZE:02d}.json.gz"
                job = (scene, PROFILE, coordinates[start:start + BLOCK_SIZE], path)
                jobs[scene].append(job)
                if path.exists():
                    check_block(*job, fingerprint)
                else:
                    pending[pool.submit(collect_block, *job, fingerprint)] = path
        for future in as_completed(pending):
            print("IDM executions", pending[future].parent.parent.name, pending[future].name,
                  future.result(), flush=True)
    topologies = {}
    for scene, blocks in jobs.items():
        rows, block_hashes = [], {}
        for job in blocks:
            rows.extend(check_block(*job, fingerprint)["records"])
            block_hashes[job[3].relative_to(ROOT).as_posix()] = digest(job[3])
        topologies[scene] = {**tally(rows), "block_sha256": block_hashes}
    write_json(AUDIT, {"profile": PROFILE, "design_sha256": fingerprint,
                       "development_audit_sha256": digest(PILOT), "topologies": topologies})
    for scene, row in topologies.items():
        print("IDM formal", scene, {k: v for k, v in row.items() if k != "block_sha256"}, flush=True)


if __name__ == "__main__":
    collect()
