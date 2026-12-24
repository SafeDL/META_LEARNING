"""Freeze the roster and disjoint coordinates only after development validation."""

import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from experiments.collection.metadrive.physical import DESIGN, run_block, worker_runtime
from experiments.collection.metadrive.qualification import (
    PROFILES,
    REPORT,
    ROOT,
    development_coordinates,
)
from experiments.collection.metadrive.rollout import HISTORIES
from experiments.collection.metadrive.scenes import DOMAIN, FIELDS, HORIZON, MAPS, sample_coordinates
from experiments.parallel import prepare_processes
from experiments.source_registration import source_contract_matches
from experiments.storage import read_json, write_json

PILOT_COUNT = 24
HISTORY_COUNT = 300
TARGET_COUNT = 1000
PILOT_SEED = 41403
HISTORY_SEED = 41013
TARGET_SEED = 71001
TARGET_PRIORITY = ("ccppo_round", "md_cdt", "di_drive_macro_dqn", "shielded_policy",
                   "target_linear_mpc", "md_idm_policy")
PILOT_REPORT = ROOT / "scene_design/development_audit.json.gz"
PROJECT = ROOT.parents[1]


def all_development_coordinates(scene):
    paired = development_coordinates(scene)
    probes = {(v, e, t, speed, ts) for v, e, t, _, ts in paired[::3] for speed in (2, 4)}
    if scene in ("ramp_merge", "unsignalized_intersection"):
        _variant, *ranges = DOMAIN[scene]
        probes.add((0, *(values[len(values) // 2] for values in ranges)))
    return sorted(set(paired) | probes)


def execution_sources():
    paths = [
        *sorted(Path(__file__).parent.glob("*.py")),
        *sorted((PROJECT / "controllers/metadrive").glob("*.py")),
        *sorted((PROJECT / "controllers/metadrive").glob("*.json")),
        PROJECT / "driving_envs/metadrive/scenario/route_geometry.py",
        PROJECT / "driving_envs/metadrive/scenario/adapters/intersection.py",
        PROJECT / "driving_envs/metadrive/scenario/adapters/roundabout.py",
    ]
    names = {"gate_zero.py", "qualification.py", "scenes.py", "rollout.py", "feedback.py",
             "audit_feedback.py", "verify_candidates.py", "scene_design.py", "physical.py"}
    return {p.relative_to(PROJECT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths if p.parent != Path(__file__).parent or p.name in names}


def verify_execution_sources(recorded):
    current = execution_sources()
    if not source_contract_matches({name: recorded[name] for name in current}, current):
        raise ValueError("Source implementations differ from the frozen MetaDrive design")


def qualified_roster():
    report = read_json(REPORT)
    rows = {(r["profile"], r["scene"]): r for r in report["results"]}
    if len(rows) != len(PROFILES) * len(MAPS) or any("error" in row for row in rows.values()):
        raise ValueError("Complete reproducible Gate 0/1 replays are required")
    for row in rows.values():
        if (row.get("independent_replay_sha256") != [row["trace_sha256"]] * 2
                or "maximum_rss_recompute_error" not in row
                or not all("events_by_tick" in pair["occupied"] for pair in row["pairs"])):
            raise ValueError("Qualification replay is incomplete or from an earlier protocol")
    passed = {profile for profile in PROFILES if all(rows[profile, scene]["passed"] for scene in MAPS)}
    history = [*HISTORIES]
    if "coptidice" not in passed:
        history[-1] = "aim_ppo_teacher"
    targets = [name for name in TARGET_PRIORITY if name in passed and not (
        name == "shielded_policy" and "aim_ppo_teacher" in history
    )][:4]
    if len(targets) != 4 or not set(history) <= passed or "ccppo_round" not in targets:
        raise ValueError(f"Required roster did not qualify. Eligible: {sorted(passed)}")
    return {"history": history, "target": targets}


def validate_design(design):
    if not design["gate_2_passed"]:
        raise ValueError("Physical accounting requires a current, passed Gate 2")
    verify_execution_sources(design["execution_sources"])
    if design["qualification_sha256"] != hashlib.sha256(REPORT.read_bytes()).hexdigest():
        raise ValueError("Gate 1 qualification changed after design freeze")
    if design["pilot_sha256"] != hashlib.sha256(PILOT_REPORT.read_bytes()).hexdigest():
        raise ValueError("Gate 2 pilot changed after design freeze")
    if design["roster"] != qualified_roster():
        raise ValueError("Frozen roster differs from paired qualification")
    for scene in MAPS:
        splits = design["coordinates"][scene]
        development, history, target = (list(map(tuple, splits[k])) for k in ("development", "history", "target"))
        if (len(history) != HISTORY_COUNT or len(target) != TARGET_COUNT
                or len(set(development + history + target)) != len(development + history + target)
                or not set(all_development_coordinates(scene)) <= set(development)
                or any(any(v not in bounds for v, bounds in zip(row, DOMAIN[scene], strict=True))
                       for row in history + target)
                or history != sample_coordinates(scene, HISTORY_COUNT, HISTORY_SEED, development)
                or target != sample_coordinates(scene, TARGET_COUNT, TARGET_SEED, development + history)):
            raise ValueError(f"Coordinate split is inconsistent for {scene}")


def prepare_design():
    if DESIGN.exists():
        validate_design(read_json(DESIGN))
        return
    prepare_processes()
    roster = qualified_roster()
    probes = {scene: all_development_coordinates(scene) for scene in MAPS}
    pilot = {scene: sample_coordinates(scene, PILOT_COUNT, PILOT_SEED, probes[scene]) for scene in MAPS}
    audits = {scene: {} for scene in MAPS}
    with ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("spawn"),
                             initializer=worker_runtime) as pool:
        jobs = {pool.submit(run_block, scene, profile, pilot[scene]): (scene, profile)
                for scene in MAPS for profile in (*roster["history"], *roster["target"])}
        for future in as_completed(jobs):
            scene, profile = jobs[future]
            rows = future.result()
            audits[scene][profile] = {
                "records": rows,
                "collisions": sum(row["crash_vehicle"] for row in rows),
                "out_of_road": sum(row["out_of_road"] for row in rows),
                "traffic_outside_prescribed_corridor": sum(row["traffic_left_road"] for row in rows),
                "maximum_rss_error": max(row["rss_recompute_error"] for row in rows),
            }
            row = audits[scene][profile]
            print(scene, profile, "collisions", row["collisions"], "offroad", row["out_of_road"], flush=True)
    gates = {}
    for scene, profiles in audits.items():
        count = len(profiles) * PILOT_COUNT
        collisions = sum(row["collisions"] for row in profiles.values())
        out_of_road = sum(row["out_of_road"] for row in profiles.values())
        traffic_errors = sum(row["traffic_outside_prescribed_corridor"] for row in profiles.values())
        max_error = max(row["maximum_rss_error"] for row in profiles.values())
        gates[scene] = 0 < collisions < count and out_of_road * 2 < count and traffic_errors == 0 and max_error <= 1e-12
    write_json(PILOT_REPORT, {"gate_passed": gates, "seed": PILOT_SEED, "coordinates": pilot, "profiles": audits})
    if not all(gates.values()):
        raise ValueError(f"Independent development audit did not qualify all three scenes: {gates}")
    coordinates = {}
    for scene in MAPS:
        development = probes[scene] + pilot[scene]
        history = sample_coordinates(scene, HISTORY_COUNT, HISTORY_SEED, development)
        target = sample_coordinates(scene, TARGET_COUNT, TARGET_SEED, development + history)
        coordinates[scene] = {"development": development, "history": history, "target": target}
    design = {
        "gate_2_passed": True, "roster": roster, "maps": MAPS, "window_steps": HORIZON,
        "coordinate_fields": FIELDS, "domain": {k: [list(r) for r in v] for k, v in DOMAIN.items()},
        "seeds": {"history": HISTORY_SEED, "target": TARGET_SEED}, "coordinates": coordinates,
        "qualification_sha256": hashlib.sha256(REPORT.read_bytes()).hexdigest(),
        "pilot_sha256": hashlib.sha256(PILOT_REPORT.read_bytes()).hexdigest(),
        "execution_sources": execution_sources(),
    }
    write_json(DESIGN, design)
    validate_design(read_json(DESIGN))
    print("Gate 2 passed", roster, flush=True)


if __name__ == "__main__":
    prepare_design()
