"""Freeze and qualify the SC following design, then collect the admitted physical library."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np
from filelock import FileLock

from controllers.metadrive.planner_transfer import PLANNER_ID
from experiments.costs import PeakMemory
from experiments.collection.metadrive.audit_feedback import recompute
from experiments.collection.metadrive.feedback import minimum_envelope_clearance, rss_margin
from experiments.collection.metadrive.gate_zero import SEED, initialize_runtime, road_config
from experiments.collection.metadrive.idm_extension import digest, tally
from experiments.collection.metadrive.physical import BLOCK_SIZE, check_block, validate_row
from experiments.collection.metadrive.physical import DESIGN as OLD_DESIGN
from experiments.collection.metadrive.qualification import REPORT, describe_pair
from experiments.collection.metadrive.rollout import HISTORIES, Rollout
from experiments.collection.metadrive.scene_design import (
    HISTORY_COUNT,
    HISTORY_SEED,
    PILOT_COUNT,
    PILOT_SEED,
    PROJECT,
    TARGET_COUNT,
    TARGET_SEED,
    verify_execution_sources,
)
from experiments.collection.metadrive.scenes import FIELDS, HORIZON, ConflictRoutes
from experiments.parallel import prepare_processes
from experiments.source_registration import maintained_path, source_contract_matches
from experiments.storage import freeze, read_json, write_json
from driving_envs.metadrive.scenario.adapters import curve

SCENE = "curve_following"
ROOT = PROJECT / "results/unified_ablation/metadrive_extension" / SCENE
REGISTRATION = ROOT / "registration.json"
DESIGN = ROOT / "frozen_coordinates.json"
DOMAIN = (range(2), range(24, 40), range(5, 17), range(7, 13), range(3, 9))
TARGETS = ("ccppo_round", "di_drive_macro_dqn", "shielded_policy",
           "target_linear_mpc", "md_idm_policy", "aim_ppo_teacher")


class CurveRollout(Rollout):
    """Supply native SC lane geometry to the unchanged trajectory/feedback loop."""

    def __init__(self, profile):
        from metadrive import MetaDriveEnv

        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        config = road_config("SC", HORIZON, official=profile == "md_ppo_expert")
        config["random_spawn_lane_index"] = False
        if profile in ("shielded_policy", PLANNER_ID):
            config["vehicle_config"]["lidar"]["num_others"] = 1
        self.env = MetaDriveEnv(config)
        self.profile = profile
        self.scene = SCENE
        self.traffic = None
        self.env.reset(seed=SEED)
        self.routes = {}
        for lane in DOMAIN[0]:
            route, station = curve.following_route(self.env, lane)
            self.routes[lane] = ConflictRoutes(route, route, station, station)


def registration():
    previous = read_json(OLD_DESIGN)
    excluded = {tuple(point) for splits in previous["coordinates"].values()
                for coords in splits.values() for point in coords}
    paired = [list((lane, *point)) for lane in DOMAIN[0]
              for point in ((26, 7, 8, 4), (31, 10, 10, 6), (36, 14, 11, 5))]
    if any(tuple(point) in excluded for point in paired):
        raise ValueError("Development coordinates overlap the sealed topologies")
    excluded.update(map(tuple, paired))

    def draw(seed, size):
        eligible = [p for p in product(*DOMAIN) if p not in excluded]
        selected = [eligible[i] for i in np.random.default_rng(seed).choice(len(eligible), size, replace=False)]
        excluded.update(selected)
        return list(map(list, selected))

    pilot = draw(PILOT_SEED, PILOT_COUNT)
    history = draw(HISTORY_SEED, HISTORY_COUNT)
    target = draw(TARGET_SEED, TARGET_COUNT)
    old = previous["execution_sources"]
    verify_execution_sources(old)
    paths = (Path(curve.__file__), Path(__file__))
    added_sources = {path.relative_to(PROJECT).as_posix(): digest(path) for path in paths}
    if REGISTRATION.is_file():
        registered = read_json(REGISTRATION)["execution_sources"]
        checked = {name: val for name, val in registered.items() if maintained_path(name) in added_sources}
        if not source_contract_matches(checked, added_sources):
            raise ValueError("Source implementations differ from the frozen curve design")
        added_sources = checked
    sources = {**old, **added_sources}
    return freeze(REGISTRATION, {
        "maps": {SCENE: "SC"}, "window_steps": HORIZON, "coordinate_fields": FIELDS,
        "domain": {SCENE: [list(r) for r in DOMAIN]}, "gate1_points": paired, "gate2_points": pilot,
        "coordinates": {SCENE: {"development": paired + pilot, "history": history, "target": target}},
        "seeds": {"history": HISTORY_SEED, "target": TARGET_SEED, "pilot": PILOT_SEED},
        "requested_roster": {"history": HISTORIES, "target": TARGETS},
        "original_design_sha256": digest(OLD_DESIGN), "original_qualification_sha256": digest(REPORT),
        "execution_sources": sources,
    })


def audited(trial, point, occupied=True):
    row = trial.run(point, with_traffic=occupied)
    route = trial.routes[point[0]].ego
    row["rss_margin"] = rss_margin(row["trajectory"], route)
    row["rss_recompute_error"] = abs(row["rss_margin"] - recompute(row["trajectory"], route))
    row["minimum_envelope_clearance_m"] = minimum_envelope_clearance(row["trajectory"])
    validate_row(row)
    return row


def qualify(profile, points, path, identity):
    versions = initialize_runtime()
    started = time.perf_counter()
    trial = CurveRollout(profile)
    pairs = []
    try:
        for point in points:
            empty, occupied = [audited(trial, point, traffic) for traffic in (False, True)]
            for row in (empty, occupied):
                del row["wall_s"]
            pairs.append({"empty": empty, "occupied": occupied, "comparison": describe_pair(empty, occupied)})
    finally:
        trial.close()
    crossed = sum(p["empty"]["progress_m"] >= p["empty"]["coordinate"][1] + 5 for p in pairs)
    early_offroad = sum(p["empty"]["out_of_road"] and
                        p["empty"]["progress_m"] < p["empty"]["coordinate"][1] + 5 for p in pairs)
    evidence = sum(p["comparison"]["visible_before_termination"] and not p["occupied"]["traffic_left_road"]
                   and (p["occupied"]["crash_vehicle"] or p["occupied"]["passed_conflict"]
                        or p["comparison"]["maximum_longitudinal_action_delta"] > 0.1) for p in pairs)
    trace = hashlib.sha256(json.dumps(pairs, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_json(path, {"registration_sha256": identity, "scene": SCENE, "profile": profile,
                      "versions": versions, "pairs": pairs, "trace_sha256": trace, "baseline_crossings": crossed,
                      "baseline_early_offroad": early_offroad, "interaction_evidence": evidence,
                      "passed": crossed * 2 >= len(pairs) and not early_offroad and evidence * 2 >= len(pairs),
                      "wall_s": time.perf_counter() - started})


def collect_block(profile, points, path, identity):
    with PeakMemory() as resource:
        trial = CurveRollout(profile)
        try:
            rows = [audited(trial, point) for point in points]
        finally:
            trial.close()
    write_json(path, {"design_sha256": identity, "scene": SCENE, "profile": profile,
                      "records": rows, "resources": resource.result})


def gate1_path(profile, repeat):
    return ROOT / "qualification" / profile / f"repeat_{repeat}.json.gz"


def gate1(profiles, registered, identity, repeats, workers):
    for repeat in repeats:
        # A fresh pool gives the confirmatory run an independent native process.
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            jobs = []
            for profile in profiles:
                path = gate1_path(profile, repeat)
                if not path.exists():
                    jobs.append(pool.submit(qualify, profile, registered["gate1_points"], path, identity))
            for future in as_completed(jobs):
                future.result()
        for profile in profiles:
            row = read_json(gate1_path(profile, repeat))
            if (row["registration_sha256"] != identity or row["profile"] != profile
                    or [p["empty"]["coordinate"] for p in row["pairs"]] != registered["gate1_points"]):
                raise ValueError("Gate 1 identity changed")
            print("Gate 1", profile, repeat, row["passed"], round(row["wall_s"], 2), flush=True)


def blocks(jobs, identity, workers):
    pending = []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=initialize_runtime) as pool:
        for profile, points, path in jobs:
            if path.exists():
                check_block(SCENE, profile, points, path, identity)
            else:
                pending.append(pool.submit(collect_block, profile, points, path, identity))
        for completed, future in enumerate(as_completed(pending), 1):
            future.result()
            print("Complete", completed, "/", len(pending), flush=True)


def qualify_roster(registered, identity, workers):
    profiles = (*HISTORIES, *TARGETS)
    gate1(profiles, registered, identity, (1, 2), workers)
    passed = []
    summary = {}
    for profile in profiles:
        first, second = [read_json(gate1_path(profile, repeat)) for repeat in (1, 2)]
        if first["trace_sha256"] != second["trace_sha256"]:
            raise ValueError(f"Independent Gate 1 traces differ for {profile}")
        summary[profile] = {"gate1_passed": first["passed"], "trace_sha256": first["trace_sha256"]}
        if first["passed"]:
            passed.append(profile)
    points = registered["gate2_points"]
    jobs = [(p, points, ROOT / "development" / f"{p}.json.gz") for p in passed]
    blocks(jobs, identity, workers)
    admitted = []
    mixed = []
    for profile, coords, path in jobs:
        rows = check_block(SCENE, profile, coords, path, identity)["records"]
        data = tally(rows)
        ok = not data["traffic_route_errors"] and data["out_of_road"] * 2 < len(rows)
        summary[profile].update(gate2=data, gate2_profile_passed=ok)
        if ok:
            admitted.append(profile)
            mixed.extend(row["crash_vehicle"] for row in rows)
    roster = {k: [p for p in v if p in admitted] for k, v in registered["requested_roster"].items()}
    outcome = {"registration_sha256": identity, "profiles": summary, "admitted": roster,
               "topology_has_both_labels": any(mixed) and not all(mixed)}
    write_json(ROOT / "development_audit.json", outcome)
    print(outcome, flush=True)
    if roster != registered["requested_roster"] or not outcome["topology_has_both_labels"]:
        print("Partial roster or failed topology gate. Review the development audit before collection.", flush=True)
        return
    freeze(DESIGN, {**registered, "roster": roster, "gate_2_passed": True,
                    "development_audit_sha256": digest(ROOT / "development_audit.json")})


def formal(registered, workers):
    design = read_json(DESIGN)
    audit = read_json(ROOT / "development_audit.json")
    if (not design["gate_2_passed"] or design["development_audit_sha256"] != digest(ROOT / "development_audit.json")
            or not audit["topology_has_both_labels"] or audit["registration_sha256"] != digest(REGISTRATION)
            or design["roster"] != audit["admitted"]
            or any(design[k] != v for k, v in registered.items())):
        raise ValueError("Formal collection requires the frozen qualified design")
    identity = digest(DESIGN)
    jobs = []
    for split, profiles in design["roster"].items():
        coordinates = design["coordinates"][SCENE][split]
        for profile in profiles:
            for i in range(0, len(coordinates), BLOCK_SIZE):
                path = ROOT / "physical" / split / SCENE / profile / f"block_{i // BLOCK_SIZE:02d}.json.gz"
                jobs.append((profile, coordinates[i:i + BLOCK_SIZE], path))
    blocks(jobs, identity, workers)
    hashes = {}
    for profile, points, path in jobs:
        check_block(SCENE, profile, points, path, identity)
        hashes[path.relative_to(ROOT).as_posix()] = digest(path)
    write_json(ROOT / "physical/audit.json", {"passed": True, "roster": design["roster"],
               "design_sha256": identity, "executions": sum(len(j[1]) for j in jobs), "block_sha256": hashes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "qualification", "formal"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    prepare_processes()
    ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(ROOT / "collection.lock", timeout=0):
        registered = registration()
        identity = digest(REGISTRATION)
        if args.phase == "pilot":
            gate1(("md_ppo_expert",), registered, identity, (1,), 1)
        elif args.phase == "qualification":
            qualify_roster(registered, identity, args.workers)
        else:
            formal(registered, args.workers)


if __name__ == "__main__":
    main()
