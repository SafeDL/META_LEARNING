"""Register and collect with the pinned native runtime, then seal with the data runtime.

Run as a module with register, collect, seal (completed cells only), or summarize.
Only the evaluator opens target shards. A completed cell supersedes its checkpoints.
"""
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import psutil

from experiments.collection.metadrive.feedback import minimum_envelope_clearance
from experiments.parallel import prepare_processes
from experiments.source_registration import source_contract_matches
from experiments.storage import freeze, read_json, sha256_file, write_json

from . import naturalistic_gmm as gmm
from . import naturalistic_gmm_scenes as scenes

REG = gmm.OUT / "bank_registration.json"
BANKS = gmm.OUT / "banks"
SUMMARY = gmm.OUT / "bank_summary.json"
COST = BANKS / "collection.json"
HISTORY, TARGETS = tuple(gmm.ADS)[:6], tuple(gmm.ADS)[6:]
ROSTER = {"history": HISTORY, "target": TARGETS}
SIZES = {"history": 600, "target": 1200}
SEEDS = {"history": 54020, "target": 55020}
SHARD = 200
WORKERS = 16
SAFE = 8
ROOT = Path(__file__).resolve().parents[2]


def code_hashes():
    files = [Path(__file__), Path(gmm.__file__), Path(scenes.__file__)]
    for folder, modules in (
        ("experiments/manifold_transfer", "platform_b_expand standard_benchmark"),
        ("experiments/low_rate", "design junction_conflicts metadrive planner_checks route_checks "
         "confirmation_evaluation"),
        ("experiments/collection/metadrive", "feedback audit_feedback rollout gate_zero scenes external_baselines"),
        ("experiments", "rss storage parallel"),
        ("testing_methods/baselines/scenario_fuzz", "driving_quality"),
        ("driving_envs/metadrive/scenario", "route_geometry"),
    ):
        files.extend(ROOT / folder / (m + ".py") for m in modules.split())
    for folder in ("controllers/highway", "controllers/metadrive"):
        files.extend(sorted((ROOT / folder).rglob("*.py")))
    return {p.resolve().relative_to(ROOT).as_posix(): sha256_file(p) for p in files}


def weights():
    from controllers.metadrive.published import MANIFEST, checked_file
    from experiments.low_rate.md_qualification import actor

    profiles = read_json(MANIFEST.with_name("osrl_candidates.json"))
    hashes = {name: actor(name)["sha256"] for name in gmm.ADS
              if name not in (*scenes.PLANNERS, "md_idm_policy", "coptidice")}
    hashes["coptidice"] = sha256_file(checked_file(profiles["coptidice"]["checkpoint"]))
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("Duplicate ADS weights")
    return hashes


def public_routes(scene, designs):
    return dict(scene=scene, roles=["ego", *scenes.ROLES[scene]], variants={
        str(i): dict(stations=design.stations, paths=[
            dict(lanes=p.lane_indices, xy=p.points.tolist(), arc=p.arc_lengths_m.tolist(),
                 ends=p.lane_end_s_m) for p in design.paths])
        for i, design in enumerate(designs)})


def reserved(scene, designs, old, pilot):
    legacy = {gmm.exclusion_key(scene, r, designs[0 if scene in (gmm.LVD, gmm.CUT) else r[0]], True)
              for r in old}
    prior = {gmm.exclusion_key(scene, c["row"], designs[c["row"][0]]) for c in pilot}
    if len(prior) != gmm.N or not legacy or prior & legacy:
        raise ValueError(("Invalid pilot exclusions", scene))
    return legacy, prior


def sample(env, scene, designs, model, stage, excluded):
    """Same PCG64 batch order as the pilot, with independent streams and shared exclusions."""
    seed = SEEDS[stage] + gmm.SCENES.index(scene)
    rng = np.random.Generator(np.random.PCG64(seed))
    lo, hi = np.asarray(model["support"])
    means = np.asarray(model["means"])
    chol = np.linalg.cholesky(model["covariances"])
    cases, rejected = [], Counter()
    n = SIZES[stage]
    while len(cases) < n:
        labels = rng.choice(len(means), size=4096, p=model["weights"])
        z = means[labels] + np.einsum("ijk,ik->ij", chol[labels], rng.standard_normal((len(labels), 6)))
        variants = rng.integers(len(designs), size=len(labels))
        for variant, x in zip(variants.tolist(), z * model["scale"] + model["center"], strict=True):
            if not ((x >= lo) & (x <= hi)).all():
                rejected["support"] += 1
                continue
            values = gmm.physical(scene, x)
            if values is None:
                rejected["domain"] += 1
                continue
            row = [variant, *map(float, values)]
            design = designs[variant]
            key = gmm.exclusion_key(scene, row, design)
            if key in excluded:
                rejected["duplicate"] += 1
                continue
            try:
                gaps = scenes.gate(env, design, scene, row)
            except IndexError:
                # The pilot's lead_braker has no end stop. An out-of-map
                # forecast has no last tangent and cannot pass the gate.
                if scene != gmm.LVD:
                    raise
                station, speed = scenes.placements(scene, row, design.stations)[1]
                t = np.arange(scenes.HORIZON * 5 + 1) / 50
                v = np.maximum(2.5, speed - row[4] * np.minimum(scenes.braking_time(t), 2.))
                end = station + np.cumsum(np.diff(t) * .5 * (v[1:] + v[:-1]))[-1]
                if end < design.paths[1].length_m:
                    raise
                rejected["nominal_route_end"] += 1
                continue
            if isinstance(gaps, str):
                rejected[gaps] += 1
                continue
            excluded.add(key)
            cases.append(dict(row=row, features=x.tolist(), clearance=gaps,
                              physical_key=list(gmm.physical_key(scene, row, design.stations))))
            if len(cases) == n:
                break
    return dict(seed=seed, accepted=n, attempts=n + sum(rejected.values()), rejected=dict(rejected), cases=cases)


def validate_registration(reg):
    pilot = gmm.protocol()
    if (reg["models_sha256"] != sha256_file(gmm.MODELS) or reg["pilot_sha256"] != sha256_file(gmm.REG)
            or not source_contract_matches(reg["code_sha256"], code_hashes()) or reg["versions"] != pilot["versions"]
            or reg["history"] != list(HISTORY) or reg["targets"] != list(TARGETS)
            or list(reg["plans"]) != list(gmm.SCENES)
            or (reg["physics_hz"], reg["control_hz"], reg["horizon"]) != (50, 10, 150)):
        raise ValueError("Changed bank protocol")
    old = gmm.existing_cases()
    models = read_json(gmm.MODELS)["models"]
    physical = {tuple(c["physical_key"]) for p in pilot["plans"].values() for c in p["cases"]}
    if len(physical) != 900:
        raise ValueError("Incomplete pilot")
    for scene, plan in reg["plans"].items():
        routes = plan["routes"]
        designs = [scenes.Geometry((), routes["variants"][str(i)]["stations"])
                   for i in range(scenes.VARIANTS[scene])]
        legacy, prior = reserved(scene, designs, old[scene], pilot["plans"][scene]["cases"])
        seen = legacy | prior
        if plan["excluded"] != dict(existing=len(legacy), pilot=len(prior)):
            raise ValueError(("Changed exclusions", scene))
        lo, hi = np.asarray(models[scene]["support"])
        for stage, n in SIZES.items():
            batch = plan[stage]
            if (batch["seed"] != SEEDS[stage] + gmm.SCENES.index(scene)
                    or batch["accepted"] != n or len(batch["cases"]) != n
                    or batch["attempts"] != n + sum(batch["rejected"].values())):
                raise ValueError(("Incomplete sample", scene, stage))
            for c in batch["cases"]:
                row, gaps, x = c["row"], c["clearance"], np.array(c["features"])
                design = designs[row[0]]
                key = gmm.exclusion_key(scene, row, design)
                actual = gmm.physical_key(scene, row, design.stations)
                if (key in seen or actual in physical or actual != tuple(c["physical_key"])
                        or row[0] not in range(len(designs)) or not ((lo <= x) & (x <= hi)).all()
                        or gmm.physical(scene, x) != row[1:] or not min(gaps["spawn_m"]) > .6
                        or not gaps["background_m"] - gaps["between_samples_bound_m"] > .8):
                    raise ValueError(("Overlapping or infeasible case", scene, stage, row))
                seen.add(key)
                physical.add(actual)
    return reg


def register():
    from experiments.collection.metadrive.gate_zero import SEED, road_config

    if REG.exists():
        return validate_registration(read_json(REG))
    start = time.perf_counter()
    versions = gmm.initialize()
    from metadrive import MetaDriveEnv

    pilot, old = gmm.protocol(), gmm.existing_cases()
    models = read_json(gmm.MODELS)["models"]
    plans = {}
    for topology in dict.fromkeys(scenes.MAPS.values()):
        cfg = road_config(topology, 150)
        cfg["random_spawn_lane_index"] = False
        env = MetaDriveEnv(cfg)
        try:
            env.reset(seed=SEED)
            for scene in gmm.SCENES:
                if scenes.MAPS[scene] != topology:
                    continue
                designs = [scenes.geometry(env, scene, i) for i in range(scenes.VARIANTS[scene])]
                legacy, prior = reserved(scene, designs, old[scene], pilot["plans"][scene]["cases"])
                excluded = legacy | prior
                plan = dict(routes=public_routes(scene, designs),
                            excluded=dict(existing=len(legacy), pilot=len(prior)))
                for stage in SIZES:
                    plan[stage] = sample(env, scene, designs, models[scene], stage, excluded)
                    print(scene, stage, plan[stage]["attempts"], plan[stage]["rejected"], flush=True)
                plans[scene] = plan
        finally:
            env.close()
    reg = dict(models_sha256=sha256_file(gmm.MODELS), pilot_sha256=sha256_file(gmm.REG),
               code_sha256=code_hashes(), weights_sha256=weights(), versions=versions,
               history=list(HISTORY), targets=list(TARGETS), n_hist=600, n_eval=1200, maps=scenes.MAPS,
               seed=SEED, physics_hz=50, control_hz=10, horizon=150, workers=WORKERS, shard_size=SHARD,
               trace_digest="UTF-8 compact sorted JSON of trace and actions",
               safe_replays="First 8 without collision or offroad by steering_flip_rate, then index",
               plans=plans, registration_s=time.perf_counter() - start)
    validate_registration(reg)
    return freeze(REG, reg)


def trajectory_digest(trace, actions):
    raw = json.dumps(dict(trace=trace, actions=actions), sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def replay_indices(rows):
    safe = sorted((r["steering_flip_rate"], r["index"]) for r in rows
                  if not r["collision"] and not r["offroad"])
    hits = [r["index"] for r in rows if r["collision"]]
    return sorted(hits + [i for _, i in safe[:SAFE]])


def clearance(scene, trace):
    return min(minimum_envelope_clearance([(f["ego"], f[k]) for f in trace]) for k in scenes.ROLES[scene])


def execute_case(token, scene, stage, name, i, case):
    started = time.time()
    r = scenes.execute((scene, name, case["row"], False))
    trace, actions = r["trace"], r["actions"]
    r.update(registration=token, index=i, stage=stage, started=started, ended=time.time(),
             features=case["features"], physical_key=case["physical_key"],
             conflict_cleared=any("conflict_cleared" in flags for _, flags in r["events"]),
             trace_sha256=trajectory_digest(trace, actions), min_clearance_m=clearance(scene, trace))
    # Retain the paid scalar for later ScenarioFuzz queries before discarding safe traces.
    if stage == "target" and not r["collision"]:
        from experiments.low_rate.confirmation_evaluation import quality
        r["driving_quality"] = quality(r, "metadrive")
    json.dumps(r, allow_nan=False)
    r["nonfinite"] = 0
    gmm.validate(r, token, scene, name, case["row"])
    return r


def shard_path(cell, offset):
    return cell / f"shard_{offset:04d}.json.gz"


def collect_shard(token, scene, stage, name, offset, cases):
    path = shard_path(BANKS / scene / stage / name, offset)
    if path.exists() or len(cases) != SHARD:
        raise ValueError(path)
    rows, replays = [], {}
    for i, case in enumerate(cases, offset):
        r = execute_case(token, scene, stage, name, i, case)
        replays[i] = dict(index=i, trace=r.pop("trace"), actions=r.pop("actions"))
        rows.append(r)
    write_json(path, dict(trials=rows, replays=[replays[i] for i in replay_indices(rows)]))
    return scene, stage, name, offset


def cells():
    for stage, names in ROSTER.items():
        for scene in gmm.SCENES:
            for name in names:
                yield scene, stage, name


def pending(reg):
    for scene, stage, name in cells():
        cell = BANKS / scene / stage / name
        if (cell / "resources.json").exists():
            continue
        cases = reg["plans"][scene][stage]["cases"]
        for offset in range(0, len(cases), SHARD):
            if not shard_path(cell, offset).exists():
                yield scene, stage, name, offset, cases[offset:offset + SHARD]


def collect():
    prepare_processes()
    reg = validate_registration(read_json(REG))
    if gmm.initialize() != reg["versions"] or weights() != reg["weights_sha256"]:
        raise ValueError("Changed native runtime or ADS weights")
    jobs = list(pending(reg))
    if not jobs:
        return
    token = sha256_file(REG)
    costs = read_json(COST) if COST.exists() else dict(registration=token, runs=[])
    if costs["registration"] != token or SUMMARY.exists():
        raise ValueError("Bank is sealed or registration changed")
    start = time.perf_counter()
    process = psutil.Process()
    run = dict(started=time.time(), workers=WORKERS, planned=len(jobs) * SHARD, completed=0,
               sampled_peak_rss_bytes=0, wall_s=0., finished=False, failures=[])
    costs["runs"].append(run)
    write_json(COST, costs)
    with ProcessPoolExecutor(WORKERS, initializer=gmm.initialize) as pool:
        tasks = {pool.submit(collect_shard, token, *job): job[:4] for job in jobs}
        futures = set(tasks)
        while futures:
            done, futures = wait(futures, timeout=5, return_when=FIRST_COMPLETED)
            rss = process.memory_info().rss
            for child in process.children():
                try:
                    rss += child.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            run["sampled_peak_rss_bytes"] = max(run["sampled_peak_rss_bytes"], rss)
            for future in done:
                if future.exception() is not None:
                    error = dict(shard=tasks[future], reason=repr(future.exception()))
                    print("Failed", error, flush=True)
                    run["failures"].append(error)
                    continue
                identity = future.result()
                run["completed"] += SHARD
                print(run["completed"], *identity, round(time.perf_counter() - start, 1), flush=True)
            run["wall_s"] = time.perf_counter() - start
            if done:
                write_json(COST, costs)
    run.update(wall_s=time.perf_counter() - start, finished=not run["failures"])
    write_json(COST, costs)
    print(run, flush=True)
    if not run["finished"]:
        raise RuntimeError("Native collection incomplete, inspect collection.json")


def check_trial(r, token, scene, stage, name, i, case):
    """Recheck the compact record against the public registration without opening a replay."""
    gmm.validate_events(r)
    roles = set(scenes.ROLES[scene])
    hits = [t for t, partners, _ in r["contacts"] if partners]
    cleared = any("conflict_cleared" in flags for _, flags in r["events"])
    if not (r["index"] == i and r["registration"] == token and r["scene"] == scene
            and r["stage"] == stage and r["ads"] == name and name in ROSTER[stage]
            and all(r[k] == case[k] for k in ("row", "features", "physical_key"))
            and 0 < r["steps"] <= 150 and r["steps"] / 10 == r["seconds"]
            and 0 <= r["error"] < 1e-12 and r["background_contact"] == r["nonfinite"] == 0
            and len(r["spawn_gaps"]) == 3 and min(r["spawn_gaps"]) > .6
            and r["conflict_cleared"] == cleared and r["collision"] == bool(hits)
            and hits == [t for t, flags in r["events"] if "crash_vehicle" in flags]
            and all(not bg and set(p) <= roles for _, p, bg in r["contacts"])
            and set(r["margins"]) == roles and r["rss"] == min(r["margins"].values())
            and r["peak_bytes"] > 0 and r["wall_s"] > 0 and 0 <= r["steering_flip_rate"] <= 1
            and np.isfinite([r["min_clearance_m"], r["progress_m"], r["rss"], r["wall_s"],
                             *r["margins"].values(), *r["spawn_gaps"]]).all()
            and len(bytes.fromhex(r["trace_sha256"])) == 32 and "trace" not in r and "actions" not in r):
        raise ValueError(("Invalid bank record", scene, stage, name, i))


def check_records(rows, replays, token, scene, stage, name, cases):
    if len(rows) != SIZES[stage] or [p["index"] for p in replays] != replay_indices(rows):
        raise ValueError(("Incomplete bank or replay set", scene, stage, name))
    for i, (r, case) in enumerate(zip(rows, cases, strict=True)):
        check_trial(r, token, scene, stage, name, i, case)
    for p in replays:
        r = rows[p["index"]]
        trace, actions = p["trace"], p["actions"]
        gmm.validate(r | p, token, scene, name, r["row"])
        if (trajectory_digest(trace, actions) != r["trace_sha256"]
                or abs(clearance(scene, trace) - r["min_clearance_m"]) > 1e-12
                or scenes.flip_rate(trace, r["collision"]) != r["steering_flip_rate"]):
            raise ValueError(("Changed replay", scene, name, r["index"]))


def resources(rows, cell):
    collisions = sum(r["collision"] for r in rows)
    started, ended = min(r["started"] for r in rows), max(r["ended"] for r in rows)
    return dict(registration=rows[0]["registration"], scene=rows[0]["scene"], stage=rows[0]["stage"],
                ads=rows[0]["ads"], n=len(rows), collisions=collisions, collision_rate=collisions / len(rows),
                replays=len(replay_indices(rows)), offroad=sum(r["offroad"] for r in rows),
                conflict_cleared=sum(r["conflict_cleared"] for r in rows),
                background_contact=sum(r["background_contact"] for r in rows),
                nonfinite=sum(r["nonfinite"] for r in rows), max_error=max(r["error"] for r in rows),
                min_spawn_m=min(min(r["spawn_gaps"]) for r in rows),
                started=started, ended=ended, span_s=ended - started, worker_s=sum(r["wall_s"] for r in rows),
                simulation_s=sum(r["steps"] for r in rows) / 10,
                peak_worker_bytes=max(r["peak_bytes"] for r in rows),
                trials_sha256=sha256_file(cell / "trials.json.gz"),
                replays_sha256=sha256_file(cell / "replays.json.gz"))


def verify_cell(reg, token, scene, stage, name):
    cell = BANKS / scene / stage / name
    rows, replays = (read_json(cell / f"{k}.json.gz") for k in ("trials", "replays"))
    check_records(rows, replays, token, scene, stage, name, reg["plans"][scene][stage]["cases"])
    receipt = resources(rows, cell)
    if receipt != read_json(cell / "resources.json"):
        raise ValueError(("Resource mismatch", cell))
    return receipt


def seal():
    reg = validate_registration(read_json(REG))
    token = sha256_file(REG)
    for scene, stage, name in cells():
        cell = BANKS / scene / stage / name
        paths = [shard_path(cell, i) for i in range(0, SIZES[stage], SHARD)]
        receipt = cell / "resources.json"
        if not receipt.exists():
            if not all(p.exists() for p in paths):
                continue
            rows, kept = [], {}
            for path in paths:
                part = read_json(path)
                rows.extend(part["trials"])
                kept.update({r["index"]: r for r in part["replays"]})
            replays = [kept[i] for i in replay_indices(rows)]
            check_records(rows, replays, token, scene, stage, name, reg["plans"][scene][stage]["cases"])
            freeze(cell / "trials.json.gz", rows)
            freeze(cell / "replays.json.gz", replays)
            freeze(receipt, resources(rows, cell))
        if any(p.exists() for p in paths):
            verify_cell(reg, token, scene, stage, name)
            for path in paths:
                path.unlink(missing_ok=True)
            print("Sealed", scene, stage, name, flush=True)


def summarize():
    seal()
    reg = validate_registration(read_json(REG))
    token = sha256_file(REG)
    cost = read_json(COST)
    if cost["registration"] != token or not cost["runs"][-1]["finished"]:
        raise ValueError("Unfinished native pool")
    table = {s: {} for s in gmm.SCENES}
    for scene, stage, name in cells():
        table[scene][name] = verify_cell(reg, token, scene, stage, name)
    records = [r for row in table.values() for r in row.values()]
    total = {k: sum(r[k] for r in records) for k in
             ("n", "collisions", "offroad", "conflict_cleared", "nonfinite", "background_contact",
              "worker_s", "simulation_s", "replays")}
    total.update(max_error=max(r["max_error"] for r in records),
                 min_spawn_m=min(r["min_spawn_m"] for r in records),
                 peak_worker_bytes=max(r["peak_worker_bytes"] for r in records),
                 sampled_peak_rss_bytes=max(r["sampled_peak_rss_bytes"] for r in cost["runs"]),
                 pool_wall_s=sum(r["wall_s"] for r in cost["runs"] if r["finished"]),
                 span_s=max(r["ended"] for r in records) - min(r["started"] for r in records))
    counts = {stage: sum(r["n"] for r in records if r["stage"] == stage) for stage in ROSTER}
    if (counts != dict(history=21600, target=57600) or total["n"] != 79200 or len(records) != 84
            or total["background_contact"] or total["nonfinite"] or not 0 <= total["max_error"] < 1e-12):
        raise ValueError("Incomplete or invalid bank")
    print(total, flush=True)
    return freeze(SUMMARY, dict(registration_sha256=token, collection_sha256=sha256_file(COST),
                                workers=WORKERS, versions=reg["versions"], runs=cost["runs"],
                                executions=counts, total=total, ads=gmm.ADS, scenes=table))


if __name__ == "__main__":
    commands = dict(register=register, collect=collect, seal=seal, summarize=summarize)
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit("Choose register, collect, seal or summarize")
    commands[sys.argv[1]]()
