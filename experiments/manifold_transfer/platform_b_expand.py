"""Post-registration Platform B expansion. Physical admission never consumes method scores."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache/metadrive_agents"


def paths():
    head = [str(p) for p in (ROOT, CACHE/"metadrive", CACHE/"physics_runtime", CACHE/"OSRL",
                             CACHE/"runtime/Lib/site-packages")]
    sys.path[:] = head + [p for p in sys.path if p not in head]
    old = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    os.environ["PYTHONPATH"] = os.pathsep.join(head + [p for p in old if p and p not in head])
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


paths()
import numpy as np
from controllers.metadrive.published import MANIFEST, checked_file
from experiments.low_rate.design import MD_H, MD, native_key
from experiments.low_rate.junction_conflicts import Junction
from experiments.low_rate.metadrive import NeighborsMPC, Ramp, ROLES
from experiments.low_rate.route_checks import MAPS, WEAVE, ROLES as JUNCTION_ROLES
from experiments.collection.metadrive.audit_feedback import recompute
from experiments.collection.metadrive.gate_zero import SEED, initialize_runtime, road_config
from experiments.collection.metadrive.scenes import HORIZON
from experiments.parallel import prepare_processes
from experiments.storage import freeze, read_json, sha256_file, write_json

OUT = ROOT/"results/manifold_transfer/platform_b_expansion"
LOW = ROOT/"results/low_rate"
ISO = LOW/"qualification/metadrive/isolated/registration.json"
CONF = LOW/"confirmation"
BANKS = [LOW/"pilot/ramp_arrival_strata", *[CONF/"banks"/("two_vehicle_"+name) for name in
         ("unsignalized_intersection", "t_junction_merge", "unprotected_left_turn")]]
ROUND1 = ("md_cdt", "md_cpq_hist", "ts2c_bc_teacher")
ROUND1_SHA = "5e1295ec74d03cd73fc7911b90dda4568fd17ebac362b34177b11b0a01228575"
OSRL = ("coptidice", "bcql", "bearl")
ROUTE = {
    "route_idm_mobil": dict(headway_s=1.3, desired_speed_mps=16., politeness=.5, rear_brake_limit=2.5),
    "route_fvdm_lane": dict(headway_s=1.8, desired_speed_mps=16., velocity_gain=.5, rear_brake_limit=4.),
    "route_beam": dict(horizon_steps=5, beam_width=12, desired_speed_mps=16.),
}
ROUND2 = (*OSRL, "md_idm_policy", *ROUTE)
CANDIDATES = ROUND1 + ROUND2
PARADIGM = {a: "learning" if a in OSRL else "planning" for a in ROUND2}
EXISTING = ("ccppo_round", "cl_inter", "md_ppo_hist", "di_drive_macro_dqn", "frenet_lattice", "cbf_qp")
WORKERS = min(8, max(2, (os.cpu_count() or 1)//2))
FROZEN = "05755dd67dbec6cf14c5da093aed877fb79da63dc682ed6b4da9f2f27057001a"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def runtime():
    paths()
    import torch
    versions = initialize_runtime()
    torch.set_num_threads(1)
    require(versions == dict(metadrive="0.4.3", panda3d="1.10.13", numpy="2.2.6"), versions)
    return versions


class RouteDriver(NeighborsMPC):
    def __init__(self, env, profile, kind):
        from controllers.highway.decision_interface import DecisionInterface
        from controllers.highway.rule import RuleController
        from controllers.highway.search import SearchController
        super().__init__(env)
        controller = SearchController if profile == "route_beam" else RuleController
        self.driver = DecisionInterface(controller(profile.removeprefix("route_"), ROUTE[profile]))
        self.lanes = (0., 3.5, 7.) if kind in (None, WEAVE) else (-7., -3.5, 0.)

    def act(self, ego, tick, obs):
        from driving_envs.highway.observation import VehicleState, VisibleWorld
        if tick % 2 == 0:
            point = self.route.projection(ego.position, ego.heading_theta)
            state = VehicleState("ego", point.s_m, point.lateral_m, ego.speed,
                                 point.heading_error, ego.LENGTH, ego.WIDTH)
            traffic = self.visible_neighbor(ego, obs)
            control = self.driver.act(VisibleWorld(tick / 10, state, traffic, self.lanes, 30.))
            control = control.limited(state.speed, state.length)
            throttle = control.acceleration / (3 if control.acceleration >= 0 else 8)
            wheelbase = ego.FRONT_WHEELBASE + ego.REAR_WHEELBASE
            curvature = self.route.curvature_at_s(point.s_m + .1 * ego.speed)
            steer = control.steering + math.atan(wheelbase * curvature)
            self.action = np.clip([steer / math.radians(ego.max_steering), throttle], -1, 1)
        return self.action


class _Candidate:
    def __init__(self, profile, kind=None):
        from metadrive import MetaDriveEnv
        require(profile in CANDIDATES, profile)
        self.kind = kind
        config = road_config("SrS" if kind is None else MAPS[kind], HORIZON)
        config["random_spawn_lane_index"] = False
        config["vehicle_config"]["lidar"]["num_others"] = 2 if profile in ROUTE else 0
        if profile == "md_cdt":
            config["crash_vehicle_penalty"] = 0.0
        self.profile = profile
        self.vehicles, self.routes, self.pairs = {}, {}, set()
        self.env = MetaDriveEnv(config)

    def make_policy(self):
        if self.profile in OSRL:
            import torch
            from experiments.collection.metadrive.verify_candidates import load_osrl
            policy = load_osrl(self.profile)
            # BCQL samples a VAE latent. Model cache hits must not shift the episode RNG.
            torch.manual_seed(SEED)
            return (lambda obs, tick: policy(obs)), policy
        if self.profile == "md_idm_policy":
            from metadrive.policy.idm_policy import IDMPolicy
            policy = IDMPolicy(self.env.agent, SEED)
            return (lambda obs, tick: policy.act()), policy
        if self.profile in ROUTE:
            policy = RouteDriver(self.env, self.profile, self.kind)
            return (lambda obs, tick: policy.act(self.env.agent, tick, obs)), policy
        act, detail = super().make_policy()
        if self.profile == "md_cdt":
            # Both inherited run loops call make_policy once, after their final reset.
            env = self.env
            ego = env.agent
            step = env.step

            def step_with_feedback(action):
                obs, reward, terminated, truncated, info = step(action)
                detail.feedback(obs, ego.speed_km_h, reward, info["cost"])
                return obs, reward, terminated, truncated, info

            env.step = step_with_feedback
        return act, detail


class ExpansionRamp(_Candidate, Ramp):
    pass


class ExpansionJunction(_Candidate, Junction):
    pass


def hashes():
    from experiments.low_rate.md_qualification import actor
    a_files = sorted(p for folder in ("controllers/highway/checkpoints", "cache/highway_agents/online_mc")
                     for p in (ROOT/folder).rglob("*") if p.suffix in {".pt", ".npz", ".pth", ".zip"})
    platform_a = {p.relative_to(ROOT).as_posix():sha256_file(p) for p in a_files}
    require(len(platform_a) >= 13, "Missing Platform A checkpoints")
    pinned = read_json(BANKS[1]/"registration.json")["weights"]
    platform_b = {}
    for name in (*MD_H, *EXISTING):
        expected = pinned[name]["actor"].get("sha256")
        if name not in ("target_linear_mpc", "frenet_lattice", "cbf_qp"):
            require(expected and actor(name)["sha256"] == expected, name)
        else:
            require(expected is None, name)
        platform_b[name] = expected
    catalog = read_json(MANIFEST)
    osrl = MANIFEST.with_name("osrl_candidates.json")
    profiles = catalog["profiles"] | catalog["candidates"] | read_json(osrl)
    known = set(platform_a.values()) | set(platform_b.values())
    checked = {}
    for name in (*ROUND1, *OSRL):
        info = profiles[name]
        files = {}
        for field in (("checkpoint",) if name=="ts2c_bc_teacher" else ("checkpoint", "config")):
            item = info[field]
            digest = sha256_file(checked_file(item))
            require(digest == item["sha256"] and digest not in known, (name, field, digest))
            files[item["path"]] = digest
            known.add(digest)
        checked[name] = files
    return dict(manifest=sha256_file(MANIFEST), osrl=sha256_file(osrl), platform_a=platform_a, platform_b=platform_b,
                candidates=checked, overlap=[], null_weight="planner without a checkpoint")


def screen_inputs(bank):
    spec = read_json(bank/"registration.json")
    name = spec["scene"]
    if bank == BANKS[0]:
        parent = LOW/"screen/stratified_ramp/registration.json"
        base = parent.parent/name/"base"
        kind = None  # The ramp pilot predates the domain field.
    else:
        kind = spec["domain"]["kind"]
        base = CONF/"screen"/name/"base"
        parent = CONF/"replacements"/name/"registration.json"
        if not parent.exists():
            parent = CONF/"registration.json"
    reg = base/"registration.json"
    meta = read_json(reg)
    require(meta.get("source", meta.get("parent")) == sha256_file(parent)
            and meta["level"] == "base" and meta.get("name", meta.get("scene")) == name
            and meta.get("slot", name) == bank.name, reg)
    source = read_json(parent)
    design = source["design"]
    if kind:
        require(source.get("domain", source.get("domains", {}).get(name)) == spec["domain"], name)
    rows = design.get(name, design)["base"]["coordinates"]
    require(len(rows) == len(set(map(tuple, rows))) == 200, name)
    trials = base/"trials.json.gz"
    require(read_json(base/"gate.json")["trials"] == sha256_file(trials), trials)
    original = read_json(trials)
    digest = sha256_file(reg)
    require(spec["roster"]["history"] == MD_H, name)
    for a, cases in original.items():
        require([r["coordinate"] for r in cases] == rows and
                all(r["registration"] == digest and r["ads"] == a for r in cases), a)
    split = spec["design"]
    h, t = [split[k]["coordinates"] for k in ("history", "target")]
    require((len(h), len(t)) == (800, 1200) and len(set(map(tuple, h+t+rows))) == 2200, name)
    if not kind:
        require(len({native_key(MD, x) for x in h+t+rows}) == 2200, name)
    receipt = dict(bank=sha256_file(bank/"registration.json"), base=digest, parent=sha256_file(parent),
                   trials=sha256_file(trials), kind=kind, scene=name, unique_history_and_target=2000)
    return receipt, rows, original


def episode(name, kind, row, roles, target):
    import psutil
    start = perf_counter()
    sim = ExpansionJunction(name, kind) if kind else ExpansionRamp(name)
    try:
        r = sim.run(row, roles)
        if not kind:
            route = sim.routes[row[0]].ego
            r["error"] = max((abs(r["margins"][k] - recompute(
                [[f["ego"], f[k]] for f in r["trace"]], route)) for k in roles), default=0.)
            r["lateral_m"] = [float(route.projection(f["ego"][:2], f["ego"][4]).lateral_m)
                              for f in r["trace"]]
    finally:
        sim.close()
    r["elapsed"] = perf_counter()-start
    r["peak_rss"] = psutil.Process().memory_info().peak_wset
    r["rss_recompute_error"] = r["error"]
    if target and not r["collision"]:
        from experiments.low_rate.confirmation_evaluation import quality
        r["driving_quality"] = quality(r, "metadrive")
    return r


def validate(r, name, row, roles, registration):
    json.dumps(r, allow_nan=False)
    impacts = [t for t, p, _ in r["contacts"] if p]
    require(r["ads"] == name and r["coordinate"] == row and r["registration"] == registration
            and 0 <= r["rss_recompute_error"] == r["error"] < 1e-12
            and r["background_contact"] is False and not any(b for _, _, b in r["contacts"])
            and impacts == [t for t, flags in r["events"] if "crash_vehicle" in flags]
            and all(set(p) <= set(roles) for _, p, _ in r["contacts"])
            and r["collision"] == bool(impacts)
            and r["first_collision_s"] == (impacts[0]/10 if impacts else None)
            and len(r["trace"]) == r["steps"]+1 == len(r["actions"])+1
            and r["seconds"] == r["steps"]/10
            and all(set(f) == {"ego", *roles} for f in r["trace"])
            and set(r["first_visible"]) == set(r["deviations"]) == set(roles)
            and (not roles or r["rss"] == min(r["margins"][k] for k in roles)),
            (name, row, "invalid native evidence"))


def case(job):
    path, name, kind, row, roles, registration, stage = job
    lock = path.with_suffix(".sha256")
    if not path.exists():
        require(not lock.exists(), path)
        r = episode(name, kind, row, roles, stage=="native")
        r.update(registration=registration, stage=stage, kind=kind, requested_roles=list(roles))
        validate(r, name, row, roles, registration)
        write_json(path, r)
    digest = sha256_file(path)
    r = read_json(path)
    validate(r, name, row, roles, registration)
    require((r["stage"], r["kind"], r["requested_roles"]) == (stage, kind, list(roles)), path)
    if lock.exists():
        require(lock.read_text() == digest, path)
    else:
        tmp = lock.with_suffix(".sha256.tmp")
        tmp.write_text(digest)
        tmp.replace(lock)
    require(sha256_file(path) == lock.read_text(), path)
    if stage != "isolated":
        for field in ("trace", "actions", "lateral_m"):
            r.pop(field, None)
    return dict(**r, file_sha256=digest, size=path.stat().st_size)


def isolated_jobs(name, rows, registration):
    for i, row in enumerate(rows):
        options = dict(empty=(), dual=ROLES)
        if i == 0:
            options.update(reverse=ROLES[::-1], ramp_merger=ROLES[:1], adj_passer=ROLES[1:])
        for label, roles in options.items():
            path = OUT/"isolated"/name/f"{i}_{label}.json.gz"
            yield (i, label), (path, name, None, row, roles, registration, "isolated")


def capability(cases):
    require(len(cases) == 21, "Incomplete isolated suite")
    crossings = early = interactions = 0
    for i in range(9):
        empty, dual = cases[i, "empty"], cases[i, "dual"]
        d = empty["coordinate"][1]
        crossings += empty["progress_m"] >= d+5
        early += empty["noncollision_offroad"] and empty["progress_m"] < d+5
        n = min(empty["steps"], dual["steps"])
        delta = np.array(empty["actions"][:n])[:, 1] - np.array(dual["actions"][:n])[:, 1]
        visible = any(t is not None for t in dual["first_visible"].values())
        interactions += int(visible and max(dual["deviations"].values()) <= 2 and (
            dual["collision"] or dual["progress_m"] >= d or abs(delta).max() > .1))
    stable = all(cases[0, "dual"][k] == cases[0, "reverse"][k]
                 for k in ("actions", "trace", "contacts", "events"))
    error = max(r["error"] for r in cases.values())
    reasons = [key for key, fail in (("crossings < 5", crossings < 5), ("early > 0", early > 0),
               ("interactions < 5", interactions < 5), ("replay mismatch", not stable),
               ("invalid RSS", not 0 <= error < 1e-12)) if fail]
    return dict(crossings=crossings, early=early, interactions=interactions, replay_identical=stable,
                error=error, qualified=not reasons, reasons=reasons, **resources(cases.values()),
                files={f"{i}_{k}":r["file_sha256"] for (i,k),r in cases.items()})


def resources(rows):
    return dict(executions=len(rows), execution_wall_sum_s=sum(r["elapsed"] for r in rows),
                simulation_s=sum(r["seconds"] for r in rows), peak_worker_bytes=max(r["peak_rss"] for r in rows),
                max_error=max(r["error"] for r in rows), bytes=sum(r["size"] for r in rows))


def blind(name, kind, rows, original):
    from experiments.low_rate.blind_gate import assess
    from experiments.low_rate.screen_gate import classify
    require(len(rows) == 200 and [r["coordinate"] for r in rows] ==
            [r["coordinate"] for r in original[MD_H[0]]], name)
    table = {**original, name:rows}
    families = {k:k for k in table}
    gate = assess(kind, table, MD_H, families) if kind else classify(table, MD_H, families, False)
    result = gate["summary"][name]
    reasons = []
    if kind:
        reasons.extend(gate["physical_review"].get(name, []))
    else:
        for key, bad in (("noncollision departure", result["noncollision_offroad"] >= 10),
                         ("early impact", result["early"] > 3), ("background contact", result["background"])):
            if bad:
                reasons.append(key)
        reasons.extend("no exposure "+k for k,v in result["exposure"].items() if not v)
        require(bool(reasons) == (name in gate["physical_review"]), name)
    result["max_deviation_m"] = max(max(r["deviations"].values()) for r in rows)
    if result["max_deviation_m"] >= 2:
        reasons.append("deviation >= 2 m")
    if result["group"] not in ("core", "adjacent"):
        reasons.append("collisions outside 6..32")
    return dict(**result, passed=not reasons, reasons=reasons, **resources(rows))


def collect(pool, name, bank, kind, rows, registration, stage):
    roles = JUNCTION_ROLES[kind] if kind else ROLES
    folder = OUT/stage/bank.name/name
    jobs = [(folder/f"{i:04d}.json.gz", name, kind, row, roles, registration, stage)
            for i,row in enumerate(rows)]
    records = list(pool.map(case, jobs))
    for r, job in zip(records, jobs, strict=True):
        require(sha256_file(job[0]) == r["file_sha256"], job[0])
    index = folder/"trials.json.gz"
    freeze(index, records)
    return records, sha256_file(index)


def round_one(inputs):
    """Keep the first registration and the byte-identical original audit for future resumes."""
    path = OUT/"admission_audit_round1.json"
    if not path.exists():
        source = OUT/"admission_audit.json"
        require(sha256_file(source) == ROUND1_SHA, source)
        with path.open("xb") as stream:
            stream.write(source.read_bytes())
    require(sha256_file(path) == ROUND1_SHA, path)
    prior = read_json(path)
    reg = OUT/"registration.json"
    require(prior["registration"] == sha256_file(reg) and prior["protocol"] == read_json(reg)
            and prior["protocol"]["screens"] == {b.name:v[0] for b,v in inputs.items()}
            and prior["early_stop"] and not prior["admitted"]
            and tuple(prior["candidates"]) == ROUND1, path)
    for name, item in prior["candidates"].items():
        require(item == read_json(OUT/"decisions"/(name+".json")), name)
        for key, digest in item["isolated"]["files"].items():
            verify_file(OUT/"isolated"/name/(key+".json.gz"), digest)
        for scene, result in item["screens"].items():
            folder = OUT/"screen"/scene/name
            index = folder/"trials.json.gz"
            require(sha256_file(index) == result["trials_sha256"], index)
            records = read_json(index)
            require(len(records) == 200, index)
            for i, r in enumerate(records):
                verify_file(folder/f"{i:04d}.json.gz", r["file_sha256"])
    return prior


def verify_file(path, digest):
    require(sha256_file(path) == path.with_suffix(".sha256").read_text() == digest, path)


def admit(pool, inputs, registration, protocol):
    prior = round_one(inputs)
    audit = dict(registration=registration, protocol=protocol, admitted=[], candidates=dict(prior["candidates"]),
                 round1=prior, round1_sha256=ROUND1_SHA,
                 new_physical_calls_during_selection=0, selector_calls=0, target_trials=0)
    for name in ROUND2:
        if len(audit["admitted"]) == 2:
            audit["candidates"][name] = dict(skipped="two candidates already admitted")
            continue
        jobs = dict(isolated_jobs(name, read_json(ISO)["rows"], registration))
        suite = capability(dict(zip(jobs, pool.map(case, jobs.values()), strict=True)))
        print(name, "isolated", {k:v for k,v in suite.items() if k!="files"}, flush=True)
        item = dict(isolated=suite, screens={}, passed_scenes=[], admitted=False)
        audit["candidates"][name] = item
        for bank, (meta, rows, original) in inputs.items():
            records, digest = collect(pool, name, bank, meta["kind"], rows, registration, "screen")
            result = blind(name, meta["kind"], records, original)
            item["screens"][bank.name] = dict(**result, trials_sha256=digest)
            if result["passed"]:
                item["passed_scenes"].append(bank.name)
            print(name, bank.name, result, flush=True)
        item["reasons"] = list(suite["reasons"])
        if len(item["passed_scenes"]) < 2:
            item["reasons"].append("fewer than two eligible scenes")
        if not item["reasons"]:
            item["admitted"] = True
            audit["admitted"].append(name)
        freeze(OUT/"decisions"/(name+".json"), item)
    audit["early_stop"] = len(audit["admitted"]) < 2
    path = OUT/"admission_audit.json"
    if sha256_file(path) == ROUND1_SHA:
        write_json(path, audit)
    return freeze(path, audit)


def main():
    from experiments.manifold_transfer.evaluate import frozen
    require(frozen()[0] == FROZEN, "Calibration changed")
    prepare_processes()
    versions = runtime()
    checked = hashes()
    inputs = {bank:screen_inputs(bank) for bank in BANKS}
    iso = read_json(ISO)
    require(iso["code"] == sha256_file(ROOT/"experiments/low_rate/md_cold.py")
            and iso["parent"] == sha256_file(ISO.parents[1]/"registration.json")
            and len(iso["rows"]) == 9, ISO)
    protocol = dict(calibration=FROZEN, code=sha256_file(Path(__file__)), order=ROUND2,
                    round1_sha256=ROUND1_SHA, paradigms=PARADIGM, route=ROUTE, policy_seed=SEED,
                    cap=2, minimum_scenes=2, isolated=sha256_file(ISO), runtime=versions, workers=WORKERS,
                    hashes=checked, screens={b.name:m for b,(m,_,_) in inputs.items()})
    reg = OUT/"registration_round2.json"
    freeze(reg, protocol)
    registration = sha256_file(reg)
    print("Gate 1 passed", registration, versions, WORKERS, flush=True)
    with ProcessPoolExecutor(WORKERS, initializer=runtime) as pool:
        audit = admit(pool, inputs, registration, protocol)
        if audit["early_stop"]:
            print("EARLY STOP", audit["admitted"], flush=True)
            return
        for name in audit["admitted"]:
            for scene in audit["candidates"][name]["passed_scenes"]:
                bank = next(b for b in BANKS if b.name == scene)
                meta = inputs[bank][0]
                require(sha256_file(bank/"registration.json") == meta["bank"], scene)
                rows = read_json(bank/"registration.json")["design"]["target"]["coordinates"]
                records, digest = collect(pool, name, bank, meta["kind"], rows, registration, "native")
                require(len(records) == 1200 and all(r["collision"] or "driving_quality" in r
                                                     for r in records), scene)
                freeze(OUT/"native"/scene/name/"resources.json", dict(**resources(records), trials_sha256=digest))
                print("native", name, scene, resources(records), flush=True)


if __name__ == "__main__":
    main()
