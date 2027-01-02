"""Prospective natural-pool confirmation. Run as a module from the repository root.

Use register, screen, collect_hist / collect_target, train, replay, aggregate.
Merge preceding outputs under --input-dir (defaults to --out-dir). Keep
pool_registration.json with the inputs. Shard indices start at zero. Physical
shards partition rows per ADS, train shards partition scene/slice pairs and
replay shards partition paired prefixes. Use separate history-only inputs
for training with Colab wrappers. Both slices are trained and replayed by
default. For TD3 fallback merge td3_fresh/ and screen --ads md_td3_fresh
after the cached candidates have failed. All admission uses screen data only.
"""
import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
import json
from math import fsum
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.storage import freeze, read_json, sha256_file

from . import coupled_traffic, digest, naturalistic_pool_design as d, payload, require, resampling
from .coupled_traffic import BUDGET, SEEDS
from .naturalistic_pool_design import gmm

ARMS = ("Ours", "U1_v2", "embed_only", "CM-SPGP", "Pooling-Only",
        "Binary-Strict-GP", "HyperBO", "ATSLG")
SLICES = ("full_m6", "single_source_mismatch")
CACHED = d.NEW_LEARNING_CANDIDATES[:-1]
FRESH = d.NEW_LEARNING_CANDIDATES[-1]
REG = "pool_registration.json"
PARAMS = {
    "route_beam": dict(horizon_steps=5, beam_width=12, desired_speed_mps=16.),
    "route_nonlinear_mpc": dict(desired_speed_mps=15., headway_s=1.4, horizon_s=2, effort_weight=.12),
    "route_uct": dict(desired_speed_mps=15., horizon_steps=5, iterations=96, exploration=1.15),
}
# No U2 winner is specified for this eight-arm protocol.
PRIMARY = {"full_m6": ("Ours", "CM-SPGP"), "single_source_mismatch": ("U1_v2", "Ours")}


class ExtendedRouteDriver:
    """Reuse the Platform B projection, visible neighbors, clipping and curvature feedforward."""
    def __init__(self, env, profile, kind=None):
        from controllers.highway.decision_interface import DecisionInterface
        from controllers.highway.optimization import OptimizationController
        from controllers.highway.search import SearchController

        if profile == "route_nonlinear_mpc":
            policy = OptimizationController("nonlinear_trajectory", PARAMS[profile])
        else:
            policy = SearchController(profile.removeprefix("route_"), PARAMS[profile])
        self.driver = DecisionInterface(policy)
        self.lanes = (0., 3.5, 7.) if kind is None else (-7., -3.5, 0.)
        if env is not None:
            from experiments.low_rate.metadrive import NeighborsMPC
            self.adapter = NeighborsMPC(env)
            self.adapter.driver = self.driver

    def act(self, ego, tick, obs):
        from experiments.manifold_transfer.platform_b_expand import RouteDriver
        self.adapter.lanes = self.lanes
        return RouteDriver.act(self.adapter, ego, tick, obs)


@lru_cache(None)
def runtime():
    if (Path(__file__).resolve().parents[2]/"cache/metadrive_agents/metadrive/metadrive").is_dir():
        return gmm.initialize()
    # Colab can have the matching simulator installed directly.
    from .coupled_traffic_env import initialize
    return initialize()


@lru_cache(None)
def _native_type():
    runtime()
    from metadrive import MetaDriveEnv
    from experiments.manifold_transfer import naturalistic_gmm_scenes as sc, platform_b_expand as platform

    class ExtendedNative(platform._Candidate, sc.Native):
        def __init__(self, scene, profile, root):
            self.scene, self.profile, self.root = scene, profile, root
            self.kind = {gmm.MERGE: None, gmm.SCP: sc.CROSS, gmm.LEFT: sc.LEFT_KIND}.get(scene, scene)
            self.vehicles, self.routes, self.pairs = {}, {}, set()
            cfg = sc.road_config(sc.MAPS[scene], sc.HORIZON, official=profile == "md_ppo_expert")
            cfg["random_spawn_lane_index"] = False
            if profile in sc.PLANNERS or profile.startswith("route_") or profile == FRESH:
                cfg["vehicle_config"]["lidar"]["num_others"] = 2
            if profile == "md_cdt":
                cfg["crash_vehicle_penalty"] = 0.
            self.dim = 259 + 4*cfg["vehicle_config"]["lidar"]["num_others"]
            self.env = MetaDriveEnv(cfg)

        def make_policy(self):
            if self.profile in PARAMS:
                driver = ExtendedRouteDriver(self.env, self.profile, self.kind)
                driver.lanes = sc.LANES if self.scene in (gmm.LVD, gmm.CUT) else (
                    (0., 3.5, 7.) if self.scene == gmm.MERGE else (0.,))
                return lambda obs, tick: driver.act(self.env.agent, tick, obs), driver
            if self.profile == FRESH:
                import torch
                actor = td3_actor(self.dim)
                actor.load_state_dict(torch.load(self.root/"td3_fresh/actor.pt", map_location="cpu",
                                                 weights_only=True))
                actor.eval().requires_grad_(False)
                return lambda obs, tick: actor(torch.as_tensor(obs, dtype=torch.float32)).numpy(), actor
            if self.profile in (*platform.OSRL, "md_cdt"):
                return super().make_policy()
            return sc.Native.make_policy(self)

    return ExtendedNative


def ExtendedNative(scene, profile, root=Path(".")):
    return _native_type()(scene, profile, root)


def native(scene, ads, row, empty=False, root=Path(".")):
    from experiments.collection.metadrive.feedback import minimum_envelope_clearance
    start = perf_counter()
    sim = ExtendedNative(scene, ads, root)
    try:
        r = sim.run(row, empty)
        trace = r.pop("trace")
        actions = r.pop("actions")
        require(len(trace) == len(actions)+1 == r["steps"]+1 and r["seconds"] == r["steps"]/10
                and 0 <= r["error"] < 1e-12, "Native audit")
        gmm.validate_events(r)
        require([t for t, hits, _ in r["contacts"] if hits] ==
                [t for t, flags in r["events"] if "crash_vehicle" in flags], "Contact mismatch")
        r["trace_sha256"] = digest(dict(trace=trace, actions=actions))
        r["clearance"] = min((minimum_envelope_clearance([[f["ego"], f[role]] for f in trace])
                              for role in r["margins"]), default=None)
        r["wall_s"] = perf_counter()-start
        json.dumps(r, allow_nan=False)
        return r
    finally:
        sim.close()


def gated_plan(scene, counts):
    runtime()
    from metadrive import MetaDriveEnv
    from experiments.manifold_transfer import naturalistic_gmm_scenes as sc
    cfg = sc.road_config(sc.MAPS[scene], sc.HORIZON)
    cfg["random_spawn_lane_index"] = False
    env = MetaDriveEnv(cfg)
    try:
        env.reset(seed=sc.SEED)
        designs = [sc.geometry(env, scene, i) for i in range(sc.VARIANTS[scene])]
        require(digest([v.stations for v in designs]) == digest([v.stations for v in d.designs(scene)]),
                "Native stations changed")

        def gate(row):
            design = designs[row[0]]
            try:
                return sc.gate(env, design, scene, row)
            except IndexError:
                if scene != gmm.LVD:
                    raise
                # Bank convention for lead-braker forecasts beyond the last tangent.
                station, speed = sc.placements(scene, row, design.stations)[1]
                t = np.arange(sc.HORIZON*5+1)/50
                v = np.maximum(2.5, speed-row[4]*np.minimum(sc.braking_time(t), 2.))
                if station + np.sum(np.diff(t)*.5*(v[1:]+v[:-1])) < design.paths[1].length_m:
                    raise
                return "nominal_route_end"

        return d.generate_pool_specs(scene, counts, gate=gate)
    finally:
        env.close()


def policy_pins():
    directory = Path(__file__).resolve().parents[2]/"controllers/metadrive"
    catalog = read_json(directory/"sources.json")
    profiles = catalog["profiles"] | catalog["candidates"] | read_json(directory/"osrl_candidates.json")
    weights = {a: profiles[a]["checkpoint"]["sha256"] for a in CACHED}
    old = read_json(d.BANK)["weights_sha256"]
    require(len(set(weights.values())) == len(weights) and set(weights.values()).isdisjoint(old.values()),
            "Candidate checkpoint already used")
    return {**old, **weights}


def register(args):
    path = args.out_dir/REG
    require(not path.exists(), "Pool already frozen")
    plans = {s: gated_plan(s, args.counts) for s in args.scenes}
    shared = set()
    for scene, plan in plans.items():
        require(d.verify_disjoint_pools(scene, plan, args.counts, gated=True, shared=shared)
                == plan["audit"], "Registration audit")
    preferred = args.new_targets or d.DEFAULT_NEW_TARGETS
    require(len(preferred) == 4 and set(d.NEW_NONLEARNING) <= set(preferred)
            and preferred[-1] in d.NEW_LEARNING_CANDIDATES, "Expected three planners and one learner")
    reg = dict(registered_utc=datetime.now(timezone.utc).isoformat(), plans=plans, counts=args.counts,
               versions=runtime(), bank_sha256=sha256_file(d.BANK), pilot_sha256=sha256_file(gmm.REG),
               models_sha256=sha256_file(gmm.MODELS), seeds=d.SEEDS, gate=d.GATE, params=PARAMS,
               history=d.HISTORY, targets=d.EXISTING_TARGETS, new_targets=preferred, weights=policy_pins(),
               candidates=d.NEW_LEARNING_CANDIDATES, allow_partial=args.allow_partial_scenes,
               mismatch={s: args.mismatch_source or d.HISTORY[d.SCENES.index(s)] for s in plans},
               arms=ARMS, primary=PRIMARY, endpoint="AURC", budget=BUDGET, prefixes=SEEDS,
               planned_blocks=12, p_min=2**-11, min_blocks_holm=7,
               physics_hz=50, control_hz=10, horizon=150, empty="first screen row per variant",
               inference="two-sided exact ADS sign flips, Holm over two AURC tests",
               stopping="all registered seeds and admitted cells, no interim efficacy analysis")
    freeze(path, dict(reg, sha256=digest(reg)))


def td3_actor(dim):
    from torch import nn
    return nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                         nn.Linear(256, 2), nn.Tanh())


def train_learning(args):
    """TD3 on independent procedural maps. No registered case or target feedback."""
    from copy import deepcopy
    import torch
    from torch import nn
    runtime()
    from metadrive import MetaDriveEnv
    from experiments.collection.metadrive.gate_zero import road_config
    root = args.out_dir/"td3_fresh"
    root.mkdir(parents=True, exist_ok=False)
    device, dim = args.device, 259+4*2
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    actor = td3_actor(dim).to(device)
    critics = nn.ModuleList(nn.Sequential(nn.Linear(dim+2, 256), nn.ReLU(), nn.Linear(256, 256),
                                          nn.ReLU(), nn.Linear(256, 1)) for _ in range(2)).to(device)
    target, twins = deepcopy(actor), deepcopy(critics)
    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_q = torch.optim.Adam(critics.parameters(), lr=3e-4)
    cap = min(args.steps, 100000)
    buffer = np.empty((cap, 2*dim+4), np.float32)
    cfg = road_config(4, 150)
    cfg.update(start_seed=100000+args.seed, num_scenarios=200, traffic_density=.1)
    cfg["vehicle_config"]["lidar"]["num_others"] = 2
    env = MetaDriveEnv(cfg)
    updates = 0
    try:
        done = True
        for i in range(args.steps):
            if done:
                obs, _ = env.reset(seed=int(cfg["start_seed"]+rng.integers(200)))
            with torch.no_grad():
                action = actor(torch.as_tensor(obs, dtype=torch.float32, device=device)).cpu().numpy()
            action = rng.uniform(-1, 1, 2) if i < min(1000, args.steps//10) else (
                action+rng.normal(0, .1, 2)).clip(-1, 1)
            nxt, reward, terminal, limit, _ = env.step(action)
            done = terminal or limit
            buffer[i % cap] = np.r_[obs, action, reward, float(terminal), nxt]
            require(np.isfinite(buffer[i % cap]).all(), "Nonfinite TD3 transition")
            obs = nxt
            batch = torch.as_tensor(buffer[rng.integers(min(i+1, cap), size=128)], device=device)
            x, a, r, end, z = batch.split([dim, 2, 1, 1, dim], 1)
            with torch.no_grad():
                noisy = (target(z)+(.2*torch.randn_like(a)).clamp(-.5, .5)).clamp(-1, 1)
                y = r + .99*(1-end)*torch.minimum(*(q(torch.cat([z, noisy], 1)) for q in twins))
            loss = sum((q(torch.cat([x, a], 1))-y).square().mean() for q in critics)
            require(torch.isfinite(loss), "TD3 loss")
            opt_q.zero_grad()
            loss.backward()
            opt_q.step()
            if i % 2 == 0:
                opt_a.zero_grad()
                (-critics[0](torch.cat([x, actor(x)], 1)).mean()).backward()
                opt_a.step()
                updates += 1
                with torch.no_grad():
                    for src, dst in ((actor, target), (critics, twins)):
                        for p, t in zip(src.parameters(), dst.parameters(), strict=True):
                            t.lerp_(p, .005)
    finally:
        env.close()
    torch.save(actor.cpu().state_dict(), root/"actor.pt")
    torch.save(critics.cpu().state_dict(), root/"critics.pt")
    freeze(root/"metadata.json", dict(algorithm="TD3", seed=args.seed, steps=args.steps,
           device=device, actor_updates=updates, observation_dim=dim, config=cfg,
           actor_sha256=sha256_file(root/"actor.pt"), critics_sha256=sha256_file(root/"critics.pt")))

def registration(args):
    path = args.input_dir/REG
    if path.exists():
        reg = read_json(path)
    else:
        candidates = [w[REG] for p in args.input_dir.rglob("shard_*.json.gz")
                      if REG in (w := resampling.read_wrapper(p))]
        require(candidates and all(c == candidates[0] for c in candidates), "Missing or mixed registration")
        reg = candidates[0].copy()
    token = reg.pop("sha256")
    require(digest(reg) == token and reg["gate"] == d.GATE and reg["params"] == PARAMS
            and tuple(reg["arms"]) == ARMS and reg["budget"] == BUDGET
            and digest(reg["primary"]) == digest(PRIMARY) and tuple(reg["prefixes"]) == SEEDS
            and tuple(reg["candidates"]) == d.NEW_LEARNING_CANDIDATES
            and tuple(reg["history"]) == d.HISTORY and tuple(reg["targets"]) == d.EXISTING_TARGETS,
            "Registration drift")
    reg["sha256"] = token
    args.scenes = args.scenes or tuple(reg["plans"])
    require(set(args.scenes) <= reg["plans"].keys()
            and (not args.new_targets or list(args.new_targets) == reg["new_targets"])
            and (not args.allow_partial_scenes or reg["allow_partial"])
            and (not args.mismatch_source or all(reg["mismatch"][s] == args.mismatch_source
                                                for s in args.scenes)), "Use registered settings")
    return reg


def checkpoint(root):
    path = root/"td3_fresh/actor.pt"
    meta = read_json(path.with_name("metadata.json"))
    require(meta["observation_dim"] == 267 and meta["actor_sha256"] == sha256_file(path),
            "TD3 checkpoint changed")
    return meta["actor_sha256"]


def physical_name(scene, split, ads):
    return f"collect-{scene}-{split}-{ads}-"


def empty_indices(cases):
    # One prespecified empty road per observed spawn variant.
    return sorted({c["row"][0]: i for i, c in reversed(list(enumerate(cases)))}.values())


def collect(args, reg, scene, split, ads, status, matrix=None):
    idx, total = args.shard_index, args.shard_total
    name = physical_name(scene, split, ads) + f"{idx:05d}-of-{total:05d}.json.gz"
    path = args.out_dir/name
    require(not path.exists(), f"Existing shard {name}")
    cases = reg["plans"][scene][split]["cases"]
    indices = list(range(idx, len(cases), total))
    empty = empty_indices(cases) if split == "screen" and idx == 0 else []
    rows, checks, failures = [], [], []
    calls = 0
    weight = reg["weights"].get(ads)
    if ads == FRESH and status != "skipped_not_admitted":
        weight = checkpoint(args.input_dir)
        if matrix:
            require(weight == matrix["reports"][ads][scene]["weight"], "TD3 changed after screen")
    if status != "skipped_not_admitted":
        for is_empty, jobs, out in ((True, empty, checks), (False, indices, rows)):
            for i in jobs:
                calls += 1
                try:
                    row = native(scene, ads, cases[i]["row"], is_empty, args.input_dir)
                    require(split == "screen" or not row["background_contact"], "Background collision")
                    out.append(dict(row, index=i))
                except Exception as exc:
                    if split != "screen":
                        raise
                    failures.append(dict(index=i, empty=is_empty, reason=f"{type(exc).__name__}: {exc}"))
                    break
            if failures:
                break
    evidence = dict(rows=rows, empty=checks, failures=failures, weight=weight)
    freeze(path, payload(calls=calls, error=max((r["error"] for r in rows+checks), default=0.),
                         scene=scene, split=split, ads=ads, shard=idx, total=total, status=status,
                         registration=reg["sha256"], admission=digest(matrix), evidence=digest(evidence),
                         **evidence))


def bank(root, reg, scene, split, ads, status, matrix=None):
    prefix = physical_name(scene, split, ads)
    names = sorted(k for k in resampling.index_outputs(root) if k.startswith(prefix))
    require(names, f"Missing {prefix}")
    cases = reg["plans"][scene][split]["cases"]
    rows, empty, failures, hashes, errors, weights = [], [], [], [], [], set()
    admission = digest(matrix)
    for i, name in enumerate(names):
        part = resampling.artifact(root, name)
        require((part["registration"], part["scene"], part["ads"], part["split"], part["status"],
                 part["shard"], part["total"], part["admission"]) ==
                (reg["sha256"], scene, ads, split, status, i, len(names), admission),
                "Mixed or incomplete shards " + prefix)
        evidence = {k: part[k] for k in ("rows", "empty", "failures", "weight")}
        hashes.append(digest(evidence))
        weights.add(part["weight"])
        errors.append(part["max_error"])
        require(part["nonfinite"] == 0 and hashes[-1] == part["evidence"]
                and part["new_physical_calls"] == sum(len(part[k]) for k in ("rows", "empty", "failures"))
                and 0 <= errors[-1] < 1e-12 and errors[-1] == max(
                    (r["error"] for r in part["rows"]+part["empty"]), default=0.), "Shard audit")
        for field, dest in (("rows", rows), ("empty", empty)):
            for r in part[field]:
                j = r["index"]
                require(r["scene"] == scene and r["ads"] == ads and r["row"] == cases[j]["row"]
                        and 0 <= r["error"] < 1e-12 and type(r["collision"]) is bool
                        and r["collision"] == any(h for _, h, _ in r["contacts"])
                        and r["background_contact"] == any(b for _, _, b in r["contacts"])
                        and (split == "screen" or not r["background_contact"])
                        and (field == "empty" or (len(r["margins"]) == 2
                             and r["rss"] == min(r["margins"].values()) and np.isfinite(r["clearance"]))),
                        "Invalid native evidence")
                dest.append(r)
        failures.extend(part["failures"])
    rows.sort(key=lambda r: r["index"])
    require(len(weights) == 1 and (None not in weights if ads == FRESH else
            weights == {reg["weights"].get(ads)}), "Mixed weights")
    if failures:
        require(split == "screen", "Incomplete native collection")
    else:
        require([r["index"] for r in rows] == list(range(len(cases)))
                and [r["index"] for r in empty] == (empty_indices(cases) if split == "screen" else []),
                "Incomplete physical pool")
    return rows, empty, dict(failures=failures, sha256=digest(hashes), weight=weights.pop(),
                             max_error=max(errors))


def admission_matrix(root, reg, *, cached_only=False):
    """Use the whole registered scene set even if invoked for just one target shard."""
    scenes = tuple(reg["plans"])
    reports, passes = {}, {}
    order = tuple(dict.fromkeys((reg["new_targets"][-1], *CACHED)))
    for a in (*d.NEW_NONLEARNING, *CACHED, FRESH):
        if a == FRESH:
            if cached_only or any(len(passes[k]) == len(scenes) for k in CACHED):
                break
            if not any(k.startswith(physical_name(s, "screen", a))
                       for s in scenes for k in resampling.index_outputs(root)):
                break
            order += (a,)
        reports[a], passes[a] = {}, []
        for s in scenes:
            rows, checks, receipt = bank(root, reg, s, "screen", a, "screen")
            report = d.assess(rows, checks)
            if receipt["failures"]:
                report["reasons"].append("execution_failed")
                report["passed"] = False
            reports[a][s] = dict(report, **receipt)
            if report["passed"]:
                passes[a].append(s)
    learner = next((a for a in order if len(passes.get(a, [])) == len(scenes)), None)
    need_td3 = learner is None and FRESH not in passes
    if learner is None and reg["allow_partial"]:
        learner = next((a for a in order if passes.get(a)), None)
    slots = [*d.NEW_NONLEARNING, learner or reg["new_targets"][-1]]
    cells = {}
    for s in scenes:
        cells[s] = dict.fromkeys(d.EXISTING_TARGETS, "primary")
        for a in slots:
            passed = passes.get(a, [])
            cells[s][a] = ("primary" if len(passed) == len(scenes) else
                           "external_validity" if s in passed and reg["allow_partial"]
                           else "skipped_not_admitted")
    if FRESH in passes:
        require(len({v["weight"] for v in reports[FRESH].values()}) == 1, "Multiple TD3 actors")
    return dict(registration=reg["sha256"], cells=cells, reports=reports, slots=slots,
                new_targets=[a for a in slots if any(c[a] != "skipped_not_admitted" for c in cells.values())],
                learning_status="train_learning_required" if need_td3 else
                "no_eligible_learner" if not learner else learner)


def public(reg, scene, split):
    from experiments.domain import Domain
    from experiments.schema import Scenario
    from experiments.manifold_transfer.naturalistic_gmm_models import BOUNDS, FIELDS
    from experiments.manifold_transfer.naturalistic_gmm_scenes import VARIANTS
    bounds = dict(zip(FIELDS[scene], BOUNDS[scene], strict=True))
    domain = Domain(bounds, dict.fromkeys(bounds, .01), {"variant": tuple(map(str, range(VARIANTS[scene])))})
    pool = []
    for i, case in enumerate(reg["plans"][scene][split]["cases"]):
        v, *params = case["row"]
        pool.append(Scenario(f"{scene}/{split}/{i:04d}", scene, dict(zip(bounds, params, strict=True)),
                             {"variant": str(v)}))
    x = domain.features(pool)
    require(x.min() >= 0 and x.max() <= 1 and len(set(c.coordinate() for c in pool)) == len(pool),
            "Invalid public domain")
    return domain, pool


def histories(root, reg, scene, layer):
    from experiments.rss import measurement_contract
    from testing_methods.common.response import ResponseArchive
    domain, cases = public(reg, scene, "history")
    history, errors = [], []
    for ads in d.HISTORY if layer == SLICES[0] else (reg["mismatch"][scene],):
        rows, _, audit = bank(root, reg, scene, "history", ads, "history")
        errors.append(audit["max_error"])
        history.append(ResponseArchive(ads, ads, ads, "history", cases, np.array([r["collision"] for r in rows]),
                       np.array([[r["clearance"], np.inf] for r in rows]), domain=domain,
                       rss_margin=[r["rss"] for r in rows], rss_contract=measurement_contract(),
                       provenance=dict(contract=audit, record_ids=[r["trace_sha256"] for r in rows])))
    return history, max(errors)


def fit_joint(history, config):
    if len(history) != 1:
        return resampling.fit_joint(history, config)
    # Mirror subset_training.singleton for any registered source. The multi-ADS
    # specification builder rejects singletons. Never duplicate a source.
    from dataclasses import asdict
    import torch
    from testing_methods.common.response import archive_fingerprints
    from testing_methods.history_transfer import joint_learning as jl
    a, = history
    require(a.role == "history" and a.source_id in d.HISTORY, "Unregistered singleton")
    scale = jl.MarginScale.historical(history)
    spec = dict(scenario=a.scenarios[0].kind, config=asdict(config), visit_seed=resampling.FIXED_SEED,
                history_fingerprints=archive_fingerprints(history), training_contract=jl.contract(),
                response_kernel="StandardizedJointKernel", margin_scale=asdict(scale),
                lambda_r=.1, lambda_w=None, single_source=True)
    torch.manual_seed(config.seed)
    net = jl.StandardizedJointKernel(a.x.shape[1]).to(config.device).double()
    optimizer = torch.optim.Adam(net.parameters(), lr=config.learning_rate)
    margins = scale.transform(a.continuous_margin)
    curve, losses = [], []
    for step in range(config.steps):
        ix = jl.selected_indices(a, config, resampling.FIXED_SEED, step)
        optimizer.zero_grad(set_to_none=True)
        loss = jl.evidence(net, net.features(a.x[ix]), a.collision[ix], margins[ix], .1)
        require(torch.isfinite(loss), "Nonfinite single-source evidence")
        jl.optimize(net, optimizer, loss)
        losses.append(float(loss.detach()))
        if (step+1) % config.diagnostic_interval == 0 or step+1 == config.steps:
            curve.append(dict(step=step+1, training_evidence=float(np.mean(losses))))
            losses.clear()
    jl.validate_model(net)
    return dict(dimension=net.dimension, specification=spec, diagnostics=curve,
                state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()})


def train(args, reg, scene, layer):
    import torch
    from testing_methods.baselines import recent
    from testing_methods.history_transfer.training import Config
    path = args.out_dir/f"train-{scene}-{layer}.json.gz"
    require(not path.exists(), "Model already frozen")
    history, error = histories(args.input_dir, reg, scene, layer)
    config = Config(device=args.device, seed=resampling.FIXED_SEED, budget=BUDGET)
    torch.use_deterministic_algorithms(True)
    joint = fit_joint(history, config)
    weights = dict(joint=resampling.encode(joint))
    weights.update({a: resampling.encode(recent.train(history, a)) for a in resampling.PRIORS})
    freeze(path, payload(error=error, registration=reg["sha256"], scene=scene, layer=layer,
                         history=joint["specification"]["history_fingerprints"], device=args.device,
                         diagnostics=joint["diagnostics"], model=digest(weights), weights=weights))


def model(root, reg, scene, layer):
    import torch
    from testing_methods.common.response import archive_fingerprints
    from testing_methods.history_transfer.joint_learning import load, MarginScale
    data = resampling.verified(resampling.artifact(root, f"train-{scene}-{layer}.json.gz"))
    history, error = histories(root, reg, scene, layer)

    def stream(key):
        return BytesIO(base64.b64decode(data["weights"][key], validate=True))

    base, spec = load(stream("joint"))
    require(data["scene"] == scene and data["layer"] == layer and data["registration"] == reg["sha256"]
            and digest(data["weights"]) == data["model"] and data["max_error"] == error
            and spec["history_fingerprints"] == data["history"] == archive_fingerprints(history)
            and spec["config"]["seed"] == spec["visit_seed"] == resampling.FIXED_SEED
            and spec["lambda_r"] == .1,
            "Stale model or history")
    priors = {
        a: (None, torch.load(stream(a), map_location="cpu", weights_only=True))
        for a in resampling.PRIORS
    }
    return data["model"], error, history, base, MarginScale(**spec["margin_scale"]), priors


def binary_selector(oracle, **kwargs):
    """Only U1 gets support and canonical source IDs. Pooling gets frozen pooled moments."""
    from experiments.manifold_transfer.stage_r_u1v2 import binary
    feedback = []

    class Client:
        stopped = False

        def query(self, i, *, purpose):
            f = oracle.query(i, purpose=purpose)
            feedback.append(f.to_dict())
            return f

    result = binary(Client(), **kwargs)
    order = []
    for q, f in zip(result["queries"], feedback, strict=True):
        order.append(q["index"])
        q.update(feedback=f, query=len(order))
    rest = sorted(set(range(len(kwargs["x"]))) - set(kwargs["initial"]))
    result.update(selected_indices=order, snapshot=dict(indices=rest, probabilities=result["snapshot"]))
    return result


def replay_one(task, pool, truth, arm, seed, protected):
    if arm in coupled_traffic.ARMS:
        return coupled_traffic.replay_one(task, pool, truth, arm, seed, protected)
    from experiments.low_rate.matrix import paid
    from experiments.manifold_transfer import stage_r_u1v2 as stage
    from experiments.query import QueryLedger, run_isolated
    require(arm in ("U1_v2", "Pooling-Only"), "Unknown arm")
    public_args = dict(base=task["base"], x=task["x"], budget=BUDGET,
                       initial=coupled_traffic.initial_indices(len(pool), 20, seed),
                       sources=None, arm=arm)
    if arm == "U1_v2":
        public_args.update(arm=stage.U1, sources=task["sources"])
    else:
        public_args.update(prior=task["pooled"])
    lookup = {r["key"]: r for r in truth}
    ledger = QueryLedger(pool, BUDGET, lambda c: paid(c, lookup[c.scenario_id], "binary"),
                         allow_registration=False)
    start = perf_counter()
    result = run_isolated(coupled_traffic.isolated, dict(selector=binary_selector, public=public_args,
                                           protected=protected), ledger)
    idx = coupled_traffic.validate_paid(ledger.records, truth, seed, arm)
    error = stage.audit(dict(result, indices=idx, budget=BUDGET, labels=[truth[i]["collision"] for i in idx]))
    return payload(binary=True, error=error, rss_leak=0, wall_s=perf_counter()-start, result=result,
                   query_ledger=ledger.records, paid_feedback_hash=digest(ledger.records))


def measures(runs, truth, seed):
    from experiments.manifold_transfer import stage_r_u1v2 as stage
    require(set(runs) == set(ARMS), "Incomplete arm set")
    metrics, errors = {}, []
    for arm in ARMS:
        run = resampling.verified(runs[arm])
        values, error = coupled_traffic.score(run, truth, seed, arm, (), np.zeros(len(truth), bool))
        result = run["result"]
        ids = result["selected_indices"]
        if arm in ("U1_v2", "Pooling-Only"):
            require(result["gate"] == ("v2" if arm == "U1_v2" else "single"), "Wrong gate")
            errors.append(stage.audit(dict(result, indices=ids, budget=BUDGET,
                                           labels=[truth[i]["collision"] for i in ids])))
        require(all(r["feedback"]["execution_s"] == truth[r["index"]]["wall_s"]
                    for r in run["query_ledger"]), "Execution feedback changed")
        metrics[arm] = {k: values[k] for k in resampling.METRICS}
        errors.append(error)
    return metrics, max(errors), digest([runs[a]["paid_feedback_hash"] for a in ARMS])


def evaluate(args, reg, matrix, scene, layer, jobs):
    from experiments.manifold_transfer.stage_r_u1v2 import model_inputs
    from testing_methods.manifold_transfer.matched_controls import pooled_moments
    root = args.input_dir
    token, err, history, base, scale, priors = model(root, reg, scene, layer)
    _, pool = public(reg, scene, "target")
    require(len(pool) >= BUDGET, "Target pool smaller than paid budget")
    task = None
    if args.stage == "replay":
        task = model_inputs(base, scale, history, pool)
        task.update(priors=priors, pooled=pooled_moments(base, history, task["x"], scale))
    protected = (root.resolve(), args.out_dir.resolve())
    for ads, seeds in jobs.items():
        status = matrix["cells"][scene][ads]
        rows, _, audit = bank(root, reg, scene, "target", ads, status, matrix)
        if ads == FRESH:
            require(audit["weight"] == matrix["reports"][ads][scene]["weight"], "TD3 changed after screen")
        truth = [dict(key=c.scenario_id, collision=r["collision"], rss=r["rss"], wall_s=r["wall_s"])
                 for c, r in zip(pool, rows, strict=True)]
        for seed in seeds:
            name = f"replay-{scene}-{layer}-{ads}-{seed}.json.gz"
            identity = dict(scene=scene, layer=layer, ads=ads, seed=seed, status=status, model=token,
                            registration=reg["sha256"], admission=digest(matrix), bank=audit["sha256"])
            if task is not None:
                path = args.out_dir/name
                require(not path.exists(), "Already replayed " + name)
                runs = {a: replay_one(task, pool, truth, a, seed, protected) for a in ARMS}
                metrics, error, receipt = measures(runs, truth, seed)
                freeze(path, payload(**identity, error=max(error, err, audit["max_error"]), runs=runs,
                                     metrics=metrics, rss_leak=0, paid_feedback_hash=receipt))
            else:
                data = resampling.verified(resampling.artifact(root, name))
                require(all(data[k] == v for k, v in identity.items()), "Changed replay identity")
                metrics, error, receipt = measures(data["runs"], truth, seed)
                require(data["paid_feedback_hash"] == receipt and data["metrics"] == metrics
                        and data["max_error"] == max(error, err, audit["max_error"]), "Replay drift")
                yield dict(**identity, metrics=metrics, error=data["max_error"], receipt=receipt)


def contrast(entries, left, right, key):
    cells = defaultdict(list)
    errors = []

    def mean(values):
        v = fsum(values)/len(values)
        errors.append(abs(v-float(np.mean(values))))
        return v

    for e in entries:
        pair = [e["metrics"][a][key] for a in (left, right)]
        cells[e["ads"], e["scene"]].append(None if None in pair else pair[0]-pair[1])
    blocks, missing = defaultdict(list), set()
    for (a, _), values in cells.items():
        if None in values:
            missing.add(a)
        else:
            blocks[a].append(mean(values))
    delta = {a: mean(v) for a, v in blocks.items() if a not in missing}
    stats = d.paired_block_stats(delta.values()) if delta else dict(
        B=0, estimate=None, interval=None, p=None, p_min=None, max_error=0.)
    return dict(stats, deltas=delta, undefined=sorted(missing),
                max_error=max([stats["max_error"], *errors]))


def aggregate(args, reg, matrix, entries):
    from experiments.low_rate.paired import holm
    require(entries, "No paired prefixes")
    errors = [e["error"] for e in entries]
    errors.extend(r["max_error"] for reports in matrix["reports"].values() for r in reports.values())
    tables, raw = {}, {}
    lines = ["# P3-1", "", f"Registration `{reg['sha256']}` at {reg['registered_utc']}", "",
             f"Previous bank `{reg['bank_sha256']}`", "",
             f"Learning slot  {matrix['learning_status']}", "",
             "Paired differences use left minus right. Seeds are averaged within scene, then scenes "
             "within ADS. Intervals are 95% paired ADS bootstrap percentiles. P values are two-sided "
             "exact sign flips. Undefined recall excludes the whole affected ADS for that endpoint.", ""]
    lines.extend(["|Candidate|" + "|".join(matrix["cells"]) + "|",
                  "|---|" + "---|"*len(matrix["cells"])])
    for ads, reports in matrix["reports"].items():
        cells = [matrix["cells"][s].get(ads, "reserve") if v["passed"] else ", ".join(v["reasons"])
                 for s, v in reports.items()]
        lines.append(f"|{ads}|" + "|".join(cells) + "|")
    lines.extend(["", "Single source per scene", ""])
    lines.extend(f"- {s}  {a}" for s, a in reg["mismatch"].items())
    lines.append("")
    for layer in SLICES:
        rows = [e for e in entries if e["layer"] == layer]
        primary = [e for e in rows if e["status"] == "primary"]
        tables[layer] = {}
        for group, subset in (("existing", [e for e in primary if e["ads"] in d.EXISTING_TARGETS]),
                              ("new", [e for e in primary if e["ads"] not in d.EXISTING_TARGETS]),
                              ("all", primary),
                              ("external_validity", [e for e in rows if e["status"] != "primary"])):
            table = tables[layer][group] = {}
            lines.extend([f"## {layer} / {group}", "", "|Contrast|Metric|ADS|Delta|95% CI|p|p min|",
                          "|---|---|---:|---:|---|---:|---:|"])
            for left, right in [("Ours", a) for a in ARMS[1:]] + [("U1_v2", "Ours")]:
                name = f"{left} - {right}"
                table[name] = {}
                for key, label in resampling.METRICS.items():
                    v = table[name][label] = contrast(subset, left, right, key)
                    errors.append(v["max_error"])
                    if group == "all" and (left, right) == PRIMARY[layer] and key == "aurc":
                        raw[layer] = v
                    if v["B"]:
                        lo, hi = v["interval"]
                        lines.append(f"|{name}|{label}|{v['B']}|{v['estimate']:.6g}|[{lo:.6g}, {hi:.6g}]"
                                     f"|{v['p']:.6g}|{v['p_min']:.6g}|")
                    else:
                        lines.append(f"|{name}|{label}|0|NA|NA|NA|NA|")
            lines.append("")
    adjusted = holm({k: v["p"] for k, v in raw.items()}) if all(v["B"] for v in raw.values()) else {}
    full = (reg["counts"] == d.COUNTS and set(args.scenes) == set(d.SCENES)
            and not args.ads and tuple(SEEDS) == (11, 23, 37, 53, 71))
    lines.extend(["## AURC Holm", ""])
    tests = {}
    for k, v in raw.items():
        tests[k] = dict(contrast=PRIMARY[k], p=v["p"], holm=adjusted.get(k), B=v["B"],
                        resolution_ok=v["B"] >= 7, full_protocol=full)
        lines.append(f"- {k}  {' - '.join(PRIMARY[k])}  B = {v['B']}, p = {v['p']}, "
                     f"Holm = {adjusted.get(k)}, resolution sufficient = {v['B'] >= 7}, full protocol = {full}")
    summary = payload(error=max(errors), rss_leak=0, registration=reg["sha256"], admission_matrix=matrix,
                      previous_bank=reg["bank_sha256"], registered_utc=reg["registered_utc"],
                      mismatch=reg["mismatch"], counts=reg["counts"], seeds=SEEDS,
                      paired_prefixes=len(entries), contrasts=tables, primary_tests=tests,
                      paid_feedback_hash=digest([e["receipt"] for e in entries]))
    lines.extend(["", f"max_error = {max(errors):.6g}, nonfinite = 0, rss_leak = 0",
                  "", f"paid_feedback_hash = `{summary['paid_feedback_hash']}`"])
    freeze(args.out_dir/"summary.json.gz", summary)
    (args.out_dir/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def selected(items):
    if not items:
        return ()
    values = tuple(v for item in items for v in item.split(","))
    require(len(set(values)) == len(values), "Duplicate selection")
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", required=True,
        choices=("register", "train_learning", *coupled_traffic.STAGES, "train", "replay", "aggregate"),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path)
    for key in ("scenes", "ads", "new-targets", "counts"):
        parser.add_argument("--"+key, nargs="+")
    parser.add_argument("--allow-partial-scenes", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=63018)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-total", type=int, default=1)
    parser.add_argument("--slice", choices=SLICES)
    parser.add_argument("--mismatch-source", choices=d.HISTORY)
    args = parser.parse_args(argv)
    repository = Path(__file__).resolve().parents[2]
    require(not any(args.out_dir.resolve().is_relative_to(repository/p)
                    for p in ("cache", "results", "figures", "manuscript", "docs",
                              "controllers", "testing_methods")), "Use a separate P3-1 output directory")
    args.input_dir = args.input_dir or args.out_dir
    args.scenes, args.ads, args.new_targets = map(selected, (args.scenes, args.ads, args.new_targets))
    require(0 <= args.shard_index < args.shard_total and args.steps > 0 and args.seed >= 0
            and set(args.scenes) <= set(d.SCENES), "Invalid CLI settings")
    resampling.index_outputs.cache_clear()
    resampling.read_wrapper.cache_clear()
    if args.stage == "register":
        args.scenes = args.scenes or d.SCENES
        values = [v for part in args.counts or [] for v in part.split(",")]
        if not values:
            args.counts = dict(d.COUNTS)
        elif "=" in values[0]:
            args.counts = {k: int(n) for k, n in (v.split("=") for v in values)}
        else:
            args.counts = dict(zip(d.COUNTS, map(int, values), strict=True))
        return register(args)
    reg = registration(args)
    root = args.input_dir
    if args.stage == "train_learning":
        report = admission_matrix(root, reg, cached_only=True)
        require(report["learning_status"] == "train_learning_required", "Cached learner qualified")
        freeze(args.out_dir/"cached_screen.json", report)
        return train_learning(args)
    if args.stage in coupled_traffic.STAGES:
        require(runtime() == reg["versions"] and policy_pins() == reg["weights"], "Physical runtime drift")
    full_batch = args.shard_total == 1 and not args.ads and set(args.scenes) == set(reg["plans"])
    if args.stage in ("screen", "collect_hist"):
        split = coupled_traffic.STAGES[args.stage]
        roster = (*d.NEW_NONLEARNING, *CACHED) if split == "screen" else d.HISTORY
        for ads in args.ads or roster:
            require(ads in roster or (ads == FRESH and split == "screen"), "Invalid ADS")
            if ads == FRESH:
                require(admission_matrix(root, reg, cached_only=True)["learning_status"]
                        == "train_learning_required", "Cached learner qualified")
            for scene in args.scenes:
                collect(args, reg, scene, split, ads, split)
        if split == "screen" and full_batch:
            resampling.index_outputs.cache_clear()
            freeze(args.out_dir/"cached_screen.json", admission_matrix(args.out_dir, reg, cached_only=True))
        return
    from experiments.parallel import initialize_worker
    initialize_worker()
    layers = (args.slice,) if args.slice else SLICES

    def mine(i):
        return i % args.shard_total == args.shard_index

    if args.stage == "train":
        for i, (s, layer) in enumerate((s, l) for s in args.scenes for l in layers):
            if mine(i):
                train(args, reg, s, layer)
        return
    matrix = admission_matrix(root, reg)
    roster = (*d.EXISTING_TARGETS, *matrix["slots"])
    require(set(args.ads) <= set(roster), "Target outside registered slots")
    if args.stage == "collect_target":
        # Shards bind to the complete matrix by digest. The aggregate includes it once.
        if full_batch:
            freeze(args.out_dir/"admission_matrix.json", matrix)
        for scene in args.scenes:
            for a in args.ads or roster:
                collect(args, reg, scene, "target", a, matrix["cells"][scene][a], matrix)
        return
    require(args.stage != "aggregate" or (args.shard_total == 1 and not args.slice),
            "Aggregate needs both slices and all shards")
    entries, i = [], 0
    for scene in args.scenes:
        for layer in layers:
            jobs = defaultdict(list)
            for a in args.ads or roster:
                if matrix["cells"][scene][a] == "skipped_not_admitted":
                    continue
                for seed in SEEDS:
                    if mine(i):
                        jobs[a].append(seed)
                    i += 1
            if jobs:
                entries.extend(evaluate(args, reg, matrix, scene, layer, jobs))
    if args.stage == "aggregate":
        aggregate(args, reg, matrix, entries)


if __name__ == "__main__":
    main()
