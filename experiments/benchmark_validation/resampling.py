"""python -B -m experiments.benchmark_validation.resampling --stage audit --out-dir DIR

Run audit, train, replay, aggregate in order. Use --input-dir for merged
outputs (including Colab shard_*.json.gz wrappers). Train needs only base
history. Replay and aggregate need both bases. Default five repeats yield
48 distinct training jobs (target-only repeats share one frozen fit per
scene), 420 replay cells and 2,100 paired prefix files. Indices start at 0.
Use --shard-total 48 for one model per train shard and 60 for one
scene/layer/repeat per replay shard. All six arms share a prefix file.

Optional native path: run collect with --hist-mode fresh and/or --target-mode
fresh before train. Keep modes consistent across stages. This reuses the
registered cohort, never changes admission. --extra-fresh-audit on audit
independently reexecutes one sealed historical case per scene and source.
"""
import argparse
import base64
from collections import defaultdict
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.storage import freeze, read_json, sha256_file

from . import digest, payload, require
from .resampling_design import (
    BANKS, EXPANSION, FIXED_SEED, HISTORY, LAYERS, NAMES, SCENES,
    admission_matrix, decompose, fresh_design, public, registration,
    seeds, stratified_indices,
)
# Reuse the same spawn boundary, sys.addaudithook, closed QueryLedger,
# matched controls, permissions and independent ledger/forecast checks.
from .coupled_traffic import ARMS, BUDGET, SEEDS, replay_one, score

METRICS = {"aurc": "AURC", "r100": "R(100)", "nll": "NLL@20", "brier": "Brier@20"}
PRIORS = ("hyperbo", "atslg")


def verified(data):
    require(data["nonfinite"] == 0 and 0 <= data["max_error"] < 1e-12
            and data["new_physical_calls"] == 0 and type(data["binary_only"]) is bool
            and data.get("rss_leak", 0) == 0, "Invalid shard counters")
    return data


@lru_cache(2)
def index_outputs(root):
    paths = {}
    for path in sorted(root.rglob("*.json.gz")):
        if path.name.startswith("shard_"):
            names = read_json(path)["outputs"]
        else:
            names = [path.name]
        for name in names:
            if name.startswith(("train-", "replay-", "collect-")):
                require(name not in paths, f"Duplicate input {name}")
                paths[name] = path
    return paths


@lru_cache(1)
def read_wrapper(path):
    return read_json(path)["outputs"]


def artifact(root, name):
    path = index_outputs(root)[name]
    return read_json(path) if path.name == name else read_wrapper(path)[name]


@lru_cache(1)
def sealed_history(scene):
    from experiments.manifold_transfer.folds import histories
    history, _ = histories(BANKS[scene].name)
    require(tuple(a.source_id for a in history) == HISTORY, "Wrong history")
    return history


@lru_cache(1)
def sealed_targets(scene):
    from experiments.low_rate.ramp_models import checked_split
    spec = registration(scene)
    data = checked_split(BANKS[scene], "target", spec)
    gate = read_json(EXPANSION / "admission_audit.json")
    for ads in gate["admitted"]:
        if BANKS[scene].name not in gate["candidates"][ads]["passed_scenes"]:
            continue
        folder = EXPANSION / "native" / BANKS[scene].name / ads
        path = folder / "trials.json.gz"
        require(sha256_file(path) == read_json(folder / "resources.json")["trials_sha256"],
                "Expansion truth changed")
        data[ads] = read_json(path)
        require(all(r["registration"] == gate["registration"] and r["stage"] == "native"
                    for r in data[ads]), "Incorrect expansion registration")
    for ads, rows in data.items():
        validate_native(ads, rows, spec["design"]["target"]["coordinates"])
    return data


def validate_native(ads, rows, coordinates):
    for r, x in zip(rows, coordinates, strict=True):
        require(r["ads"] == ads and r["coordinate"] == x and not r["background_contact"]
                and 0 <= r["error"] < 1e-12 and r["rss"] == min(r["margins"].values())
                and r["collision"] is any(p for _, p, _ in r["contacts"])
                and not any(bg for _, _, bg in r["contacts"]), "Native evidence mismatch")


def physical_name(scene, repeat, split, ads):
    return f"collect-{scene}-{repeat}-{split}-{ads}.json.gz"


def physical_rows(root, scene, repeat, split, ads):
    data = artifact(root, physical_name(scene, repeat, split, ads))
    design = fresh_design(scene, repeat)[split]
    rows = data["rows"]
    require((data["scene"], data["repeat"], data["split"], data["ads"]) == (scene, repeat, split, ads)
            and data["design"] == digest(design) and not data["failures"] and data["nonfinite"] == 0
            and data["new_physical_calls"] == len(rows)+len(data["empty"])
            and {r["coordinate"][0] for r in data["empty"]} == {x[0] for x in design["coordinates"]}
            and all(r["ads"] == ads and not r["collision"] and not r["noncollision_offroad"]
                    and r["progress_m"] > 0 for r in data["empty"])
            and 0 <= data["max_error"] < 1e-12, "Unverified fresh pool")
    validate_native(ads, rows, design["coordinates"])
    require(max(r["error"] for r in rows) == data["max_error"], "Changed physical error")
    return rows


def history_pool(root, scene, repeat, mode):
    from experiments.rss import measurement_contract
    from testing_methods.common.response import ResponseArchive
    from testing_methods.history_transfer.joint_learning import source_subset
    if repeat is None:
        return sealed_history(scene)
    if mode == "subsample":
        design = registration(scene)["design"]["history"]
        idx = stratified_indices(design["coordinates"], design["strata"], seeds(scene, "hist", repeat)["hist"])
        return [source_subset(a, idx) for a in sealed_history(scene)]
    design = fresh_design(scene, repeat)["history"]
    domain, cases = public(scene, "history", design)
    history = []
    for ads in HISTORY:
        rows = physical_rows(root, scene, repeat, "history", ads)
        history.append(ResponseArchive(ads, ads, ads, "history", cases,
                       np.array([r["collision"] for r in rows]),
                       np.array([[r["clearance"], np.inf] for r in rows]),
                       domain=domain, rss_margin=[r["rss"] for r in rows],
                       rss_contract=measurement_contract()))
    return history


def target_pool(root, scene, repeat, mode, ads):
    if repeat is not None and mode == "fresh":
        rows = physical_rows(root, scene, repeat, "target", ads)
        _, cases = public(scene, "target", fresh_design(scene, repeat)["target"])
    else:
        rows = sealed_targets(scene)[ads]
        _, cases = public(scene, "target")
        if repeat is not None:
            part = registration(scene)["design"]["target"]
            idx = stratified_indices(part["coordinates"], part["strata"],
                                     seeds(scene, "target", repeat)["target"],
                                     [r["collision"] for r in rows])
            cases, rows = [cases[i] for i in idx], [rows[i] for i in idx]
    truth = [dict(key=c.scenario_id, collision=r["collision"], rss=r["rss"], wall_s=r["wall_s"])
             for c, r in zip(cases, rows, strict=True)]
    return cases, truth


def fit_joint(history, config):
    """Follow joint_learning.train_target with independent initialization.

    train_target uses config.seed for BOTH torch and the visit permutations.
    Keep the latter at the registered 1301 even when the former changes.
    """
    import torch
    from testing_methods.history_transfer import joint_learning as jl
    scale = jl.MarginScale.historical(history)
    spec = jl.model_specification(history, config, joint=True, scale=scale, lambda_r=.1)
    spec["visit_seed"] = FIXED_SEED
    torch.manual_seed(config.seed)
    model = jl.StandardizedJointKernel(history[0].x.shape[1]).to(config.device).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    margins = [scale.transform(a.continuous_margin) for a in history]
    curve, losses = [], []
    for step in range(config.steps):
        visit, source = divmod(step, len(history))
        a = history[source]
        idx = jl.selected_indices(a, config, FIXED_SEED+source, visit)
        optimizer.zero_grad(set_to_none=True)
        loss = jl.evidence(model, model.features(a.x[idx]), a.collision[idx], margins[source][idx], .1)
        require(torch.isfinite(loss), "Nonfinite training evidence")
        jl.optimize(model, optimizer, loss)
        losses.append(float(loss.detach()))
        if (step+1) % config.diagnostic_interval == 0 or step+1 == config.steps:
            curve.append(dict(step=step+1, training_evidence=float(np.mean(losses))))
            losses.clear()
    jl.validate_model(model)
    return dict(dimension=model.dimension, specification=spec, diagnostics=curve,
                state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()})


def encode(value):
    import torch
    stream = BytesIO()
    torch.save(value, stream)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def model_name(scene, layer, repeat):
    return f"train-{scene}-{layer}-{0 if layer == 'target' else repeat}.json.gz"


def train(args, scene, layer, repeat):
    import torch
    from testing_methods.baselines import recent
    from testing_methods.history_transfer.training import Config
    path = args.out_dir / model_name(scene, layer, repeat)
    require(not path.exists(), f"Already trained {path}")
    start = perf_counter()
    seed = seeds(scene, layer, repeat)
    history = history_pool(args.input_dir, scene, repeat if seed["hist"] else None, args.hist_mode)
    config = Config(device=args.device, seed=seed["init"], budget=BUDGET)
    torch.use_deterministic_algorithms(True)
    joint = fit_joint(history, config)
    weights = dict(joint=encode(joint))
    for arm in PRIORS:
        weights[arm] = encode(recent.train(history, arm))
    freeze(path, payload(scene=scene, layer=layer, repeat=repeat, hist_mode=args.hist_mode,
                         init=seed["init"], device=args.device, weights=weights, model=digest(weights),
                         history=joint["specification"]["history_fingerprints"],
                         diagnostics=joint["diagnostics"], wall_s=perf_counter()-start))


def load_model(args, scene, layer, repeat):
    import torch
    from testing_methods.common.response import archive_fingerprints
    from testing_methods.history_transfer.joint_learning import load, MarginScale
    data = model_receipt(args.input_dir, scene, layer, repeat, args.hist_mode)
    seed = seeds(scene, layer, repeat)
    history = history_pool(args.input_dir, scene, repeat if seed["hist"] else None, args.hist_mode)

    def stream(name):
        return BytesIO(base64.b64decode(data["weights"][name], validate=True))

    base, spec = load(stream("joint"))
    require(spec["history_fingerprints"] == data["history"] == archive_fingerprints(history)
            and spec["config"]["seed"] == seed["init"] and spec["visit_seed"] == FIXED_SEED
            and spec["lambda_r"] == .1, "Stale training data")
    priors = {a: (None, torch.load(stream(a), weights_only=True, map_location="cpu")) for a in PRIORS}
    return history, base, MarginScale(**spec["margin_scale"]), priors, data["model"]


@lru_cache(2)
def model_receipt(root, scene, layer, repeat, mode):
    data = verified(artifact(root, model_name(scene, layer, repeat)))
    require((data["scene"], data["layer"], data["repeat"], data["hist_mode"]) ==
            (scene, layer, 0 if layer == "target" else repeat, mode)
            and data["init"] == seeds(scene, layer, repeat)["init"]
            and digest(data["weights"]) == data["model"], "Incorrect model receipt")
    return data


def measures(runs, truth, seed):
    require(set(runs) == set(ARMS), "Incomplete arms")
    methods, errors = {}, []
    for arm in ARMS:
        values, error = score(verified(runs[arm]), truth, seed, arm, (), np.zeros(len(truth), bool))
        require(all(values[k] is not None and np.isfinite(values[k]) for k in METRICS),
                "Undefined endpoint")
        methods[arm] = {k: values[k] for k in METRICS}
        errors.append(error)
    return methods, max(errors)


def replay_name(scene, layer, repeat, ads, seed):
    return f"replay-{scene}-{layer}-{repeat}-{ads}-{seed}.json.gz"


def replay(args, scene, layer, repeat, jobs):
    from testing_methods.history_transfer.joint_likelihood import build_sources
    history, base, scale, priors, model = load_model(args, scene, layer, repeat)
    protected = (args.input_dir.resolve(), args.out_dir.resolve())
    perturb = seeds(scene, layer, repeat)
    previous = None
    for ads, prefixes in jobs.items():
        pool, truth = target_pool(args.input_dir, scene, repeat if perturb["target"] else None,
                                  args.target_mode, ads)
        if pool != previous:
            task = dict(base=base, x=history[0].domain.features(pool), priors=priors,
                        sources=build_sources(base, history, pool, scale))
            previous = pool
        for seed in prefixes:
            path = args.out_dir / replay_name(scene, layer, repeat, ads, seed)
            require(not path.exists(), f"Already replayed {path}")
            runs = {a: replay_one(task, pool, truth, a, seed, protected) for a in ARMS}
            metrics, error = measures(runs, truth, seed)
            freeze(path, payload(error=error, scene=scene, layer=layer, repeat=repeat, ads=ads,
                                 seed=seed, perturb=perturb, model=model, target_mode=args.target_mode,
                                 bank=digest(truth), runs=runs, metrics=metrics, rss_leak=0,
                                 paid_feedback_hash=digest([runs[a]["paid_feedback_hash"] for a in ARMS])))


def results(args, scene, layer, repeat, ads, seed, truth, model):
    data = verified(artifact(args.input_dir, replay_name(scene, layer, repeat, ads, seed)))
    require((data["scene"], data["layer"], data["repeat"], data["ads"], data["seed"]) ==
            (scene, layer, repeat, ads, seed) and data["bank"] == digest(truth)
            and data["perturb"] == seeds(scene, layer, repeat) and data["model"] == model
            and data["target_mode"] == args.target_mode and data["paid_feedback_hash"] ==
            digest([data["runs"][a]["paid_feedback_hash"] for a in ARMS]), "Changed replay identity")
    metrics, error = measures(data["runs"], truth, seed)
    drift = max(abs(data["metrics"][a][k]-metrics[a][k]) for a in ARMS for k in METRICS)
    require(drift < 1e-12, "Changed metrics")
    return data["metrics"], max(drift, error, data["max_error"])


def aggregate(args, roster):
    # Average paired prefixes first. In the overall estimand average scenes
    # within ADS, then ADS, so a system with three scenes gets no extra vote.
    contrasts = defaultdict(lambda: defaultdict(list))
    errors = []
    for layer in LAYERS:
        for repeat in range(args.repeats):
            by_ads = defaultdict(list)
            for scene, systems in roster.items():
                model = model_receipt(args.input_dir, scene, layer, repeat, args.hist_mode)["model"]
                target = repeat if layer in ("joint", "target") else None
                tasks = []
                for ads in systems:
                    _, truth = target_pool(args.input_dir, scene, target, args.target_mode, ads)
                    pairs = []
                    for seed in SEEDS:
                        metrics, error = results(args, scene, layer, repeat, ads, seed, truth, model)
                        errors.append(error)
                        pairs.append([[metrics["Ours"][k]-metrics[a][k] for k in METRICS] for a in ARMS[1:]])
                    delta = np.mean(pairs, axis=0)
                    tasks.append(delta)
                    by_ads[ads].append(delta)
                contrasts[scene][layer].append(np.mean(tasks, axis=0))
            contrasts["overall"][layer].append(np.mean([np.mean(v, axis=0) for v in by_ads.values()], axis=0))

    prefixes = len(errors)
    table = {}
    lines = ["# P3-2 MetaDrive", "",
             f"Primary tasks only. History {args.hist_mode}, target {args.target_mode}, "
             f"{args.repeats} repeats. Subsampling retains 80% of sealed cases without replacement. "
             "Subsample results describe retrospective sensitivity.",
             "", "Each difference subtracts the comparator from Ours. Lower NLL and Brier are better. "
             "AURC averages recall over queries 21–180. Forecasts at 20 exclude the first 100 "
             "permutation entries. Only HyperBO receives paid RSS. Average paired seeds first, "
             "then scenes within each ADS, then ADS.",
             "", "Shares divide each single-factor sample variance by joint variance. The signed "
             "residual includes interactions and estimation error. Dashes indicate zero joint variance.",
             "", "|Scope|Comparator|Metric|Layer|Mean|SD|IQR|Min|Max|Share|Residual share|",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]

    def fmt(x):
        return "—" if x is None else f"{x:.6g}"

    for scope, layers in contrasts.items():
        table[scope] = {}
        for i, arm in enumerate(ARMS[1:]):
            name = "Embed-Only" if arm == "embed_only" else arm
            table[scope][name] = {}
            for j, metric in enumerate(METRICS.values()):
                record = decompose({k: [m[i, j] for m in v] for k, v in layers.items()})
                table[scope][name][metric] = record
                errors.append(record["max_error"])
                for k, stats in record["layers"].items():
                    values = [fmt(stats[f]) for f in ("mean", "sd", "iqr", "min", "max")]
                    shares = record["shares"]
                    values += [fmt(shares.get(k)), fmt(shares["residual"]) if k == "joint" else ""]
                    lines.append("|"+"|".join([scope, name, metric, k, *values])+"|")
    summary = payload(error=max(errors), rss_leak=0, contrasts=table, repeats=args.repeats,
                      hist_mode=args.hist_mode, target_mode=args.target_mode, seeds=SEEDS,
                      primary={s: [NAMES[a] for a in ads] for s, ads in roster.items()},
                      paired_prefixes=prefixes, paid_queries=prefixes*len(ARMS)*BUDGET,
                      sample_ddof=1, contrasts_sha256=digest(table))
    freeze(args.out_dir / "summary.json.gz", summary)
    (args.out_dir / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def native(scene, ads, x, empty=False):
    """Lazy simulator imports. One cold world for each native execution."""
    from .coupled_traffic_env import initialize
    initialize()
    from controllers.highway.low_rate_planners import PLANNERS
    from experiments.collection.metadrive.audit_feedback import recompute
    from experiments.collection.metadrive.feedback import minimum_envelope_clearance
    from experiments.low_rate.junction_conflicts import Junction
    from experiments.low_rate.metadrive import Ramp, ROLES
    from experiments.low_rate.planner_checks import PlannerRamp
    from experiments.low_rate.route_checks import ROLES as junction_roles
    kind = registration(scene).get("domain", {}).get("kind")
    if ads in ("md_idm_policy", "coptidice"):
        from experiments.manifold_transfer.platform_b_expand import ExpansionRamp, ExpansionJunction
        sim = ExpansionJunction(ads, kind) if kind else ExpansionRamp(ads)
    elif kind:
        sim = Junction(ads, kind)
    else:
        sim = PlannerRamp(ads) if ads in PLANNERS else Ramp(ads)
    roles = () if empty else (junction_roles[kind] if kind else ROLES)
    try:
        r = sim.run(x, roles)
        trace = r["trace"]
        if not kind:
            route = sim.routes[x[0]].ego
            r["error"] = max((abs(r["margins"][role]-recompute(
                [[f["ego"], f[role]] for f in trace], route)) for role in roles), default=0.)
        require(len(trace) == r["steps"]+1 and len(r["actions"]) == r["steps"]
                and r["seconds"] == r["steps"]/10 and 0 <= r["error"] < 1e-12, "Physical audit")
        if empty:
            require(not r["collision"] and not r["noncollision_offroad"] and r["progress_m"] > 0,
                    "Empty-road failure")
        else:
            validate_native(ads, [r], [x])
            r["clearance"] = min(minimum_envelope_clearance(
                [[f["ego"], f[role]] for f in trace]) for role in roles)
        return r
    finally:
        sim.close()


def collect(args, scene, repeat, split, ads):
    path = args.out_dir / physical_name(scene, repeat, split, ads)
    require(not path.exists(), f"Already collected {path}")
    design = fresh_design(scene, repeat)[split]
    coords = design["coordinates"]
    empty, rows, failures = [], [], []
    variants = sorted({r[0] for r in coords})
    checks = [next(r for r in coords if r[0] == v) for v in variants]
    for is_empty, points, output in [(True, checks, empty), (False, coords, rows)]:
        for x in points:
            try:
                output.append(native(scene, ads, x, is_empty))
            except Exception as exc:
                failures.append(dict(coordinate=x, empty=is_empty, reason=repr(exc)))
                break
        if failures:
            break
    freeze(path, payload(calls=len(rows)+len(empty)+len(failures), design=digest(design),
                         error=max((r["error"] for r in rows), default=0.),
                         scene=scene, ads=ads, split=split, repeat=repeat,
                         rows=rows, empty=empty, failures=failures))
    require(not failures, f"Native collection failed {failures}")


def audit(args, matrix):
    path = args.out_dir / "admission_matrix.json"
    checks = []
    if args.extra_fresh_audit:
        require(not path.exists(), "Use a new output directory for physical re-verification")
        for scene in args.scenes:
            for a in sealed_history(scene):
                x = registration(scene)["design"]["history"]["coordinates"][0]
                check = dict(scene=scene, source=NAMES[a.source_id], index=0)
                try:
                    r = native(scene, a.source_id, x)
                    error = max(r["error"], abs(r["rss"]-float(a.continuous_margin[0])))
                    require(r["collision"] == bool(a.collision[0]) and error < 1e-12,
                            f"Physical re-verification mismatch, RSS error {error}")
                    checks.append(dict(check, error=error))
                except Exception as exc:
                    freeze(args.out_dir / "failed-audit.json", payload(calls=len(checks)+1,
                           reverified=checks, failure=dict(check, reason=repr(exc))))
                    raise
    admitted = sum(r["admitted"] for r in matrix)
    missing = sum(r["status"] == "unarchived" for r in matrix)
    freeze(path, payload(calls=len(checks), error=max((r["error"] for r in checks), default=0.),
                         rows=matrix, admitted=admitted, rejected=len(matrix)-admitted,
                         unarchived=missing, reverified=checks,
                         expansion_sha256=sha256_file(EXPANSION / "admission_audit.json")))
    print(f"{len(matrix)} rows, {admitted} admitted, {len(matrix)-admitted} rejected, "
          f"{missing} unarchived, {len(checks)} new physical calls")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("audit", "collect", "train", "replay", "aggregate"))
    parser.add_argument(
        "--out-dir", type=Path,
        default=os.getenv("COLAB_OUT_DIR", "results/runs/benchmark_validation/resampling"),
    )
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-total", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for split in ("hist", "target"):
        parser.add_argument(f"--{split}-mode", choices=("subsample", "fresh"), default="subsample")
    parser.add_argument("--extra-fresh-audit", action="store_true")
    args = parser.parse_args(argv)
    args.input_dir = args.input_dir or args.out_dir
    require(args.repeats >= (2 if args.stage == "aggregate" else 1), "Insufficient repeats")
    require(len(set(args.scenes)) == len(args.scenes), "Repeated scene")
    require(0 <= args.shard_index < args.shard_total, "Invalid shard")
    require(args.stage in ("collect", "train", "replay") or args.shard_total == 1, "Unsharded stage")
    require(not args.extra_fresh_audit or args.stage == "audit", "Use --extra-fresh-audit with audit")
    index_outputs.cache_clear()
    read_wrapper.cache_clear()
    model_receipt.cache_clear()
    if args.stage == "audit":
        return audit(args, admission_matrix())

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from experiments.parallel import initialize_worker
    initialize_worker()
    cells = [(s, k, i) for s in args.scenes for k in LAYERS for i in range(args.repeats)]
    shard = slice(args.shard_index, None, args.shard_total)
    if args.stage == "train":
        jobs = [(s, k, i) for s, k, i in cells if k != "target" or i == 0]
        require(args.shard_total <= len(jobs), "Empty train shard")
        for job in jobs[shard]:
            train(args, *job)
        return

    matrix = admission_matrix()
    roster = {s: [r["ads_id"] for r in matrix if r["scene"] == s and r["admitted"]] for s in args.scenes}
    if args.stage == "aggregate":
        return aggregate(args, roster)
    if args.stage == "collect":
        jobs = [(s, i, split, a) for s in args.scenes for i in range(args.repeats)
                for split, mode, systems in (("history", args.hist_mode, HISTORY),
                                              ("target", args.target_mode, roster[s]))
                if mode == "fresh" for a in systems]
        require(args.shard_total <= len(jobs), "Collect requires fresh mode and a nonempty shard")
        for job in jobs[shard]:
            collect(args, *job)
        return

    # Keep prior construction local to one shard when there are enough cells.
    whole_cells = args.shard_total <= len(cells)
    selected = cells[shard] if whole_cells else cells
    jobs = [(cell, a, seed) for cell in selected for a in roster[cell[0]] for seed in SEEDS]
    if not whole_cells:
        require(args.shard_total <= len(jobs), "Empty replay shard")
        jobs = jobs[shard]
    groups = defaultdict(lambda: defaultdict(list))
    for cell, ads, seed in jobs:
        groups[cell][ads].append(seed)
    for cell, group in groups.items():
        replay(args, *cell, group)


if __name__ == "__main__":
    main()
