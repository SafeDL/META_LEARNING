"""Run with python -B -m experiments.benchmark_validation.coupled_traffic --stage STAGE --out-dir DIR.

Use the same directory across stages, or point --input-dir at a merged tree
of preceding shards. Shard indices are zero based. Screen -> collect_hist /
collect_target -> train -> replay -> aggregate. Smoke uses separate designs.
Use the same --level throughout. Tight artifacts have a tight- filename prefix.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import perf_counter, time

import numpy as np

from experiments.initialization import initial_indices
from experiments.storage import freeze, read_json, sha256_file

from . import COUNTS, GATE, digest, payload, require
from .coupled_traffic_design import (
    BOUNDS_BY_LEVEL, FIELDS, HISTORY, NAMES, SCENES, SEED_OFFSET, TARGETS,
    design_key, generate_pools, sample, verify_disjoint_pools,
)

STAGES = dict(screen="screen", collect_hist="history", collect_target="target")
SEEDS = (11, 23, 37, 53, 71)
ARMS = ("Ours", "CM-SPGP", "embed_only", "Binary-Strict-GP", "HyperBO", "ATSLG")
BUDGET = 180
METRICS = dict(aurc="AURC", r100="R(100)", uu100="R_UU(100)", cluster100="Cluster@100",
               nll="NLL@20", brier="Brier@20")


@lru_cache(4)
def design(scene, level="base"):
    pools = generate_pools(scene, level=level)
    return pools, verify_disjoint_pools(scene, **pools, level=level)


def artifact(name, level):
    return name if level == "base" else f"{level}-{name}"


def peak_mb():
    if sys.platform.startswith("linux"):
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    import psutil
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 2**20


def execute(job):
    from .coupled_traffic_env import rollout
    scene, ads, i, row, empty = job
    record = rollout(scene, ads, row, empty=empty)
    record.update(index=i, empty=empty, peak_rss_mb=peak_mb())
    return record


def smoke(workers=(1, 2), level="base"):
    jobs = []
    for scene in SCENES:
        # Development designs never consume blind screen, historical or target cases.
        blocked = {design_key(scene, r) for pool in design(scene, level)[0].values() for r in pool}
        rows = sample(scene, 2, 93501+int(scene[1])+SEED_OFFSET[level], blocked, level=level)
        for ads in ("cbf_qp", "md_idm_policy"):
            jobs.extend((scene, ads, i, r, False) for i, r in enumerate(rows))
    runs, fingerprints, errors = [], None, []
    for n in workers:
        start = perf_counter()
        with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as pool:
            rows = list(pool.map(execute, jobs))
        wall = perf_counter()-start
        for row in rows:
            require(not row["background_contact"], "Smoke background collision")
            row["trace_sha256"] = digest([row.pop("trace"), row.pop("actions")])
            errors.append(row["error"])
        current = [r["trace_sha256"] for r in rows]
        require(fingerprints is None or fingerprints == current, "Worker-dependent trajectory")
        fingerprints = current
        runs.append(dict(workers=n, wall_s=wall, steps_s=sum(r["steps"] for r in rows)/wall,
                         peak_rss_mb=max(r["peak_rss_mb"] for r in rows), rows=rows))
    result = payload(calls=len(errors), error=max(errors), runs=runs, memory="peak per worker")
    if level != "base":
        result["level"] = level
    return result


def physical_path(stage, scene, ads, shard, total, level="base"):
    return artifact(f"{stage}-{scene}-{ads}-{shard:04d}-of-{total:04d}.json.gz", level)


def collect(args, scene, ads):
    stage = args.stage
    path = args.out_dir / physical_path(stage, scene, ads, args.shard_index, args.shard_total, args.level)
    require(not path.exists(), f"Already collected: {path}")
    pools, manifest = design(scene, args.level)
    rows = pools[STAGES[stage]]
    if stage == "collect_target":
        gate = admission(args.input_dir, scene, ads, args.level)
        if not gate["admitted"]:
            freeze(path, payload(stage=stage, scene=scene, ads=ads, manifest=manifest,
                                 gate=GATE, skipped=gate, shard_index=args.shard_index,
                                 shard_total=args.shard_total))
            return
    indices = range(args.shard_index, len(rows), args.shard_total)
    require(len(indices), "Empty physical shard")
    start = time()
    records, empty, failures = [], [], []

    def attempt(i, is_empty):
        try:
            record = execute((scene, ads, i, rows[i], is_empty))
        except Exception as exc:
            failures.append(dict(index=i, empty=is_empty, key=design_key(scene, rows[i]), reason=repr(exc)))
            return
        (empty if is_empty else records).append(record)

    # Empty-road checks for both configurations are charged once per screen/source.
    if stage != "collect_target" and not args.shard_index:
        for variant in (0, 1):
            i = next(i for i, row in enumerate(rows) if row[0] == variant)
            attempt(i, True)
    for i in indices:
        if failures:
            break
        attempt(i, False)
    data = payload(calls=len(records)+len(empty)+len(failures),
                   error=max((r["error"] for r in records), default=0.), failures=failures,
                   stage=stage, scene=scene, ads=ads, shard_index=args.shard_index,
                   shard_total=args.shard_total, manifest=manifest, gate=GATE,
                   started=start, ended=time(), rows=records, empty=empty)
    freeze(path, data)
    require(not failures, f"Physical shard failed: {failures}")


def load_bank(root, stage, scene, ads, level="base"):
    pools, manifest = design(scene, level)
    expected = pools[STAGES[stage]]
    rows, empty = {}, []
    for path in sorted(root.rglob(artifact(f"{stage}-{scene}-{ads}-*-of-*.json.gz", level))):
        data = read_json(path)
        require(not data.get("skipped") and not data["failures"] and
                data["manifest"] == manifest and data["gate"] == GATE and
                (data["stage"], data["scene"], data["ads"]) == (stage, scene, ads) and
                data["nonfinite"] == 0 and 0 <= data["max_error"] < 1e-12 and
                data["new_physical_calls"] == len(data["rows"])+len(data["empty"]), str(path))
        require([r["index"] for r in data["rows"]] == list(range(
            data["shard_index"], len(expected), data["shard_total"])), "Changed shard assignment")
        for r in data["empty"]:
            require(r["empty"] and r["ads"] == ads and r["scene"] == scene
                    and r["coordinate"] == expected[r["index"]], "Incorrect empty-road check")
            empty.append(r)
        for r in data["rows"]:
            i = r["index"]
            require(i not in rows and 0 <= i < len(expected) and r["coordinate"] == expected[i]
                    and r["key"] == design_key(scene, expected[i]) and r["ads"] == ads
                    and r["scene"] == scene and not r["empty"] and r["clearance0_m"] > .6
                    and 0 <= r["error"] <= data["max_error"] and r["seconds"] == r["steps"]/10
                    and len(r["trace"]) == r["steps"]+1 and len(r["actions"]) == r["steps"]
                    and len(r["margins"]) == 3 and r["rss"] == min(r["margins"].values())
                    and type(r["collision"]) is bool and r["collision"] == any(c[1] for c in r["contacts"])
                    and r["background_contact"] == any(c[2] for c in r["contacts"]), f"Bad trial {path}/{i}")
            rows[i] = {k: v for k, v in r.items() if k not in ("actions", "trace")}
    require(len(rows) == len(expected), f"Incomplete {stage}/{scene}/{ads}: {len(rows)}")
    if stage != "collect_target":
        require(len(empty) == 2 and {r["coordinate"][0] for r in empty} == {0, 1}, "Missing empty checks")
    return [rows[i] for i in range(len(expected))], empty


def assess(rows, empty):
    require(len(rows) == COUNTS["screen"], "Incomplete blind screen")
    require(len(empty) == 2, "Missing empty-road checks")
    hits = sum(r["collision"] for r in rows)
    bg = sum(r["background_contact"] for r in rows)
    exits = sum(r["noncollision_offroad"] for r in rows)
    reasons = []
    if bg > GATE["max_background"]:
        reasons.append("background contact")
    if exits > GATE["max_noncollision_offroad"]:
        reasons.append("noncollision offroad")
    if not GATE["min_hits"] <= hits <= GATE["max_hits"]:
        reasons.append("collision count")
    if any(r["collision"] or r["noncollision_offroad"] or r["progress_m"] <= 0 for r in empty):
        reasons.append("empty road")
    return dict(admitted=not reasons, reasons=reasons, n=len(rows), collisions=hits,
                background_contact=bg, noncollision_offroad=exits, offroad_rate=exits/len(rows))


def admission(root, scene, ads, level="base"):
    return assess(*load_bank(root, "screen", scene, ads, level))


def cases(scene, split, level="base"):
    from experiments.domain import Domain
    from experiments.schema import Scenario
    # A binary 0/1 indicator avoids a redundant second one-hot column.
    fields = FIELDS[scene]
    bounds = dict(zip(fields, BOUNDS_BY_LEVEL[level][scene]))
    domain = Domain(bounds, {k: 1 if k == fields[0] else .0001 for k in fields}, {})
    return domain, [Scenario(design_key(scene, row, level=level), scene, dict(zip(fields, row)))
                    for row in design(scene, level)[0][split]]


def histories(root, scene, level="base"):
    from experiments.rss import measurement_contract
    from testing_methods.common.response import ResponseArchive
    domain, past = cases(scene, "history", level)
    history = []
    for ads in HISTORY:
        rows, empty = load_bank(root, "collect_hist", scene, ads, level)
        require(not any(r["background_contact"] for r in rows)
                and all(not r["collision"] and not r["noncollision_offroad"] and r["progress_m"] > 0
                        for r in empty), f"Invalid history bank {scene}/{ads}")
        history.append(ResponseArchive(ads, ads, ads, "history", past,
                       np.array([r["collision"] for r in rows]),
                       np.array([[r["min_clearance_m"], np.inf] for r in rows]),
                       domain=domain, rss_margin=[r["rss"] for r in rows], rss_contract=measurement_contract()))
    return history


def train(args, scene):
    import torch
    from testing_methods.baselines import recent
    from testing_methods.common.response import archive_fingerprints
    from testing_methods.history_transfer.joint_learning import train_target
    from testing_methods.history_transfer.training import Config
    history = histories(args.input_dir, scene, args.level)
    folder = args.out_dir / artifact("models", args.level) / scene
    require(not folder.exists(), f"Refusing to overwrite {folder}")
    start = time()
    config = Config(budget=BUDGET, device=args.device)
    for joint in ([True, False] if args.no_offline_rss else [True]):
        path = folder / ("joint.pt" if joint else "no_offline_rss.pt")
        train_target(history, path, joint=joint, lambda_r=.1 if joint else 0., config=config)
    for arm in ("hyperbo", "atslg"):
        torch.save(recent.train(history, arm), folder / f"{arm}.pt")
    freeze(folder/"metadata.json", payload(scene=scene, started=start, ended=time(), device=args.device,
           manifest=design(scene, args.level)[1], history=archive_fingerprints(history),
           checkpoints={p.name: sha256_file(p) for p in folder.glob("*.pt")}))


def models(root, scene, history, pool, ablation, level="base"):
    import torch
    from testing_methods.common.response import archive_fingerprints
    from testing_methods.history_transfer.joint_learning import load
    from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources
    folder = root / artifact("models", level) / scene
    metadata = read_json(folder/"metadata.json")
    require(metadata["manifest"] == design(scene, level)[1] and metadata["history"] == archive_fingerprints(history),
            "Stale history")
    def checkpoint(name):
        path = folder / (name+".pt")
        require(sha256_file(path) == metadata["checkpoints"][path.name], "Checkpoint changed")
        return path

    def branch(name):
        base, spec = load(checkpoint(name))
        require(spec["history_fingerprints"] == metadata["history"], "Wrong source archive")
        scale = MarginScale(**spec["margin_scale"]) if spec["margin_scale"] else None
        return dict(base=base, sources=build_sources(base, history, pool, scale))

    task = branch("joint")
    task["x"] = history[0].domain.features(pool)
    if ablation:
        task["collision"] = branch("no_offline_rss")
    task["priors"] = {m: (None, torch.load(checkpoint(m), weights_only=True, map_location="cpu"))
                      for m in ("hyperbo", "atslg")}
    return task, digest(metadata)


def isolated(oracle, selector, public, protected):
    from experiments.parallel import initialize_worker
    def deny(event, args):
        if event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).resolve()
            if (any(p.lower() in ("results", "natural_dataset", "colab_pull") for p in path.parts)
                    or any(path.is_relative_to(root) for root in protected)):
                raise PermissionError("Selector cannot access evaluation files")
    sys.addaudithook(deny)
    initialize_worker()
    return selector(oracle=oracle, **public)


def control(oracle, **kwargs):
    """Adapt the frozen matched controls to the repository's spawned QueryClient."""
    from experiments.manifold_transfer.stage_r_u1v2 import binary
    feedback = []
    class Client:
        stopped = False

        def query(self, i, *, purpose):
            f = oracle.query(i, purpose=purpose)
            feedback.append(f.to_dict())
            return f

    result = binary(Client(), sources=None, **kwargs)
    idx = []
    for q, f in zip(result["queries"], feedback, strict=True):
        q.update(feedback=f, query=len(idx)+1)
        idx.append(q["index"])
    remaining = sorted(set(range(len(kwargs["x"]))) - set(kwargs["initial"]))
    result.update(selected_indices=idx, snapshot=dict(indices=remaining, probabilities=result["snapshot"]))
    return result


def call_for(task, arm, initial, seed):
    from experiments.manifold_transfer.study_replay import inputs
    from testing_methods.history_transfer.joint_likelihood import raw_kernel
    if arm in ("CM-SPGP", "embed_only", "Binary-Strict-GP"):
        base = task["base"]
        if arm == "Binary-Strict-GP":
            base = raw_kernel(base, joint=False)
        return control, dict(arm=arm, base=base, x=task["x"], initial=initial, budget=BUDGET), False
    method = "manifold" if arm == "Ours" else arm.lower()
    return inputs(task, method, initial, BUDGET, seed)


def validate_paid(records, rows, seed, arm):
    prefix = initial_indices(len(rows), 20, seed)
    idx = [r["index"] for r in records]
    require(idx[:20] == prefix and len(idx) == len(set(idx)) == BUDGET, "Unpaid or repeated selection")
    for t, record in enumerate(records):
        i, f = idx[t], record["feedback"]
        require(0 <= i < len(rows) and record["call"] == t+1 and record["status"] == "complete"
                and record["purpose"] == ("initial" if t < 20 else "target")
                and f["scenario_id"] == record["scenario_id"] == rows[i]["key"]
                and f["collision"] is rows[i]["collision"], "Ledger mismatch")
        if arm == "HyperBO":
            require(f["safety"]["rss_margin"] == rows[i]["rss"], "Continuous disclosure mismatch")
        else:
            require(set(f) == {"scenario_id", "collision", "safety", "execution_s"}
                    and set(f["safety"]) == {"min_clearance_m", "min_ttc_s", "violations",
                                           "impact_delta_v_mps", "driving_quality_score"}
                    and all(v is None or k == "violations" and not v for k, v in f["safety"].items()),
                    "Forbidden binary disclosure")
    return idx


def replay_one(task, pool, rows, arm, seed, protected):
    from experiments.low_rate.matrix import paid
    from experiments.manifold_transfer import ledger, stage_r_u1v2
    from experiments.query import QueryLedger, run_isolated
    prefix = initial_indices(len(pool), 20, seed)
    selector, public, rss = call_for(task, arm, prefix, seed)
    require(rss == (arm == "HyperBO"), "Feedback permission changed")
    by_id = {r["key"]: r for r in rows}

    def reveal(c):
        return paid(c, by_id[c.scenario_id], "strict" if rss else "binary")

    account = QueryLedger(pool, BUDGET, reveal, allow_registration=False)
    start = perf_counter()
    result = run_isolated(isolated, dict(selector=selector, public=public, protected=protected), account)
    elapsed = perf_counter()-start
    idx = validate_paid(account.records, rows, seed, arm)
    error = 0.
    if selector is control:
        error = stage_r_u1v2.audit(dict(result, indices=idx, budget=BUDGET,
                                        labels=[rows[i]["collision"] for i in idx]))
    elif arm in ("Ours", "no_offline_rss"):
        error = ledger.audit(result, account.records, pool, reveal, public)
    return payload(binary=not rss, error=error, rss_leak=0, wall_s=elapsed, result=result,
                   query_ledger=account.records, paid_feedback_hash=digest(account.records))


def arms(args):
    return (*ARMS, "no_offline_rss") if args.no_offline_rss else ARMS


def replay(args, scene, ads, task, model_id, pool, seed):
    path = args.out_dir / artifact(f"replay-{scene}-{ads}-{seed}.json.gz", args.level)
    require(not path.exists(), f"Already replayed: {path}")
    rows, _ = load_bank(args.input_dir, "collect_target", scene, ads, args.level)
    if any(r["background_contact"] for r in rows):
        freeze(path, payload(scene=scene, ads=ads, seed=seed, skipped="target background contact"))
        return
    protected = tuple({args.input_dir.resolve(), args.out_dir.resolve()})
    runs = {arm: replay_one(task, pool, rows, arm, seed, protected) for arm in arms(args)}
    freeze(path, payload(error=max(r["max_error"] for r in runs.values()), scene=scene, ads=ads,
                         seed=seed, model=model_id, bank=digest(rows), rss_leak=0, runs=runs,
                         paid_feedback_hash=digest([r["paid_feedback_hash"] for r in runs.values()])))


def score(run, rows, seed, arm, groups, outside):
    from experiments.manifold_transfer.calibrate import cluster_recall
    from experiments.manifold_transfer.ledger import fixed_metrics
    from experiments.manifold_transfer.statistics import endpoints
    records, result = run["query_ledger"], run["result"]
    require(run["paid_feedback_hash"] == digest(records) and run["binary_only"] == (arm != "HyperBO")
            and run["rss_leak"] == run["nonfinite"] == 0 and 0 <= run["max_error"] < 1e-12,
            "Unverified replay receipt")
    idx = validate_paid(records, rows, seed, arm)
    require(idx == result["selected_indices"] and all(
        q["feedback"] == r["feedback"] and q["index"] == r["index"]
        for q, r in zip(result["queries"], records, strict=True)), "Changed paid feedback")
    y = np.array([r["collision"] for r in rows])
    metrics, error = endpoints(idx, y, outside)
    # The fixed holdout excludes the first 100 public permutation entries for every arm.
    order = initial_indices(len(rows), 100, seed)
    metrics.update(fixed_metrics(result, order, y, initial=order[:20]), cluster100=cluster_recall(groups, idx),
                   binary_only=run["binary_only"], wall_s=run["wall_s"])
    return metrics, max(error, run["max_error"])


def comparisons(entries, roster):
    from experiments.low_rate.paired import holm
    from experiments.manifold_transfer.statistics import paired
    table = {}
    for key, name in METRICS.items():
        family = {a: paired(entries, a, key, inference=True) for a in roster[1:]}
        raw = {a: v["p"] for a, v in family.items() if v and v["p"] is not None}
        for a, p in (holm(raw) if raw else {}).items():
            family[a]["holm"] = p
        table[name] = family
    return table


def aggregate(args):
    from experiments.manifold_transfer.stage_r_u1v2 import masks
    matrix, entries, errors, receipts = {}, [], [], []
    root = args.input_dir
    for scene in args.scenes:
        history = None
        for ads in args.ads:
            name = NAMES[ads]
            cell = matrix[f"{scene}/{name}"] = admission(root, scene, ads, args.level)
            if not cell["admitted"]:
                continue
            rows, _ = load_bank(root, "collect_target", scene, ads, args.level)
            cell.update(target_n=len(rows), target_hits=sum(r["collision"] for r in rows),
                        target_offroad=sum(r["noncollision_offroad"] for r in rows),
                        target_background=sum(r["background_contact"] for r in rows))
            if cell["target_background"]:
                cell["admitted"] = False
                cell["reasons"].append("target background contact")
                continue
            if history is None:
                history = histories(root, scene, args.level)
                domain, pool = cases(scene, "target", args.level)
                x = domain.features(pool)
                metadata = read_json(root / artifact("models", args.level) / scene / "metadata.json")
                require(metadata["manifest"] == design(scene, args.level)[1], "Stale design")
                model_id = digest(metadata)
            groups, outside = masks(history, x, np.array([r["collision"] for r in rows]))
            cell.update(clusters=len(groups), outside=int(outside.sum()))
            for seed in SEEDS:
                path, = root.rglob(artifact(f"replay-{scene}-{ads}-{seed}.json.gz", args.level))
                data = read_json(path)
                require((data["scene"], data["ads"], data["seed"]) == (scene, ads, seed)
                        and data["bank"] == digest(rows) and data["model"] == model_id
                        and data["paid_feedback_hash"] == digest(
                            [data["runs"][arm]["paid_feedback_hash"] for arm in arms(args)])
                        and set(data["runs"]) == set(arms(args)), "Replay identity mismatch")
                receipts.append(sha256_file(path))
                methods = {}
                for arm, run in data["runs"].items():
                    values, error = score(run, rows, seed, arm, groups, outside)
                    methods["manifold" if arm == "Ours" else arm] = values
                    errors.append(error)
                entries.append(dict(ads=name, scene=scene, seed=seed, version="", methods=methods))
    table = comparisons(entries, arms(args))
    for entry in entries:
        entry["methods"]["Ours"] = entry["methods"].pop("manifold")
    summary = payload(error=max(errors, default=0.), admission=matrix, gate=GATE, entries=entries,
                      comparisons=table, receipts=receipts, rss_leak=0, bootstrap_draws=10000)
    if args.level != "base":
        summary["level"] = args.level
    freeze(args.out_dir / artifact("summary.json.gz", args.level), summary)
    lines = ["# P3-3 MetaDrive", "", "## Blind admission", "",
             "|Scene / ADS|Hits / 150|Background contacts|Offroad without collision|Decision|",
             "|---|---:|---:|---:|---|"]
    for name, r in matrix.items():
        decision = "Admitted" if r["admitted"] else "— " + ", ".join(r["reasons"])
        lines.append(f"|{name}|{r['collisions']}|{r['background_contact']}|{r['noncollision_offroad']}|{decision}|")
    lines.extend(["", "## Paired comparisons", "",
        "Differences subtract the comparator from Ours. Smaller NLL and Brier are better. "
        "HyperBO receives paid RSS. All other arms receive collision bits. Forecasts after query 20 "
        "use the same 1,100 held-out cases. AURC averages cumulative recall at queries 21–180.",
        "", "Each ADS block averages scene means over five paired seeds. Intervals use 10,000 "
        "paired block draws. Two-sided exact tests assume exchangeable signs under zero effect. "
        "Holm adjustment is within each metric. W/T/L counts tasks. Dashes indicate undefined values.",
        "", "|Metric|Comparator|ADS|Ours|Reference|Difference|95% CI|p|Holm p|W/T/L|",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---|"])
    def fmt(v):
        return "—" if v is None else f"{v:.6g}"
    for metric, family in table.items():
        for arm, r in family.items():
            if r:
                ci = ", ".join(map(fmt, r["interval"])) if r["interval"] else "—"
                values = [fmt(r[k]) for k in ("ours", "reference", "estimate")]
                fields = [metric, arm, str(r["n_ads"]), *values, ci, fmt(r["p"]), fmt(r.get("holm")),
                          "/".join(map(str, r["wtl"]))]
                lines.append("|"+"|".join(fields)+"|")
    (args.out_dir / artifact("summary.md", args.level)).write_text("\n".join(lines)+"\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=BOUNDS_BY_LEVEL, default="base")
    parser.add_argument("--stage", required=True, choices=("smoke", *STAGES, "train", "replay", "aggregate"))
    parser.add_argument(
        "--out-dir", type=Path,
        default=os.getenv("COLAB_OUT_DIR", "results/runs/benchmark_validation/coupled_traffic"),
    )
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--ads", nargs="+", choices=HISTORY+TARGETS)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-total", type=int, default=1)
    parser.add_argument("--smoke-workers", nargs="+", type=int, choices=(1, 2), default=[1, 2])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--no-offline-rss", "--3A", action="store_true")
    args = parser.parse_args(argv)
    args.input_dir = args.input_dir or args.out_dir
    roster = HISTORY if args.stage == "collect_hist" else TARGETS
    args.ads = args.ads or roster
    require(set(args.ads) <= set(roster) and len(set(args.ads)) == len(args.ads), "Invalid ADS split")
    require(0 <= args.shard_index < args.shard_total, "Invalid shard")
    from experiments.parallel import initialize_worker
    initialize_worker()
    if args.stage == "smoke":
        result = smoke(args.smoke_workers, args.level)
        freeze(args.out_dir / artifact("smoke.json", args.level), result)
        print({k: v for k, v in result.items() if k != "runs"})
    elif args.stage == "aggregate":
        aggregate(args)
    else:
        for s, scene in enumerate(args.scenes):
            if args.stage == "train":
                if s % args.shard_total == args.shard_index:
                    train(args, scene)
            elif args.stage in STAGES:
                for ads in args.ads:
                    collect(args, scene, ads)
            else:
                task = None
                for j, ads in enumerate(args.ads):
                    seeds = [seed for i, seed in enumerate(SEEDS) if
                             ((s*len(args.ads)+j)*len(SEEDS)+i) % args.shard_total == args.shard_index]
                    if not seeds or not admission(args.input_dir, scene, ads, args.level)["admitted"]:
                        continue
                    if task is None:
                        _, pool = cases(scene, "target", args.level)
                        history = histories(args.input_dir, scene, args.level)
                        task, model_id = models(args.input_dir, scene, history, pool,
                                                args.no_offline_rss, args.level)
                    for seed in seeds:
                        replay(args, scene, ads, task, model_id, pool, seed)


if __name__ == "__main__":
    main()
