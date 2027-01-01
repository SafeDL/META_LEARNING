"""P0-1 in-house controls. Run with -B -X utf8 -m and a stage name."""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from itertools import islice
from pathlib import Path
from time import perf_counter, time


def selector_io(event, args):
    if event in ("open", "os.listdir", "os.scandir") and isinstance(args[0], (str, bytes)):
        name = os.fsdecode(args[0])
        for path in (name, os.path.realpath(name)):
            if {"results", "natural_dataset"}.intersection(path.casefold().replace(chr(92), "/").split("/")):
                raise PermissionError("Private data unavailable to selector")


if __name__ == "__mp_main__":
    sys.addaudithook(selector_io)

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch

from experiments.initialization import initial_indices
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import freeze, read_json, sha256_file, write_json, write_json_text
from testing_methods.common.classification import NODES, WEIGHTS
from testing_methods.history_transfer.joint_likelihood import raw_kernel
from testing_methods.manifold_transfer import matched_controls as mc
from . import study_replay
if __name__ != "__mp_main__":
    from . import mechanism_calibration as old
    from . import study_inputs, upgrade_contest
from .folds import OUT, SEEDS, histories, split
from .paired_reports import receipt
from .receipts import replay_receipt

ROOT = OUT / "p0_upgrade/p0_1_matched_controls"
MISSING = ROOT / "b1_embed_only_missing_a"
HISTORY = ROOT / "b3_history"
LOCK = ROOT / "b3_history_loo_selection.json"
GRID = (.25, .5, 1., 2.)
WORKERS = 16
KEYS = ("aurc", "r100", "uu100", "cluster100", "nll20", "brier20")
COST = ("wall_s", "selection_s", "adaptation_s", "cpu_mb", "gpu_mb", "equivalent_s", "execution_s")
TOL = 1e-12


def call(task, arm, initial):
    base = task["base"]
    if arm == "B0":
        base = raw_kernel(base, joint=False)
    prior = task["priors"][arm] if arm in ("B2", "B3", "B4") else None
    public = dict(arm=arm, base=base, prior=prior, x=task["x"], initial=initial, budget=task["budget"])
    return mc.select, public, False


def isolated(oracle, calls):
    sys.addaudithook(selector_io)
    return study_replay.batch(oracle, calls)


def replay(task, calls):
    assert all(not rss for _, _, rss in calls)
    transport = study_replay.Transport(task, task["budget"], calls)
    assert not any(a.allow_registration for a in transport.ledgers)
    results = run_isolated(isolated, dict(calls=[c[:2] for c in calls]), transport)
    return list(zip(results["rows"], transport.ledgers, strict=True))


def numpy_audit(result, public):
    """Start at the registered weights. Recompute all pre-query quantities."""
    arm, budget = public["arm"], public["budget"]
    qs, idx = result["queries"], result["selected_indices"]
    assert len(qs) == len(set(idx)) == len(idx) == budget and idx[:20] == public["initial"]
    for t, q in enumerate(qs):
        assert (q["query"], q["index"]) == (t+1, idx[t])
        mc.check_binary(q["feedback"])

    def col(k):
        return np.asarray([q[k] for q in qs])

    y = np.array([q["feedback"]["collision"] for q in qs])
    assert np.array_equal(col("hits"), y.cumsum()-y)
    mean, var = col("component_mean"), col("component_var")
    prior = public.get("prior")
    n = 2 if arm == "B1" else len(prior["mean"]) if arm == "B4" else 1
    if arm == "manifold_mismatch":
        sources = public["sources"]
        source_weights = np.asarray(sources["weights"])
        n = len(source_weights)+2
        prior = dict(var=np.pad(np.asarray(sources["blocks"])[:, :, 0, 0], ((0, 2), (0, 0))))
    assert mean.shape == var.shape == (budget, n) and (var >= 0).all()
    assert np.isfinite(mean+var).all()
    latent = mean[..., None] + np.sqrt(2*var.clip(1e-12))[..., None]*NODES
    p = ((1/(1+np.exp(-latent))) @ WEIGHTS).clip(1e-15, 1-1e-15)
    w = np.full_like(p, 1./n)
    if arm in ("B1", "manifold_mismatch"):
        if arm == "manifold_mismatch":
            w[0] = np.r_[.5*source_weights/source_weights.sum(), .25, .25]
        eta = 4/min(budget, 200)
        for t in range(1, budget):
            post = w[t-1]*(p[t-1] if y[t-1] else 1-p[t-1])
            w[t] = (1-eta)*post/post.sum() + eta*w[0]
    center = (w*mean).sum(1)
    within = (w*var).sum(1)
    dis = (w*(mean-center[:, None])**2).sum(1)
    extra = 0 if prior is None else np.atleast_2d(prior["var"])[:, idx].T.clip(0)
    z = .5*np.sqrt(np.maximum(0, min(500, budget)-np.arange(1, budget+1))/max(1, min(500, budget)-20))
    z[:20] = 0
    score = center + z*np.sqrt((w*(var-extra).clip(0)).sum(1)+dis)
    expected = dict(weights=w, component_p=p, probability=(w*p).sum(1),
                    center=center, within=within, dis=dis, score=score)
    assert all(col(k).shape == a.shape for k, a in expected.items())
    errors = {k: float(np.max(np.abs(col(k)-a))) for k, a in expected.items()}
    assert all(e < TOL for e in errors.values()), errors
    return errors


@lru_cache(None)
def method_hash():
    return sha256_file(Path(mc.__file__))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def spec_for(task, seed, arm, initial, prior):
    if "fold" in task:
        f = task["fold"]
        identity = dict(fold=f["id"], seed=seed, model=f["kernel"])
    else:
        identity = old.identity(task, seed)
        if arm == "B0":
            identity.pop("model")
        elif "removed" in task:
            identity.update(removed=task["removed"], subset=task["subset_sha256"])
    spec = dict(**identity, arm=arm, initial=initial, budget=task["budget"], binary=True,
                method=method_hash(), cohort=task["cohort"], pool=task["pool"])
    if prior:
        spec.update(prior=hashlib.sha256(prior["mean"].tobytes()+prior["var"].tobytes()).hexdigest(),
                    branches=len(np.atleast_2d(prior["mean"])))
        if "gamma_eff" in prior:
            spec.update(gamma_eff=prior["gamma_eff"])
        if arm == "B3" and "fold" not in task:
            spec.update(selection=task["selection"])
    return spec


def measurements(task, seed, result):
    if "fold" in task:
        idx = result["selected_indices"]
        values, _ = old.endpoints(idx, task["labels"], task["outside"])
        fixed = old.ledger.fixed_metrics(result, idx[:20], task["labels"])
        values.update(nll20=fixed["nll"], brier20=fixed["brier"],
                      cluster100=old.cluster_recall(task["groups"], idx))
    else:
        values = old.metrics(task, seed, result)
    values.update(old.ledger.costs(result, task["durations"])[0])
    return values


def validate(task, seed, entry, account, public, spec):
    assert entry["specification"] == spec and entry["nonfinite"] == 0
    r = study_replay.verify(entry, account, public["initial"], spec)
    errors = numpy_audit(r, public)
    values = measurements(task, seed, r)
    if public["arm"] == "manifold_mismatch":
        frozen = archived_mismatch()[task["scene"], task["ads"], seed]["methods"][public["arm"]]
        errors["frozen_metrics"] = compare_values(values, dict(frozen, nll20=frozen["nll"], brier20=frozen["brier"]))
        assert all(values[k] == frozen[k] for k in ("total", "hits", "hits100", "paid", "outside"))
    return values, errors


def path_for(task, seed, name):
    if "fold" in task:
        return HISTORY / task["fold"]["id"] / str(seed) / (name+".json.gz")
    directory = MISSING if name == "B1" else ROOT / task["cohort"] / name
    return directory / task["scene"] / task["ads"] / f"{seed}.json.gz"


def jobs_for(task, seeds, names):
    for seed in seeds:
        initial = initial_indices(len(task["cases"]), 20, seed)
        for name in names:
            if name == "Ours_recheck":
                ref = old.references("mismatch")[task["scene"], task["ads"]][seed]
                if receipt(ref, "manifold_mismatch").exists():
                    continue
                c = study_replay.inputs(task, "manifold_mismatch", initial, task["budget"], seed)
                spec = spec_for(task, seed, "manifold_mismatch", initial, None)
                spec.update(original_hash=ref["paid_feedback_hash"]["manifold_mismatch"],
                            selector=sha256_file(Path(study_replay.ablations.__file__)))
                yield seed, name, path_for(task, seed, name), c, spec
                continue
            arm = "B3" if "fold" in task else name
            if "fold" in task:
                t = dict(task, priors=dict(B3=task["priors"][name]))
            else:
                t = task
            c = call(t, arm, initial)
            spec = spec_for(t, seed, arm, initial, c[1]["prior"])
            yield seed, name, path_for(t, seed, name), c, spec


def batch_task(task, seeds, names, rotation=0):
    """Batch independent ledger clients for one task. Check every resumed receipt."""
    start = perf_counter()
    jobs = list(jobs_for(task, seeds, names))
    missing = [j for j in jobs if not j[2].exists()]
    if missing:
        i = rotation % len(missing)
        missing = missing[i:] + missing[:i]
        rows = replay(task, [j[3] for j in missing])
        for (seed, _, path, c, spec), (r, ledger) in zip(missing, rows, strict=True):
            entry = dict(replay_receipt(spec, r, ledger), nonfinite=0)
            entry["metrics"], entry["errors"] = validate(task, seed, entry, ledger, c[1], spec)
            write_json(path, entry)
    results = []
    ledgers = study_replay.Transport(task, task["budget"], [j[3] for j in jobs]).ledgers
    for (seed, name, path, c, spec), ledger in zip(jobs, ledgers, strict=True):
        entry = read_json(path)
        values, errors = validate(task, seed, entry, ledger, c[1], spec)
        assert entry["metrics"] == values and entry["errors"] == errors
        results.append(dict(seed=seed, name=name, metrics=values, errors=errors,
                            paid_feedback_hash=entry["paid_feedback_hash"], sha256=sha256_file(path)))
    return dict(rows=results, new=len(missing), wall_s=perf_counter()-start)


def prepare_task(task, cohort):
    ids = [s.scenario_id for s in task["cases"]]
    pool = digest([ids, hashlib.sha256(task["x"].tobytes()).hexdigest()])
    return dict(task, cohort=cohort, pool=pool)


@lru_cache(None)
def full_refs():
    rows = old.sealed("platform_b_ablations")["rows"]
    refs = defaultdict(dict)
    for r in rows:
        refs[r["scene"], r["ads"]][r["seed"]] = r
    assert len(refs) == 74 and all(sorted(v) == SEEDS for v in refs.values())
    return refs


def missing_tasks():
    refs = full_refs()
    missing = set(refs) - set(old.references("low"))
    assert len(missing) == 31
    assert all(r["library"] == "A" and r["saturated"] for k in missing for r in refs[k].values())
    for task in study_inputs.tasks("ablations", only=missing):
        assert task["digest"] == refs[task["scene"], task["ads"]][11]["digest"]
        yield prepare_task(task, "full")


def stage(label, jobs, workers=WORKERS):
    start = perf_counter()
    results = {}
    with ThreadPoolExecutor(workers) as pool:
        active = {pool.submit(batch_task, *args): k for k, args in jobs}
        for i, f in enumerate(as_completed(active), 1):
            try:
                results[active[f]] = f.result()
            except BaseException:
                for future in active:
                    future.cancel()
                raise
            if i == 1 or i % 5 == 0 or i == len(active):
                print(label, i, "/", len(active), round(perf_counter()-start, 2), flush=True)
    rows = [r for j in results.values() for r in j["rows"]]
    info = dict(label=label, workers=workers, jobs=len(results), count=len(rows),
                new=sum(j["new"] for j in results.values()), wall_s=perf_counter()-start,
                max_error=max(max(r["errors"].values()) for r in rows),
                mean_selector_s=float(np.mean([r["metrics"]["wall_s"] for r in rows])),
                mean_task_s=float(np.mean([j["wall_s"] for j in results.values()])))
    print(info, flush=True)
    write_json(ROOT / "timings" / f"{label}_{time():.3f}.json", info)
    return results


def b1(smoke=False):
    if smoke:
        t = next(missing_tasks())
        return stage("b1_smoke", [(0, (t, [11], ["B1"]))], 1)
    results = stage("b1", ((i, (t, SEEDS, ["B1"])) for i, t in enumerate(missing_tasks())))
    assert len(results) == 31


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Fresh run order: b1-smoke, b1, audit-b1, history-smoke, history, smoke, all. "
        "Use separate invocations to keep historical selection isolated. "
        "After smoke, check profile.json before launching all. Each trajectory is resumable."))
    parser.add_argument("stage", choices=("b1-smoke", "b1", "audit-b1", "resume-audit",
                                         "history-smoke", "history", "smoke", "all",
                                         "full", "mismatch", "gmm", "summary"))
    args = parser.parse_args()
    initialize_worker()
    assert sys.dont_write_bytecode and sys.flags.utf8_mode and __debug__
    if args.stage in ("b1", "b1-smoke"):
        b1(args.stage.endswith("smoke"))
    else:
        dispatch(args.stage)



def history_only(event, args):
    """Allow only the historical inputs and the B3 work area under results."""
    if event not in ("open", "os.listdir", "os.scandir") or not isinstance(args[0], (str, bytes)):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    root = upgrade_contest.ROOT
    if path.is_relative_to(root / "natural_dataset"):
        raise PermissionError(path)
    if not path.is_relative_to(root / "results"):
        return
    p = path.relative_to(root)
    if p.is_relative_to(HISTORY) or p in (LOCK, LOCK.with_suffix(".tmp")):
        return
    if p.parent == ROOT / "timings" and p.name.startswith("history_"):
        return
    if (event != "open" or args[1] in ("r", "rb")) and (
        p in upgrade_contest.ALLOWED or any(p.is_relative_to(h) for h in upgrade_contest.HISTORY_ROOTS)
    ):
        return
    raise PermissionError(path)


def history_jobs(folds, smoke):
    names = [str(g) for g in GRID]
    archives = lru_cache(None)(histories)
    for i, (fold, task) in enumerate(upgrade_contest.prepare(folds)):
        history, parts = archives(fold["scene"])
        j = [a.source_id for a in history].index(fold["held"])
        train, held = split(history, parts, j, fold["direction"])
        assert held.scenarios == task["cases"]
        assert [a.source_id for a in train] == task["sources"]["names"]
        priors = {str(g): mc.build_pooled_source(task["base"], train, task["cases"],
                                                task["scale"], gamma_eff=g) for g in GRID}
        task = prepare_task(dict(task, fold=fold, priors=priors), "history")
        yield fold["id"], (task, SEEDS[:1] if smoke else SEEDS, names, i)
        if smoke:
            return


def history_summary(folds, results):
    rows = []
    for fid, fold in folds.items():
        runs = results[fid]["rows"]
        for j, seed in enumerate(SEEDS):
            arms = {r["name"]: r for r in runs if r["seed"] == seed}
            assert set(arms) == set(map(str, GRID))
            methods = {a: r["metrics"] for a, r in arms.items()}
            methods["Ours"] = fold["seeds"][j]["reducible_lq"]
            rows.append(dict(fold=fid, seed=seed, ads=fold["held"], scene=fold["scene"],
                             version=str(fold["direction"]), methods=methods))
    output = {}
    for label, group in upgrade_contest.subsets(rows, folds).items():
        if label not in ("全库 96 折", "全部 M≥3"):
            continue
        key = "main" if label == "全部 M≥3" else "all"
        assert len(group) == 5*(91 if key == "main" else 96)
        output[key] = {}
        for g in GRID:
            name = str(g)
            stat = upgrade_contest.contrast(group, name, "Ours", ("aurc",))["aurc"]
            output[key][name] = dict(aurc=stat["ours"], delta=stat["estimate"], wtl=stat["wtl"],
                                     blocks=stat["n_ads"], valid_folds=stat["tasks"],
                                     folds=len(group)//5, reference=stat["reference"],
                                     mean_wall_s=float(np.mean([r["methods"][name]["wall_s"] for r in group])),
                                     sha256=digest([next(x["sha256"] for x in results[r["fold"]]["rows"]
                                                         if x["name"] == name and x["seed"] == r["seed"])
                                                    for r in group]))
    return output


def history_stage(smoke=False):
    sys.addaudithook(history_only)
    start = perf_counter()
    assert study_inputs.frozen()[0] == upgrade_contest.ANCHOR
    file = OUT / "antihijack.json.gz"
    folds = {f["id"]: f for f in read_json(file)["folds"]}
    assert len(folds) == 96 and sum(f["total"] >= 3 for f in folds.values()) == 91
    if LOCK.exists():
        return selected()
    results = stage("history_smoke" if smoke else "history", history_jobs(folds, smoke),
                    1 if smoke else WORKERS)
    if smoke:
        return
    assert len(results) == 96 and all(len(x["rows"]) == 20 for x in results.values())
    grid = history_summary(folds, results)
    best = max(GRID, key=lambda g: grid["main"][str(g)]["aurc"])
    record = dict(grid=grid, gamma_eff=best, seeds=SEEDS, stage="H", audit="sys.addaudithook",
                  criterion="max whole-ADS mean AURC on 91 folds with >=3 collisions; first grid value on tie",
                  comparison="grid minus frozen reducible_lq; W/T/L by fold",
                  input_sha256=sha256_file(file), method=method_hash(), code=sha256_file(Path(__file__)),
                  hashes={k: f["kernel"] for k, f in folds.items()},
                  max_error=max(max(r["errors"].values()) for j in results.values() for r in j["rows"]),
                  wall_s=perf_counter()-start, workers=WORKERS, count=1920, nonfinite=0, new_physical_calls=0)
    freeze(LOCK, dict(record, checksum=digest(record)))
    print(grid, "selected", selected(), flush=True)


def selected():
    record = read_json(LOCK)
    checksum = record.pop("checksum")
    assert checksum == digest(record) and record["method"] == method_hash()
    assert record["count"] == 1920 and record["max_error"] < TOL
    assert record["gamma_eff"] == max(GRID, key=lambda g: record["grid"]["main"][str(g)]["aurc"])
    return record["gamma_eff"]


def dispatch(name):
    if name in ("history", "history-smoke"):
        return history_stage(name.endswith("smoke"))
    return target_stage(name)



def tasks_for(cohort):
    if cohort == "full":
        yield from missing_tasks()
        source = "low"
    else:
        source = cohort
    for t in old.cohort_tasks(source):
        yield prepare_task(t, cohort)


@lru_cache(None)
def archived_mismatch():
    from .expansion_report import source
    return {old.key(r): r for r in source("mismatch.json.gz")["rows"]}


def baseline_entry(task, seed):
    cohort = task["cohort"]
    mode = "manifold_mismatch" if cohort == "mismatch" else "manifold"
    if cohort == "gmm":
        ref = old.ref_for(task, seed)
        entry = next(e for a, e in old.archived(task, seed, "search", "discovery") if a == mode)
    else:
        refs = full_refs() if cohort == "full" else old.references(cohort)
        ref = refs[task["scene"], task["ads"]][seed]
        path = receipt(ref, mode)
        if cohort == "mismatch" and not path.exists():
            # Some frozen Ours ledgers are absent. Cross-check the retained
            # reference against both releases; never claim a stepwise audit.
            other = archived_mismatch()[old.key(ref)]
            assert ref["initial"] == other["initial"] == old.orders(task, seed)[0]
            assert ref["paid_feedback_hash"][mode] == other["paid_feedback_hash"][mode]
            original = other["methods"][mode]
            assert all(ref["methods"][mode][k] == v for k, v in original.items()) and other["error"] < TOL
            values = dict(original, nll20=original["nll"], brier20=original["brier"])
            return dict(paid_feedback_hash=ref["paid_feedback_hash"][mode]), values, None, 0.
        entry = read_json(path)
    assert ref["initial"] == old.orders(task, seed)[0]
    assert entry["paid_feedback_hash"] == paid_feedback_hash(entry["query_ledger"])
    assert entry["new_physical_calls"] == 0
    result = entry["result"]
    account, = study_replay.Transport(task, task["budget"], [(None, None, False)]).ledgers
    public = dict(cfg=old.CONFIG, initial=ref["initial"], budget=task["budget"], sources=task["sources"])
    assert len(result["queries"]) == task["budget"]
    for q in result["queries"]:
        mc.check_binary(q["feedback"])
    error = old.ledger.audit(result, entry["query_ledger"], task["cases"], account.execute, public)
    values = measurements(task, seed, result)
    gap = compare_values(values, ref["methods"][mode])
    return entry, values, error, gap


def compare_values(values, expected):
    errors = []
    for k in KEYS:
        if k not in expected:
            continue
        a, b = values[k], expected[k]
        if a is None or b is None:
            assert a == b, (k, a, b)
        else:
            errors.append(abs(a-b))
    assert errors and max(errors) < TOL, (values, expected)
    return max(errors)


def audit_pair(task, seed):
    cohort = task["cohort"]
    source = "low" if cohort == "full" else cohort
    reused = source != "low" or (task["scene"], task["ads"]) in old.references("low")
    ref, ours, err_ref, gap = baseline_entry(task, seed)
    prefix = old.orders(task, seed)[0]
    c = call(task, "B1", prefix)
    ledger, = study_replay.Transport(task, task["budget"], [c]).ledgers
    if reused:
        path = old.seed_path(task, seed, "mechanism_isolation", source)
        saved = old.check(read_json(path))
        identity = dict(old.identity(task, seed), cohort=source)
        assert saved["identity"] == identity and saved["max_error"] < TOL
        spec = dict(identity, arm=old.ARMS[0])
        entry = old.check(saved["arms"][old.ARMS[0]])
        assert old.audit_arm(entry, ledger, dict(c[1], arm=old.ARMS[0])) == entry["errors"]
        gap = max(gap, compare_values(ours, saved["reference"]))
    else:
        path = path_for(task, seed, "B1")
        entry = read_json(path)
        spec = spec_for(task, seed, "B1", prefix, None)
    b1, errors = validate(task, seed, entry, ledger, c[1], spec)
    gap = max(gap, compare_values(b1, entry["metrics"]))
    assert all(b1[k] == v for k, v in entry["metrics"].items())
    return dict(**old.identity(task, seed), cohort=cohort, library=task["library"],
                sources=len(task["sources"]["names"]), pool=task["pool"],
                low=source == "low" and reused, reused=reused,
                methods=dict(Ours=ours, B1=b1), errors=errors, ours_error=err_ref, metrics_error=gap,
                hashes=dict(Ours=ref["paid_feedback_hash"], B1=entry["paid_feedback_hash"]),
                receipts=dict(B1=sha256_file(path)))


def audit_b1(resume=False):
    start = perf_counter()
    rows = []
    for cohort, count in (("full", 370), ("mismatch", 370), ("gmm", 240)):
        path = ROOT / ("b1_"+cohort+".json.gz")
        if resume and path.exists():
            group = read_json(path)
            assert len(group) == count
            rows.extend(group)
            continue
        group = []
        for task in tasks_for(cohort):
            group.extend(audit_pair(task, seed) for seed in SEEDS)
            if len(group) % 50 == 0:
                print("B1 audit", cohort, len(group), round(perf_counter()-start, 2), flush=True)
        assert len(group) == count
        print(cohort, count, max(max(r["errors"].values()) for r in group), flush=True)
        rows.extend(group)
        write_json(ROOT / ("b1_"+cohort+".json.gz"), group)
    assert len(rows) == 980 and sum(r["reused"] for r in rows) == 825
    summary = {name: old.report.pair([r for r in rows if r["cohort"] == "full"],
               lambda r: difference(r, "Ours", "B1", name), lower=name in KEYS[-2:]) for name in KEYS}
    print({k: x["estimate"] for k, x in summary.items()}, flush=True)
    write_json(ROOT / "b1_audit.json", dict(full=summary, wall_s=perf_counter()-start,
               max_ref_gap=max(r["metrics_error"] for r in rows), count=len(rows),
               max_error=max(max(r["errors"].values()) for r in rows), method=method_hash(),
               files={c: sha256_file(ROOT / ("b1_"+c+".json.gz")) for c in ("full", "mismatch", "gmm")}))


def difference(r, left, right, name):
    a, b = [r["methods"][k].get(name) for k in (left, right)]
    return None if a is None or b is None else a-b


def target_stage(name):
    if name in ("audit-b1", "resume-audit"):
        return audit_b1(name == "resume-audit")
    return controls(name)



COHORTS = ("full", "mismatch", "gmm")
CONTROLS = ("B0", "B2", "B3", "B4", "B5")


def target_priors(tasks):
    gamma, token = selected(), sha256_file(LOCK)
    cache = {}
    for task in tasks:
        scene, cohort = task["scene"], task["cohort"]
        identity = old.identity(task, SEEDS[0])
        k = (scene, task["pool"], identity["model"], task.get("removed"))
        sources = task["sources"]
        if k not in cache:
            if cohort == "gmm":
                train = list(old.full_archives(scene).values())
            else:
                history = histories(scene)[0]
                train = (study_inputs.subsets.subset(scene, task["removed"], history)
                         if cohort == "mismatch" else history)
            assert [a.source_id for a in train] == sources["names"]
            args = task["base"], train, task["cases"], task["scale"]
            prior = dict(B2=mc.build_pooled_source(*args), B3=mc.build_pooled_source(*args, gamma_eff=gamma),
                         B4=dict(mean=np.asarray(sources["means"])[:, :, 0].copy(),
                                 var=np.asarray(sources["blocks"])[:, :, 0, 0].clip(0)))
            cache[k] = prior
        assert np.array_equal(cache[k]["B4"]["mean"], np.asarray(sources["means"])[:, :, 0])
        assert np.array_equal(cache[k]["B4"]["var"], np.asarray(sources["blocks"])[:, :, 0, 0].clip(0))
        yield dict(task, priors=cache[k], selection=token)


def reuse_raw(task, seed):
    """B0 has no trained input. Require identical public inputs and binary ledger."""
    assert task["cohort"] == "mismatch"
    path = path_for(dict(task, cohort="full"), seed, "B0")
    original = read_json(path)
    _, _, dest, c, spec = next(jobs_for(task, [seed], ["B0"]))
    assert original["specification"] == dict(spec, cohort="full")
    ledger, = study_replay.Transport(task, task["budget"], [c]).ledgers
    if not dest.exists():
        copy = dict(original, specification=spec, reused_from=sha256_file(path))
        metrics, errors = validate(task, seed, copy, ledger, c[1], spec)
        assert metrics == original["metrics"] and errors == original["errors"]
        write_json(dest, copy)
    assert read_json(dest) == dict(original, specification=spec, reused_from=sha256_file(path))


def controls(name):
    if name == "smoke":
        return profile()
    if name == "summary":
        return summarize()
    if name not in (*COHORTS, "all"):
        raise ValueError(name)
    selected()
    for cohort in COHORTS if name == "all" else [name]:
        def jobs():
            for i, task in enumerate(target_priors(tasks_for(cohort))):
                if cohort == "mismatch":
                    for seed in SEEDS:
                        reuse_raw(task, seed)
                arms = (*CONTROLS, "Ours_recheck") if cohort == "mismatch" else CONTROLS
                yield (task["scene"], task["ads"]), (task, SEEDS, arms, i)
        output = stage(cohort, jobs())
        assert len(output) == (48 if cohort == "gmm" else 74)
        write_json(ROOT / (cohort+"_index.json.gz"), {"/".join(k): v["rows"] for k, v in output.items()})
    if name == "all":
        summarize()


def profile():
    # Exactly 16 concurrent task-seeds, equally split across the two pool sizes.
    selected()
    sample = []
    for library in ("A", "B"):
        sample.extend(islice((t for t in tasks_for("full") if t["library"] == library), 8))
    sample = list(target_priors(sample))
    assert len(sample) == 16
    results = stage("smoke", [(i, (t, [11], CONTROLS, i)) for i, t in enumerate(sample)])
    profile = {}
    seconds = 0.
    for lib, size in (("A", 48), ("B", 26)):
        batch = [results[i] for i, t in enumerate(sample) if t["library"] == lib]
        wall = {a: float(np.mean([r["metrics"]["wall_s"] for b in batch for r in b["rows"]
                                 if r["name"] == a])) for a in CONTROLS}
        overhead = float(np.mean([b["wall_s"] for b in batch])) - sum(wall.values())
        # 5 seeds per worker. Full B4 costs upper-bound reduced B4 branch counts.
        n = 2*size + (48 if lib == "B" else 0)
        seconds += (n*(overhead + 5*sum(wall.values())) - size*5*wall["B0"])/WORKERS
        profile[lib] = dict(selector_wall_s=wall, overhead_s=overhead, tasks=n)
    result = dict(profile=profile, estimated_minutes=seconds/60, workers=WORKERS,
                  model="5 seeds per batch; B0 reused for mismatch; B4 estimated from full",
                  measured_trajectories=80, selection_sha256=sha256_file(LOCK))
    print(result, flush=True)
    write_json(ROOT / "profile.json", result)



PAIRS = [("B5", "B0"), ("B1", "B5"), ("B2", "B5"), ("B3", "B2"), ("B4", "B2"),
         *(("Ours", a) for a in ("B1", "B2", "B3", "B4", "B5", "B0"))]
LABEL = dict(zip(KEYS, ("AURC", "R(100)", "R_UU(100)", "Cluster@100", "NLL@20", "Brier@20")))
GROUPS = {"full": "正常宽域", "A": "正常平台 A", "B": "正常平台 B", "low": "正常稀疏",
          "mismatch": "错配", "multi": "错配多源", "single": "错配单源",
          "gmm": "自然 GMM 全部", "positive": "自然 GMM 正例", "sparse": "自然 GMM 稀疏",
          "no_frenet": "自然 GMM 去 Frenet-Lattice",
          "positive_no_frenet": "自然 GMM 正例去 Frenet-Lattice",
          "sparse_no_frenet": "自然 GMM 稀疏去 Frenet-Lattice"}


def group_rows(rows):
    groups = {k: [r for r in rows if r["cohort"] == k] for k in COHORTS}
    for lib in ("A", "B"):
        groups[lib] = [r for r in groups["full"] if r["library"] == lib]
    groups["low"] = [r for r in groups["full"] if r["low"]]
    groups["multi"] = [r for r in groups["mismatch"] if r["sources"] > 1]
    groups["single"] = [r for r in groups["mismatch"] if r["sources"] == 1]
    groups["positive"] = [r for r in groups["gmm"] if r["methods"]["Ours"]["total"]]
    groups["sparse"] = [r for r in groups["positive"] if r["methods"]["Ours"]["total"] < 180]
    for name in ("gmm", "positive", "sparse"):
        key = "" if name == "gmm" else name+"_"
        groups[key+"no_frenet"] = [r for r in groups[name] if r["ads"] != "Frenet-Lattice"]
    for name, expected in zip(GROUPS, [(74, 20), (48, 12), (26, 8), (43, 17), (74, 20),
                                       (56, 15), (18, 5), (48, 8), (42, 8), (20, 7)]):
        g = groups[name]
        assert (len(g)/5, len({r["ads"] for r in g})) == expected, name
    return groups


def exact_p(blocks):
    """Enumerate all 2**B signed sums, including ties and zero blocks."""
    assert 1 <= len(blocks) <= 20
    null = np.zeros(1)
    for d in blocks:
        null = np.concatenate((null-d, null+d))
    assert len(null) == 1 << len(blocks)
    return float(np.mean(np.abs(null)/len(blocks) >= abs(np.mean(blocks))-1e-14))


def comparison(rows, left, right, key):
    lower = key in ("nll20", "brier20", *COST)
    cells = defaultdict(dict)
    for r in rows:
        a, b = [r["methods"][k].get(key) for k in (left, right)]
        if None in (a, b):
            continue
        assert np.isfinite([a, b]).all()
        cell = cells[old.report.REGISTRY[r["ads"]], r["scene"]]
        assert r["seed"] not in cell
        cell[r["seed"]] = (a, b)
    if not cells:
        return None
    blocks, deltas = defaultdict(list), {}
    for (ads, scene), values in sorted(cells.items()):
        assert sorted(values) == SEEDS
        x = np.mean([values[s] for s in SEEDS], axis=0)
        blocks[old.report.ADS[ads]].append(x)
        deltas[old.report.ADS[ads]+"/"+scene] = float(x[0]-x[1])
    matrix = np.array([np.mean(v, axis=0) for v in blocks.values()])
    effects = matrix[:, 0]-matrix[:, 1]
    stat = old.report.effect([(x, 1) for x in effects])
    sign = -1 if lower else 1
    wins = sum(sign*d > TOL for d in deltas.values())
    harmed = [t for t, d in deltas.items() if sign*d < -TOL]
    worst = min(deltas, key=lambda t: sign*deltas[t])
    stat.update(left=float(matrix[:, 0].mean()), right=float(matrix[:, 1].mean()),
                p=exact_p(effects), tasks=len(cells), pairs=len(cells)*5,
                wtl=[wins, len(cells)-wins-len(harmed), len(harmed)],
                deltas=deltas, block_deltas=dict(zip(blocks, effects.tolist())),
                worst=worst, worst_delta=deltas[worst], harmed=harmed)
    return stat


def group_stats(rows, pairs):
    from experiments.low_rate.paired import holm
    stats = {}
    for a, b in pairs:
        record = {}
        for k in (*KEYS, *COST):
            stat = comparison(rows, a, b, k)
            if stat:
                record[k] = stat
        stats[a+"-"+b] = record
    for k in (*KEYS, *COST):
        raw = {pair: rec[k]["p"] for pair, rec in stats.items() if k in rec}
        for pair, adjusted in holm(raw).items() if raw else ():
            stats[pair][k]["holm"] = adjusted
    costs = {}
    for arm in rows[0]["methods"]:
        costs[arm] = {}
        for k in COST:
            observed = [r["methods"][arm].get(k) for r in rows if r["methods"][arm].get(k) is not None]
            if observed:
                costs[arm][k] = dict(n=len(observed), mean=float(np.mean(observed)))
    return dict(contrasts=stats, resources=costs, tasks=len(rows)//5,
                blocks=len({r["ads"] for r in rows}))


def combined_rows(complete=True):
    audit = read_json(ROOT / "b1_audit.json")
    assert audit["method"] == method_hash()
    rows = []
    for cohort in COHORTS:
        path = ROOT / ("b1_"+cohort+".json.gz")
        assert sha256_file(path) == audit["files"][cohort]
        group = read_json(path)
        if complete:
            index = read_json(ROOT / (cohort+"_index.json.gz"))
            assert len(index)*5 == len(group)
        for row in group:
            task = dict(scene=row["scene"], ads=old.report.REGISTRY[row["ads"]], cohort=cohort)
            seed = row["seed"]
            b1 = (old.seed_path(task, seed, "mechanism_isolation", "low" if cohort == "full" else cohort)
                  if row["reused"] else path_for(task, seed, "B1"))
            assert sha256_file(b1) == row["receipts"]["B1"]
            row["errors"] = {"B1": row["errors"]}
            if complete:
                records = index[task["scene"]+"/"+task["ads"]]
                found = [r for r in records if r["seed"] == seed]
                if row["ours_error"] is None:
                    recheck, = [r for r in found if r["name"] == "Ours_recheck"]
                    found.remove(recheck)
                    assert sha256_file(path_for(task, seed, "Ours_recheck")) == recheck["sha256"]
                    row["recheck"] = recheck
                    row["ours_error"] = max(recheck["errors"].values())
                    assert compare_values(row["methods"]["Ours"], recheck["metrics"]) < TOL
                assert len(found) == len(CONTROLS) and {r["name"] for r in found} == set(CONTROLS)
                for rec in found:
                    a = rec["name"]
                    path = path_for(task, seed, a)
                    assert sha256_file(path) == rec["sha256"]
                    row["methods"][a] = rec["metrics"]
                    row["errors"][a] = rec["errors"]
                    row["hashes"][a] = rec["paid_feedback_hash"]
                    row["receipts"][a] = rec["sha256"]
                if cohort == "mismatch" and row["sources"] == 1:
                    a, b = (read_json(path_for(task, seed, arm))["result"] for arm in ("B2", "B4"))
                    assert a["selected_indices"] == b["selected_indices"]
                    row["single_error"] = compare_values(row["methods"]["B2"], row["methods"]["B4"])
            rows.append(row)
    assert len(rows) == len({(r["cohort"], r["scene"], r["ads"], r["seed"]) for r in rows}) == 980
    return rows


def accounting(rows):
    """Separate registered task-seed slots, executed selectors and replayed disclosures."""
    full = {(r["scene"], r["ads"], r["seed"]): r for r in rows if r["cohort"] == "full"}
    repeats = []
    for r in rows:
        if r["cohort"] == "mismatch":
            ref = full[r["scene"], r["ads"], r["seed"]]
            assert r["pool"] == ref["pool"] and r["digest"] == ref["digest"]
            assert r["hashes"]["B0"] == ref["hashes"]["B0"]
            assert r["methods"]["B0"] == ref["methods"]["B0"]
        for a in mc.NAMES:
            if (a == "B1" and r["reused"]) or (a == "B0" and r["cohort"] == "mismatch"):
                continue
            repeats.append(r["methods"][a]["paid"])
    assert len(repeats) == 4685
    assert sum("recheck" in r for r in rows) == 339
    assert sum("single_error" in r for r in rows) == 90
    history = list(HISTORY.rglob("*.json.gz"))
    assert len(history) == 1920
    # Recheck the complete receipt sets against the per-grid hashes in the lock.
    lock = read_json(LOCK)
    paid = 0
    for gamma in map(str, GRID):
        hashes = []
        for fold in lock["hashes"]:
            for seed in SEEDS:
                path = HISTORY / fold / str(seed) / (gamma+".json.gz")
                hashes.append(sha256_file(path))
                paid += read_json(path)["metrics"]["paid"]
        assert digest(hashes) == lock["grid"]["all"][gamma]["sha256"]
    return dict(slots=len(rows)*6, new_selectors=len(repeats), new_paid=sum(repeats),
                b1_reused=sum(r["reused"] for r in rows), b0_reused=len(full),
                single_max=max(r.get("single_error", 0) for r in rows),
                ours_recheck_paid=sum(r["recheck"]["metrics"]["paid"] for r in rows if "recheck" in r),
                history_paid=paid, history_runs=len(history))



def render(data):
    h = data["selection"]
    lines = ["# M1.1 合规强匹配工程对照", "",
             "全部对照均为本文自建。B0–B5 依次为 " + "、".join(mc.NAMES.values()) + "。",
             "阶段 H 仅使用历史留一数据。阶段 R 使用已封存的压力测试库，结果限于登记分布下的碰撞用例。",
             "平台 A、B 的总预算分别为 200、180，均含共同前缀 20 次。五个种子为 11、23、37、53、71。",
             "AURC 对第 21 步至预算末的累计召回取均值。R_UU 限于历史支撑外正例。"
             "NLL 与 Brier 使用付费 20 次后的预测快照和登记的固定留出集。",
             "零碰撞任务保留命中数，召回记为未定义。所有指标均仅纳入两臂共同有效的任务。",
             "", "## 历史留一选型", "",
             f"按主折整块平均 AURC 最大值冻结 γ = {h['gamma_eff']:g}。"
             "两方向在场景内平均，再按场景和留出 ADS 逐层等权。胜平负相对冻结 Ours 逐折计算。",
             "", "|γ|全 96 折有效数|AURC|胜/平/负|主 91 折 AURC|胜/平/负|主折平均秒|",
             "|---:|---:|---:|---|---:|---|---:|"]
    for g in map(str, GRID):
        a, b = h["grid"]["all"][g], h["grid"]["main"][g]
        lines.append(f"|{g}|{a['valid_folds']}|{a['aurc']:.7f}|{'/'.join(map(str, a['wtl']))}|"
                     f"{b['aurc']:.7f}|{'/'.join(map(str, b['wtl']))}|{b['mean_wall_s']:.3f}|")
    lines.extend(["", "## 复算与资源口径", "",
                  f"对照臂逐步 NumPy 复算最大绝对误差 {data['max_error']:.4g}，"
                  f"Ours 封存账本复核最大误差 {data['ours_error']:.4g}，"
                  f"参考指标差 {data['reference_gap']:.4g}。新增物理调用 0，非有限值 0。",
                  f"错配 Ours 有 {data['ours_metrics_only'] + data['rechecked']} 条原始逐笔账本未保留。"
                  "这些记录以两份封存汇总的共同指标、付费哈希和机制回执参考值交叉核对，"
                  f"其中 {data['rechecked']} 条另用冻结选择器隔离复跑并逐步核验。"
                  "复跑哈希含新计时，原始哈希及开销单列保留。全部纳入的对照回执均独立逐步复核。",
                  f"自首条冒烟至本次汇总共 {data['elapsed_s']/60:.2f} 分钟，含准备、复核与阶段间隔。"
                  "各阶段并发时间不可相加。CPU 为 Intel Core i9-14900K，最多 16 个隔离选择器，每进程单线程。",
                  "每臂资源为有记录轨迹的算术平均。选择器墙钟含初始化和揭示等待，"
                  "不含离线先验与进程启动。内存为进程采样峰值，包含批内进程复用开销。"
                  "B1 仅补齐的 155 条有在线计时，B0 错配复用正常计时。Ours 沿用封存计时。"
                  "等效仿真与原生执行秒数来自历史记录。资源差异仅作描述。",
                  "", "## 统计口径", "",
                  "每项先平均种子，再在 ADS 内平均合格场景，最后按 ADS 等权。表中均为左减右，"
                  "NLL、Brier 和成本越低越好。按任务计胜平负，容差 10⁻¹²。"
                  "95% 区间由 10,000 次 ADS 整块配对重抽得到，种子 202。双侧 p 值枚举全部整块符号组合。"
                  "Holm 校正在同一队列、同一指标的比较内进行。区间为逐项区间。"
                  "同谱系可能相关，Decision-Transformer 使用 DQN 示范。"
                  "受损任务及各任务差值、各块效应、资源配对比较和付费哈希保存在配套 JSON。",
                  "B1−B5 同时包含原始回退分支与动态组合。Ours 与各对照的差异按完整结构解读。"])
    if data["complete"]:
        cost = data["accounting"]
        lines.extend(["", "## 回放账目", "",
                      f"目标队列六臂共 {cost['slots']:,} 条，复用 B1 {cost['b1_reused']} 条、"
                      f"B0 {cost['b0_reused']} 条。新执行 {cost['new_selectors']:,} 条对照轨迹，"
                      f"付费揭示 {cost['new_paid']:,} 次。另计历史留一 {cost['history_runs']:,} 条、"
                      f"{cost['history_paid']:,} 次揭示，错配 Ours 复核 {cost['ours_recheck_paid']:,} 次揭示。",
                      f"单源错配的 90 对 B2 与 B4 轨迹选例顺序一致，六项指标最大绝对差 {cost['single_max']:.4g}。"])
        for metric, cols in (("aurc", ["full", "low", "mismatch", "multi", "single", "positive",
                                      "sparse", "positive_no_frenet"]),
                             ("nll20", ["full", "low", "mismatch", "multi", "single", "gmm",
                                        "sparse", "no_frenet"])):
            lines.extend(["", "## "+LABEL[metric]+" 整块均值差", "",
                          "|比较|"+"|".join(GROUPS[g] for g in cols)+"|",
                          "|---|"+"---:|"*len(cols)])
            for left, right in PAIRS:
                values = [data["groups"][g]["contrasts"][left+"-"+right][metric] for g in cols]
                lines.append(f"|{left} − {right}|"+"|".join(f"{v['estimate']:+.6f}" for v in values)+"|")
    if not data["complete"]:
        lines.extend(["", "**阶段性报告，仅含已核验的 B1 与 Ours。**", "", data["stop_reason"]])
    for key, title in GROUPS.items():
        group = data["groups"][key]
        lines.extend(["", f"## {title}（{group['tasks']} 项 / {group['blocks']} 块）", "",
                      "|比较|指标|任务/块|左均值|右均值|差值 [95% CI]|p|Holm p|胜/平/负|最差任务与差值|",
                      "|---|---|---:|---:|---:|---|---:|---:|---|---|"])
        for metric in KEYS:
            for pair, table in group["contrasts"].items():
                if metric not in table:
                    continue
                v = table[metric]
                ci = v["interval"]
                interval = f"[{ci[0]:+.6f}, {ci[1]:+.6f}]" if ci else "—"
                worst = v["worst"].replace("two_vehicle_", "").replace("_", " ")
                lines.append(f"|{pair.replace('-', ' − ')}|{LABEL[metric]}|{v['tasks']}/{v['n_ads']}|"
                             f"{v['left']:.6f}|{v['right']:.6f}|{v['estimate']:+.6f} {interval}|"
                             f"{v['p']:.5g}|{v['holm']:.5g}|{'/'.join(map(str, v['wtl']))}|"
                             f"{worst} {v['worst_delta']:+.6f}|")
        lines.extend(["", "|方法|计时条数|墙钟 s|选例 s|适配 s|CPU MiB|GPU MiB|等效仿真 s|原生执行 s|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for arm, costs in group["resources"].items():
            vals = [f"{costs[k]['mean']:.3f}" if k in costs else "—" for k in COST]
            lines.append(f"|{arm}|{costs.get('wall_s', {}).get('n', 0)}|"+"|".join(vals)+"|")
    return "\n".join(lines)+"\n"


def summarize(complete=True, reason=""):
    selected()
    rows = combined_rows(complete)
    groups = group_rows(rows)
    stats = {name: group_stats(group, PAIRS if complete else [("Ours", "B1")])
             for name, group in groups.items()}
    audit = read_json(ROOT / "b1_audit.json")
    for k in KEYS:
        assert abs(stats["full"]["contrasts"]["Ours-B1"][k]["estimate"] - audit["full"][k]["estimate"]) < TOL
    timings = {p.stem: read_json(p) for p in sorted((ROOT / "timings").glob("*.json"))}
    start = min(float(k.rsplit("_", 1)[1])-v["wall_s"] for k, v in timings.items())
    error = max(max(vals.values()) for r in rows for vals in r["errors"].values())
    cost = accounting(rows) if complete else {}
    data = dict(complete=complete, stop_reason=reason, groups=stats, rows=rows, arms=mc.NAMES,
                new_physical_calls=0, nonfinite=0, max_error=error, reference_gap=audit["max_ref_gap"],
                ours_error=max(r["ours_error"] for r in rows if r["ours_error"] is not None),
                ours_metrics_only=sum(r["ours_error"] is None for r in rows), selection=read_json(LOCK),
                rechecked=sum("recheck" in r for r in rows),
                profile=read_json(ROOT / "profile.json"), timings=timings, elapsed_s=time()-start, accounting=cost,
                bootstrap=dict(draws=10000, seed=202), selector=method_hash(), evaluator=sha256_file(Path(__file__)),
                paid={a: sum(r["methods"][a]["paid"] for r in rows) for a in rows[0]["methods"]})
    assert max(error, data["ours_error"], data["reference_gap"]) < TOL
    write_json(ROOT / "summary.json.gz", data)
    write_json_text(ROOT / "summary.md", render(data))
    print("summary", len(rows), error, data["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
