"""M1.2 retrospective replays. Run as a module with -B -X utf8 and a stage."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter, time


def selector_io(event, args):
    if event in ("open", "os.listdir", "os.scandir") and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0])
        for name in (path, os.path.realpath(path)):
            if {"results", "natural_dataset"} & set(name.casefold().replace(chr(92), "/").split("/")):
                raise PermissionError("Selector cannot open private data")


OFFLINE = len(sys.argv) > 1 and sys.argv[1] in ("bench", "train", "retrain")
if __name__ == "__mp_main__" and not OFFLINE:
    sys.addaudithook(selector_io)
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch
from scipy.special import expit
from experiments.costs import PeakMemory, measure_resources
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.storage import read_json, write_json, write_json_text, sha256_file
from testing_methods.common.classification import NODES, WEIGHTS, torch_moments
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer.joint_likelihood import MarginScale
from testing_methods.manifold_transfer import selection, coupled_posterior
from testing_methods.manifold_transfer.coupled_posterior import CoupledModel
from testing_methods.manifold_transfer.matched_controls import check_binary
from . import study_replay, dilution_stress as ds, subset_training as subsets
from . import family_only_gate as fg, p0_matched_controls as p1
from .folds import FORMAL_SCENARIOS, OUT, SEEDS, histories
from .lock import CONFIG
from .receipts import replay_receipt

mc = fg.mc
WORKERS = 12
ROOT = OUT / "p0_upgrade/p0_2_gate_and_coupling"
MODELS = ROOT / "models"
TOL = 1e-12
SCENES = list(FORMAL_SCENARIOS)
NOISE = ("full", "learning", "rule", "optimization", "search")
SIZES = (32, 16)
JOINT = ("J0", "J1", "J2")


class Gate:
    """Common interface. G2 in production calls the frozen family selector directly."""
    def __init__(self, level, weights, budget):
        self.level, self.m = level, len(weights)
        assert self.m > 0 and level in ("G0", "G1", "G2", "G3")
        self.eta = 4/min(budget, 200)
        if level == "G3":
            self.leaves = selection.Gate(weights, CONFIG, budget)
        else:
            self.prior = torch.tensor([.5, .5] if level == "G1" else [.5, .25, .25], dtype=torch.double)
            self.family = self.prior.clone()

    @property
    def weights(self):
        if self.level == "G3":
            return self.leaves.weights
        f = self.family
        targets = f[1].expand(2)/2 if self.level == "G1" else f[1:]
        return torch.cat([f[0].expand(self.m)/self.m, targets])

    def update(self, p, hit):
        if self.level == "G0":
            return
        if self.level == "G3":
            self.leaves.update((p if hit else 1-p).log())
            return
        targets = p[-2:].mean().view(1) if self.level == "G1" else p[-2:]
        q = torch.cat([p[:-2].mean().view(1), targets]).clamp(1e-15, 1-1e-15)
        ll = (q if hit else 1-q).log()
        self.family = (1-self.eta)*(self.family.log()+ll).softmax(0) + self.eta*self.prior


@measure_resources
def select(oracle, *, x, base, sources, initial, budget, cfg, level, coupling=None):
    torch.set_num_threads(1)
    assert len(initial) == 20 and cfg == CONFIG and (not coupling or level == "G3")
    if level == "G2":
        return fg.select_family_only(oracle, x, base, sources, initial, budget, cfg)
    model = (CoupledModel(base, x, sources, coupling, sources["weights"]) if coupling
             else selection.Model(base, x, sources))
    gate = Gate(level, sources["weights"], budget)
    remaining = torch.ones(len(x), dtype=torch.bool)
    paid, labels, queries = [], [], []
    for t in range(1, budget+1):
        start = perf_counter()
        state = model.fit(paid, labels, warmup=20)
        fitted = perf_counter()
        ix = torch.tensor([initial[t-1]]) if t <= 20 else remaining.nonzero().flatten()
        mean, var = model.predict(ix, paid, state)
        w = gate.weights
        moments = selection.decompose(w[:, None], mean, var)
        if t == 21:
            snapshot = dict(indices=ix.tolist(), probabilities=mc.predict_mix(w, mean, var).tolist())
        score = selection.acquire(cfg, t, budget, w[:, None], var, moments, model.extra[:, ix], t0=20)
        assert torch.isfinite(score).all() and mean.dtype == var.dtype == torch.double
        j = int(score.argmax())
        i = int(ix[j])
        assert remaining[i]
        p = torch_moments(mean[:, j], var[:, j])[0].clamp(1e-15, 1-1e-15)
        q = dict(query=t, index=i, hits=sum(labels), probability=float(w @ p), center=float(moments[0][j]),
                 within=float(moments[1][j]), dis=float(moments[2][j]), score=float(score[j]),
                 weights=w.tolist(), component_p=p.tolist(), component_mean=mean[:, j].tolist(),
                 component_var=var[:, j].tolist(), selection_s=perf_counter()-fitted)
        if level == "G1":
            q["family_weights"] = gate.family.tolist()
        f = oracle.query(i, purpose="initial" if t <= 20 else "target")
        update = perf_counter()
        check_binary(f.to_dict())
        gate.update(p, f.collision)
        remaining[i] = False
        paid.append(i)
        labels.append(f.collision)
        queries.append(dict(q, feedback=f.to_dict(), adaptation_s=fitted-start+(perf_counter()-update)))
    return dict(queries=queries, selected_indices=paid, snapshot=snapshot, trace=getattr(model, "trace", []))


def numpy_gate(level, p, y, source_weights):
    n, m = len(p), p.shape[1]-2
    prior = np.r_[.5*np.asarray(source_weights)/np.sum(source_weights), .25, .25]
    if level == "G1":
        prior = np.array([.5, .5])
        p = np.column_stack([p[:, :m].mean(1), p[:, m:].mean(1)])
    elif level == "G2":
        prior = np.array([.5, .25, .25])
        p = np.column_stack([p[:, :m].mean(1), p[:, m:]])
    eta = 0 if level == "G0" else 4/min(n, 200)
    mass = prior
    w = np.empty_like(p)
    p = p.clip(1e-15, 1-1e-15)
    for t, like in enumerate(np.where(y[:, None], p, 1-p)):
        w[t] = mass
        if eta:
            post = mass*like
            mass = (1-eta)*post/post.sum()+eta*prior
    if level in ("G1", "G2"):
        targets = np.repeat(w[:, 1:]/2, 2, axis=1) if level == "G1" else w[:, 1:]
        return np.column_stack([np.repeat(w[:, :1]/m, m, axis=1), targets]), w
    return w, None


def audit(r, public):
    qs, idx = r["queries"], r["selected_indices"]
    n = public["budget"]
    assert len(qs) == len(set(idx)) == len(idx) == n and idx[:20] == public["initial"]
    for t, q in enumerate(qs):
        assert (q["query"], q["index"]) == (t+1, idx[t])
        check_binary(q["feedback"])

    def col(k):
        return np.asarray([q[k] for q in qs])

    y = np.array([q["feedback"]["collision"] for q in qs])
    assert np.array_equal(col("hits"), y.cumsum()-y)
    mean, v = col("component_mean"), col("component_var")
    src = public["sources"]
    assert mean.shape == v.shape == (n, len(src["weights"])+2) and (v >= 0).all()
    p = (expit(mean[..., None]+np.sqrt(2*v.clip(1e-12))[..., None]*NODES) @ WEIGHTS).clip(1e-15, 1-1e-15)
    w, family = numpy_gate(public["level"], p, y, src["weights"])
    center = (w*mean).sum(1)
    dis = (w*(mean-center[:, None])**2).sum(1)
    residual = v.copy()
    residual[:, :-2] -= np.asarray(src["blocks"])[:, idx, 0, 0].T.clip(0)
    z = .5*np.sqrt((n-np.arange(1, n+1))/(n-20))
    z[:20] = 0
    score = center + z*np.sqrt((w*residual.clip(0)).sum(1)+dis)
    expected = dict(weights=w, component_p=p, probability=(w*p).sum(1),
                    center=center, within=(w*v).sum(1), dis=dis, score=score)
    if family is not None:
        expected["family_weights"] = family
    errors = {k: float(np.max(np.abs(col(k)-a))) for k, a in expected.items()}
    assert all(e < TOL for e in errors.values()), errors
    return errors


def historical_io(event, args):
    if event not in ("open", "os.listdir", "os.scandir") or not isinstance(args[0], (bytes, str)):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    parts = [part.lower() for part in path.parts]
    if "natural_dataset" in parts or ("physical", "target") in zip(parts, parts[1:]):
        raise PermissionError(path)
    if path.is_relative_to(subsets.ROOT / MODELS):
        return
    if path.is_relative_to(subsets.ROOT / "results"):
        if event == "open" and args[1] in ("r", "rb") and (
                path in subsets.INPUTS or any(path.is_relative_to(p) for p in subsets.HISTORY)):
            return
        raise PermissionError(path)


def isolate_history():
    initialize_worker()
    sys.addaudithook(historical_io)


def unique(train):
    return len({(a.x.tobytes(), a.collision.tobytes(), a.continuous_margin.tobytes()) for a in train})


def train_one(job):
    scene, removed, size = job
    start = perf_counter()
    folder = MODELS / scene / removed / str(size)
    history = histories(scene)[0]
    assert len(history) == 8 and scene in SCENES
    train = ds.contaminated(scene, history, removed, size)
    assert len(train) == size-(0 if removed == "full" else 2)
    cfg = subsets.config(scene)
    assert cfg.steps == 1500 and cfg.device == "cpu" and ds.SEED == 202
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(history=archive_fingerprints(train), seed=202, removed=removed, size=size,
                actual=len(train), unique=unique(train), new_physical_calls=0, hashes={}, resources={})
    for name in ("target_kernel", *ds.TRANSFER):
        path = folder / (name+".pt")
        mark = folder / (name+".json")
        if not mark.exists():
            with PeakMemory() as memory:
                if name == "target_kernel":
                    ds.joint_learning.train_target(train, path, lambda_r=.1, config=cfg)
                else:
                    if name == "hyperbo":
                        model = ds.recent.train(train, name)
                    elif name == "atslg":
                        model = ds.collapsed_atslg(train)
                    else:
                        model = ds.rgpe_parameters(train)
                        model["models"] = [{k: torch.as_tensor(v) for k, v in m.items()} for m in model["models"]]
                    torch.save(model, path)
            write_json(mark, dict(sha=sha256_file(path), history=meta["history"], cost=memory.result))
        saved = read_json(mark)
        assert saved["history"] == meta["history"] and saved["sha"] == sha256_file(path)
        meta["hashes"][name] = saved["sha"]
        meta["resources"][name] = saved["cost"]
        print(scene, removed, size, name, saved["cost"]["wall_s"], flush=True)
    write_json(folder / "receipt.json", meta)
    return dict(scene=scene, removed=removed, size=size, wall_s=perf_counter()-start,
                costs={k: v["wall_s"] for k,v in meta["resources"].items()})


def offline(stage):
    jobs = [(s, r, n) for n in SIZES for r in NOISE for s in SCENES]
    if stage == "bench":
        jobs = jobs[:1]
    elif stage == "train":
        assert (ROOT/"bench.json").exists()
    with ProcessPoolExecutor(WORKERS, initializer=isolate_history) as pool:
        rows = list(pool.map(train_one, jobs))
    write_json(ROOT/(stage+".json"), rows)
    print(rows[0], flush=True)



def isolated(oracle, calls):
    sys.addaudithook(selector_io)
    return study_replay.batch(oracle, calls)


def replay(task, jobs):
    """One client per batch, a closed ledger per seed/arm. Recheck every resumed ledger."""
    todo = [j for j in jobs if not j[0].exists()]
    if todo:
        calls = [j[1] for j in todo]
        transport = study_replay.Transport(task, task["budget"], calls)
        assert all(not account.allow_registration for account in transport.ledgers)
        result = run_isolated(isolated, dict(calls=[c[:2] for c in calls]), transport)
        for (path, call, spec), r, account in zip(todo, result["rows"], transport.ledgers, strict=True):
            assert spec["rss"] == call[2]
            if not call[2]:
                for q in r["queries"]:
                    check_binary(q["feedback"])
            saved = replay_receipt(spec, r, account)
            write_json_text(path, json.dumps(saved, allow_nan=False, separators=(",", ":")), compresslevel=2)
    ledgers = study_replay.Transport(task, task["budget"], [j[1] for j in jobs]).ledgers
    for (path, call, spec), account in zip(jobs, ledgers, strict=True):
        entry = read_json(path)
        r = study_replay.verify(entry, account, spec["initial"], spec)
        if not spec["rss"]:
            for q in r["queries"]:
                check_binary(q["feedback"])
        yield entry, call[1], account, sha256_file(path)


def diagnostic(trace):
    groups = defaultdict(list)
    for rec in trace:
        groups[rec["group"]].append(rec)
    stats = {}
    for key, rows in groups.items():
        pre = np.array([r["pre"] for r in rows])
        post = np.array([r["post"] for r in rows])
        np.testing.assert_allclose(post, pre*np.minimum(1, 5/(pre+1e-6)), rtol=0, atol=TOL)
        stats[key] = dict(n=len(rows), clipped=int((pre+1e-6 > 5).sum()), rate=float((pre+1e-6 > 5).mean()),
                          pre=float(pre.mean()), post=float(post.mean()), ratio=float(post.sum()/pre.sum()),
                          step=np.mean([r["step"] for r in rows], axis=0).tolist(),
                          final=rows[-1]["params"])
    return stats


def check_trace(left, right):
    assert left["selected_indices"] == right["selected_indices"]
    peak = 0.
    for k in (*fg.TRACE, "component_mean", "component_var"):
        a, b = (np.array([q[k] for q in r["queries"]]) for r in (left, right))
        gap = np.max(np.abs(a-b))
        assert gap < TOL, (k, gap)
        peak = max(peak, float(gap))
    return peak


def borrowed(task, seed, reused):
    """Use original G3, falling back only to the P0-1 checked mismatch replay."""
    ref, values, error, gap = p1.baseline_entry(task, seed)
    origin = "original"
    pub = fg.public_inputs(task, seed)
    account, = study_replay.Transport(task, task["budget"], [(None, None, False)]).ledgers
    if error is None:
        assert task["cohort"] == "mismatch"
        origin = "P0-1"
        saved = read_json(p1.path_for(task, seed, "Ours_recheck"))
        assert saved["specification"]["original_hash"] == ref["paid_feedback_hash"]
        study_replay.verify(saved, account, pub["initial"], saved["specification"])
        actual = p1.measurements(task, seed, saved["result"])
        gap = p1.compare_values(actual, values)
        ref, values, error = saved, actual, 0.
    errors = dict(G3=max(error, gap, max(audit(ref["result"], dict(pub, level="G3")).values())))
    methods = dict(G3=values)
    hashes = dict(G3=ref["paid_feedback_hash"])
    if reused:
        cohort = "low" if task["cohort"] == "full" else task["cohort"]
        for name, path, key in (("G0", "mechanism_isolation", fg.FROZEN), ("G2", fg.ARM, fg.ARM)):
            saved = mc.check(read_json(mc.seed_path(task, seed, path, cohort)))
            assert saved["identity"] == dict(mc.identity(task, seed), cohort=cohort)
            entry = mc.check(saved["arms"][key])
            assert entry["specification"] == dict(saved["identity"], arm=key)
            r = study_replay.verify(entry, account, pub["initial"], entry["specification"])
            errors[name] = max(audit(r, dict(pub, level=name)).values())
            methods[name] = mc.metrics(task, seed, r)
            p1.compare_values(methods[name], entry["metrics"])
            hashes[name] = entry["paid_feedback_hash"]
            if name == "G2" and len(pub["sources"]["weights"]) == 1:
                errors["D4"] = check_trace(r, ref["result"])
    return methods, errors, hashes, origin, ref["result"]


def job(task, seed, arm, folder, **details):
    pub = fg.public_inputs(task, seed)
    assert len(pub["initial"]) == 20 and pub["budget"] == (200 if task["library"] == "A" and
                                                            task["cohort"] != "gmm" else 180)
    joint = arm if arm in JOINT else None
    pub.update(level="G3" if joint else arm, coupling=joint)
    spec = dict(mc.identity(task, seed), cohort=task["cohort"], arm=arm, initial=pub["initial"],
                budget=pub["budget"], pool=task["pool"], rss=False, **details)
    return folder/(arm+".json.gz"), (select, pub, False), spec


def cell(task, seed, group="main"):
    return ROOT/group/task["cohort"]/task["scene"]/task["ads"]/str(seed)


def main_batch(task, seeds):
    cohort = task["cohort"]
    low = cohort == "full" and (task["scene"], task["ads"]) in mc.references("low")
    reused = low or cohort != "full"
    arms = ("G1", *JOINT) if reused else ("G0", "G1", "G2")
    jobs, rows = [], {}
    for seed in seeds:
        folder = cell(task, seed)
        jobs.extend(job(task, seed, a, folder) for a in arms)
    current = None
    for entry, pub, account, sha in replay(task, jobs):
        spec = entry["specification"]
        seed, arm = spec["seed"], spec["arm"]
        if current != seed:
            methods, errors, hashes, origin, ref = borrowed(task, seed, reused)
            rows[seed] = dict(mc.identity(task, seed), cohort=cohort, library=task["library"], low=low,
                              sources=len(task["sources"]["weights"]), origin=origin,
                              methods=methods, errors=errors, hashes=hashes, diagnostics={}, files={})
            current = seed
        row = rows[seed]
        r = entry["result"]
        errors[arm] = max(audit(r, pub).values())
        methods[arm] = p1.measurements(task, seed, r)
        hashes[arm] = entry["paid_feedback_hash"]
        row["files"][arm] = sha
        if arm in JOINT:
            row["diagnostics"][arm] = diagnostic(r["trace"])
        if arm == "J0":
            errors["J0_identity"] = max(check_trace(r, ref), p1.compare_values(methods[arm], methods["G3"]))
        if arm == arms[-1]:
            assert max(errors.values()) < TOL
            write_json(cell(task, seed)/"row.json", row)
    return len(jobs)


def dispatch(jobs):
    start = perf_counter()
    count = 0
    pending = set()
    with ThreadPoolExecutor(WORKERS) as pool:
        for func, args in jobs:
            pending.add(pool.submit(func, *args))
            if len(pending) >= WORKERS*2:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in done:
                    count += f.result()
                print("verified", count, round(perf_counter()-start, 2), flush=True)
        for f in as_completed(pending):
            count += f.result()
            print("verified", count, round(perf_counter()-start, 2), flush=True)
    return count


def main_jobs(stage):
    for cohort in ("full", "mismatch", "gmm"):
        for task in p1.tasks_for(cohort):
            if stage == "smoke":
                if cohort == "full" and (task["scene"], task["ads"]) not in mc.references("low"):
                    yield main_batch, (task, [11])
                    task = p1.prepare_task(next(mc.cohort_tasks("low")), "full")
                yield main_batch, (task, [11])
                break
            yield main_batch, (task, SEEDS)


def run_stage(stage):
    assert mc.ng.check_lock() == CONFIG
    if stage in ("main", "smoke"):
        n = dispatch(main_jobs(stage))
        if stage == "main":
            assert n == 3765
    else:
        extra_stage(stage)
    assert mc.ng.check_lock() == CONFIG



def patterns(m):
    return {1: ((2,), (4,)), 2: ((1, 2), (1, 4), (2, 4)),
            3: ((1, 2, 4), (4, 1, 1)), m: ((2,)*m, (4,)*m, (4,)+(1,)*(m-1))}


def duplicate(sources, counts, policy):
    ids = np.repeat(np.arange(len(counts)), counts)
    if policy == "class":
        weights = 1/(len(counts)*np.asarray(counts)[ids])
    else:
        weights = np.full(len(ids), 1/len(ids))
    return dict(names=[sources["names"][i] for i in ids], weights=weights,
                **{k: sources[k][ids] for k in ("means", "blocks")})


def dup_delta(a, b, counts):
    """Absolute drift along active paths and separately on the paid common prefix."""
    def trace(r, k):
        return np.asarray([q[k] for q in r["queries"]])
    def steps(r, k):
        return np.asarray([np.ravel(s[k]) for s in r["trace"]], dtype=object)
    def gap(k, until):
        return float(max(np.abs(np.asarray(x, float)-np.asarray(y, float)).max()
                         for x, y in zip(steps(a, k)[:until], steps(b, k)[:until], strict=True)))

    assert [(q["group"], q["paid"]) for q in a["trace"]] == [(q["group"], q["paid"]) for q in b["trace"]]
    match = np.equal(a["selected_indices"], b["selected_indices"])
    common = len(match) if match.all() else int(np.argmin(match))
    assert common >= 20
    w = trace(a, "weights")
    v = np.add.reduceat(trace(b, "weights"), np.cumsum([0, *counts, 1]), axis=1)
    diff = np.abs(trace(a, "probability")-trace(b, "probability"))
    out = dict(agreement=float(match.mean()), active_agreement=float(match[20:].mean()),
               prefix=common, weight=float(np.max(np.abs(w-v))), probability=float(diff.max()),
               fixed_probability=float(diff[:20].max()), fixed_weight=float(np.max(np.abs(w[:20]-v[:20]))),
               snapshot=float(np.max(np.abs(np.subtract(a["snapshot"]["probabilities"],
                                                         b["snapshot"]["probabilities"])))))
    fixed = sum(s["paid"] <= 20 for s in a["trace"])
    for k in ("grad", "clipped", "step", "delta", "params"):
        out[k] = gap(k, None)
        out["fixed_"+k] = gap(k, fixed)
    for k in ("pre", "post"):
        x, y = (sum(s[k] for s in r["trace"]) for r in (a, b))
        out[k+"_ratio"] = y/x
    for state in ("exp_avg", "exp_avg_sq"):
        out[state] = float(max(np.abs(np.subtract(i[state], j[state])).max()
                               for s,t in zip(a["trace"], b["trace"], strict=True)
                               for i,j in zip(s["adam"], t["adam"], strict=True)))
    return out


def duplicate_batch(task, history, k, arm):
    from .report import ADS_NAMES
    seed = 11
    folder = cell(task, seed, "copies")/str(k)
    patterns_k = patterns(len(history))[k]
    jobs, meta = [], []
    for counts in ((1,)*k, *patterns_k):
        for policy in (("leaf", "class") if arm != "J0" and len(set(counts)) > 1 else ("leaf",)):
            src = duplicate(task["sources"], counts, policy)
            t = dict(task, sources=src)
            scale = MarginScale.historical([history[i] for i in np.repeat(np.arange(k), counts)])
            path = folder/("_".join(map(str, counts))+"_"+policy)
            jobs.append(job(t, seed, arm, path, counts=list(counts), policy=policy, weights=src["weights"].tolist()))
            meta.append((counts, policy, scale))
    rows = []
    for (entry, pub, _, sha), (counts, policy, scale) in zip(replay(task, jobs), meta, strict=True):
        r = entry["result"]
        errors = audit(r, pub)
        values = p1.measurements(task, seed, r)
        if counts == (1,)*k:
            base, initial, initial_scale = r, values, scale
        labels = [("Route-MPC (Hist)" if a.source_id == "target_linear_mpc" else ADS_NAMES[a.source_id])
                  for a in history[:k]]
        row = dict(mc.identity(task, seed), library=task["library"], counts=list(counts), arm=arm,
                   M_nom=sum(counts), M_actual=sum(counts), K_unique=k, sources=labels,
                   policy=policy, metrics=values, scale=asdict(scale), sha256=sha,
                   hash=entry["paid_feedback_hash"], diagnostics=diagnostic(r["trace"]), errors=errors,
                   mean=scale.mean-initial_scale.mean, std=scale.std-initial_scale.std)
        if counts != (1,)*k:
            row.update(dup_delta(base, r, counts), aurc=values["aurc"]-initial["aurc"])
            row["invariant"] = row["agreement"] == 1 and max(row[key] for key in (
                "weight", "probability", "step", "params", "snapshot", "grad", "clipped")) < TOL
        rows.append(row)
    write_json(folder/(arm+"_rows.json"), rows)
    return len(rows)


def copies():
    # Prefer the registered low cohort. Fall back to the remaining tasks for any absent scene.
    from itertools import chain
    seen = set()
    for t in chain((p1.prepare_task(t, "full") for t in mc.cohort_tasks("low")), p1.missing_tasks()):
        scene = t["scene"]
        if scene in seen:
            continue
        seen.add(scene)
        history = histories(scene)[0]
        assert [a.source_id for a in history] == t["sources"]["names"]
        if t["library"] == "B":
            i = t["sources"]["names"].index("target_linear_mpc")
            ids = [i]+[j for j in range(len(history)) if j != i]
            history = [history[j] for j in ids]
            src = dict(names=[a.source_id for a in history],
                       **{k: t["sources"][k][ids] for k in ("means", "blocks", "weights")})
            t = dict(t, sources=src)
        for k in (len(history), 3, 2, 1):
            if k > 1 or t["library"] == "B":
                for arm in JOINT:
                    yield duplicate_batch, (t, history, k, arm)
    assert seen == set(ds.SCENES)


def short_retrain(counts):
    scene = SCENES[0]
    history = histories(scene)[0][:2]
    train = [replace(history[i], source_id=f"copy{i}_{j}") for i, count in enumerate(counts) for j in range(count)]
    assert unique(train) == 2
    path = MODELS/"copies"/("x".join(map(str, counts))+".pt")
    with PeakMemory() as memory:
        model, scale = ds.joint_learning.train_target(train, path, lambda_r=.1, config=subsets.config(scene))
    return dict(counts=counts, hash=sha256_file(path), scale=asdict(scale), cost=memory.result,
                parameters={k: v.detach().flatten().tolist() for k, v in model.named_parameters()})


def retrain():
    with ProcessPoolExecutor(WORKERS, initializer=isolate_history) as pool:
        a, b = pool.map(short_retrain, ((1, 1), (1, 4)))
    drift = {k: float(np.linalg.norm(np.subtract(x, b["parameters"][k])))
             for k, x in a["parameters"].items()}
    encoder = [v for k,v in drift.items() if k.startswith("embedding.")]
    kernel = [v for k,v in drift.items() if not k.startswith("embedding.")]
    assert encoder and kernel
    write_json(ROOT/"retrain.json", dict(scene=SCENES[0], original=a, duplicate=b, drift=drift,
                                        encoder_l2=float(np.linalg.norm(encoder)), kernel_l2=float(np.linalg.norm(kernel))))



def external_error(arm, r, pub):
    """Recondition on each paid prefix. Rebuild the selected acquisition in NumPy."""
    from scipy.linalg import solve_triangular
    idx, qs = r["selected_indices"], r["queries"]
    x = torch.as_tensor(pub["x"], dtype=torch.double)
    gp = ds.recent.frozen_gp(arm, x, pub["prior"])
    mean, k, noise = gp
    mean, k = mean.numpy(), k.numpy()
    labels = [q["feedback"]["collision"] for q in qs]
    margins = [] if noise is None else [q["feedback"]["safety"]["rss_margin"] for q in qs]
    errors = []
    for t in range(20, len(idx)):
        paid, i = idx[:t], idx[t]
        alpha, factor, root = ds.recent.condition(gp, paid, labels[:t], margins[:t])
        cross = k[paid, i]
        mu = mean[i] + cross @ alpha.numpy()
        rhs = cross if root is None else root.numpy()*cross
        z = solve_triangular(factor.numpy(), rhs, lower=True)
        var = max(1e-15, k[i, i]-z@z)
        if noise is None:
            samples = expit(mu + np.sqrt(2*max(1e-12, var))*NODES)
            p = samples@WEIGHTS
            score = p + np.sqrt(max(0, p-(samples*(1-samples))@WEIGHTS-p*p))
        else:
            score = mu + np.sqrt(var)
        errors.append(abs(score-qs[t]["score"]))
    assert np.isfinite(errors).all() and max(errors) < TOL, max(errors)
    return float(max(errors))


def rgpe_error(r, task):
    """Check the acquisition against the saved rank weights and refit schedule."""
    rgpe = ds.rgpe
    fit = task["fitted_history"]
    idx = r["selected_indices"]
    x = task["x"][idx]
    means = np.stack([rgpe.GaussianProcess(**v).predictions(x)[0] for v in fit["models"]])
    y = np.array([float(q["feedback"]["collision"]) + .25*expit(
        -(q["feedback"]["safety"]["rss_margin"]-fit["center"])/fit["scale"]) for q in r["queries"]])
    params = rgpe.INITIAL
    errors = []
    for t in range(20, len(idx)):
        q = r["queries"][t]
        model = rgpe.GaussianProcess(x[:t], y[:t], parameters=None if t%10 == 0 else params, initial=params)
        params = model.parameters
        target = model.predictions(x[t:t+1])[0][0]
        weights = np.asarray(q["rank_weights"])
        errors.extend([abs(weights.sum()-1), abs(weights@np.r_[means[:, t], target]-q["acquisition"])])
    assert np.isfinite(errors).all() and max(errors) < TOL, max(errors)
    return float(max(errors))


def noise_batch(task, seeds, arms):
    from .study_audit import calculate
    jobs = []
    meta = task["contamination"]
    for seed in seeds:
        prefix, _ = mc.orders(task, seed)
        folder = cell(task, seed, "noise")/task["removed"]/str(meta["size"])
        for a in arms:
            call = study_replay.inputs(task, a, prefix, 200, seed)
            if a == "rgpe_mean":
                call = ds.rank_selector, call[1], True
            assert call[2] == (a in ("hyperbo", "rgpe_mean"))
            spec = dict(mc.identity(task, seed), initial=prefix, arm=a, rss=call[2], noise_seed=202,
                        hashes=meta["hashes"], removed=meta["removed"], size=meta["size"], budget=200)
            jobs.append((folder/(a+".json.gz"), call, spec))
    for (path, _, spec), (entry, pub, ledger, sha) in zip(jobs, replay(task, jobs), strict=True):
        r = entry["result"]
        arm = spec["arm"]
        if arm in ds.POLICIES:
            err = mc.ledger.audit(r, entry["query_ledger"], task["cases"], ledger.execute, pub)
        elif arm == "rgpe_mean":
            err = rgpe_error(r, task)
        else:
            err = external_error(arm, r, pub)
        values, delta = calculate(task, r, *mc.orders(task, spec["seed"]))
        assert max(err, delta) < TOL
        row = dict(mc.identity(task, spec["seed"]), layer="end_to_end", library="A", arm=arm,
                   metrics=values, error=max(err, delta), rss=spec["rss"], sha256=sha,
                   paid_feedback_hash=entry["paid_feedback_hash"], removed=meta["removed"],
                   M_nom=meta["size"], M_actual=meta["actual"], K_unique=meta["unique"])
        write_json(path.with_name(arm+"_row.json"), row)
    return len(jobs)


def noise_jobs(stage, arms):
    selected = {k for k, refs in mc.references("low").items() if refs[11]["library"] == "A"}
    assert len(selected) == 17
    tasks = list(mc.study_inputs.tasks("ablations", only=selected))
    assert len(tasks) == 17
    for n in SIZES:
        for removal in NOISE:
            part = "primary" if n == 32 and removal in NOISE[:2] else "rest32" if n == 32 else "all16"
            if stage != part and stage != "probe":
                continue
            models = {}
            for t in tasks:
                scene = t["scene"]
                if removal != "full" and subsets.group("A", t["ads"]) != removal:
                    continue
                if scene not in models:
                    train = ds.contaminated(scene, histories(scene)[0], removal, n)
                    folder = MODELS/scene/removal/str(n)
                    meta = read_json(folder/"receipt.json")
                    assert meta["actual"] == len(train) and meta["unique"] == unique(train)
                    models[scene] = dict(ds.offline_inputs(folder, train, t["cases"]), contamination=meta)
                task = dict(t, **models[scene], cohort="A", removed=removal)
                if stage == "probe":
                    yield noise_batch, (task, [11], arms)
                    return
                for seed in SEEDS:
                    yield noise_batch, (task, [seed], arms)


def extra_stage(stage):
    if stage == "copies":
        dispatch(copies())
    elif stage in ("primary", "rest32", "all16", "probe"):
        dispatch(noise_jobs(stage, (*ds.POLICIES, "atslg")))
    elif stage == "summary":
        summarize()
    elif stage == "timed":
        timed_noise((*ds.POLICIES, "atslg"))
    else:
        raise ValueError(stage)



GATES = [("G1", "G0"), ("G2", "G1"), ("G3", "G2"), ("G3", "G0")]
COUPLING = [("J1", "J0"), ("J2", "J1"), ("J2", "J0")]
LAYERS = ("full", "A", "B", "low", "mismatch", "multi", "single", "gmm", "positive", "sparse")
J_LAYERS = LAYERS[3:]
KEYS = p1.KEYS
METRIC = dict(p1.LABEL, wall_s="墙钟秒")
NAMES = dict(manifold="本文方法", flat_uniform="初始与分享均匀", atslg="ATSLG",
             hyperbo="HyperBO", rgpe_mean="RGPE-Mean")
REMOVED = dict(full="全覆盖", learning="移除学习类", rule="移除规则类",
               optimization="移除优化类", search="移除搜索类", planning="移除规划类", reduced="错配")


def contrasts(rows, pairs, keys):
    from experiments.low_rate.paired import holm
    data = {a+"−"+b: {} for a,b in pairs}
    for key in keys:
        raw = {}
        for a,b in pairs:
            pair = a+"−"+b
            stat = p1.comparison(rows, a, b, key)
            if stat is not None:
                data[pair][key] = stat
                raw[pair] = stat["p"]
        if raw:
            for pair, adj in holm(raw).items():
                data[pair][key]["holm"] = adj
    return data


def summarize_diagnostics(rows):
    stats = {}
    for a, group in (("J0", "global"), ("J1", "global"), ("J2", "H"), ("J2", "T")):
        x = [r["diagnostics"][a][group] for r in rows]
        n = sum(v["n"] for v in x)
        pre, post = [sum(v[k]*v["n"] for v in x)/n for k in ("pre", "post")]
        step = np.average([v["step"] for v in x], weights=[v["n"] for v in x], axis=0)
        wall = np.mean([r["methods"][a]["wall_s"] for r in rows])
        stats[a+"/"+group] = dict(trajectories=len(rows), steps=n, pre=pre, post=post,
                                   ratio=post/pre, rate=sum(v["clipped"] for v in x)/n,
                                   step=step.tolist(), wall_s=float(wall))
    return stats


def main_tables(rows):
    data = [dict(r, methods=dict(r["methods"], Ours=r["methods"]["G3"])) for r in rows]
    groups = p1.group_rows(data)
    assert sum("D4" in r["errors"] for r in rows) == 90
    assert sum("J0_identity" in r["errors"] for r in rows) == 825
    assert sum(r["origin"] == "P0-1" for r in rows) == 339
    assert len({(r["cohort"], r["scene"], r["ads"], r["seed"]) for r in rows}) == 980
    tables = {}
    for title, layers, pairs, keys in (("gates", LAYERS, GATES, KEYS),
                                       ("coupling", J_LAYERS, COUPLING, (*KEYS, "wall_s"))):
        tables[title] = {}
        for layer in layers:
            g = groups[layer]
            tables[title][layer] = dict(contrasts=contrasts(g, pairs, keys), tasks=len(g)//5,
                                        blocks=len({r["ads"] for r in g}))
    tables["diagnostics"] = {k: summarize_diagnostics(groups[k]) for k in J_LAYERS}
    tables["diagnostics"]["all"] = summarize_diagnostics([r for r in rows if r["diagnostics"]])
    return tables


def duplicate_tables(rows):
    by = defaultdict(list)
    for r in rows:
        if "agreement" not in r:
            continue
        policies = [r["policy"]]
        if len(set(r["counts"])) == 1 and r["arm"] != "J0":
            policies.append("class")
        for policy in policies:
            by[r["library"], tuple(r["counts"]), r["arm"], policy].append(r)
    data = []
    for (lib, counts, arm, policy), group in sorted(by.items()):
        keys = ("pre_ratio", "post_ratio", "aurc", "agreement", "active_agreement")
        worst = ("mean", "std", "grad", "clipped", "step", "params", "exp_avg", "exp_avg_sq",
                 "weight", "probability", "fixed_grad", "fixed_step", "fixed_weight", "snapshot")
        values = {k: float(np.mean([r[k] for r in group])) for k in keys}
        values.update({k: max(abs(r[k]) for r in group) for k in worst})
        values.update(invariant=sum(r["invariant"] for r in group), tasks=len(group))
        data.append(dict(library=lib, counts=list(counts), arm=arm, policy=policy, **values))
    return data


def old_noise():
    archive = mc.sealed("dilution_stress")
    assert archive["max_error"] < TOL
    source = {}
    output = []
    for r in archive["rows"]:
        lib, layer, size, removed = (r[k] for k in ("library", "layer", "size", "removed"))
        if size not in SIZES or (lib == "B" and layer != "end_to_end"):
            continue
        assert r["new_physical_calls"] == 0 and r["error"] < TOL
        key = r["scene"], removed, size
        if key not in source:
            scene = r["scene"]
            train = ds.contaminated(scene, histories(scene)[0], removed, size)
            source[key] = len(train), unique(train)
        actual, distinct = source[key]
        assert actual == r["actual"]
        for arm, metrics in r["methods"].items():
            if arm in NAMES:
                output.append(dict(library=lib, layer=layer, M_nom=size, M_actual=actual, K_unique=distinct,
                                   scene=r["scene"], ads=mc.report.ADS[r["ads"]], seed=r["seed"], removed=removed,
                                   arm=arm, metrics=metrics, error=r["error"], rss=arm in ("hyperbo","rgpe_mean"),
                                   paid_feedback_hash=r["paid_feedback_hash"].get(arm)))
    assert len(output) == 340*2 + 520*5
    return output


def noise_tables(rows):
    grouped = defaultdict(list)
    for row in rows:
        keys = [row["removed"]]
        if row["removed"] != "full":
            keys.append("reduced")
        for removed in keys:
            grouped[row["library"], row["layer"], row["M_nom"], removed, row["arm"]].append(row)
    data = []
    for (lib, layer, size, removed, arm), g in sorted(grouped.items()):
        tasks = defaultdict(dict)
        for r in g:
            cell = tasks[r["ads"],r["scene"]]
            assert r["seed"] not in cell
            cell[r["seed"]] = r["metrics"]
        complete = {k:v for k,v in tasks.items() if sorted(v) == SEEDS}
        if not complete:
            continue
        metrics = {}
        for key in ("aurc","r100","uu100","cluster100","nll","brier"):
            blocks = defaultdict(list)
            for (ads,_), seeds in complete.items():
                v = [x[key] for x in seeds.values()]
                if None not in v:
                    blocks[ads].append(np.mean(v))
            metrics[key] = float(np.mean([np.mean(v) for v in blocks.values()])) if blocks else None
            metrics[key+"_n"] = sum(map(len, blocks.values()))
        sizes = sorted({(r["M_actual"],r["K_unique"]) for r in g if (r["ads"],r["scene"]) in complete})
        data.append(dict(library=lib, layer=layer, M_nom=size, actual_unique=sizes,
                         removed=removed, arm=arm, tasks=len(complete), blocks=len({a for a,s in complete}),
                         trajectories=len(g), rss=g[0]["rss"], **metrics))
    return data


def noise_pairs(rows):
    # Compare on the identical intersection, including when a stage stops after priority subsets.
    wide = defaultdict(dict)
    for r in rows:
        if r["library"] != "A" or r["arm"] not in ds.POLICIES:
            continue
        k = r["M_nom"], r["removed"], r["ads"], r["scene"], r["seed"]
        wide[k][r["layer"]+"/"+r["arm"]] = dict(r["metrics"], nll20=r["metrics"]["nll"],
                                                brier20=r["metrics"]["brier"])
    result = {}
    pairs = [("end_to_end/"+a, "online/"+a) for a in ds.POLICIES]
    pairs += [("end_to_end/manifold", "end_to_end/flat_uniform")]
    for size in SIZES:
        for hist in ("full", "reduced"):
            sample = [dict(ads=ads, scene=scene, seed=seed, methods=values)
                      for (n,rm,ads,scene,seed), values in wide.items()
                      if len(values)==4 and n==size and (rm=="full") == (hist=="full")
                      and all(len(wide.get((n,rm,ads,scene,s), {}))==4 for s in SEEDS)]
            if sample:
                result[f"{size}/{hist}"] = dict(tasks=len(sample)//5, blocks=len({r["ads"] for r in sample}),
                                                 contrasts=contrasts(sample, pairs, KEYS))
    return result



def fmt(v):
    return "—" if v is None else f"{v:.7g}"


def contrast_text(out, tables):
    for layer, group in tables.items():
        title = p1.GROUPS.get(layer, layer.replace("full", "全覆盖").replace("reduced", "错配"))
        out.extend(["", f"### {title} · {group['tasks']} 项任务 / {group['blocks']} 套 ADS", "",
                    "|对比|指标|有效任务/ADS|左臂|右臂|差值|95% CI|双侧 p|Holm p|胜/平/负|最差任务与差值|",
                    "|---|---|---:|---:|---:|---:|---|---:|---:|---|---|"])
        for pair, metrics in group["contrasts"].items():
            pair = pair.replace("end_to_end/", "重训 ").replace("online/", "追加 ")
            for arm, name in NAMES.items():
                pair = pair.replace(arm, name)
            for k,s in metrics.items():
                ci = ("["+", ".join(map(fmt, s["interval"]))+"]") if s["interval"] else "—"
                wtl = "/".join(map(str, s["wtl"]))
                out.append(f"|{pair}|{METRIC[k]}|{s['tasks']}/{s['n_ads']}|{fmt(s['left'])}|{fmt(s['right'])}|"
                           f"{s['estimate']:+.7g}|{ci}|{fmt(s['p'])}|{fmt(s['holm'])}|{wtl}|"
                           f"{s['worst']} {s['worst_delta']:+.6g}|")


def overview(d):
    if "gates" not in d:
        return []
    out = ["## 主要结果", "",
           "下表为按 ADS 等权的 AURC 差值。括号内为 Holm 校正后的双侧 p。"
           "自然 GMM 的召回率只对 42 项含碰撞任务有定义，预测误差可在全部 48 项上评估。", "",
           "|队列|G1−G0|G2−G1|G3−G2|G3−G0|J1−J0|J2−J1|J2−J0|",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for layer in LAYERS:
        values = []
        for title, pairs in (("gates", GATES), ("coupling", COUPLING)):
            group = d[title].get(layer)
            for a,b in pairs:
                if not group:
                    values.append("—")
                    continue
                s = group["contrasts"][a+"−"+b]["aurc"]
                values.append(f"{s['estimate']:+.6f} ({s['holm']:.4g})")
        out.append("|"+p1.GROUPS[layer]+"|"+"|".join(values)+"|")
    if d["copies"]:
        out.extend(["", "### 非均匀精确复制", "",
                    "每个场景与复制模式等权。顺序一致率包含共同前缀，主动一致率仅计算后续查询。"
                    "类权方案同时调整训练和门控，所有副本均保留。", "",
                    "|臂|权重|组数|裁剪前比|裁剪后比|最大梯度差|最大步长差|顺序一致率|主动一致率|ΔAURC|",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for arm in JOINT:
            for policy in ("leaf","class"):
                rows = [r for r in d["copies"] if r["arm"]==arm and r["policy"]==policy
                        and len(set(r["counts"]))>1]
                if not rows:
                    continue
                stats = [fmt((max if k in ("grad","step") else np.mean)([r[k] for r in rows]))
                         for k in ("pre_ratio","post_ratio","grad","step","agreement","active_agreement","aurc")]
                name = "类权" if policy=="class" else "等权"
                out.append(f"|{arm}|{name}|{len(rows)}|"+"|".join(stats)+"|")
        out.append("")
    return out+[""]


def markdown(d):
    counts = d["counts"]
    out = ["# M1.2 四级门控、在线训练耦合与来源压力测试", "",
           "阶段 R 使用已封存的压力测试库。碰撞计数仅代表登记分布下的测试用例。"
           "平台 A 预算 200，平台 B 与自然 GMM 预算 180，均包含共同初始化 20 次。"
           "五个种子为 11、23、37、53、71。选择器只接收公开输入和已付费反馈，禁止注册新用例。", "",
           f"主矩阵已核验 {counts['main']}/980 个任务种子组合。本阶段账本共 {counts['new_main']}/3765 条，"
           f"其中 G1 为 {counts['G1']}，G0 和 G2 各 {counts['G0']}，J0、J1、J2 各 {counts['J0']}。"
           f"冻结 G3 中有 {counts['fallback']} 条错配轨迹引用 P0-1 的复跑回执。"
           f"单来源 G2 与 G3 核验 {counts['D4']} 条，最大轨迹差 {fmt(d['D4'])}。"
           f"J0 与 G3 最大轨迹或指标差 {fmt(d['J0_identity'])}。", "",
           f"最大 NumPy 复算误差 {fmt(d['max_error'])}，nonfinite = 0，new_physical_calls = 0。"
           f"本阶段累计付费查询 {d['paid']} 次，包含重启前断点、精确复制和平台 A 重训。"
           "主矩阵、复制与本文方法的污染评估均只使用二值反馈。", "",
           *overview(d), "## 计算与断点", "",
           "CPU 双精度，12 个工作进程上限，每进程单线程。选择器墙钟包含揭示等待。"
           "单轨迹计时来自各进程独立计量，阶段耗时来自外层时钟。"
           "每条轨迹保存查询账本、反馈摘要、时序预测与成本，训练臂另存逐步梯度、Adam 状态及参数。", "",
           "|阶段|实测墙钟秒|", "|---|---:|"]
    out.extend(f"|{v['stage']}|{v['wall_s']:.2f}|" for v in d["timings"])
    if d["recovery"]:
        prev = d["recovery"]["paid"]
        out.extend(["", f"其中重启前已保存 {prev} 次付费查询，续跑补齐 {d['paid']-prev} 次。"
                    "封存对照与逐笔复核均不重复计费。"])
    out.extend(["", *d["notes"], "", "## 统计口径", "",
                "先在每项任务内平均五个种子，再在 ADS 内平均有效场景，最后对各 ADS 等权。"
                "95% 区间使用 10,000 次 ADS 整块配对重抽，种子 202。"
                "在 ADS 差值可交换符号的零假设下穷举全部符号组合并计算双侧 p。"
                "Holm 在每个队列、每个指标内分别校正四个门控对比、三个耦合对比或三个污染对比。"
                "胜平负按任务统计，容差 1e-12，差值均为左减右。NLL、Brier 和耗时越低越好。"
                "配套 JSON 包含逐任务差值、受损列表、各 ADS 差值和零碰撞任务的绝对命中数。", "",
                "AURC 取第 21 次至预算末的累计召回均值。R_UU 限于历史支撑外碰撞。"
                "簇覆盖按冻结划分计算。NLL 与 Brier 使用共同前缀后的固定留出集。"
                "召回分母为零时记为未定义，统计限于共同有效样本。", "",
                "## 四级嵌套门控", "",
                "G1−G0 测量历史族与目标族之间的切换，G2−G1 测量两个目标分支之间的切换，"
                "G3−G2 测量历史族内的分源加权。G3−G0 为总差。"])
    contrast_text(out, d.get("gates", {}))
    out.extend(["", "## 训练耦合", "",
                "J0 对分支求和后全局裁剪。J1 对历史族、嵌入目标分支、原始目标分支分别赋权 0.5、0.5、1。"
                "J2 将历史族与两条目标分支的 Newton 判定、参数、Adam 和梯度裁剪分开，目标两分支联合裁剪。"
                "三臂使用 G3 与相同的可约方差采集。", "",
                "### 梯度与耗时", "",
                "梯度范数按适应步平均，比例为裁剪后与裁剪前范数之和的比值。步长为各参数向量的实际更新二范数均值。"
                "J2 两行共享同一条轨迹的墙钟。", "",
                "|队列|臂/裁剪组|轨迹|步数|触发率|裁剪前|裁剪后|后/前|Adam 步长|秒/轨迹|",
                "|---|---|---:|---:|---:|---:|---:|---:|---|---:|"])
    for layer, stats in d.get("diagnostics", {}).items():
        for key,v in stats.items():
            out.append(f"|{p1.GROUPS.get(layer,'三队列合计')}|{key}|{v['trajectories']}|{v['steps']}|"
                       f"{v['rate']:.3%}|{fmt(v['pre'])}|{fmt(v['post'])}|{fmt(v['ratio'])}|"
                       f"{'/'.join(map(fmt,v['step']))}|{v['wall_s']:.3f}|")
    contrast_text(out, d.get("coupling", {}))
    out.extend(["", "## 精确复制", "",
                "每个平台每个功能场景选一项登记任务，种子 11。所有叶均保留。等权方案为每叶 1/M，"
                "类权方案将每类 1/K 的权重按副本数平分，同时用于训练和初始及分享权重。J0 训练保持直接求和。"
                "均匀复制时两种分配完全相同，复用同一回执。主矩阵冻结编码器和核。"
                "RSS 列为重算标准化参数相对未复制基底的最大绝对偏移，未写回模型。", "",
                "前后比列分别对裁剪前和裁剪后的梯度范数求和并除以基底，再跨场景平均。"
                "步长、权重与概率为最大绝对偏移，副本的分支权重先按类相加。"
                "前缀列限于共同 20 次反馈，快照列涵盖第 21 次查询前所有未付费候选。"
                "顺序为逐位置一致率均值。完整轨迹偏移包含选例分叉后的反馈差异。", ""])
    if d.get("retrain"):
        r = d["retrain"]
        a, b = (r[k]["scale"] for k in ("original", "duplicate"))
        out.append(f"离线短检在 {r['scene']} 将 (1,1) 改为 (1,4)，各自重训 1,500 步。"
                   f"RSS 均值从 {fmt(a['mean'])} 变为 {fmt(b['mean'])}，标准差从 {fmt(a['std'])} 变为 {fmt(b['std'])}。"
                   f"核参数差的二范数为 {fmt(r['kernel_l2'])}，编码器为 {fmt(r['encoder_l2'])}。")
    out.extend(["", "|平台|复制向量|臂|权重|Δ均值|Δ标准差|裁剪前比|裁剪后比|前缀梯度|前缀步长|步长|权重|快照|概率|ΔAURC|顺序|主动顺序|",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in d["copy_table"]:
        values = "|".join(fmt(r[k]) for k in ("mean","std","pre_ratio","post_ratio","fixed_grad","fixed_step",
                                                "step","weight","snapshot","probability","aurc","agreement","active_agreement"))
        policy = "等权" if r["policy"] == "leaf" else "类权"
        out.append(f"|{r['library']}|{tuple(r['counts'])}|{r['arm']}|{policy}|{values}|")
    out.extend(["", "### 精确复制的参数与 Adam 状态", "",
                "每格显示相对基底的最大绝对差。参数和一阶、二阶矩均按标量比较。", "",
                "|平台|复制向量|臂|权重|梯度|裁剪后梯度|参数|Adam 一阶矩|Adam 二阶矩|",
                "|---|---|---|---|---:|---:|---:|---:|---:|"])
    for r in d["copy_table"]:
        policy = "等权" if r["policy"] == "leaf" else "类权"
        values = "|".join(fmt(r[k]) for k in ("grad","clipped","params","exp_avg","exp_avg_sq"))
        out.append(f"|{r['library']}|{tuple(r['counts'])}|{r['arm']}|{policy}|{values}|")
    out.extend(["", "## 噪声污染", "",
                "平台 A 以 8 个真实历史源为基底，按种子 202 嵌套追加 8 或 24 个污染源。"
                "按次序循环成对置乱、反转标签并倒排裕度秩、独立白噪声。错配先移除同范式历史，再从保留历史抽取母源。"
                "K 按输入、二值标签和裕度数组完全一致归类。每个三元组依次为名义、实际、唯一源数。"
                "平台 A 在线追加与平台 B 端到端为历史封存汇总复算，原逐笔目录缺失。"
                "外部基线按原论文移植协议标出反馈通道。仅纳入五种子完整的任务。", "",
                "### 平台 A 离线重训", "",
                "每个子集核验联合核、HyperBO、ATSLG 和 RGPE-Mean 四份模型文件的哈希。"
                "离线覆盖四个场景，在线限于有未饱和任务的场景。", "",
                "|功能场景|历史|M_nom/M_actual/K_unique|联合核训练秒|", "|---|---|---|---:|"])
    for m in d["offline"]:
        out.append(f"|{m['scene']}|{REMOVED[m['removed']]}|{m['size']}/{m['actual']}/{m['unique']}|"
                   f"{m['resources']['target_kernel']['wall_s']:.2f}|")
    out.extend(["", "### 在线回放与封存对照", "",
                "|平台|训练|历史|方法|反馈|M_nom/M_actual/K_unique|任务/ADS|AURC|R(100)|R_UU(100)|Cluster@100|NLL@20|Brier@20|",
                "|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in d["noise_table"]:
        sizes = "、".join(f"{r['M_nom']}/{a}/{k}" for a,k in r["actual_unique"])
        values = "|".join(fmt(r[k]) for k in ("aurc","r100","uu100","cluster100","nll","brier"))
        layer = "追加" if r["layer"]=="online" else "重训"
        out.append(f"|{r['library']}|{layer}|{REMOVED[r['removed']]}|{NAMES[r['arm']]}|"
                   f"{'二值与 RSS' if r['rss'] else '二值'}|{sizes}|{r['tasks']}/{r['blocks']}|{values}|")
    out.extend(["", "## 平台 A 同任务配对差值", ""])
    contrast_text(out, d["noise_pairs"])
    return mc.report.safe("\n".join(out)+"\n")


def recovery_audit(notes):
    path = ROOT/"recovery.json"
    if not path.exists():
        return None
    record = read_json(path)
    hashes = record["ledger_sha256"]
    for rel, digest in hashes.items():
        assert sha256_file(ROOT/rel) == digest
    for rel in record["zeroed_rows"]:
        row = read_json(ROOT/rel)
        for arm, digest in row["files"].items():
            assert hashes[Path(rel).with_name(arm+".json.gz").as_posix()] == digest
    notes.extend([
        f"重启前有 {record['good_rows']} 份可读行汇总。另有 {len(record['zeroed_rows'])} 份全零行汇总，"
        f"均已从原始账本重建。断点 {len(hashes)} 份压缩账本经 SHA-256 比对全部未变。",
        f"中断前主矩阵最后一条进度记录为 725 条，已耗时至少 {record['verified_log_s']:.2f} 秒。"
        "缺少该轮结束时间，未计入续跑墙钟。"
    ])
    paid = sum(read_json(ROOT/rel)["specification"]["budget"] for rel in hashes)
    return dict(sha256=sha256_file(path), preserved=len(hashes), paid=paid,
                **{k:v for k,v in record.items() if k != "ledger_sha256"})


def summarize():
    main_rows = []
    for path in sorted((ROOT/"main").rglob("row.json")):
        r = read_json(path)
        for a, digest in r["files"].items():
            assert sha256_file(path.with_name(a+".json.gz")) == digest
        main_rows.append(r)
    copies_rows = []
    for path in sorted((ROOT/"copies").rglob("*_rows.json")):
        for row in read_json(path):
            sub = "_".join(map(str, row["counts"]))+"_"+row["policy"]
            assert sha256_file(path.parent/sub/(row["arm"]+".json.gz")) == row["sha256"]
            copies_rows.append(row)
    noise = []
    for path in sorted((ROOT/"noise").rglob("*_row.json")):
        row = read_json(path)
        assert sha256_file(path.with_name(row["arm"]+".json.gz")) == row["sha256"]
        noise.append(row)
    offline_rows = []
    for path in sorted(MODELS.rglob("receipt.json")):
        meta = read_json(path)
        scene, removed, size, _ = path.relative_to(MODELS).parts
        assert (meta["removed"], meta["size"], meta["new_physical_calls"]) == (removed, int(size), 0)
        assert set(meta["hashes"]) == {"target_kernel", *ds.TRANSFER}
        for arm, digest in meta["hashes"].items():
            assert sha256_file(path.with_name(arm+".pt")) == digest
        offline_rows.append(dict(scene=scene, **meta))
    old = old_noise()
    combined = old + noise
    counts = dict(main=len(main_rows), new_main=sum(len(r["files"]) for r in main_rows),
                  fallback=sum(r["origin"]=="P0-1" for r in main_rows),
                  copies=len(copies_rows), noise=len(noise), models=len(offline_rows))
    counts.update({k: sum(k in r["files"] for r in main_rows) for k in ("G0","G1","G2",*JOINT)})
    counts["D4"] = sum("D4" in r["errors"] for r in main_rows)
    paid = sum(r["methods"][a]["paid"] for r in main_rows for a in r["files"])
    paid += sum(r["metrics"]["paid"] for r in noise+copies_rows)
    peak = max([max(r["errors"].values()) for r in main_rows+copies_rows]+[r["error"] for r in combined])
    assert peak < TOL
    timings = [read_json(p) for p in (ROOT/"timings").glob("*.json") if not p.name.startswith("summary_")]
    timings.sort(key=lambda r: r["start"])
    bench = read_json(ROOT/"bench.json")[0]
    notes = [f"32 源全覆盖单子集实测 {bench['wall_s']:.2f} 秒，其中联合核 {bench['costs']['target_kernel']:.2f} 秒。"
             f"离线子集完成 {counts['models']}/40，精确复制回放 {len(copies_rows)} 条，"
             f"平台 A 污染重训在线回放 {len(noise)}/1700 条。"]
    if not any(r["rss"] for r in noise):
        notes.append("本次仅允许在线二值反馈。HyperBO 和 RGPE-Mean 原实现要求付费 RSS，仅保留离线重训及封存比较。")
    if (ROOT/"plan.json").exists():
        plan = read_json(ROOT/"plan.json")
        notes.extend(plan["notes"][:2])
        tail = sum(t["wall_s"] for t in timings if t["stage"]=="all16")
        notes.append(f"计时阶段含前期测速、训练与试跑共 {plan['seconds']:.2f} 秒。"
                     f"计时调度完成 {plan['completed']} 组，另有试跑 1 组。"
                     f"16 源断点收尾与复核用时 {tail:.2f} 秒，污染阶段合计 {(plan['seconds']+tail)/60:.2f} 分钟。")
    recovery = recovery_audit(notes)
    for size in SIZES:
        for removal in NOISE:
            expected = [r for r in old if r["library"]=="A" and r["arm"]=="manifold"
                        and r["M_nom"]==size and r["removed"]==removal]
            done = [r for r in noise if r["M_nom"]==size and r["removed"]==removal]
            counts[f"noise_{size}_{removal}"] = dict(expected_per_arm=len(expected),
                completed={a:sum(r["arm"]==a for r in done) for a in NAMES})
    notes.extend(["", "每格为已核验轨迹数，分母为本组每臂所需的任务种子数。下方均值表限于完整五种子任务。", "",
                  "|名义源数|历史|每臂应跑|"+"|".join(NAMES.values())+"|", "|---:|---|---:|---:|---:|---:|---:|---:|"])
    for size in SIZES:
        for removal in NOISE:
            c = counts[f"noise_{size}_{removal}"]
            done = "|".join(str(c["completed"][a]) for a in NAMES)
            notes.append(f"|{size}|{REMOVED[removal]}|{c['expected_per_arm']}|{done}|")
    data = dict(**mc.LOCK, counts=counts, main=main_rows, copies=copies_rows, noise=noise, paid=paid,
                recovery=recovery, offline=offline_rows,
                copy_table=duplicate_tables(copies_rows), noise_table=noise_tables(combined),
                noise_pairs=noise_pairs(combined), archive_sha256=sha256_file(OUT/"dilution_stress.json.gz"),
                max_error=peak, timings=timings, bench=bench, notes=notes, workers=WORKERS,
                code={p.name: sha256_file(p) for p in (Path(__file__), Path(coupled_posterior.__file__))})
    for key in ("D4","J0_identity"):
        data[key] = max((r["errors"].get(key, 0.) for r in main_rows), default=0.)
    if (ROOT/"retrain.json").exists():
        data["retrain"] = read_json(ROOT/"retrain.json")
    if len(main_rows) == 980:
        data.update(main_tables(main_rows))
    md = markdown(data)
    write_json(ROOT/"summary.json.gz", data)
    write_json_text(ROOT/"summary.md", md)
    assert markdown(read_json(ROOT/"summary.json.gz")) == md
    print(counts, "max error", peak, flush=True)



def timed_noise(arms):
    """Use the measured first wave to decide which further batches fit the noise budget."""
    started = time()
    completed, elapsed = 0, []
    previous = sum(read_json(p)["wall_s"] for p in (ROOT/"timings").glob("*.json")
                   if p.name.startswith(("bench_", "train_", "probe_", "timed_")))
    bench = read_json(ROOT/"bench.json")[0]["wall_s"]
    archive = mc.sealed("dilution_stress")
    estimate = sum(r["methods"][a]["wall_s"] for r in archive["rows"]
                   if r["library"] == "A" and r["size"] in SIZES for a in ds.POLICIES)/WORKERS
    notes = [f"按 32 源单子集折算 40 个离线子集约 {bench*40/WORKERS/60:.1f} 分钟。"
             f"以平台 A 封存计时估算，两规模的两条门控臂合计约 {estimate/60:.1f} 分钟，优先 32 源全覆盖与移除学习类。"]

    def save():
        wall = time()-started+previous
        plan = dict(arms=list(arms), seconds=wall, completed=completed, batch_s=elapsed,
                    notes=notes+[f"污染阶段累计实测 {wall/60:.1f} 分钟，本轮完成 {completed} 个任务种子组合。"])
        write_json(ROOT/"plan.json", plan)

    def do_one(args):
        t = time()
        n = noise_batch(*args)
        return n, time()-t

    for stage in ("primary","rest32","all16"):
        jobs = []
        for _, args in noise_jobs(stage, arms):
            task, seeds, _ = args
            root = cell(task, seeds[0], "noise")/task["removed"]/str(task["contamination"]["size"])
            if not all((root/(a+"_row.json")).exists() for a in arms):
                jobs.append(args)
        if not jobs:
            continue
        with ThreadPoolExecutor(WORKERS) as pool:
            active = {}
            while jobs or active:
                while jobs and len(active)<WORKERS:
                    remaining = 3600-previous-(time()-started)
                    estimate_s = float(np.percentile(elapsed, 85)) if elapsed else 0
                    if remaining <= 0 or (elapsed and remaining < estimate_s and stage != "primary"):
                        break
                    args = jobs.pop(0)
                    active[pool.submit(do_one, args)] = args[0]["removed"]
                if not active:
                    break
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for f in done:
                    removal = active.pop(f)
                    n, cost = f.result()
                    elapsed.append(cost)
                    completed += 1
                    if completed == WORKERS:
                        notes.append(f"首批 12 个任务种子平均 {np.mean(elapsed):.1f} 秒，"
                                     f"按同速运行两规模 340 组在线评估约 {np.mean(elapsed)*340/WORKERS/60:.1f} 分钟。")
                    print(stage, removal, completed, n, round(cost,2), round(time()-started+previous,2), flush=True)
                    save()
        if jobs:
            notes.append(f"时间窗口内未启动的本阶段组合还有 {len(jobs)} 个。后续规模保持断点。")
            break
    save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    args = parser.parse_args()
    assert sys.dont_write_bytecode and os.environ["PYTHONDONTWRITEBYTECODE"] == "1"
    assert sys.flags.utf8_mode and __debug__ and SEEDS == [11, 23, 37, 53, 71]
    initialize_worker()
    start = time()
    if args.stage == "retrain":
        retrain()
    elif OFFLINE:
        offline(args.stage)
    else:
        run_stage(args.stage)
    write_json(ROOT/"timings"/f"{args.stage}_{start:.3f}.json",
               dict(stage=args.stage, start=start, wall_s=time()-start, workers=WORKERS))


if __name__ == "__main__":
    main()

