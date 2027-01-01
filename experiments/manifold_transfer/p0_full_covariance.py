"""Read-only M1.4 bank replay. Run with -m experiments.manifold_transfer.p0_full_covariance."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter, time


def selector_io(event, args):
    if event in ("open", "os.listdir", "os.scandir") and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0])
        for candidate in (path, os.path.realpath(path)):
            if {"results", "natural_dataset"}.intersection(candidate.casefold().replace(chr(92), "/").split("/")):
                raise PermissionError("Private data unavailable to selector")


if __name__ == "__mp_main__":
    sys.addaudithook(selector_io)
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import psutil
import torch
from experiments.costs import PeakMemory
from experiments.parallel import initialize_worker
from experiments.query import QueryLedger, run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import read_json, write_json, write_json_text, sha256_file
from testing_methods.manifold_transfer import full_covariance as fc, selection
from . import study_replay
from .folds import OUT, SEEDS, histories, FORMAL_SCENARIOS
from .lock import CONFIG
from .receipts import replay_receipt

if __name__ != "__mp_main__":
    from . import mechanism_calibration as mc
    from .paired_reports import receipt

ROOT = OUT / "p0_upgrade/p0_4_full_covariance"
WORKERS = 8
ARMS = ("C1", "C2", "C3")
COHORTS = ("low", "mismatch", "gmm")
KEYS = ("aurc", "r100", "uu100", "cluster100", "nll20", "brier20")
COST = ("selection_s", "adaptation_s", "wall_s", "cpu_mb", "gpu_mb", "equivalent_s", "execution_s")
TOL = 1e-12


def binary(q):
    f = q["feedback"]
    assert type(f["collision"]) is bool and "rss_margin" not in f and "rss_margin" not in f["safety"]
    assert not f.get("trajectory") and not f.get("rss_contract")


def numpy_audit(result, public):
    """Replay every disclosed label, quadrature, share update and selected score."""
    budget, cfg, arm = public["budget"], public["cfg"], public["arm"]
    qs, idx = result["queries"], result["selected_indices"]
    t0 = len(public["initial"])
    assert len(qs) == len(set(idx)) == len(idx) == budget and idx[:t0] == public["initial"]
    for t, q in enumerate(qs):
        binary(q)
        assert (q["query"], q["index"]) == (t+1, idx[t])

    def col(name):
        return np.asarray([q[name] for q in qs])

    src = public["sources"]
    prior = np.asarray(src["weights"])
    y = np.array([q["feedback"]["collision"] for q in qs])
    assert np.array_equal(col("hits"), y.cumsum()-y)
    m, v = col("component_mean"), col("component_var")
    assert m.shape == v.shape == (budget, len(prior)+2) and (v >= 0).all()
    p = fc.probability(m, v).clip(1e-15, 1-1e-15)
    w = np.empty_like(p)
    w[0] = np.r_[cfg.w0[0]*prior/prior.sum(), cfg.w0[1:]]
    share = np.r_[cfg.share_target[0]*prior/prior.sum(), cfg.share_target[1:]]
    eta = cfg.k/min(200, budget)
    for t in range(1, budget):
        post = w[t-1]*(p[t-1] if y[t-1] else 1-p[t-1])
        w[t] = (1-eta)*post/post.sum()+eta*share
    center = (w*m).sum(1)
    dis = (w*(m-center[:, None])**2).sum(1)
    expected = dict(weights=w, component_p=p, probability=(w*p).sum(1),
                    center=center, within=(w*v).sum(1), dis=dis)
    residual = v.copy()
    if arm == "C0":
        residual[:, :-2] -= np.asarray(src["blocks"])[:, idx, 0, 0].T.clip(0)
    else:
        ug = v-col("uh")-2*col("cgh")
        expected["ug"] = ug
        assert col("ug").min() >= -1e-10 and result["d9"] < TOL
        if arm == "C1":
            residual = ug
        elif arm == "C3":
            residual[:, :-2] -= np.asarray(public["diagnostic"])[:, idx].T
        else:
            assert arm == "C2"
    end = min(budget, 500)
    z = cfg.kappa*np.sqrt(np.maximum(0, end-np.arange(1, budget+1))/max(1, end-t0))
    z[:t0] = 0
    expected["score"] = center + z*np.sqrt((w*residual.clip(0)).sum(1)+dis)
    errors = {k: float(np.abs(col(k)-a).max()) for k, a in expected.items()}
    assert all(e < TOL for e in errors.values()), errors
    return max(errors.values())


def isolated(oracle, calls):
    sys.addaudithook(selector_io)
    return study_replay.batch(oracle, calls)


def directory(task, seed):
    base = ROOT / ("smoke" if task.get("smoke") else "traces")
    return base / task["cohort"] / task["scene"] / mc.report.ADS[task["ads"]] / str(seed)


def public(task, seed):
    return dict(x=task["x"], base=task["base"], sources=task["sources"], cfg=CONFIG,
                initial=mc.orders(task, seed)[0], budget=task["budget"])


def account(task):
    return study_replay.Transport(task, task["budget"], [(None, None, False)]).ledgers[0]


def metrics(task, seed, result):
    values = mc.metrics(task, seed, result)
    values.update(mc.ledger.costs(result, task["durations"])[0])
    return values


def baseline(task, seed):
    cohort = task["cohort"]
    arm = "manifold_mismatch" if cohort == "mismatch" else "manifold"
    if cohort == "gmm":
        ref = mc.ref_for(task, seed)
        entry = next(e for a, e in mc.archived(task, seed, "search", "discovery") if a == arm)
        origin = "GMM"
    else:
        ref = task["reference"][seed]
        path = receipt(ref, arm)
        origin = "sealed"
        if not path.is_file():
            assert cohort == "mismatch"
            path = OUT/"p0_upgrade/p0_1_matched_controls/mismatch/Ours_recheck"/task["scene"]/task["ads"]/f"{seed}.json.gz"
            origin = "P0-1"
        entry = read_json(path)
        if origin == "P0-1":
            assert entry["specification"]["original_hash"] == ref["paid_feedback_hash"][arm]
    assert entry["new_physical_calls"] == 0
    assert paid_feedback_hash(entry["query_ledger"]) == entry["paid_feedback_hash"]
    if arm in ref.get("paid_feedback_hash", {}) and origin != "P0-1":
        if entry["paid_feedback_hash"] != ref["paid_feedback_hash"][arm]:
            # The retained example ledger includes its own wall clock. Verify it
            # against native disclosures and all recorded endpoints below.
            assert cohort == "mismatch" and mc.key(ref) == ("car_following_braking_onset", "continuous_sac", 11)
            origin = "retained_example"
    r = entry["result"]
    pub = public(task, seed)
    assert ref["initial"] == pub["initial"]
    err = mc.ledger.audit(r, entry["query_ledger"], task["cases"], account(task).execute, pub)
    err = max(err, numpy_audit(r, dict(pub, arm="C0")))
    values = metrics(task, seed, r)
    frozen = ref["methods"][arm]
    for key in (*KEYS, "hits", "total", "hits100"):
        if key not in frozen:
            continue
        a, b = values[key], frozen[key]
        if None in (a, b):
            assert a == b
        else:
            assert abs(a-b) < TOL, (key, a, b)
            err = max(err, abs(a-b))
    return r, values, err, entry["paid_feedback_hash"], origin


def job(task, seed, arm, cache):
    args = public(task, seed)
    spec = dict(mc.identity(task, seed), cohort=task["cohort"], arm=arm, initial=args["initial"],
                pool=cache["pool"], budget=task["budget"], rss=False, algorithm=sha256_file(Path(fc.__file__)),
                regularizer=fc.EPS, calibration=mc.ng.ANCHOR)
    args.update(covariance=cache["c"], diagnostic=cache["d"], arm=arm)
    return directory(task, seed)/(arm+".json.gz"), (fc.select, args, False), spec


def process(task, cache, seeds):
    now = perf_counter()
    work = [job(task, s, a, cache) for s in seeds for a in ARMS]
    todo = [j for j in work if not j[0].is_file()]
    if todo:
        calls = [j[1] for j in todo]
        transport = study_replay.Transport(task, task["budget"], calls)
        assert all(isinstance(a, QueryLedger) and not a.allow_registration for a in transport.ledgers)
        batch = run_isolated(isolated, dict(calls=[c[:2] for c in calls]), transport,
                             memory_limit_bytes=3_000_000_000)
        for (path, call, spec), r, ledger in zip(todo, batch["rows"], transport.ledgers, strict=True):
            saved = replay_receipt(spec, r, ledger)
            write_json_text(path, json.dumps(saved, allow_nan=False, separators=(",", ":")), compresslevel=2)
    for path, call, spec in work:
        seed, arm = spec["seed"], spec["arm"]
        if arm == "C1":
            ref, values, err, token, origin = baseline(task, seed)
            row = dict(mc.identity(task, seed), cohort=task["cohort"], library=task["library"],
                       sources=len(task["sources"]["weights"]), pool=cache["pool"], d8=cache["error"],
                       methods=dict(C0=values), errors=dict(C0=err), origin=origin, hashes=dict(C0=token),
                       files={}, negative={}, d9={}, prefix=spec["initial"])
        entry = read_json(path)
        result = study_replay.verify(entry, account(task), spec["initial"], spec)
        row["errors"][arm] = numpy_audit(result, call[1])
        row["methods"][arm] = metrics(task, seed, result)
        row["files"][arm] = sha256_file(path)
        row["hashes"][arm] = entry["paid_feedback_hash"]
        row["d9"][arm] = result["d9"]
        assert len(result["snapshot"]["indices"]) == len(task["cases"])-20
        assert row["methods"][arm]["cpu_mb"]*2**20 < 3_000_000_000
        active = result["queries"][20:]
        counts = {k: sum(q[k] for q in active) for k in ("negative", "false_zero", "selected_negative", "sites")}
        counts.update(steps=len(active), selected_sites=len(active)*row["sources"],
                      affected_steps=sum(q["negative"] > 0 for q in active))
        row["negative"][arm] = counts
        if arm == "C3":
            write_json(path.parent/"row.json", row)
    print(task["cohort"], task["scene"], row["ads"], len(todo), round(perf_counter()-now, 2), flush=True)


def history(task):
    scene = task["scene"]
    bank = mc.full_archives(scene) if task["cohort"] == "gmm" else {a.source_id:a for a in histories(scene)[0]}
    return [bank[key] for key in task["sources"]["names"]]


def prepare(task, pool):
    start = perf_counter()
    p = fc.project(task["base"], history(task), task["cases"], task["scale"], sources=task["sources"])
    c = p.dense()
    d = fc.innovation(c)
    print("D8", task["scene"], task.get("removed"), p.error, round(perf_counter()-start, 2), flush=True)
    # CPU shared memory is created before spawning selectors. No target records are shared.
    return dict(pool=pool, c=c.share_memory_(), d=d.share_memory_(), error=p.error)


def tasks(cohort):
    if cohort == "saturated":
        refs = defaultdict(dict)
        for r in mc.sealed("platform_b_ablations")["rows"]:
            if r["saturated"]:
                refs[r["scene"], r["ads"]][r["seed"]] = r
        stream = mc.study_inputs.tasks("ablations", only=refs)
    else:
        refs = mc.references(cohort)
        stream = mc.cohort_tasks(cohort)
    for t in stream:
        yield dict(t, cohort=cohort, reference=refs[t["scene"], t["ads"]])


def queue(cohorts, smoke=False):
    start = time()
    stamp = "smoke" if smoke else "-".join(cohorts)
    log = ROOT/("run_"+stamp+".json")
    info = read_json(log) if log.exists() else []
    info.append(dict(start=start, workers=WORKERS))
    write_json(log, info)
    pending = set()
    with ThreadPoolExecutor(WORKERS) as executor:
        for cohort in cohorts:
            cache = {}
            last = None
            for t in tasks(cohort):
                if t["scene"] != last:
                    cache.clear()
                    last = t["scene"]
                pool = hashlib.sha256(t["x"].tobytes()+json.dumps(
                    [s.scenario_id for s in t["cases"]]).encode()).hexdigest()
                key = (pool, t.get("removed"), tuple(t["sources"]["names"]))
                if key not in cache:
                    cache[key] = prepare(t, pool)
                if smoke:
                    process(dict(t, smoke=True), cache[key], SEEDS[:1])
                    break
                pending.add(executor.submit(process, t, cache[key], SEEDS))
                if len(pending) >= WORKERS+1:
                    completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for f in completed:
                        f.result()
        for f in pending:
            f.result()
    info[-1].update(wall_s=time()-start, end=time())
    write_json(log, info)


def storage():
    """The measured cache occupies newly committed pages independent of allocator reuse."""
    import gc
    import mmap
    from .folds import BANKS
    rows = []
    for lib, scene in (("A", FORMAL_SCENARIOS[0]), ("B", BANKS[0].name)):
        cell = next(k for k in mc.references("low") if k[0] == scene)
        task = dict(next(mc.study_inputs.tasks("ablations", only={cell})), cohort="low")
        bank = history(task)
        m, n, size = len(bank), len(bank[0].x), len(task["x"])
        assert (m, n, size) == ((8, 500, 2000) if lib == "A" else (4, 800, 1200))
        for name, count in (("separate", 2*m*n*size), ("shared", (m+1)*n*size), ("dense", m*size**2)):
            gc.collect()
            with PeakMemory() as mem:
                p = fc.project(task["base"], bank, task["cases"], task["scale"],
                               share=name != "separate", sources=task["sources"])
                if name == "dense":
                    buffers = [p.dense()]
                else:
                    buffers = list({v.data_ptr():v for v in p.br+p.bc}.values())
            size_bytes = sum(x.untyped_storage().nbytes() for x in buffers)
            assert size_bytes == count*8
            proc = psutil.Process()
            with mmap.mmap(-1, size_bytes) as pages:
                rss = proc.memory_info().rss
                offset = 0
                for x in buffers:
                    np.ndarray(tuple(x.shape), dtype=np.float64, buffer=pages, offset=offset)[:] = x.numpy()
                    offset += x.numel()*8
                resident = proc.memory_info().rss-rss
            assert offset == size_bytes and resident > 0
            row = dict(library=lib, scene=scene, format=name, sources=m, n=n, N=size,
                       theoretical_bytes=count*8, storage_bytes=size_bytes,
                       resident_mib=resident/2**20, peak_mib=mem.peak/2**20,
                       build_s=mem.result["wall_s"], error=p.error)
            print(row, flush=True)
            rows.append(row)
            del buffers, p, x
    write_json(ROOT/"storage.json", rows)


def tight(pair):
    actual, bound = pair
    assert (actual <= bound+TOL).all()
    ratio = np.divide(actual, bound, out=np.zeros_like(bound), where=bound > 0)
    return dict(n=len(actual), nonzero=int((bound > 0).sum()), measured_sum=float(actual.sum()),
                bound_sum=float(bound.sum()), ratio_sum=float(ratio.sum()), max_ratio=float(ratio.max()),
                max_measured=float(actual.max()), max_bound=float(bound.max()),
                max_excess=float((actual-bound).max()))


def combine_tight(rows):
    n = sum(r["n"] for r in rows)
    defined = sum(r["nonzero"] for r in rows)
    return dict(n=n, nonzero=defined, mean_measured=sum(r["measured_sum"] for r in rows)/n,
                mean_bound=sum(r["bound_sum"] for r in rows)/n,
                mean_ratio=sum(r["ratio_sum"] for r in rows)/defined if defined else None,
                **{k: max(r[k] for r in rows) for k in ("max_ratio", "max_measured", "max_bound", "max_excess")})


def ranking(w, z, d, c, em, eu):
    def score(v):
        mu, _, u, _ = v
        center = w @ mu
        return center + z*np.sqrt(w @ (u.clip(0)+(mu-center)**2))

    before, after = score(d), score(c)
    radius = w @ em + z*np.sqrt(w @ (eu+em**2))
    assert (np.abs(before-after) <= radius+TOL).all()
    first, other = int(before.argmax()), int(after.argmax())
    gap = before[first]-before
    safe = gap > radius[first]+radius
    assert (after[first] > after[safe]).all()
    delta = np.abs(w @ (c[3]-d[3]))
    limit = w @ (np.abs(c[0]-d[0])/4+np.abs(c[1]-d[1])/(12*np.sqrt(3)))
    # Count all unordered pairs without materializing a quadratic matrix.
    by_upper = np.sort(before+radius)
    pairs = int(np.searchsorted(by_upper, before-radius, side="left").sum())
    return dict(challengers=len(before)-1, certified=int(safe.sum()), top1=int(first == other),
                all_certified=int(safe.sum() == len(before)-1), pairs=len(before)*(len(before)-1)//2,
                certified_pairs=pairs, score=tight((np.abs(before-after), radius)),
                probability=tight((delta, limit)), first=first, other=other)


@torch.no_grad()
def bound_step(model, state, c, delta, paid, labels, q, t, budget):
    ix = np.setdiff1d(np.arange(c.size(1)), paid)
    order = np.r_[paid, ix]
    n = len(paid)
    mu, v = model.predict(torch.tensor(ix), paid, state)
    prior = model.prior(torch.tensor(order))[0].numpy()
    extra = model.extra[:, ix].numpy()
    # Only the diagonal is needed below the first n rows.
    k = np.zeros((len(order), len(order)))
    k[:n] = model.covariance(model.distance[:, torch.tensor(paid)[:, None], order])[0].numpy()
    np.fill_diagonal(k, float((2*model.shared_params[1]).exp()))
    w = np.asarray(q["weights"])
    z = fc.bonus(t, budget, 20, CONFIG)
    u = v.numpy().copy()
    u[:-2] -= extra
    diag = np.stack([mu.numpy(), v.numpy(), u, fc.probability(mu.numpy(), v.numpy())])
    full = diag.copy()
    em, eu = np.zeros_like(u), np.zeros_like(u)
    branches = []
    for j in range(model.m):
        matrix = c[j].numpy()[np.ix_(order, order)]
        result = fc.perturbation(prior[j], k, matrix, labels, delta=delta[j])
        # Cold Newton and the live warm start can differ within the solver tolerance.
        solver_gap = float(np.max(np.abs(diag[:, j]-result["D"])))
        assert solver_gap < 1e-8
        diag[:, j], full[:, j] = result.pop("D"), result.pop("C")
        em[j], eu[j] = result["refit"]["mu"][1], result["refit"]["u"][1]
        dx = result.pop("dx")
        result.update(branch=j+1, dx_min=float(dx.min()), dx_max=float(dx.max()),
                      dx_mean=float(dx.mean()), cold_mode_gap=solver_gap)
        for name in ("fixed", "refit"):
            result[name] = {k: tight(v) for k, v in result[name].items()}
        branches.append(result)
    rank = ranking(w, z, diag, full, em, eu)
    assert ix[rank["first"]] == q["index"]
    rank.update(first=int(ix[rank["first"]]), other=int(ix[rank["other"]]))
    return dict(t=t, paid=n, remaining=len(ix), ranking=rank, branches=branches)


def t1_task(task):
    seed = SEEDS[0]
    ref, _, error, token, origin = baseline(task, seed)
    args = public(task, seed)
    ledger = account(task)
    entry = run_isolated(isolated, dict(calls=[(selection.select, args)]), ledger,
                         memory_limit_bytes=3_000_000_000)["rows"][0]
    assert ref["selected_indices"] == entry["selected_indices"] and ref["snapshot"] == entry["snapshot"]
    for k in ("component_mean", "component_var", "component_p", "weights", "score", "probability"):
        assert np.array_equal(*[np.array([q[k] for q in r["queries"]]).view(np.uint64) for r in (ref, entry)]), k
    error = max(error, numpy_audit(entry, dict(args, arm="C0")))
    spec = dict(mc.identity(task, seed), cohort=task["cohort"], arm="C0", initial=args["initial"])
    path = ROOT/"t1"/task["cohort"]/task["scene"]
    saved = replay_receipt(spec, entry, ledger)
    write_json(path/"C0.json.gz", saved)
    study_replay.verify(read_json(path/"C0.json.gz"), account(task), args["initial"], spec)
    p = fc.project(task["base"], history(task), task["cases"], task["scale"], sources=task["sources"])
    c = p.dense()
    delta = [fc.spectral(a - np.diag(a.diagonal())) for a in c.numpy()]
    model = selection.Model(task["base"], task["x"], task["sources"])
    paid, y, steps = [], [], []
    for t, q in enumerate(ref["queries"][:150], 1):
        state = model.fit(paid, y, warmup=20)
        if t in (21, 50, 100, 150):
            steps.append(bound_step(model, state, c, delta, paid, y, q, t, task["budget"]))
        paid.append(q["index"])
        y.append(q["feedback"]["collision"])
    row = dict(**spec, library=task["library"], d8=p.error, origin=origin, token=token, numpy_error=error,
               replay_sha=sha256_file(path/"C0.json.gz"), bitwise=True, paid=task["budget"], steps=steps)
    write_json(path/"bounds.json.gz", row)
    print(task["cohort"], task["scene"], spec["ads"], delta, flush=True)


def t1():
    start = perf_counter()
    done = set()
    futures = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for cohort in ("low", "saturated", "gmm"):
            for task in tasks(cohort):
                if task["scene"] in done:
                    continue
                done.add(task["scene"])
                path = ROOT/"t1"/cohort/task["scene"]/"bounds.json.gz"
                if not path.exists():
                    futures.append(pool.submit(t1_task, task))
                else:
                    assert read_json(path)["bitwise"]
        for future in futures:
            future.result()
    assert len(done) == 8+len(mc.gmm.SCENES)
    write_json(ROOT/"t1.json", dict(wall_s=perf_counter()-start, scenes=sorted(done)))


LAYERS = {"full": (74, 20), "low": (43, 17), "mismatch": (74, 20), "multi": (56, 15),
          "single": (18, 5), "gmm": (48, 8), "positive": (42, 8), "sparse": (20, 7)}
TITLES = dict(full="正常宽域", low="正常稀疏", mismatch="错配", multi="错配多源", single="错配单源",
              gmm="自然全量", positive="自然正例", sparse="自然稀疏")
METRICS = dict(zip(KEYS, ("AURC", "R(100)", "R_UU(100)", "Cluster@100", "NLL@20", "Brier@20")))
METRICS.update(nll="剩余池 NLL@20", brier="剩余池 Brier@20", wall_s="墙钟秒", selection_s="选例秒",
               adaptation_s="适配秒", cpu_mb="峰值主存 MiB", gpu_mb="峰值显存 MiB",
               execution_s="封存执行秒", equivalent_s="等效仿真秒", hits="命中数")
COMPARISONS = [("C1", "C0"), ("C2", "C1"), ("C3", "C1"), ("C2", "C0")]
REFERENCES = ("full_var_lq", "prob_ucb", "latent_greedy")


def layers(rows):
    groups = {k: [r for r in rows if r["cohort"] == k] for k in COHORTS}
    groups.update(multi=[r for r in groups["mismatch"] if r["sources"] > 1],
                  single=[r for r in groups["mismatch"] if r["sources"] == 1])
    groups["positive"] = [r for r in groups["gmm"] if r["total"] > 0]
    groups["sparse"] = [r for r in groups["positive"] if r["total"] < 180]
    extra = [r for r in rows if r["cohort"] == "saturated"]
    if extra:
        groups["full"] = extra+groups["low"]
    for group, cells in groups.items():
        assert (len(cells)/5, len({r["ads"] for r in cells})) == LAYERS[group], group
        assert len({(r["ads"], r["scene"], r["seed"]) for r in cells}) == len(cells)
    return {k: groups[k] for k in LAYERS if k in groups}


def comparison(rows, left, right, metric):
    """Pair within seed, then reduce seeds, scenes, and finally equal-weight ADS blocks."""
    from experiments.low_rate.paired import effect
    cells = defaultdict(dict)
    for row in rows:
        pair = [row["methods"].get(a, {}).get(metric) for a in (left, right)]
        if None in pair:
            continue
        assert np.isfinite(pair).all()
        cells[mc.report.REGISTRY[row["ads"]], row["scene"]][row["seed"]] = pair
    if not cells:
        return None
    blocks, deltas, tasks = defaultdict(list), {}, {}
    for (ads, scene), seeds in sorted(cells.items()):
        assert sorted(seeds) == SEEDS
        mean = np.mean([seeds[s] for s in SEEDS], axis=0)
        name = mc.report.ADS[ads]
        blocks[name].append(mean)
        tasks[name+"/"+scene] = mean.tolist()
        deltas[name+"/"+scene] = float(mean[0]-mean[1])
    matrix = np.array([np.mean(entries, axis=0) for entries in blocks.values()])
    differences = matrix[:, 0]-matrix[:, 1]
    result = effect([(v, 1) for v in differences])
    null = np.zeros(1)
    for d in differences:
        null = np.concatenate((null+d, null-d))
    assert len(null) == 1 << len(blocks)
    p = float((np.abs(null)/len(blocks) >= abs(result["estimate"])-1e-14).mean())
    sign = -1 if metric.startswith(("nll", "brier")) or metric in COST else 1
    wins = sum(sign*v > TOL for v in deltas.values())
    harmed = [k for k, v in deltas.items() if sign*v < -TOL]
    worst = min(deltas, key=lambda k: sign*deltas[k])
    result.update(left=float(matrix[:, 0].mean()), right=float(matrix[:, 1].mean()), p=p,
                  tasks=len(cells), pairs=5*len(cells), wtl=[wins, len(cells)-wins-len(harmed), len(harmed)],
                  harmed=harmed, worst=worst, worst_delta=deltas[worst], task_means=tasks, deltas=deltas,
                  block_deltas=dict(zip(blocks, differences.tolist())))
    return result


def contrasts(rows, pairs, keys):
    from experiments.low_rate.paired import holm
    table = {}
    for left, right in pairs:
        entries = {k: comparison(rows, left, right, k) for k in keys}
        table[left+" − "+right] = {k:v for k, v in entries.items() if v}
    for key in keys:
        raw = {name: data[key]["p"] for name, data in table.items() if key in data}
        if raw:
            for name, p in holm(raw).items():
                table[name][key]["holm"] = p
    return table


PROTOCOL = ("阶段 R 封存池回溯。每任务先平均五个配对种子，再在每套 ADS 内平均场景，最后对 ADS 等权。"
            "区间采用 10,000 次整块配对自助抽样的 2.5% 和 97.5% 分位数，随机种子 202。"
            "双侧精确 p 穷举全部 ADS 块符号翻转，含零块和并列。Holm 按队列和指标分别校正本表可配对对照，"
            "与原论文更大的检验族分列。胜平负以任务为单位，容差 1e−12，NLL、Brier 和开销越低越好。"
            "差值均取左臂减右臂。无碰撞任务保留命中数，召回未定义，未知区域无碰撞时跳过该项。"
            "同谱系依赖可能影响推断。命中数指压力分布下的碰撞用例。")


def table_text(tables):
    lines = []
    for cohort, table in tables.items():
        n, blocks = LAYERS[cohort]
        lines.extend([f"## {TITLES[cohort]} · {n} 项任务 / {blocks} 套 ADS", "",
                      "|对照|指标|任务/块|左均值|右均值|差值|95% CI|精确 p|Holm p|胜/平/负|最差任务及差值|",
                      "|---|---|---|---|---|---|---|---|---|---|---|"])
        for name, entries in table.items():
            if not entries:
                lines.append(f"|{name}|未封存该错配臂|0/0|—|—|—|—|—|—|—|—|")
            for k, stat in entries.items():
                lo, hi = stat["interval"]
                wtl = "/".join(map(str, stat["wtl"]))
                lines.append(f"|{name}|{METRICS[k]}|{stat['tasks']}/{stat['n_ads']}|{stat['left']:.8f}|"
                             f"{stat['right']:.8f}|{stat['estimate']:+.8f}|[{lo:+.8f}, {hi:+.8f}]|"
                             f"{stat['p']:.10g}|{stat['holm']:.10g}|{wtl}|{stat['worst']} {stat['worst_delta']:+.6f}|")
        lines.extend(["", "### AURC 受损任务", ""])
        for name, data in table.items():
            if "aurc" in data:
                s = data["aurc"]
                losses = "、".join(f"{t}（{s['deltas'][t]:+.6f}）" for t in s["harmed"])
                lines.append(f"- {name}　{losses or '无'}")
        lines.append("")
    return lines


def rq_rows():
    from .expansion_report import source
    wide = mc.sealed("platform_b_ablations")
    mc.report.wide(wide, mc.sealed("platform_b_expansion"))
    mismatch = mc.sealed("mismatch_gating")
    checked = {}
    rows = []
    for cohort, data, file in (("full", wide, "ablations"), ("mismatch", mismatch, "mismatch")):
        original = {mc.key(r):r for r in source(file+".json.gz")["rows"] if r["library"] in ("A", "B")}
        suffix = "_mismatch" if cohort == "mismatch" else ""
        for r in data["rows"]:
            assert r["error"] < TOL and r["new_physical_calls"] == 0
            prev = original.pop(mc.key(r), None)
            if prev:
                assert prev["initial"] == r["initial"] and prev["digest"] == r["digest"]
            methods, hashes = {}, {}
            for name in ("manifold", *REFERENCES):
                key = name+suffix
                if key not in r["methods"]:
                    assert suffix and name in REFERENCES[1:]
                    continue
                v = r["methods"][key]
                if prev:
                    for k in (*KEYS[:4], "nll", "brier"):
                        assert v[k] == prev["methods"][key][k]
                arm = "Ours" if name == "manifold" else name
                methods[arm] = {k: v[k] for k in (*KEYS[:4], "hits")}
                methods[arm].update(nll20=v["nll"], brier20=v["brier"])
                if suffix or name == "manifold":
                    path = receipt(r, key)
                else:
                    folder = "expansion_ablations" if r["ads"] in ("coptidice", "md_idm_policy") else "ablations"
                    path = OUT/"paid"/folder/r["scene"]/r["ads"]/str(r["seed"])/(key+".json.gz")
                label = cohort+"/"+arm
                count = checked.setdefault(label, dict(sealed=0, ledgers=0, different_receipts=[]))
                count["sealed"] += 1
                hashes[arm] = r["paid_feedback_hash"].get(key)
                if path.exists():
                    e = read_json(path)
                    idx = e["result"]["selected_indices"]
                    assert e["new_physical_calls"] == 0 and idx[:20] == r["initial"]
                    assert e["paid_feedback_hash"] == paid_feedback_hash(e["query_ledger"])
                    if hashes[arm] and hashes[arm] != e["paid_feedback_hash"]:
                        assert mc.key(r) == ("car_following_braking_onset", "continuous_sac", 11)
                        count["different_receipts"].append(dict(scene=r["scene"], ads="SAC", seed=11,
                            sealed=hashes[arm], retained=e["paid_feedback_hash"]))
                    hashes[arm] = hashes[arm] or e["paid_feedback_hash"]
                    assert idx == [q["index"] for q in e["query_ledger"]]
                    curve = np.cumsum([q["feedback"]["collision"] for q in e["query_ledger"]])
                    assert (curve[-1], curve[99]) == (v["hits"], v["hits100"])
                    assert abs(curve[20:].mean()/v["total"]-v["aurc"]) < TOL
                    snap = e["result"]["snapshot"]["indices"]
                    assert sorted(snap+idx[:20]) == list(range(2000 if r["library"] == "A" else 1200))
                    count["ledgers"] += 1
            group = cohort if suffix else ("saturated" if r["saturated"] else "low")
            rows.append(dict(cohort=group, scene=r["scene"], ads=mc.report.ADS[r["ads"]], seed=r["seed"],
                             sources=len(r.get("sources", [])), library=r["library"], methods=methods, hashes=hashes))
        assert not original
    return rows, checked


def natural_rq(rows):
    calibration = mc.sealed("mechanism_calibration")["f3a"]["manifold"]
    count, peak = 0, 0.
    for ref in mc.natural_rows().values():
        scene, ads, seed = mc.key(ref)
        raw = mc.report.REGISTRY[ads]
        order = np.random.default_rng(seed).permutation(1200).tolist()
        assert ref["initial"] == order[:20]
        entry = mc.check(read_json(mc.ROOT/"multistep_calibration"/scene/raw/f"{seed}.json.gz"))
        assert entry["prefix"] == order[:100] and entry["holdout"] == order[100:]
        assert entry["identity"]["ads"] == ads
        fixed = entry["metrics"]["manifold"]
        for step in ("20", "50", "100"):
            assert sum(b["n"] for b in fixed[step]["bins_width"]) == 1100
        target = dict(scene=scene, ads=raw, identity={"scene":scene, "ads":raw})
        methods, hashes = {}, {}
        for arm, saved in mc.archived(target, seed, "search", "discovery"):
            if arm not in ("manifold", *REFERENCES):
                continue
            name = "Ours" if arm == "manifold" else arm
            s = saved["result"]
            v = ref["methods"][arm]
            assert saved["paid_feedback_hash"] == ref["paid_feedback_hash"][arm]
            assert s["selected_indices"] == v["selected_indices"] and s["selected_indices"][:20] == order[:20]
            assert sorted(s["snapshot"]["indices"]+order[:20]) == list(range(1200))
            for key in ("nll", "brier"):
                peak = max(peak, abs(v[key+"20"]-fixed["20"][key]))
            methods[name] = {k:v[k] for k in (*KEYS, "nll", "brier", "hits")}
            hashes[name] = saved["paid_feedback_hash"]
            count += 1
        assert len(methods) == 4 and peak < TOL
        rows.append(dict(cohort="gmm", library="B", scene=scene, ads=ads, seed=seed,
                         total=ref["total_collisions"], methods=methods, hashes=hashes))
    assert count == 960
    return dict(ledgers=count, max_fixed_gap=peak, fixed={step:{k: v[k] for k in ("nll", "brier")}
                                                       for step, v in calibration.items()})


def rq5():
    start = perf_counter()
    rows, audit = rq_rows()
    natural = natural_rq(rows)
    groups = layers(rows)
    assert tuple(groups) == tuple(LAYERS)
    pairs = [("Ours", b) for b in REFERENCES]
    tables = {}
    for name, cells in groups.items():
        keys = KEYS if name != "gmm" else (*KEYS[-2:], "hits")
        if name in ("gmm", "positive", "sparse"):
            keys = (*keys, "nll", "brier")
        tables[name] = contrasts(cells, pairs, keys)
    files = ["evaluation", "ablations", "platform_b_ablations", "platform_b_expansion", "mismatch",
             "mismatch_gating", "naturalistic_gmm_benchmark", "mechanism_calibration"]
    missing = {k: [a for a, v in tables[k].items() if not v] for k in ("mismatch", "multi", "single")}
    data = dict(tables=tables, rows=rows, receipts=audit, natural=natural, missing=missing,
                denominators=dict(A=dict(remaining=1980, fixed=1800), B=dict(remaining=1180, fixed=1100,
                                  registered=1100, effective=1100)), new_physical_calls=0, nonfinite=0,
                sha256={name: sha256_file(OUT/(name+".json.gz")) for name in files}, wall_s=perf_counter()-start)
    lines = ["# RQ5 · 纯采集干预的封存配对结果", "", PROTOCOL, "",
             "## 预测分母和证据范围", "",
             "平台 B 及自然驾驶池各有 1,200 例。第 21 次选例前的剩余池含 1,180 例。"
             "固定预测在第 20、50、100 次付费后均排除共同序列前 100 例，预登记与实际有效留出均为 1,100 例。"
             "第 20 次之后尚未查看的 80 个后续前缀样本未计入固定留出。平台 A 的相应分母是 1,980 和 1,800。"
             "无“剩余池”标记的预测行均使用固定留出。", "",
             "合并宽域与自然驾驶队列均有三项纯采集对照。错配及其多源、单源分层仅封存完整潜方差对照。"
             "概率 UCB、潜均值贪心的错配轨迹缺失，对应比较不可估计。未以正常历史替代，未启动新选例。", "",
             "自然全量保留 6 项无碰撞任务。正例层共 42 项，其中碰撞数小于 180 的任务构成稀疏层。"
             "下表列出封存多步预测中本文方法的固定留出结果。三种纯采集臂只在共同前缀后改变选例。", "",
             "|付费数|每条轨迹有效分母|NLL|Brier|", "|---|---|---|---|"]
    for step, v in natural["fixed"].items():
        lines.append(f"|{step}|1,100|{v['nll']:.9f}|{v['brier']:.9f}|")
    lines += ["", "### 统计行与可核验账本", "", "|队列及方法|封存行|已核验账本|", "|---|---|---|"]
    for name, entry in audit.items():
        lines.append(f"|{name}|{entry['sealed']}|{entry['ledgers']}|")
    lines += ["|自然全量四臂|960|960|", "", "统计采用完整封存表。账本列仅统计可重核的顺序与反馈摘要，"
              "其中 SAC 跟驰制动场景种子 11 的 5 份示例账本与封存表摘要不同，账本自身哈希、共同前缀、"
              "命中数和 AURC 已独立核对，两种摘要均保留，原始逐笔一致性无法据此确认。压缩 JSON 保存每项指标的全部受损任务、逐任务与逐块差值、"
              "有效分母和封存文件摘要。新增物理执行 0。", "", *table_text(tables)]
    write_json(ROOT/"rq5_backfill_summary.json.gz", data)
    write_json_text(ROOT/"rq5_backfill_summary.md", "\n".join(lines)+"\n")
    print(audit, natural, missing, flush=True)


def t1_summary():
    rows = [read_json(path) for path in sorted((ROOT/"t1").glob("*/*/bounds.json.gz"))]
    assert len(rows) == 8+len(mc.gmm.SCENES)
    steps = [step for row in rows for step in row["steps"]]
    assert len(steps) == 4*len(rows)
    branches = [b for step in steps for b in step["branches"]]
    ranks = [step["ranking"] for step in steps]
    summary = dict(representatives=rows, decisions=len(steps), branches=len(branches),
                   by_step={}, trajectories=len(rows), paid=sum(row["paid"] for row in rows))
    for key in ("delta", "deltaP", "aC", "aD", "aRefit", "abar", "dx_min", "dx_max", "cold_mode_gap"):
        values = [b[key] for b in branches]
        summary[key] = [min(values), max(values)]
    for layer in ("fixed", "refit"):
        summary[layer] = {k: combine_tight([b[layer][k] for b in branches]) for k in branches[0][layer]}
        summary[layer]["increases"] = sum(b[layer+"_increases"] for b in branches)
        summary[layer]["max_increase"] = max(b[layer+"_max_increase"] for b in branches)
    for step in (21, 50, 100, 150, "all"):
        selected = [s["ranking"] for s in steps if step in (s["t"], "all")]
        counts = {k: sum(r[k] for r in selected) for k in ("top1", "challengers", "certified",
                                                            "all_certified", "pairs", "certified_pairs")}
        summary["by_step"][str(step)] = dict(n=len(selected), **counts)
    for key in ("probability", "score"):
        summary[key] = combine_tight([r[key] for r in ranks])
    return summary


def aggregate(rows):
    counts = {}
    resources = {}
    for arm in ("C0", *ARMS):
        costs = [r["methods"][arm] for r in rows]
        resources[arm] = dict(paid=sum(v["paid"] for v in costs), trajectories=len(rows),
                              peak_mib=max(v["cpu_mb"] for v in costs),
                              gpu_mib=max(v["gpu_mb"] for v in costs),
                              **{k: sum(v[k] for v in costs) for k in COST if k not in ("cpu_mb", "gpu_mb")})
        if arm == "C0":
            continue
        values = [r["negative"][arm] for r in rows]
        rec = {k: sum(v[k] for v in values) for k in values[0]}
        rec.update(affected_trajectories=sum(v["negative"] > 0 for v in values),
                   rate=rec["negative"]/rec["sites"], false_zero_rate=rec["false_zero"]/rec["sites"])
        counts[arm] = rec
    return dict(negative=counts, resources=resources)


def overview(data):
    t1 = data["t1"]
    audit = data["audit"]
    primary = [data["tables"][k]["C1 − C0"] for k in COHORTS]
    findings = ["## 主对照 C1 − C0", "",
                "|队列|AURC 差值|95% CI|Holm p|胜/平/负|簇召回差值|固定 NLL 差值|",
                "|---|---|---|---|---|---|---|"]
    for cohort, row in zip(COHORTS, primary, strict=True):
        a = row["aurc"]
        lo, hi = a["interval"]
        findings.append(f"|{TITLES[cohort]}|{a['estimate']:+.7f}|[{lo:+.7f}, {hi:+.7f}]|{a['holm']:.6g}|"
                        f"{'/'.join(map(str, a['wtl']))}|{row['cluster100']['estimate']:+.7f}|"
                        f"{row['nll20']['estimate']:+.7f}|")
    if all(row["aurc"]["holm"] > .05 for row in primary):
        findings.extend(["", "三队列的主对照均未通过 AURC 四项比较的 Holm 校正。稀疏队列的区间下界为正，"
                         "错配和自然正例的区间均跨零。三队列固定预测 NLL 点估计下降，同时簇召回点估计也下降。"
                         "自然全量保留 48 项任务计算预测指标，召回仅取 42 项正例任务。", ""])
    lines = ["# 完整历史协方差与逐点近似误差", "", PROTOCOL, "",
             "C0 使用封存逐点先验和原采集规则。C1、C2、C3 采用相同的完整历史协方差，依次以目标残差后验方差、"
             "完整潜方差和 max(0, v_f − d) 进行探索。C3 在历史协方差上加 ε = 1e−8，取精度矩阵对角元素的"
             "倒数并截入 [0, Cᵢᵢ]。该量仅为单点机制诊断，未用于构造联合过程。两条目标分支的历史协方差恒为零。", "",
             *findings, "## 查询、数值与时间审计", "",
             f"- 每臂 {len(data['rows']):,} 条主动轨迹。新增三臂付费回放 {audit['paid']:,} 次，"
             f"C0 复用 {audit['baseline_paid']:,} 次。T1 独立重放 {t1['paid']:,} 次，代表轨迹的选序、快照、"
             "门控、分支预测与分数逐位一致。封存回放不推进仿真，新增物理执行、非有限值和在线 RSS 披露均为 0。",
             f"- D-8 最大绝对误差 {audit['d8']:.5g}，D-9 最大绝对误差 {audit['d9']:.5g}。"
             f"独立 NumPy 复算最大误差 {audit['numpy']:.5g}。复算从分支矩与分解项独立恢复逐步概率、"
             "门控、混合矩和所选分数。所有新增轨迹通过固定候选池账本及禁止读取结果与自然数据的隔离进程。",
             f"- 错配 C0 缺失原始账本的 {audit['origins'].get('P0-1', 0)} 条轨迹采用既有 P0-1 复核账本。"
             "SAC 示例与原始摘要不同，单独标记。复核逐笔对照原生反馈，"
             "全部 C0 轨迹的六项指标和绝对命中数均与 RQ5 封存统计逐条一致。计算开销与既有 C0 的运行条件不同，时差仅供描述。",
             f"- 正式队列启动前的独立冒烟回放 {audit['smoke_paid']} 次，用时 {audit['smoke_s']:.2f} 秒，"
             "不计入主比较。首次运行在核对上述错配示例摘要时中断，恢复时重读已落盘的全部对应账本，"
             "未重复计费。首次进程独立终止时刻未登记，队列墙钟按首次启动至断点恢复完成计算。",
             f"- Intel Core i9-14900K，CPU float64，{WORKERS} 个并发选择进程，每进程 Torch、OMP、MKL 各一线程。"
             f"队列历时 {audit['queue_elapsed_s']:.2f} 秒，含断点恢复间隔。"
             "分轨迹适配、选例、封存执行与等效仿真耗时各自求和，彼此及并发轨迹间不相加估算墙钟。", "",
             "## 双道投影缓存", "",
             "实测驻留为逐页写入同内容的匿名映射前后进程工作集增量。理论值不计公共核、特征和均值。"
             "构建计时包括条件化、投影、数值核验及稠密格式所需的矩阵乘法，排除输入加载、映射复制和 C3 逆矩阵。"
             "每种格式单次测量，存在并发负载。构建峰值为进程总量，每 10 ms 采样。", "",
             "|平台|格式|理论字节|驻留 MiB|构建秒|构建峰值 MiB|", "|---|---|---|---|---|---|"]
    for r in data["storage"]:
        name = dict(shared="共享 RSS 投影", separate="未共享双投影", dense="稠密缓存")[r["format"]]
        lines.append(f"|{r['library']}|{name}|{r['theoretical_bytes']:,}|{r['resident_mib']:.4f}|"
                     f"{r['build_s']:.4f}|{r['peak_mib']:.2f}|")
    lines += ["", "平台 A 的 M/n/N 为 8/500/2,000，平台 B 为 4/800/1,200。"
              "平台 B 未共享双投影为 61.44 MB，高于稠密缓存 46.08 MB。共享后为 38.40 MB。", "",
              "## 主动窗口中的负值误清零", "",
              "每次选例前，对全部未测候选与所有历史分支计数。前 20 次共同初始化与目标分支不计。"
              "负值指完整潜方差小于历史边际方差，误清零另要求精确目标残差方差为正。", "",
              "|队列|臂|负值|分支与候选总数|负值率|误清零数|涉及轨迹|已选分支负值/分母|", "|---|---|---|---|---|---|---|---|"]
    for cohort, group in data["groups"].items():
        for arm, v in group["negative"].items():
            lines.append(f"|{TITLES.get(cohort, '全部')}|{arm}|{v['negative']:,}|{v['sites']:,}|{v['rate']:.7%}|"
                         f"{v['false_zero']:,}|{v['affected_trajectories']}|{v['selected_negative']}/{v['selected_sites']}|")
    lines += ["", "## 计算与回放成本", "", "|臂|付费查询|适配秒|选例秒|单轨迹平均墙钟秒|主存峰值 MiB|显存峰值 MiB|封存执行秒|等效仿真秒|",
              "|---|---|---|---|---|---|---|---|---|"]
    for arm, v in data["groups"]["all"]["resources"].items():
        lines.append(f"|{arm}|{v['paid']:,}|{v['adaptation_s']:.2f}|{v['selection_s']:.2f}|"
                     f"{v['wall_s']/v['trajectories']:.2f}|{v['peak_mib']:.2f}|{v['gpu_mib']:.2f}|"
                     f"{v['execution_s']:.2f}|{v['equivalent_s']:.2f}|")
    lines += ["", "## T1 · 谱范数与 Laplace 传播", "",
              "每个功能场景按封存枚举顺序取第一项合格任务和种子 11。平台 A、B 各四个场景，另含六个自然驾驶场景。"
              "第 t 次决策沿用 C0 的前 t−1 次付费反馈、残差超参数与门控质量。固定层保持对角模型的曲率与伪观测，"
              "重收敛层重新求解两种先验的 logistic 众数。残差方差重收敛界包含曲率变化项。"
              "两种先验从零初值独立求解。对角模型冷启动与原在线热启动的候选矩和概率最大绝对差为 "
              f"{t1['cold_mode_gap'][1]:.5g}，56 次决策的对角模型第一名均与实付选例相同。"
              "该数值比较涉及重新求解众数，逐笔 C0 重放和 NumPy 复算另行核验。", "",
              f"共 {t1['decisions']} 次决策，{t1['branches']} 个分支快照。δ 范围 {t1['delta']}，"
              f"δP 范围 {t1['deltaP']}，δx 范围 [{t1['dx_min'][0]:.6g}, {t1['dx_max'][1]:.6g}]。"
              f"固定与重收敛层 aC 最小值分别为 {t1['aC'][0]:.8f}、{t1['aRefit'][0]:.8f}。"
              "Weyl 界、曲率界、逆矩阵界及逐点漂移界均经检验，漂移容差 1e−12。"
              "紧度取每个非零上界对应的实测绝对漂移与上界之比。", "",
              "|层次|量|点数|平均漂移|平均上界|平均紧度|最大紧度|", "|---|---|---|---|---|---|---|"]
    for label, values in (("固定", t1["fixed"]), ("重收敛", t1["refit"]),
                          ("混合", {k:t1[k] for k in ("score", "probability")})):
        for k, v in values.items():
            if not isinstance(v, dict):
                continue
            lines.append(f"|{label}|{k}|{v['n']:,}|{v['mean_measured']:.6g}|{v['mean_bound']:.6g}|"
                         f"{v['mean_ratio']:.6g}|{v['max_ratio']:.6g}|")
    lines += ["", "mu、v、u、p 依次为潜均值、潜方差、目标残差方差和分支概率。global_mu 使用全池谱范数，"
              "local_u 和 local_v 使用实测曲率差，其余重收敛方差界使用曲率的 Lipschitz 上界。"
              "混合层分别对应采集分数和混合概率。", "",
              f"完整潜方差高出对角近似超过 1e−12 的分支候选数，固定层 {t1['fixed']['increases']:,}，"
              f"重收敛层 {t1['refit']['increases']:,}。完整协方差并不保证潜方差下降。", "",
              "|决策次序|第一名一致|第一名全局获证|第一名对其余候选满足充分条件|全部无序对获证率|", "|---|---|---|---|---|"]
    for t, v in t1["by_step"].items():
        lines.append(f"|{t}|{v['top1']}/{v['n']}|{v['all_certified']}/{v['n']}|"
                     f"{v['certified']}/{v['challengers']}|{v['certified_pairs']/v['pairs']:.6%}|")
    lines += ["", "## 四臂配对比较", "",
              "固定前缀 NLL、Brier 在平台 A 采用 1,800 例，在平台 B 和自然驾驶池采用 1,100 例。"
              "压缩 JSON 另含逐任务差值、受损清单、最差差值、逐块读数、账本摘要和每次代表决策的扰动检验。", "",
              *table_text(data["tables"])]
    return "\n".join(lines)+"\n"


def summarize():
    start = time()
    rows = []
    def pair_id(row):
        return tuple(row[k] for k in ("cohort", "ads", "scene", "seed"))

    sealed = {pair_id(r): r["methods"]["Ours"] for r in read_json(ROOT/"rq5_backfill_summary.json.gz")["rows"]}
    for path in sorted((ROOT/"traces").glob("*/*/*/*/row.json")):
        row = read_json(path)
        assert all(row["methods"]["C0"][k] == sealed[pair_id(row)][k] for k in (*KEYS, "hits"))
        for arm in ARMS:
            assert row["files"][arm] == sha256_file(path.parent/(arm+".json.gz"))
        row["total"] = row["methods"]["C0"]["total"]
        assert all(row["total"] == row["methods"][arm]["total"] for arm in ARMS)
        rows.append(row)
    groups = layers(rows)
    stats = {name: aggregate(cells) for name, cells in dict(groups, all=rows).items()}
    tables = {name: contrasts(cells, COMPARISONS, (*KEYS, "hits", *COST)) for name, cells in groups.items()}
    t1 = t1_summary()
    runs = [rec for path in ROOT.glob("run_*.json") if path.name != "run_smoke.json" for rec in read_json(path)]
    smoke = [p for sub in ("paid", "smoke") for p in (ROOT/sub).glob("*/*/*/*/C?.json.gz")]
    smoke_log = ROOT/"run_smoke.json"
    audit = dict(c0_exact_metrics=len(rows), smoke_paid=sum(len(read_json(p)["query_ledger"]) for p in smoke),
                 smoke_s=sum(r.get("wall_s", 0) for r in read_json(smoke_log)) if smoke_log.exists() else 0,
                 d8=max(max(r["d8"].values()) for r in rows+t1["representatives"]),
                 d9=max(max(r["d9"].values()) for r in rows),
                 numpy=max(max(max(r["errors"].values()) for r in rows),
                           max(r["numpy_error"] for r in t1["representatives"])),
                 queue_elapsed_s=max(r["end"] for r in runs if "end" in r)-min(r["start"] for r in runs),
                 paid=sum(stats["all"]["resources"][a]["paid"] for a in ARMS),
                 baseline_paid=stats["all"]["resources"]["C0"]["paid"],
                 origins={k: sum(r["origin"] == k for r in rows) for k in sorted({r["origin"] for r in rows})})
    assert max(audit[k] for k in ("d8", "d9", "numpy")) < TOL
    data = dict(rows=rows, groups=stats, tables=tables, t1=t1, audit=audit, queue=runs,
                t1_run=read_json(ROOT/"t1.json"), storage=read_json(ROOT/"storage.json"), epsilon=fc.EPS,
                workers=WORKERS, calibration=mc.ng.ANCHOR, new_physical_calls=0, nonfinite=0, rss_leaks=0,
                rq5=sha256_file(ROOT/"rq5_backfill_summary.json.gz"),
                code={path.name:sha256_file(path) for path in (Path(__file__), Path(fc.__file__),
                      Path("tests/experiments/manifold_transfer/test_p0_full_covariance.py"))},
                summary_s=time()-start, elapsed_s=time()-min(r["start"] for r in runs))
    write_json(ROOT/"summary.json.gz", data)
    write_json_text(ROOT/"summary.md", overview(data))
    print(audit, flush=True)


def main():
    initialize_worker()
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("cohort", nargs="*", default=list(COHORTS))
    args = parser.parse_args()
    if args.stage in ("queue", "smoke"):
        assert all(k in (*COHORTS, "saturated") for k in args.cohort)
        queue(args.cohort, args.stage == "smoke")
    elif args.stage == "summary":
        summarize()
    elif args.stage == "rq5":
        rq5()
    elif args.stage == "storage":
        storage()
    elif args.stage == "t1":
        t1()
    else:
        raise ValueError(args.stage)


if __name__ == "__main__":
    main()
