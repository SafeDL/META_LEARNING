"""Calibrate the log exposure term on held historical policies before target replay."""
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import logsumexp

from experiments.costs import measure_resources
from experiments.initialization import initial_indices
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback, read_json, sha256_file, write_json
from testing_methods.common.classification import torch_moments
from testing_methods.manifold_transfer import selection

from . import naturalistic_exposure as nat
from . import robustness_replay as rr
from . import upgrade_contest as history
from .evaluate import frozen
from .folds import OUT, SEEDS
from .lazy_nystrom_scaling import NOTES
from .ledger import audit, fixed_metrics
from .paired_reports import ANCHOR, SLOTS, canonical
from .robustness_reports import BASE, FIXED, matrix, paired, publish
from .statistics import endpoints
from .study_replay import Transport, batch, verify

CACHE = OUT / "paid/exposure_tilt"
BETAS = (0., .05, .10, .25, .50)
ARM = "log_nat_tilt"
KEYS = ("w_aurc", "w_r100", "top100", "aurc", "nll", "brier", "censored")


def density(cases, info):
    """Evaluate only the saved marginal densities, in their original field order."""
    bounds = np.array(info["bounds"])
    raw = np.array([[c.parameters[k] for k in info["fields"]] for c in cases])
    width = np.ptp(bounds, axis=1)
    x = (raw - bounds[:, 0]) / width
    logs = np.zeros(len(cases))
    unused = set(range(x.shape[1]))
    for fit in info["factors"]:
        cols = fit["columns"]
        unused.difference_update(cols)
        ll = nat.mixture(x[:, cols], tuple(map(np.asarray, fit["model"])))
        logs += logsumexp(ll, axis=1) - np.log(width[cols]).sum()
    logs -= np.log(width[sorted(unused)]).sum()
    return (1 - nat.FLOOR) * np.exp(logs - logsumexp(logs)) + nat.FLOOR / len(x)


@measure_resources
def select(oracle, x, base, sources, initial, budget, cfg, weights, beta):
    torch.set_num_threads(1)
    assert cfg.acquisition == "reducible_lq"
    if beta == 0:
        return selection.select.__wrapped__(oracle, x, base, sources, initial, budget, cfg)
    mass = torch.as_tensor(weights, dtype=torch.double)
    tilt = beta * (mass / mass.mean()).log()
    model = selection.Model(base, x, sources)
    gate = selection.Gate(sources["weights"], cfg, budget)
    remaining = torch.ones(len(x), dtype=torch.bool)
    idx, labels, queries = [], [], []
    t0 = len(initial)
    for t in range(1, budget + 1):
        start = perf_counter()
        state = model.fit(idx, labels, warmup=t0)
        ready = perf_counter()
        ix = torch.tensor([initial[t-1]]) if t <= t0 else remaining.nonzero().flatten()
        mean, var = model.predict(ix, idx, state)
        w = gate.weights
        moments = selection.decompose(w[:, None], mean, var)
        if t == t0 + 1:
            p = w @ torch_moments(mean, var)[0].clamp(1e-15, 1-1e-15)
            snapshot = dict(indices=ix.tolist(), probabilities=p.tolist())
        score = selection.acquire(cfg, t, budget, w[:, None], var, moments, model.extra[:, ix], t0=t0)
        if t > t0:
            score = score + tilt[ix]
        assert torch.isfinite(score).all()
        j = int(score.argmax())
        i = int(ix[j])
        p = torch_moments(mean[:, j], var[:, j])[0].clamp(1e-15, 1-1e-15)
        q = dict(query=t, index=i, probability=float(w @ p), hits=sum(labels),
                 center=float(moments[0][j]), within=float(moments[1][j]), dis=float(moments[2][j]),
                 score=float(score[j]), weights=w.tolist(), component_p=p.tolist(),
                 component_mean=mean[:, j].tolist(), component_var=var[:, j].tolist(),
                 selection_s=perf_counter() - ready)
        f = oracle.query(i, purpose="initial" if t <= t0 else "target")
        update = perf_counter()
        gate.update((p if f.collision else 1-p).log())
        remaining[i] = False
        idx.append(i)
        labels.append(f.collision)
        q.update(adaptation_s=ready-start+(perf_counter()-update), feedback=f.to_dict())
        queries.append(q)
    return dict(queries=queries, selected_indices=idx, snapshot=snapshot)


def check(task, data, ledger, args):
    # Remove just the known additive term before the independent frozen score audit.
    r = data["result"]
    w = args["weights"]
    offset = args["beta"] * np.log(w / w.mean())
    qs = [dict(q, score=q["score"] - (offset[q["index"]] if q["query"] > 20 else 0.))
          for q in r["queries"]]
    return audit(dict(r, queries=qs), data["query_ledger"], task["cases"], ledger.execute, args)


def metrics(task, result, w, initial, test_order):
    idx = result["selected_indices"]
    y = task["labels"]
    v, err = endpoints(idx, y, task["outside"])
    out, delta = nat.weighted(idx, y, w)
    out.update(fixed_metrics(result, test_order, y, initial=initial), aurc=v["aurc"],
               censored=None if not v["total"] else 1-v["reach90"])
    return out, max(err, delta)


def history_trial(fold, task, seed, w):
    fid = fold["id"]
    initial = initial_indices(len(w), 20, seed)
    public = dict(x=task["x"], base=task["base"], sources=task["sources"], initial=initial,
                  budget=task["budget"], cfg=history.CONFIG, weights=w)
    calls = {b: (select, dict(public, beta=b), False) for b in BETAS}
    folder = CACHE / "history" / fid / str(seed)
    paths = {b: folder / f"{b:.2f}.json.gz" for b in BETAS}
    # The beta=0 dispatcher is the frozen function. Verify its sealed ledger and independent archive.
    paths[0.] = history.CACHE / fid / str(seed) / "reducible_lq.json.gz"
    assert paths[0.].exists()
    specs = {b: dict(seed=seed, initial=initial, kernel=fold["kernel"], fold=fid,
                     settings=ANCHOR, arm=ARM, beta=b, density=sha256(w.tobytes()).hexdigest())
             for b in BETAS}
    specs[0.] = dict(arm="reducible_lq", seed=seed, initial=initial, kernel=fold["kernel"],
                     fold=fid, settings=ANCHOR, shortlist=history.search.SHORTLIST)
    missing = [b for b in BETAS if not paths[b].exists()]
    if missing:
        pipe = Transport(task, task["budget"], [calls[b] for b in missing])
        runs = run_isolated(batch, dict(calls=[calls[b][:2] for b in missing]), pipe)
        for b, r, ledger in zip(missing, runs["rows"], pipe.ledgers, strict=True):
            records = compact_feedback(ledger.records)
            r["queries"] = compact_feedback(r["queries"])
            write_json(paths[b], dict(specification=specs[b], result=r, query_ledger=records,
                                       paid_feedback_hash=paid_feedback_hash(records), new_physical_calls=0))
    ads, scene = canonical(fold["held"] + "/" + fold["scene"]).split("/")
    row = dict(ads=ads, scene=scene, version=str(fold["direction"]), seed=seed, methods={},
               receipts={}, error=0., new_physical_calls=0, kernel=fold["kernel"])
    ref = read_json(history.HISTORY / fid / str(seed) / "antihijack.json.gz")["reducible_lq"]
    ledgers = Transport(task, task["budget"], calls.values()).ledgers
    for b, ledger in zip(BETAS, ledgers, strict=True):
        data = read_json(paths[b])
        r = verify(data, ledger, initial, specs[b])
        assert r["snapshot"] == ref["snapshot"]
        if not b:
            assert r["selected_indices"] == ref["indices"] and task["labels"][ref["indices"]].tolist() == ref["labels"]
        name = f"{b:.2f}"
        row["receipts"][name] = data["paid_feedback_hash"]
        row["methods"][name], err = metrics(task, r, w, initial, initial)
        row["error"] = max(row["error"], err, check(task, data, ledger, calls[b][1]))
    return row


def calibrate():
    initialize_worker()
    assert frozen()[0] == ANCHOR
    folds = {f["id"]: f for f in read_json(OUT / "antihijack.json.gz")["folds"]}
    assert len(folds) == 96
    jobs = []
    with ThreadPoolExecutor(14) as pool:
        for fold, task in history.prepare(folds):
            info = read_json(nat.CACHE / (fold["scene"] + ".json.gz"))["audit"]
            w = density(task["cases"], info)
            jobs.extend(pool.submit(history_trial, fold, task, s, w) for s in SEEDS)
        for n, job in enumerate(as_completed(jobs), 1):
            job.result()
            if n % 10 == 0:
                print("history", n, flush=True)
    rows = [j.result() for j in jobs]
    assert len(rows) == 480
    curve = {f"{b:.2f}": {k: paired(rows, f"{b:.2f}", "0.00", k)["ours"] for k in KEYS} for b in BETAS}
    beta = max(BETAS, key=lambda b: curve[f"{b:.2f}"]["w_aurc"])
    result = dict(beta=beta, curve=curve, rows=rows, density={SLOTS.get(s, s): sha256_file(
        nat.CACHE / (s + ".json.gz")) for s in nat.SCENES})
    write_json(CACHE / "calibration.json.gz", result)
    print("beta", beta, curve, flush=True)
    return result


def trial(task, seed, w, beta, ref):
    prefix, order = rr.orders(task, seed)
    args = dict(x=task["x"], base=task["base"], sources=task["sources"], initial=prefix,
                budget=task["budget"], cfg=history.CONFIG, weights=w, beta=beta)
    spec = dict(beta=beta, density=sha256(w.tobytes()).hexdigest(), kernel=task["model_hash"])
    row, results = rr.replay("exposure_tilt", task, seed, {ARM: (select, args, "binary", None, spec)})
    assert ref["digest"] == task["digest"] and ref["initial"] == prefix
    folder = Path(task["scene"]) / task["ads"] / str(seed)
    data = read_json(CACHE / folder / (ARM + ".json.gz"))
    ledger = Transport(task, task["budget"], [(select, args, False)]).ledgers[0]
    row["error"] = max(ref["error"], row["error"], check(task, data, ledger, args))
    for arm, path, separate in rr.receipts(task, seed):
        if arm in BASE:
            results[arm] = rr.read_receipt(task, seed, path, separate)
            assert sha256_file(path) == ref["receipts"][arm]
    naive = OUT / "paid/naturalistic_exposure" / folder / "exposure.json.gz"
    results["exposure"] = rr.read_receipt(task, seed, naive)
    assert read_json(naive)["paid_feedback_hash"] == ref["receipts"]["exposure"]
    assert set(results) == {*BASE, "exposure", ARM}
    assert results[ARM]["snapshot"] == results["manifold"]["snapshot"] == results["exposure"]["snapshot"]
    for a, r in results.items():
        if a in BASE:
            # The registered prediction holdout may be in a separate receipt.
            v = dict(ref["methods"][a])
            extra, err = nat.weighted(r["selected_indices"], task["labels"], w)
            assert all(v[k] == val for k, val in extra.items())
            source = task["refs"][seed]["methods"][a]
            assert source["aurc"] == v["aurc"] and 1-source["reach90"] == v["censored"]
            v.update(nll=source["nll"], brier=source["brier"])
        else:
            v, err = metrics(task, r, w, prefix, order)
        row["methods"][a] = v
        if a != ARM:
            row["receipts"][a] = ref["receipts"][a]
        row["error"] = max(row["error"], err)
    for k in ("nll", "brier"):
        assert row["methods"][ARM][k] == row["methods"]["manifold"][k]
    return row


def evaluate(cal):
    beta = cal["beta"]
    inputs = rr.tasks()
    weights, info, _ = nat.densities(inputs, read_only=True)
    tasks = [t for t in inputs if t["low"]]
    refs = {(r["ads"], r["scene"], r["seed"]): r for r in
            read_json(OUT / "naturalistic_exposure.json.gz")["rows"] if r["low"]}
    pending = []
    with ThreadPoolExecutor(14) as pool:
        for t in tasks:
            tag = SLOTS.get(t["scene"], t["scene"])
            w = weights[t["scene"]]
            assert cal["density"][tag] == sha256_file(nat.CACHE / (t["scene"] + ".json.gz"))
            np.testing.assert_allclose(density(t["cases"], info[tag]), w, atol=1e-15, rtol=0)
            ads = rr.record(t, 11)["ads"]
            pending.extend(pool.submit(trial, t, s, w, beta, refs[ads, tag, s]) for s in SEEDS)
        for n, job in enumerate(as_completed(pending), 1):
            job.result()
            if n % 10 == 0:
                print("evaluation", n, flush=True)
    rows = [j.result() for j in pending]
    assert len(rows) == 215 and len(set(r["ads"] for r in rows)) == 17
    hist = cal["rows"]
    grid = matrix(hist, [(b, "0.00") for b in cal["curve"]], KEYS)
    full = matrix(rows, [(ARM, a) for a in (*BASE, "exposure")], KEYS)
    top = full[ARM + " vs manifold"]["top100"]
    lines = [NOTES, "", FIXED, "", "历史留一按来源整块等权，验证具体场景从其余历史源同步剔除。"
             "沿用八份自然密度模型及 5% 均匀下限。仅按历史 W-AURC 最高值选取，完全相同时取较小值。"
             "β 为零直接调用冻结采集，480 条历史序列、标签及前缀快照均逐项对齐。"
             "权重仅作用于采集，固定反馈下后验不变。不同主动路径后续观察可能不同。",
             "", "|β|W-AURC|W-R(100)|高暴露召回|AURC|NLL|Brier|右删失率|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for b, v in cal["curve"].items():
        lines.append("|" + b + "|" + "|".join(f"{v[k]:.6f}" for k in KEYS) + "|")
    lines += ["", f"历史选定 β = {beta:.2f}。主表仅使用此值，exposure 表示朴素概率乘权。"
              "高暴露召回取全池权重前 20% 中碰撞在前 100 次被发现的比例。"
              f'分母非零的有 {top["tasks"]} 项、{top["n_ads"]} 块，其他任务记为未定义。'
              "NLL 与 Brier 对照使用登记留出预测，倾角与冻结快照逐项相同。"
              "暴露为有限候选池的代理分布，不能据此估计道路事故率。"]
    publish("exposure_tilt", "潜风险采集中的对数暴露倾角", lines, rows,
            {"低碰撞率 43 项 / 17 块": full, "历史留一 96 折": grid},
            beta=beta, curve=cal["curve"], history=hist, density=cal["density"],
            history_error=max(r["error"] for r in hist))


if __name__ == "__main__":
    initialize_worker()
    calibration = CACHE / "calibration.json.gz"
    if not calibration.exists():
        calibrate()
    evaluate(read_json(calibration))
