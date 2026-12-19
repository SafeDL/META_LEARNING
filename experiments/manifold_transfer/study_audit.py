"""Independent reconstruction of paid scores and paired endpoints."""

from math import fsum

import numpy as np
from scipy.special import expit, ndtri, softmax
from scipy.stats import rankdata

from testing_methods.common.classification import NODES, WEIGHTS
from testing_methods.manifold_transfer.ablations import RSS_ARMS

from .banks import orders
from .calibrate import cluster_recall
from .evaluate import oracle_aurc
from .ledger import audit, costs, diagnostics, fixed_metrics
from .statistics import endpoints


def error(*arrays):
    peak = max(float(np.max(np.abs(a), initial=0.0)) for a in arrays)
    assert peak < 1e-12, peak
    return peak


def intervention(result, public):
    qs = result["queries"]
    order = result["selected_indices"]
    arm, cfg, budget = public["arm"], public["cfg"], public["budget"]
    t0 = len(public["initial"])

    def col(key):
        return np.asarray([q[key] for q in qs])

    w, m, v, p = map(col, ("weights", "component_mean", "component_var", "component_p"))
    samples = expit(m[..., None] + np.sqrt(2 * v.clip(1e-12))[..., None] * NODES)
    avg = (samples @ WEIGHTS).clip(1e-15, 1 - 1e-15)
    y = np.array([q["feedback"]["collision"] for q in qs])
    assert np.array_equal(col("hits"), y.cumsum() - y)
    ll = np.log(np.where(y[:, None], p, 1 - p))
    peak = 0.0
    if arm in RSS_ARMS:
        obs = public["scale"].transform([q["feedback"]["safety"]["rss_margin"] for q in qs])
        means, variances = col("rss_mean"), col("rss_var")
        sources = public["sources"]
        peak = error(
            obs - col("standardized_rss"),
            means[:, :-2] - sources["means"][:, order, 1].T,
            variances[:, :-2] - sources["blocks"][:, order, 1, 1].T - float(public["base"].margin_noise) ** 2,
        )
        if arm == "online_rank_rss":
            matrix = np.column_stack([obs, means])
            z = np.array([ndtri((rankdata(matrix[:n], axis=0)[-1] - 0.5) / n) for n in range(1, budget + 1)])
            obs, means = z[:, 0], z[:, 1:]
            ss = np.cumsum((obs[:, None] - means) ** 2, axis=0)
            variances = (1 + np.vstack([np.zeros_like(ss[:1]), ss[:-1]])) / np.maximum(1, np.arange(budget))[
                :, None
            ]
            peak = max(peak, error(means - col("z_pred"), obs - col("z_target"), variances - col("rank_var")))
        auxiliary = -0.5 * (np.log(2 * np.pi * variances) + (obs[:, None] - means) ** 2 / variances)
        if arm == "online_rank_rss":
            auxiliary[0] = 0.0
        peak = max(peak, error(auxiliary - col("rss_ll")))
        ll += 0.1 * auxiliary
    prior = np.r_[np.full(w.shape[1] - 2, 0.5 / (w.shape[1] - 2)), 0.25, 0.25]
    eta = cfg.k / min(200, budget)
    post = (1 - eta) * softmax(np.log(w) + ll, axis=1) + eta * prior
    center = (w * m).sum(1)
    within = (w * v).sum(1)
    dis = (w * (m - center[:, None]) ** 2).sum(1)
    residual = v.copy()
    residual[:, :-2] -= public["sources"]["blocks"][:, order, 0, 0].T.clip(0)
    spread = np.sqrt((w * residual.clip(0)).sum(1) + dis)
    mix = (w * p).sum(1)
    t = np.arange(1, budget + 1)
    end = min(500, budget)
    bonus = cfg.kappa * np.sqrt(np.maximum(0, end - t) / (end - t0))
    if arm == "prob_ucb":
        prob_var = (w * ((samples - mix[:, None, None]) ** 2 @ WEIGHTS)).sum(1)
        scores = mix + bonus * np.sqrt(prob_var)
    elif arm == "lse_straddle":
        scores = 1.96 * spread - np.abs(center)
    else:
        scores = center + bonus * spread
    scores[:t0] = center[:t0]
    return max(
        peak,
        error(
            w.sum(1) - 1,
            np.vstack([prior, post[:-1]]) - w,
            avg - p,
            mix - col("probability"),
            center - col("center"),
            within - col("within"),
            dis - col("dis"),
            scores - col("score"),
        ),
    )


def calculate(task, result, prefix, order):
    idx, y = result["selected_indices"], task["labels"]
    values, peak = endpoints(idx, y, task["outside"])
    counts = y[idx].cumsum()
    n, t0, k = len(idx), len(prefix), values["total"]
    if t0 == 5:
        first = np.flatnonzero(y[idx])
        hit = int(first[0]) + 1 if len(first) else None
        values.update(
            first=hit,
            first_censored=hit or n,
            reached=int(hit is not None),
            hits20=int(counts[19]),
            hits50=int(counts[49]),
            r50=float(counts[49] / k) if k else None,
            aurc=float(counts[t0:].mean() / k) if k else None,
        )
        if k:
            independent = fsum(n - max(t0, i) for i in first) / ((n - t0) * k)
            peak = max(peak, error(values["aurc"] - independent))
    ceiling = oracle_aurc(k, n, t0)
    values.update(
        aurc_max=ceiling,
        efficiency=values["aurc"] / ceiling if ceiling else None,
        cluster100=cluster_recall(task["groups"], idx),
    )
    values.update(fixed_metrics(result, order, y, initial=prefix))
    resources, times = costs(result, task["durations"])
    assert times is not None
    values.update(resources)
    if "model_inference_s" in result:
        values["initialization_s"] = result["model_inference_s"]
    return values, peak


def drift(result):
    q = result["queries"]
    params = np.asarray([v["params"] for v in q])
    p = np.asarray([v["component_p"][-2:] for v in q])
    y = np.asarray([v["feedback"]["collision"] for v in q])
    ll = np.log(np.where(y[:, None], p, 1 - p))
    return dict(
        initial=params[0].tolist(),
        params=params.tolist(),
        ll=ll.tolist(),
        shared_shift=(params[:, 0] - params[0, 0]).tolist(),
        raw_shift=(params[:, 1] - params[0, 1]).tolist(),
        shared_minus_raw=(params[:, 0] - params[:, 1]).tolist(),
    )


def common_exclusions(order, results):
    # fixed_metrics verifies the original ordered prefix before subtracting the exclusion set.
    paid = set().union(*(r["selected_indices"] for r in results.values()))
    return order + sorted(paid.difference(order))


def measure(task, seed, study, prefix, results, calls, hashes, receipts):
    ref = task["refs"][seed]
    row = {k: v for k, v in ref.items() if k not in ("methods", "diagnostic", "support", "error")}
    methods, traces = {}, {}
    _, order = orders(task, seed)
    assert order[: len(prefix)] == prefix
    if study == "cold_start":
        order = common_exclusions(order, results)
        row.update(initial=prefix, budget=100, excluded=order)
    else:
        comparators = (
            ("manifold",) if study == "ablations" else ("manifold", "strict", "gp50", "hyperbo", "atslg")
        )
        for a in comparators:
            key = a + "_full" if study == "mismatch" and a in ("manifold", "hyperbo", "atslg") else a
            methods[key] = ref["methods"][a]
        if study == "ablations":
            traces["manifold"] = ref["diagnostic"]["weights"]
        else:
            row.update(
                removed=task["removed"],
                subset_sha256=task["subset_sha256"],
                sources=task["sources"]["names"],
                drift=drift(results["manifold_mismatch"]),
            )
    errors = []
    for arm, result in results.items():
        _, public, _ = calls[arm]
        if "cfg" in public:
            if "arm" in public:
                errors.append(intervention(result, public))
            else:
                records, reveal = receipts[arm]
                errors.append(audit(result, records, task["cases"], reveal, public))
            if arm in ("manifold", "flat_uniform", "manifold_mismatch"):
                traces[arm] = diagnostics(result, prefix)["weights"]
        values, peak = calculate(task, result, prefix, order)
        errors.append(peak)
        methods[arm] = values
    return dict(
        row,
        methods=methods,
        weights=traces,
        paid_feedback_hash=hashes,
        error=max(errors),
        new_physical_calls=0,
    )
