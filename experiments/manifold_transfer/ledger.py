"""Evaluator-side metering, fixed-prefix audit and common time windows."""
from math import ceil
from time import perf_counter

import numpy as np
from scipy.special import expit

from experiments.low_rate.matrix import paid
from experiments.query import QueryLedger, run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback, read_json, write_json
from testing_methods.common.classification import NODES, WEIGHTS
from testing_methods.manifold_transfer.selection import select

from .statistics import prediction


class SuiteLedger(QueryLedger):
    """Only the evaluator knows the suite goal. The last response carries the stop bit."""
    def __init__(self, cases, reveal, k):
        super().__init__(cases, len(cases), reveal, allow_registration=False)
        self.goal = ceil(9*k/10)
        self.hits = 0

    def query(self, index, *, purpose):
        f = super().query(index, purpose=purpose)
        self.hits += f.collision
        if len(self.records) >= 500 and self.hits >= self.goal:
            self.budget = len(self.records)
        return f


def replay(path, cases, rows, public, identity, regression=False):
    indices = {c.scenario_id:i for i,c in enumerate(cases)}
    assert len(indices) == len(cases) == len(rows)

    def reveal(c):
        return paid(c, rows[indices[c.scenario_id]], "binary")

    if not path.exists():
        ledger = (SuiteLedger(cases, reveal, sum(r["collision"] for r in rows)) if regression
                  else QueryLedger(cases, public["budget"], reveal, allow_registration=False))
        start = perf_counter()
        result = run_isolated(select, public, ledger, signal_evaluator_stop=regression)
        write_json(path, dict(specification=identity, query_ledger=ledger.records,
                              paid_feedback_hash=paid_feedback_hash(ledger.records),
                              wall_s=perf_counter()-start, result=result, new_physical_calls=0))
    saved = read_json(path)
    assert saved["specification"] == identity
    records = saved["query_ledger"]
    assert saved["paid_feedback_hash"] == paid_feedback_hash(records)
    result = saved["result"]
    order = result["selected_indices"]
    t0 = len(public["initial"])
    assert order[:t0] == public["initial"] and len(set(order)) == len(order)
    if not regression:
        assert len(order) == public["budget"]
    return result, audit(result, records, cases, reveal, public)


def audit(result, records, cases, reveal, public, *, residuals=None):
    """Recompute selected scores and the pre-disclosure recurrence independently in NumPy."""
    cfg, budget = public["cfg"], public["budget"]
    order, queries = result["selected_indices"], result["queries"]
    t0 = len(public["initial"])
    assert order[:t0] == public["initial"] and len(set(order)) == len(order)
    hits = 0
    for step, (q, rec, i) in enumerate(zip(queries, records, order, strict=True)):
        assert q["index"] == rec["index"] == i and q["query"] == rec["call"] == step+1
        assert rec["status"] == "complete" and rec["purpose"] == ("initial" if step < t0 else "target")
        native = dict(feedback=reveal(cases[i]).feedback.to_dict())
        selected, disclosed, expected = compact_feedback([q, rec, native])
        assert selected["feedback"] == disclosed["feedback"] == expected["feedback"]
        assert hits == q["hits"]
        hits += q["feedback"]["collision"]

    def col(key):
        return np.array([q[key] for q in queries])

    w, m, v, p = map(col, ("weights", "component_mean", "component_var", "component_p"))
    z = m[..., None] + np.sqrt(2*v.clip(1e-12))[..., None]*NODES
    prob = (expit(z) @ WEIGHTS).clip(1e-15, 1-1e-15)
    sources = np.asarray(public["sources"]["weights"], float)

    def expand(mass):
        if mass is None:
            return np.full(sources.size + 2, 1/(sources.size + 2))
        return np.r_[mass[0]*sources/sources.sum(), mass[1:]]

    eta = cfg.k / min(200, budget)
    y = np.array([q["feedback"]["collision"] for q in queries])
    updated = w*np.where(y[:, None], p, 1-p)
    updated = (1-eta)*updated/updated.sum(1, keepdims=True) + eta*expand(cfg.share_target)
    expected = np.vstack([expand(cfg.w0), updated[:-1]])
    center = (w*m).sum(1)
    within = (w*v).sum(1)
    dis = (w*(m-center[:, None])**2).sum(1)
    total = (w*(m*m+v)).sum(1)-center**2
    mix = (w*p).sum(1)
    errors = {"gate": [w.sum(1)-1, expected-w],
              "moments": [prob-p, mix-col("probability"), center-col("center"),
                          within-col("within"), dis-col("dis"), within+dis-total]}
    end = min(budget, 500)
    t = np.arange(t0+1, len(order)+1)
    z = cfg.kappa * np.sqrt(np.maximum(0, end-t)/(max(1, end-t0)))
    score = col("score")
    errors["score"] = [score[:t0]-center[:t0]]
    predicted = center[t0:]
    if cfg.acquisition == "reducible_lq":
        extra = np.zeros_like(v)
        blocks = np.asarray(public["sources"]["blocks"])
        extra[:, :-2] = blocks[:, order, 0, 0].T.clip(0)
        within = (w*np.maximum(0, v-extra)).sum(1)
    if cfg.acquisition in ("latent_quantile", "reducible_lq"):
        predicted = predicted + z*np.sqrt(within[t0:]+dis[t0:])
    else:
        assert cfg.acquisition == "greedy"
    errors["score"].append(score[t0:]-predicted)
    maxima = {k: float(np.max([np.max(np.abs(a), initial=0.) for a in values]))
              for k, values in errors.items()}
    assert all(e < 1e-12 for e in maxima.values()), maxima
    if residuals is not None:
        residuals.update(maxima)
    return max(maxima.values())


def fixed_metrics(result, order, labels, *, initial=None):
    t0 = len(order if initial is None else initial)
    if "snapshot" in result:
        snap = result["snapshot"]
        assert not set(snap["indices"]).intersection(order[:t0])
        p = np.zeros(len(labels))
        p[snap["indices"]] = snap["probabilities"]
        assert sorted(snap["indices"]+order[:t0]) == list(range(len(labels)))
    else:
        snap = next(s for s in result["prediction_snapshots"] if s["paid_queries"] == t0)
        assert snap["observed_indices"] == order[:t0]
        p = snap["probabilities"]
    test = sorted(set(range(len(labels)))-set(order))
    return prediction(p, test, labels)


def diagnostics(result, initial):
    t0 = len(initial)
    q = result["queries"]
    early = q[t0:t0+60]
    baseline = np.array([r["center"] for r in early])
    bonus = np.abs([r["score"] for r in early]-baseline)
    return dict(weights=[[sum(r["weights"][:-2]), *r["weights"][-2:]] for r in q],
                exploration=float(np.mean(bonus/(bonus+abs(baseline)+1e-15))))


def costs(result, durations):
    qs = result["queries"]
    idx = result["selected_indices"]
    info = result.get("resources", {})
    times = np.array([[q.get("selection_s", 0.), q.get("adaptation_s", 0.),
                       q["feedback"]["execution_s"]] for q in qs])
    assert np.isfinite(times).all() and times.min() >= 0
    values = dict(execution_s=float(times[:, 2].sum()), wall_s=info.get("wall_s"),
                  equivalent_s=float(durations[idx].sum()) if durations is not None else None)
    for field, name in (("sampled_peak_cpu_bytes", "cpu_mb"), ("peak_cuda_allocated_bytes", "gpu_mb")):
        values[name] = info[field]/2**20 if field in info else None
    if "ranking_s" in result:
        times[0, 0] += result["ranking_s"]
    elif not all("selection_s" in q or "adaptation_s" in q for q in qs):
        return values, None
    values.update(selection_s=float(times[:, 0].sum()), adaptation_s=float(times[:, 1].sum()))
    return values, times


def windows(methods, times, curves):
    active = {a:v for a,v in times.items() if v is not None}
    for seconds in (None, .5, 5, 15, 30):
        key = "measured" if seconds is None else str(seconds)
        finish = {a:np.cumsum(t[:, 0]+t[:, 1]+(t[:, 2] if seconds is None else seconds))
                  for a,t in active.items()}
        window = min(x[-1] for x in finish.values())
        for arm, elapsed in finish.items():
            n = int(np.searchsorted(elapsed, window, side="right"))
            methods[arm]["window_"+key] = float(window)
            methods[arm]["completed_"+key] = n
            methods[arm]["hits_"+key] = int(curves[arm][n-1]) if n else 0
