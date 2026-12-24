"""Paired task contrasts and whole-policy resampling."""
from collections import defaultdict
from math import ceil, fsum
from statistics import mean

import numpy as np

from experiments.comparisons.regression.fixed_report import score
from experiments.low_rate.paired import effect

LOWER = {"nll", "brier", "q90", "paid", "q50", "wall_s", "selection_s", "adaptation_s",
         "cpu_mb", "gpu_mb", "equivalent_s", "execution_s"}


def endpoints(order, labels, outside, previous=None):
    y = np.asarray(labels, dtype=bool)
    assert len(set(order)) == len(order) and min(order) >= 0 and max(order) < len(y)
    curve = y[order].cumsum()
    k = int(y.sum())
    n = len(order)
    events = (np.flatnonzero(y[order])+1).tolist()
    values = dict(paid=n, hits=int(curve[-1]), hits100=int(curve[99]), total=k)
    errors = [abs(float(curve.mean()) - fsum(n+1-i for i in events)/n)]
    for pct in (50, 90):
        goal = ceil(pct*k/100)
        reached = bool(k and len(events) >= goal)
        values[f"q{pct}"] = events[goal-1] if reached else None
        values[f"reach{pct}"] = int(reached) if k else None
    if previous is None:
        out = y & outside
        values.update(auc=float(curve.mean()), aurc=float(curve[20:].mean()/k) if k else None,
                      r100=float(curve[99]/k) if k else None,
                      uu100=float(out[order[:100]].sum()/out.sum()) if out.any() else None,
                      outside=int(out.sum()))
        if k:
            errors.append(abs(values["aurc"]-fsum(n+1-max(21,i) for i in events)/((n-20)*k)))
    else:
        ref = score(list(map(bool, previous)), y.tolist(), order)
        assert ref["q90"] == values["q90"] and ref["logical_queries"] == n
        values.update(auc500=ref["auc_500"], new100=ref["new_in_first_100"], new=ref["new_collisions"])
        if k:
            errors.append(abs(values["auc500"]-float(curve[:500].mean()/k)))
    assert max(errors) < 1e-12
    return values, max(errors)


def prediction(p, test, labels):
    test = np.asarray(test)
    prob = np.asarray(p)[test]
    assert np.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1
    y = np.asarray(labels, dtype=bool)[test]
    ranked = np.lexsort((test, -prob))[:20]
    return dict(nll=float(-np.log(np.where(y, prob, 1-prob).clip(1e-15, 1)).mean()),
                brier=float(np.square(prob-y).mean()), top20=int(y[ranked].sum()))


def paired(rows, arm, key, inference=False):
    tasks = defaultdict(list)
    for r in rows:
        values = [r["methods"].get(name, {}).get(key) for name in ("manifold", arm)]
        if None not in values:
            assert np.isfinite(values).all()
            tasks[r["ads"], r["scene"], r["version"]].append(values)
    if not tasks:
        return None
    cells = defaultdict(list)
    delta = {}
    for (ads, scene, version), entries in sorted(tasks.items()):
        x = np.mean(entries, axis=0)
        cells[ads, scene].append(x)
        delta["/".join(filter(None, (ads, scene, version)))] = float(x[0]-x[1])
    blocks = defaultdict(list)
    for (ads, _), rounds in cells.items():
        blocks[ads].append(np.mean(rounds, axis=0))
    data = np.array([np.mean(scenes, axis=0) for scenes in blocks.values()])
    result = effect([(a-b, 1) for a, b in data], inference=inference)
    direction = -1 if key in LOWER else 1
    wins = sum(direction*v > 1e-12 for v in delta.values())
    harmed = [k for k,v in delta.items() if direction*v < -1e-12]
    worst = min(delta, key=lambda t: direction*delta[t])
    return dict(**result, ours=float(data[:, 0].mean()), reference=float(data[:, 1].mean()),
                task_delta=mean(delta.values()), tasks=len(tasks), pairs=sum(map(len, tasks.values())),
                wtl=[wins, len(tasks)-wins-len(harmed), len(harmed)], worst=worst, harmed=harmed,
                deltas=delta)
