"""Recompute R(t) and C(t) from trials. Preserve equal weighting of target ADS."""
import csv
from collections import Counter, defaultdict

import numpy as np

from experiments.low_rate.paired import effect
from experiments.manifold_transfer.report import ADS_NAMES
from experiments.plotting.manuscript.data import extract_paired, load_result
from experiments.plotting.manuscript.discovery_traces import (
    ARMS,
    COMPARATORS,
    COSTS,
    GROUPS,
    TRACE_PATH,
)
from experiments.plotting.manuscript.evaluation_tasks import PLATFORMS, PROTOCOL, SEEDS
from experiments.storage import read_json, sha256_file, write_json

TITLE = "Failure Discovery Performance under Limited Testing Budgets"
LABELS = dict(manifold="Ours", hyperbo="HyperBO", atslg="ATSLG",
              pooled="Standardized Pooled GP", strict="Strict Target-only GP", random="Random",
              gp50="GP50", huang_bo_rf="Huang-BO-RF", static="Static prior")
CHECKPOINTS = TRACE_PATH.with_name("discovery_checkpoints.csv")
STATISTICS = TRACE_PATH.with_name("discovery_statistics.json")
SHARED_TIMES = (20, 50, 100, 150)


def _blocks(rows, budget):
    # Dimensions after aggregation: ADS × method × query count (including t = 0).
    grouped = defaultdict(dict)
    for row in rows:
        key = row["ads"], row["scene"]
        methods = row["methods"]
        total = row["C_tot"]
        if set(methods) != set(ARMS) or total < 1 or row["seed"] in grouped[key]:
            raise ValueError(f"Invalid or duplicate trial for {key}")
        bits = [methods[a]["collisions"] for a in ARMS]
        if any(len(s) != budget or set(s) - {"0", "1"} or s[:20] != bits[0][:20] for s in bits):
            raise ValueError(f"Invalid binary outcome sequence or shared prefix for {key}")
        y = np.array([list(s) for s in bits], dtype=int)
        hits = np.pad(y.cumsum(axis=1), ((0, 0), (1, 0)))
        if hits.max() > total:
            raise ValueError(f"Invalid cumulative hits for {key}")
        grouped[key][row["seed"]] = (hits, total)

    by_ads = defaultdict(list)
    for (ads, scene), trials in sorted(grouped.items()):
        if sorted(trials) != SEEDS:
            raise ValueError(f"Incomplete five-seed task: {ads}/{scene}")
        total, = {n for _, n in trials.values()}
        hits = np.mean([trials[seed][0] for seed in SEEDS], axis=0)
        by_ads[ads].append(np.stack([hits, hits / total]))
    # Keep the published block order for reproducible finite bootstrap draws.
    order = {name: k for k, name in ADS_NAMES.items()}
    return {order[ads]: np.mean(tasks, axis=0) for ads, tasks in by_ads.items()}


def _curves(blocks, group, budget):
    hits, recall = np.mean(list(blocks.values()), axis=0)
    out = {}
    for i, arm in enumerate(ARMS):
        key, field = ("hyperbo", "ours") if arm == "manifold" else (arm, "reference")
        metrics = group[key]
        aurc = float(recall[i, 21:].mean())
        np.testing.assert_allclose(
            [aurc, hits[i, 100], hits[i, -1], recall[i, 100]],
            [metrics[k][field] for k in ("aurc", "hits100", "hits", "r100")],
            rtol=0, atol=1e-12,
        )
        out[arm] = dict(method=LABELS[arm], hits=hits[i].tolist(), recall=recall[i].tolist(), aurc=aurc)
    return dict(budget=budget, tasks=group["hyperbo"]["aurc"]["tasks"],
                n_ads=len(blocks), methods=out)


def _checkpoints(blocks, times, cohort):
    values = np.array([blocks[key] for key in sorted(blocks)])
    for t in times:
        hits, recall = values[:, :, :, t].mean(axis=0)
        for i, arm in enumerate(ARMS):
            diff = values[:, 0, 0, t] - values[:, 0, i, t]
            ci = effect([(x, 1) for x in diff])
            yield dict(cohort=cohort, tests=t, method=LABELS[arm], mean_hits=float(hits[i]),
                       mean_recall=float(recall[i]), ours_minus_method_hits=ci["estimate"],
                       ci95_low=ci["interval"][0], ci95_high=ci["interval"][1])


def discovery_data():
    rows = read_json(TRACE_PATH)
    report = load_result("benchmark_summary.json")["rq1"]
    curves, combined, milestones = {}, {}, []
    for lib, report_key, n, nt in (("A", "A", 12, 48), ("B", "B8", 8, 26)):
        platform = PLATFORMS[lib]
        budget = PROTOCOL[lib][1]
        subset = [r for r in rows if r["platform"] == platform]
        blocks = _blocks(subset, budget)
        if len(blocks) != n or len(subset) != 5 * nt:
            raise ValueError(f"Invalid coverage for {platform}")
        curves[platform] = _curves(blocks, report[report_key], budget)
        combined.update({ads: x[:, :, :181] for ads, x in blocks.items()})
        milestones.extend(_checkpoints(blocks, (*SHARED_TIMES, budget), platform))
    if len(combined) != 20 or len(rows) != 370:
        raise ValueError("Incomplete paired benchmark")
    milestones.extend(_checkpoints(combined, (*SHARED_TIMES, 180), "Both platforms"))
    full, sparse = [report[k] for k in GROUPS]
    summary = {}
    for arm in (*ARMS, "static"):
        key, field = ("hyperbo", "ours") if arm == "manifold" else (arm, "reference")
        summary[LABELS[arm]] = {k: full[key][k][field] for k in ("aurc", "hits100")}
        if arm in ARMS:
            per_platform = [c["methods"][arm] for c in curves.values()]
            observed = np.average([[x["aurc"], x["hits"][100]] for x in per_platform], axis=0,
                                  weights=[c["n_ads"] for c in curves.values()])
            np.testing.assert_allclose(observed, list(summary[LABELS[arm]].values()), rtol=0, atol=1e-12)
    gains = []
    for arm in COMPARATORS:
        entry = dict(method=LABELS[arm])
        for label, group, size in (("all", full, (74, 20)), ("sparse", sparse, (43, 17))):
            x = extract_paired(group, arm, "aurc")
            if (x["tasks"], x["n_ads"]) != size:
                raise ValueError(f"Wrong {label} cohort")
            entry[label] = {k: 100 * x[k] for k in ("estimate", "ci_lo", "ci_hi")}
        gains.append(entry)
    time = [dict(cost=s, **extract_paired(full, "hyperbo", f"hits_{s}")) for s in COSTS]
    counts = Counter(t["source"] for row in rows for t in row["methods"].values())
    return dict(figure="discovery_and_efficiency", title=TITLE, curves=curves, checkpoints=milestones,
                benchmark=summary, aurc_gain_pp=gains, equal_time_hits=time,
                definition="R(t) = C(t) / pool collisions per task. AURC averages t = 21 through T.",
                aggregation="Five paired seeds per task, then scenes within ADS, then equal ADS weights.",
                uncertainty="Pointwise 95% paired ADS bootstrap intervals, 10000 draws, seed 202.",
                timing="Original common window per trial and cost. Measured or assumed execution time.",
                contrast="Ours minus comparator. Positive differences favor Ours.",
                sparse="1 <= pool collisions < budget", shared_random=20, sources=dict(counts),
                traces_sha256=sha256_file(TRACE_PATH))


def export_checkpoints(data, path=CHECKPOINTS):
    rows = data["checkpoints"]
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    data = discovery_data()
    write_json(STATISTICS, data)
    export_checkpoints(data)
    print(CHECKPOINTS, data["sources"])
