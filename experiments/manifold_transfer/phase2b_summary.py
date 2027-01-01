"""Offline verification and paired statistics. Never run in the selector scope."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from math import fsum, isfinite
from pathlib import Path

import numpy as np

from . import stage_r_u1v2 as stage, p2_2_regression as rq, p2_1_naturalistic as natural
from .phase2b_inputs import ADS, M, SEEDS, check, refs, read, runner, sha256_file

METRICS = ("aurc", "hits100", "r100", "cluster100", "uu100", "nll20", "brier20")
REG = ("q90", "censored", "paid", "hits100", "auc500", "new50", "new100", "retained100",
       "R_new50", "R_new100", "R_new500", "R_retained50", "R_retained100", "R_retained500",
       "nll20", "brier20")
LOWER = {"nll20", "brier20", "exit", "q90", "censored", "paid"}
TOL = 1e-12


def exact(d):
    # All sign assignments with equal mass. Split into halves to avoid a 2^20 x 20 matrix.
    def signed(values):
        sums = np.array([0.])
        for v in values:
            sums = np.r_[sums+v, sums-v]
        return sums
    cut = abs(fsum(d))-TOL
    if cut <= 0:
        return 1.
    i = len(d)//2
    left, right = signed(d[:i]), np.sort(signed(d[i:]))
    extreme = len(right)-np.searchsorted(right, cut-left, side="left")
    return int(extreme.sum())*2/(2**len(d))


def holm(rows):
    ranked = sorted(rows, key=lambda r: r["p"])
    running = 0.
    for i, r in enumerate(ranked):
        running = max(running, min(1., (len(rows)-i)*r["p"]))
        r["holm"] = running


def contrast(rows, left, right, key):
    tasks = defaultdict(dict)
    for row in rows:
        arms = row["arms"]
        a, b = [arms.get(k, {}).get(key) for k in (left, right)]
        if a is None or b is None:
            continue
        group = tasks[row["ads"], row["scene"], row.get("version", "")]
        check(row["seed"] not in group, "Duplicate paired seed")
        group[row["seed"]] = (a, b)
    if not tasks:
        return None
    by_scene = defaultdict(list)
    delta = {}
    for task, v in tasks.items():
        pair = np.mean(list(v.values()), axis=0)
        by_scene[task[:2]].append(pair)
        delta["/".join(filter(bool, task))] = float(pair[0]-pair[1])
    by_ads = defaultdict(list)
    for (ads, scene), values in by_scene.items():
        by_ads[ads].append(np.mean(values, axis=0))
    blocks = {k: np.mean(v, axis=0) for k, v in by_ads.items()}
    effects = {k: float(v[0]-v[1]) for k, v in blocks.items()}
    x, y = map(float, np.mean(list(blocks.values()), axis=0))
    # Independent weighted sum over raw pairs. No reuse of per-task or per-block means.
    weighted = []
    for (ads, scene, _), vals in tasks.items():
        denom = len(vals)*len(by_scene[ads, scene])*len(by_ads[ads])*len(blocks)
        weighted.extend((a-b)/denom for a, b in vals.values())
    err = stage.u1.discrepancy(x-y, fsum(weighted))
    direction = -1 if key in LOWER else 1

    def wtl(values):
        a = np.array(list(values.values()))*direction
        return [int((a > TOL).sum()), int((abs(a) <= TOL).sum()), int((a < -TOL).sum())]
    worst = min(delta, key=lambda t: direction*delta[t])
    return dict(left=left, right=right, metric=key, left_mean=x, right_mean=y, delta=x-y,
                pairs=sum(map(len, tasks.values())), tasks=len(tasks), ads=len(blocks),
                wtl=wtl(delta), block_wtl=wtl(effects), task_delta=delta, block_delta=effects,
                losses=[k for k, v in delta.items() if v*direction < -TOL], worst=worst,
                worst_delta=delta[worst], p=exact(list(effects.values())), max_error=err)


def comparisons(groups, pairs, metrics):
    out = {}
    for name, rows in groups.items():
        stats = []
        for a, b in pairs:
            for key in metrics:
                if key == "exit" and name not in ("mismatch", "multi", "single"):
                    continue
                result = contrast(rows, a, b, key)
                if result:
                    stats.append(result)
        holm(stats)
        out[name] = dict(tasks=len({(r["ads"], r["scene"], r.get("version")) for r in rows}),
                         ads=len({r["ads"] for r in rows}), pairs=stats)
    return out


def cohorts(rows):
    groups = {k: [r for r in rows if r["cohort"] == k] for k in ("full", "mismatch", "gmm")}
    for lib in ("A", "B"):
        groups[lib] = [r for r in groups["full"] if r["library"] == lib]
    groups["multi"] = [r for r in groups["mismatch"] if r["sources"] > 1]
    groups["single"] = [r for r in groups["mismatch"] if r["sources"] == 1]
    groups["positive"] = [r for r in groups["gmm"] if r["arms"][stage.OURS]["total"]]
    groups["sparse"] = [r for r in groups["positive"] if r["arms"][stage.OURS]["total"] < 180]
    for name in ("gmm", "positive", "sparse"):
        groups[name+"_no_frenet"] = [r for r in groups[name] if r["ads"] != "Frenet-Lattice"]
    return groups


def stage_report(items, controls=True, complete=True):
    path = M/"p0_upgrade/p0_1_matched_controls/summary.json.gz"
    extra, control_hash = {}, None
    if controls and path.is_file():
        data = read(path)
        check(data["complete"] and data["max_error"] < TOL and not data["new_physical_calls"], "P0 summary")
        extra = {(r["cohort"], r["scene"], r["ads"], r["seed"]): r for r in data["rows"]}
        check(len(extra) == 980, "Controls census")
        control_hash = sha256_file(path)
    rows = []
    for value in items:
        job, result = value["job"], value["result"]
        r = dict(job, **result)
        r["ads"] = ADS.get(job["ads"], job["ads"])
        arms = r["arms"] = dict(r["arms"])
        if "archived" in r["anchor"]:
            arms["A00 archived"] = r["anchor"]["archived"]
        if extra:
            control = extra[r["cohort"], r["scene"], r["ads"], r["seed"]]
            # The GMM identity in P0 binds the whole models registry, not a single kernel.
            model = sha256_file(stage.G/"models/summary.json") if r["cohort"] == "gmm" else r["model"]
            check(control["model"] == model, "Unpaired P0 model")
            if control["hashes"]["Ours"] != r["sealed_hash"]:
                check(r["cohort"] == "mismatch", "Unpaired P0 hash")
                receipt = read(M/"paid/mismatch"/r["scene"]/job["ads"]/str(r["seed"])/"manifold_mismatch.json.gz")
                digest = runner.digest(receipt["query_ledger"])
                reference = refs("mismatch")[r["scene"], job["ads"], ""][r["seed"]]
                check(control["hashes"]["Ours"] == receipt["paid_feedback_hash"] == digest and
                      reference["digest"] == control["digest"] and
                      all(control["methods"]["Ours"][k] == reference["baseline"][k] for k in METRICS[:5]),
                      "Mismatch receipt drift")
                r["local_receipt_hash"] = digest
            for key in ("B1", "B5"):
                arms[stage.mc.NAMES[key]] = {k: control["methods"][key][k] for k in METRICS}
        rows.append(r)
    pairs = [(stage.U1, stage.OURS)]
    if extra:
        pairs = list(combinations((stage.U1, stage.OURS, "embed_only", "CM-SPGP"), 2))
    pairs.append((stage.U1, "A00 archived"))
    stats = comparisons(cohorts(rows), pairs, METRICS+("exit",))
    expected = dict(full=(74, 20), mismatch=(74, 20), multi=(56, 15), single=(18, 5),
                    gmm=(48, 8), positive=(42, 8), sparse=(20, 7))
    if complete:
        for k, dims in expected.items():
            check((stats[k]["tasks"], stats[k]["ads"]) == dims, k)
    return dict(stage=stage.STAGE, u1_v2_sha256=stage.U1_SHA, controls_sha256=control_hash,
                binary_only=True, groups=stats, rows=rows, anchor_disagreements=sum(
                    not r["anchor"]["agrees"] for r in rows), exit_path="U1 v2, first five post-update F_H < .10, T+1 if censored")


def natural_report(items):
    hdr, rows, pairs, paired, designs = {}, [], [], defaultdict(dict), {}
    for value in items:
        job, result = value["job"], value["result"]
        scene, cohort = job["scene"], job["cohort"]
        if cohort == "HDR":
            hdr[scene] = result
            continue
        designs[scene, cohort] = {k:v for k,v in result.items() if k != "rows"}
        for row in result["rows"]:
            rows.append(dict(job, **row))
            if cohort != "D3":
                for arm in natural.ARMS:
                    paired[scene, job["ads"], row["seed"]][cohort+"/"+arm] = row["arms"][arm]
    for scene in hdr:
        check(designs[scene, "m4"]["shared_cases_sha256"] == designs[scene, "m6"]["shared_cases_sha256"],
              "Diversity case sets differ")
    for (scene, ads, seed), arms in paired.items():
        pairs.append(dict(scene=scene, ads=ads, seed=seed, arms=arms))
    groups = dict(equal_records=pairs, positive=[r for r in pairs if r["arms"]["m4/Ours v1"]["total"]])
    effects = comparisons(groups, [("m6/"+a, "m4/"+a) for a in natural.ARMS], METRICS)
    d3 = [r for r in rows if r["cohort"] == "D3"]
    effects.update(comparisons({"D3": d3, **{s: [r for r in d3 if r["scene"] == s] for s in natural.PAIRS}},
                               [(a, stage.OURS) for a in natural.ARMS[1:]], METRICS))
    return dict(hdr=hdr, binary_only=True, groups=effects, designs={"/".join(k):v for k,v in designs.items()},
                D3=dict(**natural.STRESS, rows=[dict(r, **natural.STRESS) for r in d3]),
                diversity=[r for r in rows if r["cohort"] != "D3"])


def regression_report(items):
    merged, decomposition, activation = {}, [], None
    for value in items:
        job, out = value["job"], value["result"]
        if job["cohort"] == "activation":
            activation = out
            continue
        protocol = rq.SUPPLEMENT if job["cohort"] == rq.SUPPLEMENT else "registered_"+job["library"]
        key = (protocol, job["scene"], job["ads"], job["version"], job["seed"])
        row = merged.setdefault(key, dict(protocol_id=protocol, scene=job["scene"], ads=job["ads"],
                                          version=job["version"], seed=job["seed"], arms={}))
        check(not row["arms"].keys() & out["arms"].keys(), "Duplicate RQ2 arm")
        row["arms"].update(out["arms"])
        if "anchor" in out:
            row["anchor"] = out["anchor"]
            row["archived"] = out["anchor"]["archived"]
        if "errors" in out:
            decomposition.append(dict(job, errors=out["errors"]))
    check(activation == rq.activation() and len(decomposition) == 18, "Missing low-rank audit")
    groups = {}
    for protocol in ("registered_A", "registered_B", rq.SUPPLEMENT):
        rows = [r for r in merged.values() if r["protocol_id"] == protocol]
        expected = set(rq.ALL if protocol == rq.SUPPLEMENT else rq.CORE)
        if protocol == "registered_A":
            expected.update(f"rank_{r}" for r in rq.RANKS)
        check(all(set(r["arms"]) == expected for r in rows), "Incomplete replay")
        groups[protocol] = rows
        for t in (1, 5, 10, 20):
            groups[f"{protocol}/new>={t}"] = [r for r in rows if r["arms"][stage.OURS]["new"] >= t]
    methods = sorted(set().union(*(r["arms"] for r in merged.values())) - {stage.OURS})
    for row in merged.values():
        if "archived" in row:
            row["arms"]["A00 archived"] = row.pop("archived")
    comparisons_to_run = [(a, stage.OURS) for a in methods] + [(a, "A00 archived") for a in methods]
    return dict(groups=comparisons(groups, comparisons_to_run, REG),
                activation=activation, diagonal=rq.DIAGONAL, decomposition=decomposition,
                rows=list(merged.values()), thresholds=[1, 5, 10, 20], primary_thresholds=dict(A=1, B=5))


@lru_cache(4)
def discovery_truth(cohort, scene, ads):
    ref = refs(cohort)[scene, ads, ""][11]
    y = stage.truth(scene, ads, ref.get("digest"))
    _, history, pool = stage.natural(scene) if cohort == "gmm" else stage.wide(scene)
    if pool is None:
        pool = [stage.Scenario(**r) for r in read(stage.candidates()[ref["digest"]])["scenarios"]]
    groups, outside = stage.masks(history, stage.features(pool, domain=history[0].domain), y)
    return y, groups, outside


def metrics_diff(vals, saved):
    """Exact on counts, types and list lengths. Floats may differ by cross-platform rounding below TOL."""
    check(set(vals) == set(saved), "RQ2 count")
    delta = 0.

    def compare(a, b):
        nonlocal delta
        if isinstance(a, list) or isinstance(b, list):
            check(isinstance(a, list) and isinstance(b, list) and len(a) == len(b), "RQ2 count")
            for x, y in zip(a, b):
                compare(x, y)
        elif a is None or b is None or isinstance(a, bool) or isinstance(b, bool):
            check(type(a) is type(b) and a == b, "RQ2 count")
        elif isinstance(a, int) and isinstance(b, int):
            check(a == b, "RQ2 count")
        elif isinstance(a, float) and isinstance(b, float):
            check(isfinite(a) and isfinite(b), "RQ2 count")
            delta = max(delta, abs(a-b))
        else:
            check(False, "RQ2 count")

    for k in vals:
        compare(vals[k], saved[k])
    return delta


def validate_row(prefix, row, ledger, smoke=False):
    j, out = row["job"], row["result"]
    if j["cohort"] == "activation":
        check(out == rq.activation() and not ledger, "B activation")
        return 0.
    if j["cohort"] == "HDR":
        check(not ledger and set(out["hdr"]) == {"0.5", "0.8", "0.9"}, "Missing HDR")
        return out["max_error"]
    scene, ads = j["scene"], j["ads"]
    if prefix == "p22":
        lib, version = j["library"], j["version"]
        y, prev, rss = rq.targets(lib, scene, ads, version)
        expected = {"Binary-Strict-GP", "HyperBO"} if smoke else {j["arm"]}
        if not smoke and lib == "A" and j["cohort"] == "registered" and j["arm"] == stage.OURS:
            expected |= {"frozen_exact", *(f"matched_{r}" for r in rq.RANKS)}
    elif prefix == "u1r":
        y, groups, outside = discovery_truth(j["cohort"], scene, ads)
        expected = {stage.OURS, stage.U1}
        if j["cohort"] == "mismatch":
            expected.add("A00_same_path")
            check(ledger["A00_same_path"]["indices"] == ledger[stage.U1]["indices"], "Mismatch path")
        if j["replicate"]:
            for pattern in ("124", "411"):
                expected.add("copy_"+pattern)
                check(all(ledger["copy_"+pattern][k] == ledger[stage.U1][k] for k in ("indices","trace","queries")),
                      "D10 failure")
    else:
        y, groups, outside = discovery_truth("gmm", scene, ads)
        expected = {"11/Ours v1"} if smoke else {f"{s}/{a}" for s in SEEDS for a in natural.ARMS}
        if j["cohort"] == "D3":
            check(all(out[k] == v for k, v in natural.STRESS.items()), "D3 label")
    check(set(ledger) == expected, "Missing arm ledger")
    peak = 0.
    for name, entry in ledger.items():
        seed, arm = name.split("/", 1) if prefix == "p21" else (j["seed"], name)
        seed = int(seed)
        idx = entry["indices"]
        initial = (refs("A")[scene, ads, version][81001]["initial"] if seed == 81001 else
                   stage.initial_indices(len(y), 20, seed))
        check(idx[:20] == initial and all(type(i) is int and 0 <= i < len(y) for i in idx)
              and y[idx].tolist() == entry["labels"], "Paid truth mismatch")
        check(entry["channel"] == ("continuous" if arm in rq.CONTINUOUS else stage.BINARY), "Channel")
        if arm in rq.CONTINUOUS:
            check(entry["rss_margin"] == np.asarray(rss)[idx].tolist(), "RSS mismatch")
        peak = max(peak, stage.audit(entry))
        if prefix == "p22":
            vals = rq.metrics(entry, y, prev, smoke)
            if arm in out["arms"]:
                delta = metrics_diff(vals, {k: v for k, v in out["arms"][arm].items() if k != "channel"})
                check(delta < TOL, "RQ2 count")
                peak = max(peak, delta)
            else:
                check(idx == ledger[stage.OURS]["indices"], "Forced prefix")
        else:
            check(len(idx) == (200 if len(y) == 2000 else 180), "Discovery horizon")
            vals = stage.discovery(entry, y, groups, outside, seed, 200 if len(y) == 2000 else 100)
            if prefix == "p21":
                saved = next(v for v in out["rows"] if v["seed"] == seed)["arms"][arm]
            elif arm in out["arms"]:
                saved = dict(out["arms"][arm])
                if "own_path_exit" in saved:
                    saved["exit"] = saved.pop("own_path_exit")
            else:
                if arm == "A00_same_path":
                    check(vals["exit"] == out["arms"][stage.OURS]["exit"], "Exit mismatch")
                continue
            for key, val in vals.items():
                check(val == saved[key] if val is None else abs(val-saved[key]) < TOL, key)
        peak = max(peak, entry["max_error"])
    return peak


def summarize(prefix, items, provenance, peak, smoke=False):
    if smoke:
        report = stage_report(items, False, False) if prefix == "u1r" else dict(groups={}, rows=items)
    else:
        report = dict(u1r=stage_report, p21=natural_report, p22=regression_report)[prefix](items)
    errors = [r["max_error"] for g in report["groups"].values() for r in g["pairs"]]
    report.update(provenance=provenance, smoke=smoke, nonfinite=0, new_physical_calls=0,
                  max_error=max([peak]+errors), paired_max_error=max(errors, default=None),
                  statistics="Seed means, then rounds per scene, scenes per ADS, equal ADS weights. "
                             "Two-sided exact block sign flips. Holm family per reported cohort. "
                             "Delta = left minus right. W/T/L counts tasks, block_wtl counts ADS.")
    runner.check_metrics(report, False)
    return report
