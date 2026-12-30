"""Build Fig. 5 evidence from paid queries and archived cumulative counts.

Run with --replay-missing to complete only missing HyperBO, ATSLG and
HighwayEnv strict runs via the registered isolated selector. This module never
replaces a paid receipt or uses replay timing in the published comparison.
"""
import json
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np

from experiments.manifold_transfer.report import ADS_NAMES
from experiments.manifold_transfer.statistics import paired
from experiments.plotting.manuscript import AUDITS_DIR, RESULTS_DIR
from experiments.plotting.manuscript.data import load_result
from experiments.plotting.manuscript.evaluation_tasks import (
    PLATFORMS,
    PROTOCOL,
    SCENES,
    SEEDS,
    _truth_path,
)
from experiments.protocol import ROOT
from experiments.resume import paid_feedback_hash
from experiments.storage import read_json, sha256_file, write_json_text

TRACE_PATH = AUDITS_DIR / "discovery_traces.json"
ARCHIVE = RESULTS_DIR.parent / "unified_ablation/manuscript_evidence/discovery_curves.json.gz"
ARCHIVE_SHA = "ca971b8361cbc4243349b526ea43c66def4a2e41d562d3afaed75468d749fb5b"
ARMS = ("manifold", "hyperbo", "atslg", "pooled", "strict", "random")
COMPARATORS = ("hyperbo", "atslg", "huang_bo_rf", "gp50", "pooled", "strict")
COSTS = ("measured", "0.5", "5", "15", "30")
GROUPS = ("A+B8", "扩充低碰撞率合并")


def replay_missing(workers):
    from experiments.manifold_transfer import evidence_replay as er

    if not __debug__:
        raise RuntimeError("Receipt verification requires assertions")
    er.initialize_worker()
    with ThreadPoolExecutor(workers) as pool:
        for task in er.study_inputs.tasks("benchmark"):
            arms = ("hyperbo", "atslg", "strict") if task["library"] == "A" else ("hyperbo", "atslg")
            pending = []
            for arm, seed in product(arms, SEEDS):
                path = replay_path(task["scene"], task["ads"], seed, arm)
                if not path.exists():
                    pending.append(pool.submit(er.discovery, task, seed, arm, "discovery"))
            for future in pending:
                er.receipt_entry(future.result())


def replay_path(scene, ads, seed, arm):
    folder = "strict_A" if arm == "strict" else arm
    return RESULTS_DIR / "paid" / folder / scene / ads / str(seed) / "result.json.gz"


def receipt_path(row, arm, extra):
    lib, scene, ads, seed = (row[k] for k in ("library", "scene", "ads", "seed"))
    if extra:
        return (RESULTS_DIR / "platform_b_expansion/paid" / scene / ads / str(seed)
                / "discovery" / f"{arm}.json.gz")
    if arm == "manifold":
        return RESULTS_DIR / "paid" / lib / scene / ads / str(seed) / "result.json.gz"
    if arm in ("hyperbo", "atslg") or (lib == "A" and arm == "strict"):
        return replay_path(scene, ads, seed, arm)
    if lib == "A" and arm == "random":
        return (RESULTS_DIR.parent / "lifelong_transfer/joint_likelihood/paid/discovery" / scene / ads
                / f"seed_{seed}" / "random.json.gz")
    bank = "pilot" if scene == "ramp_arrival_strata" else "confirmation/banks"
    return (RESULTS_DIR.parent / "low_rate" / bank / scene / "evaluation/paid" / ads
            / f"s{seed}/discovery/{arm}.json.gz")


@lru_cache(maxsize=6)
def native(path):
    sha = sha256_file(path)
    if path.parent == RESULTS_DIR / "measurements":
        key = path.relative_to(ROOT).as_posix().replace("/", "\\")
        if load_result("inputs.json.gz")["files"][key] != sha:
            raise ValueError(f"Unregistered HighwayEnv truth: {path}")
    return read_json(path), sha


def checked_receipt(row, arm, extra, truth, fingerprint):
    path = receipt_path(row, arm, extra)
    data = read_json(path)
    checksum = sha256_file(path)
    result = data["result"]
    idx = result["selected_indices"]
    queries = result["queries"]
    ledger = data.get("query_ledger")
    if ledger is None:
        ledger = read_json(path.with_name("random_ledger.json.gz"))["query_ledger"]
    replayed = not extra and (arm in ("hyperbo", "atslg") or (arm == "strict" and row["library"] == "A"))
    if replayed:
        spec = data["specification"]
        if spec["method"] != arm or any(spec[k] != row[k] for k in (
            "library", "scene", "ads", "digest", "seed", "calibration", "budget", "initial"
        )):
            raise ValueError(f"Replay configuration mismatch: {path}")
        if data["new_physical_calls"] != 0:
            raise ValueError(f"Replay left the fixed bank: {path}")
    elif checksum != fingerprint:
        raise ValueError(f"Original receipt mismatch: {path}")
    if "paid_feedback_hash" in data and paid_feedback_hash(ledger) != data["paid_feedback_hash"]:
        raise ValueError(f"Ledger digest mismatch: {path}")
    if len(idx) != row["budget"] or len(set(idx)) != len(idx) or idx[:20] != row["initial"]:
        raise ValueError(f"Invalid prefix, budget or repeated case: {path}")
    for t, (i, q, entry) in enumerate(zip(idx, queries, ledger, strict=True), 1):
        if not (0 <= i < len(truth) and i == q["index"] == entry["index"]
                and q["query"] == entry["call"] == t and entry["status"] == "complete"
                and q["feedback"] == entry["feedback"] and q["feedback"]["collision"] == truth[i]):
            raise ValueError(f"Query {t} differs from ledger or native truth: {path}")
    bits = truth[idx].astype(int)
    trace = dict(source="replay" if replayed else "receipt", sha256=checksum)
    if replayed:
        trace["indices"] = idx
    return bits, trace


def validate_counts(bits, total, metrics, key):
    hits = np.cumsum(bits)
    if (not np.isin(bits, [0, 1]).all() or len(bits) != metrics["paid"]
            or total != metrics["total"] or hits[-1] != metrics["hits"]
            or hits[99] != metrics["hits100"]):
        raise ValueError(f"Inconsistent per-query collision counts: {key}")
    np.testing.assert_allclose(
        [hits.mean(), hits[20:].mean() / total, hits[99] / total],
        [metrics[k] for k in ("auc", "aurc", "r100")], atol=1e-12, rtol=0, err_msg=str(key),
    )
    for pct in (50, 90):
        reached = np.flatnonzero(100 * hits >= pct * total)
        if (int(reached[0]) + 1 if reached.size else None) != metrics[f"q{pct}"]:
            raise ValueError(f"Recall threshold differs: {key}, {pct}%")
    # Use the original completion counts, never the duration of a new replay.
    for cost in COSTS:
        n = metrics[f"completed_{cost}"]
        if not 0 <= n <= len(bits) or (hits[n - 1] if n else 0) != metrics[f"hits_{cost}"]:
            raise ValueError(f"Original equal-time hit count differs: {key}, {cost}")


def run_trace(row, extra, fingerprints, archived):
    lib, scene, ads, seed = (row[k] for k in ("library", "scene", "ads", "seed"))
    digest = row["digest"]
    raw, sha = native(_truth_path(lib, scene, ads, digest))
    truth = np.array([r["collision"] for r in (raw[ads] if isinstance(raw, dict) else raw)], dtype=bool)
    total = int(truth.sum())
    if (lib == "B" and sha != digest) or (len(truth), row["budget"]) != PROTOCOL[lib]:
        raise ValueError(f"Pool changed for {scene}/{ads}")
    record = dict(platform=PLATFORMS[lib], scene=SCENES[scene], ads=ADS_NAMES[ads],
                  seed=seed, C_tot=total, truth_sha256=sha, methods={})
    refs = fingerprints[digest, ADS_NAMES[ads], seed]
    for arm in ARMS:
        if lib == "A" and arm == "pooled":
            curve = archived[ads, scene, "standardized_pooled_gp", seed]
            if curve[0] != 0:
                raise ValueError("Cumulative hits must start at zero")
            bits = np.diff(curve)
            trace = dict(source="archived counts", sha256=ARCHIVE_SHA)
        else:
            bits, trace = checked_receipt(row, arm, extra, truth, refs[arm])
        if lib == "A" and arm == "random":
            np.testing.assert_array_equal(np.cumsum(bits), archived[ads, scene, "random", seed][1:])
        np.testing.assert_array_equal(bits[:20], truth[row["initial"]])
        validate_counts(bits, total, row["methods"][arm], (scene, ads, seed, arm))
        if arm in ("manifold", "hyperbo"):
            trace["completed"] = {c: row["methods"][arm][f"completed_{c}"] for c in COSTS}
        trace["collisions"] = "".join(map(str, bits.tolist()))
        record["methods"][arm] = trace
    return record


def verified_sources():
    sources = load_result("benchmark_summary.json")["sources"]
    for name in ("evaluation.json.gz", "platform_b_expansion.json.gz"):
        if sha256_file(RESULTS_DIR / name) != sources[name]:
            raise ValueError(f"Benchmark input changed: {name}")
    base = [r for r in load_result("evaluation.json.gz")["rows"] if r["library"] in PROTOCOL]
    extra = load_result("platform_b_expansion.json.gz")["rows"]["discovery"]
    fingerprints = {(r["digest"], r["ads"], r["seed"]): r["receipts"]
                    for r in load_result("naturalistic_exposure.json.gz")["rows"]}
    if len(fingerprints) != len(base) + len(extra) or len(fingerprints) != 370:
        raise ValueError("Missing trial fingerprints")
    if sha256_file(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("Unrecognized cumulative count archive")
    highway = read_json(ARCHIVE)["highway"]
    archived = dict(zip(product(*highway["order"]), highway["values"], strict=True))
    return base, extra, fingerprints, archived


def check_paired(rows):
    # Use original equal-time endpoints even when a selector was replayed.
    sparse = [r for r in rows if 1 <= r["methods"]["manifold"]["total"] < r["budget"]]
    for cohort, key, count, blocks in zip((rows, sparse), GROUPS, (74, 43), (20, 17), strict=True):
        group = load_result("benchmark_summary.json")["rq1"][key]
        contrasts = [(arm, "aurc") for arm in COMPARATORS]
        if cohort is rows:
            contrasts.extend(("hyperbo", f"hits_{c}") for c in COSTS)
        for arm, metric in contrasts:
            actual = paired(cohort, arm, metric)
            expected = group[arm][metric]
            if (actual["tasks"], actual["n_ads"], actual["pairs"]) != (count, blocks, 5 * count):
                raise ValueError(f"Invalid analysis cohort: {key}")
            for name in ("ours", "reference", "estimate", "interval"):
                np.testing.assert_allclose(actual[name], expected[name], atol=1e-12, rtol=0)


def build():
    base, extra, fingerprints, archived = verified_sources()
    check_paired(base + extra)
    traces = [run_trace(r, added, fingerprints, archived)
              for added, rows in ((False, base), (True, extra)) for r in rows]
    counts = Counter(t["source"] for row in traces for t in row["methods"].values())
    if counts != {"receipt": 1060, "replay": 920, "archived counts": 240}:
        raise ValueError(counts)
    # One line per trial. Store the replay order as well as each binary trajectory.
    lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in traces]
    write_json_text(TRACE_PATH, "[\n" + ",\n".join(lines) + "\n]\n")
    print(TRACE_PATH, counts)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--replay-missing", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=12)
    args = parser.parse_args()
    if args.replay_missing:
        replay_missing(args.workers)
    build()
