"""Read-only, post hoc breakdown of registered discovery results. No selector is run."""

import gzip
import hashlib
import json
from itertools import product
from pathlib import Path
from statistics import mean

from experiments.regression.statistics import contrasts


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "results/unified_ablation"
ARMS = ("joint", "target_only_unfrozen_50", "collision_only",
        "joint_pretrained_collision_online", "joint_frozen")
SEEDS = (11, 23, 37, 53, 71)


def check(valid, context):
    if not valid:
        raise ValueError(context)


def verified(path, digest):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == digest, path)
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def paired_results(folder):
    path = folder / "paired_results.json"
    hashes = json.loads((ARCHIVE / "completion.json").read_bytes())["artifacts"]
    return verified(path, hashes[path.relative_to(ROOT).as_posix()])


def read_curves(platform, size, tasks):
    path = ARCHIVE / "comparative_evaluation" / platform
    d = paired_results(path)
    budget = size // 10
    check(d["metrics"][:2] == ["c_budget", "discovery_auc"] and d["seeds"] == list(SEEDS), path)
    check(len(d["targets"]) * len(d["scenes"]) == tasks, path)
    curves, prefixes = {}, {}
    for item in d["receipts"]:
        arm = item["method"]
        if item["experiment"] != "discovery" or arm not in ARMS:
            continue
        file = ROOT / item["file"]
        result = verified(file, item["sha256"])
        spec = result["specification"]
        t, s, seed = spec["target"], spec["scene"], spec["seed"]
        key = t, s, seed, arm
        check(key not in curves and spec["mode"] == arm and spec["platform"] == platform
              and spec["experiment"] == "discovery" and spec["budget"] == budget, file)
        ledger = json.loads(gzip.decompress(file.with_name(arm + "_ledger.json.gz").read_bytes()))
        paid = ledger["query_ledger"]
        raw = json.dumps(paid, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        check(ledger["status"] == "complete" and ledger["specification"]["task"] == spec
              and hashlib.sha256(raw).hexdigest() == result["paid_feedback_hash"]
              == item["paid_feedback_hash"] == ledger["paid_feedback_hash"], file)
        order = [q["index"] for q in paid]
        queries = result["result"]["queries"]
        check(len(order) == len(set(order)) == len(queries) == budget and min(order) >= 0
              and max(order) < size and order == result["result"]["selected_indices"]
              and order[:20] == spec["initial"], file)
        # Collision-only arms deliberately omit RSS. Timing fields vary across runs.
        pair = spec["bank"], [(q["index"], q["scenario_id"], q["feedback"]["collision"])
                              for q in paid[:20]]
        check(prefixes.setdefault(key[:3], pair) == pair, file)
        curve, hits = [], 0
        for i, q in enumerate(paid):
            check(q["call"] == i + 1 and q["status"] == "complete"
                  and q["feedback"] == queries[i]["feedback"] and q["index"] == queries[i]["index"], file)
            hits += int(q["feedback"]["collision"])
            curve.append(hits)
        a, b = d["targets"].index(t), d["scenes"].index(s)
        recorded = d["task_metrics"][a][b][SEEDS.index(seed)][d["methods"].index(arm)]
        metrics = result["metrics"]
        check(recorded[:2] == [hits, mean(curve)] and metrics["candidate_count"] == size
              and metrics["candidate_collisions"] == d["native_collisions"][s + "/" + t]
              and metrics["curve"] == curve, file)
        curves[key] = curve
    check(set(curves) == set(product(d["targets"], d["scenes"], SEEDS, ARMS)), path)
    return d, curves


def summarize(platform, size, tasks):
    d, curves = read_curves(platform, size, tasks)
    print(platform, len(curves), "receipts", "budget", size // 10)
    groups = {}
    for i, t in enumerate(d["targets"]):
        for j, s in enumerate(d["scenes"]):
            n = d["native_collisions"][s + "/" + t]
            tags = ["all", "zero" if n == 0 else "low" if n * 10 < size else "other", s]
            if d["sparse_mask"][i][j]:
                tags.append("RSS mask")
            if platform == "highway":
                # experiments/joint_likelihood/highway.py, IN_FAMILY and CROSS_ARCHITECTURE
                tags.append("in family" if t.startswith("target_") else "public")
            for seed in SEEDS:
                h, gp, binary, offline, frozen = [curves[t, s, seed, m] for m in ARMS]
                upper = min(n, h[19] + len(h) - 20)
                check(upper >= max(h[-1], gp[-1]), (t, s, seed))
                row = dict(H=h[-1], GP=gp[-1], D=h[-1]-gp[-1], D50=h[49]-gp[49],
                           AUC=mean(h)-mean(gp), room_H=upper-h[-1], room_GP=upper-gp[-1],
                           vs_binary=h[-1]-binary[-1], vs_offline=h[-1]-offline[-1],
                           vs_frozen=h[-1]-frozen[-1], zero20=int(h[19] == 0),
                           d_recall_pp=100*(h[-1]-gp[-1])/n if n else None)
                for tag in tags:
                    groups.setdefault(tag, {}).setdefault((t, s), []).append(row)
    for tag, cells in groups.items():
        # All tasks have five seeds. Compute the positive part only AFTER averaging seeds.
        means = [{k: mean(r[k] for r in rows) if v is not None else None
                  for k, v in rows[0].items()} for rows in cells.values()]
        diffs = [r["D"] for r in means]
        recall = [r["d_recall_pp"] for r in means if r["d_recall_pp"] is not None]
        print(tag, len(cells), "W/T/L", sum(x > 0 for x in diffs), diffs.count(0),
              sum(x < 0 for x in diffs), "loss", round(mean(max(-x, 0) for x in diffs), 4),
              " ".join(f"{k}={mean(r[k] for r in means):.4f}" for k in means[0] if k != "d_recall_pp"),
              "d_recall_pp", round(mean(recall), 4) if recall else None, "defined", len(recall))


def regression():
    """Reuse the published weighting for the separate, post hoc nonempty-new subset."""
    report = paired_results(ARCHIVE / "fixed_suite_regression")
    updated = [r for r in report["rows"] if r["checkpoint_changed"]]
    new = [r for r in updated if r["metrics"]["unified"]["new_collisions"]]
    for sample, rows in (("updated", updated), ("with new collisions", new)):
        for ref in ("sdc_scissor", "two_stage"):
            values = contrasts(rows, ref)["metrics"]
            if sample == "updated":
                check(values == report["groups"]["updated"]["contrasts"][ref]["metrics"], ref)
            print(sample, ref, "tasks/policies", values["q90"]["paired_tasks"],
                  values["q90"]["paired_policies"], "dQ90", values["q90"]["mean_delta"],
                  "dNew100", values["new_in_first_100"]["mean_delta"])


if __name__ == "__main__":
    summarize("highway", 2000, 48)
    summarize("metadrive", 1000, 24)
    regression()
