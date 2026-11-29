"""Recompute paired MetaDrive results from the physical banks and paid ledgers."""

import hashlib
import math

import numpy as np
import torch
from scipy.special import expit

from experiments.history import build_source
from experiments.k_shot import prediction_metrics, split_candidates, validate_result
from experiments.metadrive_transfer.evaluate import (
    BUDGET, CHECKPOINTS, COLLISION_METHODS, DISCOVERY, INITIAL, MODEL_NAMES, PREDICTION, SEED, SETTINGS,
    bank_feedback, histories, model_dependencies, physical_feedback, public_candidates,
)
from experiments.metadrive_transfer.physical import DESIGN
from experiments.metadrive_transfer.qualification import ROOT
from experiments.metadrive_transfer.scene_design import validate_design
from experiments.metadrive_transfer.scenes import MAPS
from experiments.storage import read_json, write_json
from testing_methods.common.classification import NODES, WEIGHTS
from testing_methods.history_transfer.shared_private import SharedPrivateKernel
from testing_methods.history_transfer.training import load_model

SUMMARY = ROOT / "reports/summary.json"
COMPARATORS = ("target_only", "pooled_history", "global_weighting")
PREDICTION_METRICS = ("nll", "brier", "recall_50", "auroc", "auprc_ap", "ece")
DISCOVERY_METRICS = ("c100", "discovery_auc", "c50")
LOWER_IS_BETTER = {"nll", "brier", "ece"}


def verify_method(result, protocol):
    method = protocol["method"]
    if method in ("random", "static_prior"):
        return
    if method == "pooled_history":
        if (result["fit_settings"] != SETTINGS.pooled.to_dict() or result["inference_backend"] != "grouped"
                or result["historical_count"] != 1200 or result["resources"]["device"] != "cuda"):
            raise ValueError("Pooled GP differs from its registered fit, history or device")
        return
    collision_only = method in COLLISION_METHODS
    method = COLLISION_METHODS.get(method, method)
    factors = protocol.get("factors", ())
    local = method in ("local_reliability", "ours") or "spatial" in factors
    kernel = "CollisionOnlyKernel" if collision_only else "SharedPrivateKernel"
    if (result["online_settings"] != SETTINGS.online.to_dict() or result["response_kernel"] != kernel
            or result["resources"]["device"] != "cpu"
            or result["feedback_used"] != ("collision" if collision_only else "joint")
            or result["local_reliability"] != local or not result["target_feedback_updates"]
            or result["source_weight_updates"] != (method not in ("target_only", "frozen_weights"))
            or result.get("uncertainty_acquisition", False) != (method == "ours" or "ucb" in factors)):
        raise ValueError(f"Selector differs from the registered method {method}")
    if collision_only:
        for snapshot in result["prediction_snapshots"]:
            for name in ("target_parameters", "physical_parameters"):
                parameters = snapshot.get(name)
                if parameters and parameters["raw_correlation"] != 0:
                    raise ValueError("Collision-only adaptation changed the zero coupling parameter")


def verify_ledger(saved, candidates, bank, digests, fingerprint, initial, protocol):
    result, ledger = saved["result"], saved["ledger"]
    indices = result["selected_indices"]
    if (saved["block_sha256"] != digests or saved["design_sha256"] != fingerprint
            or saved["seed"] != SEED or saved.get("protocol") != protocol
            or indices[:INITIAL] != initial or len(indices) != BUDGET or len(set(indices)) != BUDGET
            or any(type(i) is not int or not 0 <= i < len(candidates) for i in indices)
            or len(indices) != len(ledger) or len(indices) != len(result["queries"])):
        raise ValueError("Ledger identity, budget or paid prefix differs from the frozen protocol")
    verify_method(result, protocol)
    collision_only = protocol.get("feedback_mode") == "collision"
    for step, (i, entry, query) in enumerate(zip(indices, ledger, result["queries"], strict=True), start=1):
        feedback = entry["feedback"]
        expected = bank_feedback(candidates[i], bank[i], collision_only).feedback.to_dict()
        expected["safety"]["violations"] = list(expected["safety"]["violations"])
        if (entry["index"] != i or entry["call"] != step or entry["status"] != "complete"
                or entry["account"] != "target"
                or entry["purpose"] != ("initial" if step <= INITIAL else "target")
                or query["query"] != step or query["index"] != i or query["feedback"] != feedback
                or feedback != expected):
            raise ValueError("Paid feedback differs from the archived physical record or disclosure mode")
        if "prequery_acquisition" in query:
            w = np.array(query["prequery_component_weights"])
            p = np.array(query["prequery_component_probabilities"])
            v = np.array(query["prequery_component_epistemic_variances"])
            mean = float(w @ p)
            sigma = math.sqrt(max(0, float(w @ (v + (p - mean) ** 2))))
            if (abs(w.sum() - 1) > 1e-12 or abs(mean - query["prequery_probability"]) > 1e-12
                    or abs(sigma - query["prequery_epistemic_standard_deviation"]) > 1e-12
                    or abs(mean + query["risk_beta"] * sigma - query["prequery_acquisition"]) > 1e-12):
                raise ValueError("Mixture probability or Risk-UCB fails independent recomputation")
    return result


def audit_rank_metrics(ranked, probabilities, labels):
    positives = sum(labels[i] for i in ranked)
    negatives = len(ranked) - positives
    if not positives:
        return None, None
    true_count, false_count, correct_pairs, weighted_precision = 0, 0, 0.0, 0.0
    start = 0
    while start < len(ranked):
        end = start + 1
        while end < len(ranked) and probabilities[ranked[end]] == probabilities[ranked[start]]:
            end += 1
        true_in_tie = sum(labels[i] for i in ranked[start:end])
        false_in_tie = end - start - true_in_tie
        correct_pairs += true_in_tie * (negatives - false_count - false_in_tie / 2)
        true_count += true_in_tie
        false_count += false_in_tie
        weighted_precision += true_in_tie * true_count / end
        start = end
    return correct_pairs / (positives * negatives) if negatives else None, weighted_precision / positives


def evaluate_prediction(result, split, labels):
    validate_result(result, split, checkpoints=CHECKPOINTS)
    metrics = []
    ids, indices = split["candidate_ids"], split["evaluation_indices"]
    for snapshot in result["prediction_snapshots"]:
        probabilities = snapshot["probabilities"]
        measures, calibration = prediction_metrics(probabilities, labels, ids, indices, top=(50,))
        bounded = [min(1 - 1e-12, max(1e-12, probabilities[i])) for i in indices]
        nll = math.fsum(-math.log(p if labels[i] else 1 - p)
                        for i, p in zip(indices, bounded, strict=True)) / len(indices)
        brier = math.fsum((probabilities[i] - bool(labels[i])) ** 2 for i in indices) / len(indices)
        residuals = [[] for _ in range(10)]
        for i in indices:
            p = probabilities[i]
            residuals[min(9, int(p * 10))].append(p - bool(labels[i]))
        ece = math.fsum(abs(math.fsum(values)) for values in residuals) / len(indices)
        ranked = sorted(indices, key=lambda i: (-probabilities[i], ids[i]))
        auroc, average_precision = audit_rank_metrics(ranked, probabilities, labels)
        positives = int(sum(labels[i] for i in indices))
        hits_at_50 = int(sum(labels[i] for i in ranked[:50]))
        recall_at_50 = hits_at_50 / positives if positives else None
        errors = (abs(nll - measures["nll"]), abs(brier - measures["brier"]), abs(ece - measures["ece"]))
        rank_metrics = zip((auroc, average_precision), (measures["auroc"], measures["auprc_ap"]), strict=True)
        if (max(errors) > 1e-12 or hits_at_50 != measures["top_50_hits"]
                or positives != measures["evaluation_collisions"] or recall_at_50 != measures["recall_50"]
                or any(a != b if a is None or b is None else abs(a - b) > 1e-12 for a, b in rank_metrics)):
            raise ValueError("Independent prediction metrics disagree")
        metrics.append({"paid_queries": snapshot["paid_queries"], **measures, "calibration": calibration})
    return metrics


def evaluate_discovery(result, labels, masks):
    indices = result["selected_indices"]
    hits = labels[indices]
    curve = np.cumsum(hits)
    area = float(curve.mean())
    independent_area = sum(BUDGET - rank for rank, i in enumerate(indices) if labels[i]) / BUDGET
    if area != independent_area or curve[-1] != sum(bool(q["feedback"]["collision"]) for q in result["queries"]):
        raise ValueError("Independent discovery counts disagree")
    successful = np.asarray(indices)[hits]
    selector_wall_s = result["resources"]["wall_s"]
    if not math.isfinite(selector_wall_s) or selector_wall_s < 0:
        raise ValueError("Invalid selector wall-clock time")
    return {"curve": curve.tolist(), "c100": int(curve[-1]), "c50": int(curve[49]),
            "discovery_auc": area,
            "regional_counts": {name: int(mask[successful].sum()) for name, mask in masks.items()},
            "mean_decision_s": selector_wall_s / len(indices),
            "resources": result["resources"]}


def prediction_average(rows, metric):
    values = [r[metric] for r in rows if r["paid_queries"] in (5, 10, 20, 50) and r[metric] is not None]
    return float(np.mean(values)) if values else None


def paired(rows, experiment, metric, comparator, method="ours"):
    get = ((lambda r, name: prediction_average(r["prediction"][name], metric)) if experiment == "prediction"
           else (lambda r, name: r["discovery"][name][metric]))
    direction = -1 if metric in LOWER_IS_BETTER else 1
    values = []
    for row in rows:
        ours, reference = get(row, method), get(row, comparator)
        gain = None if ours is None or reference is None else direction * (ours - reference)
        values.append({"scene": row["scene"], "profile": row["profile"], "ours": ours,
                       "reference": reference, "gain": gain})
    gains = np.asarray([r["gain"] for r in values if r["gain"] is not None])
    for index in range(len(gains)):
        if abs(gains[index]) <= 1e-12:
            gains[index] = 0.0
    interval = None
    if len(gains):
        sample = np.random.default_rng(1301).choice(gains, size=(10000, len(gains)), replace=True)
        interval = np.quantile(sample.mean(axis=1), [0.025, 0.975]).tolist()
    return {"tasks": values, "defined": len(gains), "mean_gain": float(gains.mean()) if len(gains) else None,
            "wins": int((gains > 0).sum()), "ties": int((gains == 0).sum()), "losses": int((gains < 0).sum()),
            "task_bootstrap_reference_95pct": interval}


def comparisons(tasks):
    return {experiment: {metric: {method: paired(tasks, experiment, metric, method) for method in COMPARATORS}
                         for metric in metrics}
            for experiment, metrics in (("prediction", PREDICTION_METRICS), ("discovery", DISCOVERY_METRICS))}


def regional_comparison(tasks):
    summary = {}
    for region in tasks[0]["regional_population"]:
        population = [task["regional_population"][region] for task in tasks]
        ours = [task["discovery"]["ours"]["regional_counts"][region] for task in tasks]
        global_weighting = [task["discovery"]["global_weighting"]["regional_counts"][region] for task in tasks]
        summary[region] = {"candidate_count": sum(row["size"] for row in population),
                           "collisions_available": sum(row["collisions"] for row in population),
                           "ours_discoveries": sum(ours), "global_weighting_discoveries": sum(global_weighting),
                           "mean_gain": float(np.mean(np.subtract(ours, global_weighting)))}
    return summary


def verify_historical_prior(scene, design, fingerprint, model_dir):
    prior = read_json(ROOT / "reports" / f"{scene}_prior.json")
    cache = model_dir / "candidate_prior.npz"
    if not cache.is_file():
        raise ValueError(f"Missing selector prior cache for {scene}")
    archives = histories(scene, design, fingerprint)
    candidates = public_candidates(scene, design["coordinates"][scene]["target"])
    model, _ = load_model(model_dir / MODEL_NAMES[1], kernel_type=SharedPrivateKernel)
    cached = build_source(model, archives, candidates, cache_path=cache)
    rebuilt = build_source(model, archives, candidates)
    if (prior["source_ids"] != rebuilt["names"] or cached["names"] != rebuilt["names"]
            or prior["candidate_ids"] != [case.scenario_id for case in candidates]
            or any(cached[key].shape != rebuilt[key].shape
                   or not np.allclose(cached[key], rebuilt[key], atol=1e-12, rtol=1e-12)
                   for key in ("means", "blocks", "weights"))):
        raise ValueError(f"Selector prior does not match the frozen historical data for {scene}")

    mean = rebuilt["means"][:, :, 0]
    variance = np.maximum(rebuilt["blocks"][:, :, 0, 0], 1e-12)
    probabilities = expit(mean[..., None] + np.sqrt(2 * variance)[..., None] * NODES) @ WEIGHTS
    archived = np.asarray(prior["probabilities"])
    if (archived.shape != probabilities.shape or not np.isfinite(archived).all()
            or not np.allclose(archived, probabilities, atol=1e-12, rtol=1e-12)):
        raise ValueError(f"Regional prior probabilities fail independent recomputation for {scene}")
    return archived


def publish_readme(summary):
    path = ROOT / "README.md"
    heading = "## 正式评估结果"
    original = path.read_text(encoding="utf-8") if path.exists() else "# MetaDrive 跨仿真器补充实验\n"
    lines = [heading, "", "12 个已登记任务均完成 M-E01 和 M-E02。配对差值为正表示 Ours method 在相应指标上更优。",
             "M-E01 的少反馈 NLL 平均取 K ∈ {5, 10, 20, 50}，M-E02 的 C(100) 是每任务 100 次查询发现的碰撞数。",
             "区间是任务级配对 bootstrap 的描述性参考区间。 [逐任务指标与独立复算](reports/summary.json)", "",
             "| 指标 | 对照方法 | 平均配对收益 | 95% 参考区间 | 胜 / 平 / 负 |",
             "|---|---|---:|---|---:|"]
    names = {"target_only": "Target-only GP", "pooled_history": "Pooled historical GP",
             "global_weighting": "Global weighting"}
    for experiment, metric, label in (("prediction", "nll", "少反馈 NLL ↓"),
                                       ("discovery", "c100", "C(100) ↑"),
                                       ("discovery", "discovery_auc", "发现 AUC ↑")):
        for comparator in COMPARATORS:
            row = summary["paired_comparisons"][experiment][metric][comparator]
            low, high = row["task_bootstrap_reference_95pct"]
            lines.append(f"| {label} | {names[comparator]} | {row['mean_gain']:+.4f} | "
                         f"[{low:+.4f}, {high:+.4f}] | {row['wins']} / {row['ties']} / {row['losses']} |")
    lines.extend(["", "| 目标 ADS | 相对 Global weighting 的少反馈 NLL 收益 | 相对 Global weighting 的 C(100) 收益 |",
                  "|---|---:|---:|"])
    for profile, group in summary["by_target_architecture"].items():
        values = group["paired_comparisons"]
        nll = values["prediction"]["nll"]["global_weighting"]["mean_gain"]
        found = values["discovery"]["c100"]["global_weighting"]["mean_gain"]
        lines.append(f"| `{profile}` | {nll:+.4f} | {found:+.2f} |")
    lines.extend(["", "| 历史先验分区 | 目标库碰撞数 | Ours method 发现数 | Global weighting 发现数 |",
                  "|---|---:|---:|---:|"])
    regions = {"common_historical_high": "共识高风险", "historical_disagreement": "历史分歧",
               "common_historical_low": "共识低风险"}
    for region, row in summary["regional_comparison"].items():
        lines.append(f"| {regions[region]} | {row['collisions_available']} | {row['ours_discoveries']} | "
                     f"{row['global_weighting_discoveries']} |")
    path.write_text(original.split(heading, 1)[0].rstrip() + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def report(*, publish=True):
    torch.set_num_threads(1)
    design = read_json(DESIGN)
    validate_design(design)
    fingerprint = hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    analyses, physical = [], []
    for scene in MAPS:
        model_dir = ROOT / "models" / scene
        model_sha256 = {name: hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
                        for name in MODEL_NAMES}
        hist_probs = verify_historical_prior(scene, design, fingerprint, model_dir)
        high = hist_probs >= np.quantile(hist_probs, 0.75, axis=1)[:, None]
        masks = {"common_historical_high": high.all(axis=0), "historical_disagreement": high.any(axis=0) & ~high.all(axis=0),
                 "common_historical_low": ~high.any(axis=0)}
        for split in ("history", "target"):
            coordinates = design["coordinates"][scene][split]
            for profile in design["roster"][split]:
                candidates, rows, digests, resources = physical_feedback(scene, profile, split, coordinates, fingerprint)
                labels = np.array([r["crash_vehicle"] for r in rows], dtype=bool)
                physical.append({"role": split, "scene": scene, "profile": profile, "records": len(rows),
                                 "collisions": int(labels.sum()), "out_of_road": sum(r["out_of_road"] for r in rows),
                                 "truncated": sum(r["truncated"] for r in rows),
                                 "traffic_route_errors": sum(r["traffic_left_road"] for r in rows),
                                 "native_simulated_s": sum(r["steps"] for r in rows) / 10,
                                 "physical_wall_s": sum(r["wall_s"] for r in rows),
                                 "peak_cpu_bytes": max(r["sampled_peak_cpu_bytes"] for r in resources),
                                 "peak_gpu_bytes": max(r["peak_cuda_allocated_bytes"] for r in resources),
                                 "rss_maximum_error": max(r["rss_recompute_error"] for r in rows)})
                if split == "history":
                    continue
                partition = split_candidates(candidates, SEED, budget=BUDGET)
                task = {"profile": profile, "scene": scene, "prediction": {}, "discovery": {},
                        "regional_population": {k: {"size": int(mask.sum()), "collisions": int(labels[mask].sum())}
                                                for k, mask in masks.items()}}
                history_weights = {}
                history_weight_quantiles = {}
                for experiment, methods in (("prediction", PREDICTION), ("discovery", DISCOVERY)):
                    for method in methods:
                        saved = read_json(ROOT / "reports/paid" / experiment / scene / profile / f"{method}.json.gz")
                        protocol = {"experiment": experiment, "method": method, "budget": BUDGET, "initial": INITIAL,
                                    "model_sha256": model_dependencies(method, model_sha256),
                                    "settings": SETTINGS.to_dict()}
                        result = verify_ledger(saved, candidates, rows, digests, fingerprint,
                                               partition["query_order"][:INITIAL], protocol)
                        task[experiment][method] = (evaluate_prediction(result, partition, labels) if experiment == "prediction"
                                                    else evaluate_discovery(result, labels, masks))
                        if experiment == "discovery" and method in ("global_weighting", "local_reliability", "ours"):
                            k50 = next(s for s in result["prediction_snapshots"] if s["paid_queries"] == 50)
                            weights = np.asarray(k50["component_weights"])
                            spatial = method != "global_weighting"
                            expected_shape = (6, len(candidates)) if spatial else (6,)
                            if (weights.shape != expected_shape or not np.isfinite(weights).all()
                                    or np.any(weights < 0) or np.any(np.abs(weights.sum(axis=0) - 1) > 1e-12)):
                                raise ValueError("Invalid historical and target component weights")
                            if spatial and np.any(weights[-2:].sum(axis=0) < 0.05 - 1e-12):
                                raise ValueError("Local credibility snapshot violates the target weight floor")
                            mass = weights[:-2].sum(axis=0) if spatial else np.full(len(candidates), weights[:-2].sum())
                            history_weights[method] = {name: float(mass[mask].mean()) if mask.any() else None
                                                       for name, mask in masks.items()}
                            history_weight_quantiles[method] = {
                                name: np.quantile(mass[mask], (0.25, 0.5, 0.75)).tolist() if mask.any() else None
                                for name, mask in masks.items()
                            }
                task["regional_history_weight_by_method_at_50"] = history_weights
                task["regional_history_weight_quartiles_by_method_at_50"] = history_weight_quantiles
                analyses.append(task)
    architectures = {}
    for profile in design["roster"]["target"]:
        tasks = [task for task in analyses if task["profile"] == profile]
        architectures[profile] = {"paired_comparisons": comparisons(tasks), "regional_comparison": regional_comparison(tasks)}
    summary = {"roster": design["roster"], "design_sha256": fingerprint,
               "physical_count": sum(r["records"] for r in physical), "physical": physical,
               "tasks": analyses, "paired_comparisons": comparisons(analyses),
               "by_target_architecture": architectures, "regional_comparison": regional_comparison(analyses),
               "timing": {"mean_decision_s": "selector wall seconds per paid query, including ledger IPC and snapshots",
                          "physical_wall_s": "archived simulator execution wall seconds"},
               "statistics": {"target_ads": len(design["roster"]["target"]), "tasks": len(analyses),
                              "bootstrap_unit": "paired ADS-by-topology task", "seed": 1301, "replicates": 10000,
                              "interpretation": "descriptive reference intervals for these registered tasks"}}
    if publish:
        write_json(SUMMARY, summary)
        publish_readme(summary)
    print(summary["physical_count"], "audited executions and", len(analyses), "paid task comparisons", flush=True)
    return summary


if __name__ == "__main__":
    report()
