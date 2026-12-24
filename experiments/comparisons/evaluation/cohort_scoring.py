"""Score seed-11 unified replays on the archived, exactly paired feedback splits."""

import numpy as np

from experiments.comparisons.evaluation.replay import EXPERIMENTS, OUTPUT, cohort, paid_directory
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.comparisons.joint_likelihood.highway import IN_FAMILY, bank_for, collision_labels
from experiments.paired_statistics import json_ready, paired_summary
from experiments.resume import paid_feedback_hash
from experiments.storage import read_json, write_json

METHODS = ("unified", "joint", "target_only_fair_joint", "pooled_history")
METRICS = ("c_budget", "discovery_auc", "few_shot_nll", "prior_nll", "sparse_nll",
           "sparse_recall", "decision_s_per_query")
SNAPSHOTS = ("nll", "brier", "recall")
PAIR_KEYS = ("platform", "scene", "target", "seed", "experiment", "bank", "budget",
             "initial", "checkpoints", "query_order")
REGIONS = ("all_eight_in_family", "mixed_in_family", "none_in_family")
ONLINE_MC = "online_mc_ppo"


def paired_runs(platform, scene, target, seed, experiment, methods=METHODS, model_versions=None,
                *, unified_directory=paid_directory):
    runs = {}
    for method in methods:
        if method in ("unified", "unified_collision_only"):
            mode = "joint" if method == "unified" else "collision_only"
            directory = unified_directory(platform, scene, target, seed, experiment, mode)
        else:
            mode = method
            directory = ev.ROOTS[platform] / "paid" / experiment / scene / target / f"seed_{seed}"
        saved = read_json(directory / f"{mode}.json.gz")
        spec = saved["specification"]
        if tuple(spec[k] for k in ("platform", "scene", "target", "seed", "experiment", "mode")) != (
                platform, scene, target, seed, experiment, mode):
            raise ValueError(f"Result belongs to another task at {directory}/{mode}")
        if method.startswith("unified"):
            weight = 0.1 if mode == "joint" else 0.0
            expected_settings = dict(joint_online=mode == "joint", lambda_r=weight, lambda_w=weight,
                                     raw_steps=10, ucb=True, update_source_weights=True)
            if (spec["source_model"] != spec["target_model"] or spec["settings"] != expected_settings
                    or (model_versions is not None and spec["target_model"] != model_versions[scene, mode])):
                raise ValueError(f"Single-model checkpoint or settings differ at {directory}/{mode}")
        order = saved["result"]["selected_indices"]
        receipt = read_json(directory / f"{mode}_ledger.json.gz")
        records = receipt["query_ledger"]
        if (receipt["status"] != "complete" or receipt["specification"]["task"] != spec
                or receipt["paid_feedback_hash"] != saved["paid_feedback_hash"]
                or paid_feedback_hash(records) != saved["paid_feedback_hash"]
                or [r["index"] for r in records] != order
                or [r["feedback"] for r in records] != [q["feedback"] for q in saved["result"]["queries"]]):
            raise ValueError(f"Archived receipt disagrees with the result in {directory}/{mode}")
        if (saved["new_physical_calls"] or len(set(order)) != ev.BUDGET[platform]
                or len(order) != ev.BUDGET[platform] or order[:ev.INIT] != spec["initial"]
                or (experiment == "prediction" and order != spec["query_order"])):
            raise ValueError(f"Invalid paid sequence in {directory}/{mode}")
        runs[method] = saved
    reference = runs["joint"]["specification"]
    if any(run["specification"][key] != reference[key] for run in runs.values() for key in PAIR_KEYS):
        raise ValueError(f"Unpaired bank or common prefix at {platform}/{scene}/{target}/{seed}")
    if any(runs["unified"]["specification"].get(key) != reference.get(key) for key in (
            "target_model", "margin_scale", "settings", "training_contract", "selector_sha256", "source_ancestry")):
        raise ValueError(f"Unified and two-stage joint runs differ beyond the prior encoder at {directory}")
    return runs


def summarize(values, targets, methods, lower):
    comparisons = {}
    for index, reference in enumerate(methods[1:], start=1):
        pair = np.take(values, (0, index), axis=3)
        summary = paired_summary(pair, ads_ids=targets, ads_families=targets, methods=(methods[0], reference),
                                 baseline=reference, lower_better=lower)
        comparisons[reference] = {key: v[0] for key, v in summary["paired"].items()
                                  if key not in ("ads_gain", "valid_scenes_per_ads")}
        comparisons[reference]["ads_gain"] = summary["paired"]["ads_gain"][:, 0]
    return comparisons


def region_masks(scene):
    banks = [bank_for(scene, target) for target in IN_FAMILY]
    candidates = banks[0].candidates
    if any(bank.candidates != candidates for bank in banks[1:]):
        raise ValueError(f"HighwayEnv banks disagree on the regional candidate order for {scene}")
    labels = [collision_labels(bank) for bank in banks]
    agreement = np.sum(labels, axis=0)
    return (agreement == len(IN_FAMILY), (agreement > 0) & (agreement < len(IN_FAMILY)), agreement == 0)


def regional_calibration(prediction, labels, masks):
    holdout = np.ones(len(labels), dtype=bool)
    holdout[prediction["specification"]["query_order"]] = False
    rows = []
    for snapshot in prediction["result"]["prediction_snapshots"]:
        k = snapshot["paid_queries"]
        if k not in ev.CHECKPOINTS:
            continue
        probabilities = np.asarray(snapshot["probabilities"])
        for region, mask in zip(REGIONS, masks, strict=True):
            use = mask & holdout
            y = labels[use]
            p = np.clip(probabilities[use], 1e-12, 1 - 1e-12)
            rows.append({"k": k, "region": region, "n": len(y), "collisions": int(y.sum()),
                         "mean_probability": float(p.mean()) if len(p) else None,
                         "nll": float(-np.where(y, np.log(p), np.log1p(-p)).mean()) if len(p) else None})
    return rows


def score_platform(platform, seeds, methods, *, model_versions=None, targets=None,
                   unified_directory=paid_directory):
    targets = cohort(platform) if targets is None else targets
    scenes = ev.SCENES[platform]
    shape = (len(targets), len(scenes), len(seeds), len(methods))
    values = np.full((*shape, len(METRICS)), np.nan)
    snapshots = np.full((*shape, len(ev.CHECKPOINTS), len(SNAPSHOTS)), np.nan)
    sparse = np.zeros(shape[:2], dtype=bool)
    cases = []
    resources = []
    recall = "recall_100" if platform == "highway" else "recall_50"
    for j, scene in enumerate(scenes):
        masks = region_masks(scene) if platform == "highway" else None
        if masks is not None:
            case_labels = np.asarray(collision_labels(bank_for(scene, ONLINE_MC)), dtype=bool)
        for i, target in enumerate(targets):
            for k, seed in enumerate(seeds):
                active, prediction = [paired_runs(platform, scene, target, seed, e, methods, model_versions,
                                                  unified_directory=unified_directory)
                                      for e in EXPERIMENTS]
                for m, method in enumerate(methods):
                    d = active[method]["metrics"]
                    ref = active["joint"]["metrics"]
                    if any(d[key] != ref[key] for key in ("candidate_count", "candidate_collisions")):
                        raise ValueError("Different prevalence for paired methods")
                    sparse[i, j] = d["candidate_collisions"] < 0.1 * d["candidate_count"]
                    preds = prediction[method]["metrics"]["predictions"]
                    rows = np.asarray([[preds[str(n)][metric] for metric in ("nll", "brier", recall)]
                                       for n in ev.CHECKPOINTS], dtype=float)
                    snapshots[i, j, k, m] = rows
                    nll = rows[1:, 0].mean()
                    values[i, j, k, m] = (d["c_budget"], d["discovery_auc"], nll, rows[0, 0],
                                           nll if sparse[i, j] else np.nan,
                                           rows[1:, 2].mean() if sparse[i, j] else np.nan,
                                           d["decision_s"] / ev.BUDGET[platform])
                    if model_versions is not None:
                        resources.append({"target": target, "scene": scene, "seed": seed, "method": method,
                                          "decision_s": d["decision_s"],
                                          "equivalent_execution_s": d["equivalent_execution_s"], **d["resources"]})
                    if platform == "highway" and target == ONLINE_MC:
                        order = active[method]["result"]["selected_indices"]
                        hits = np.diff(d["curve"], prepend=0).astype(bool)
                        regions = [int(np.sum(hits & mask[order])) for mask in masks]
                        if sum(regions) != d["c_budget"] or not np.array_equal(hits, case_labels[order]):
                            raise ValueError("Regional counts disagree with the discovery ledger")
                        case = {"scene": scene, "seed": seed, "method": method,
                                "region_collisions": dict(zip(REGIONS, regions)),
                                "region_holdout": regional_calibration(prediction[method], case_labels, masks)}
                        if scene == "cut_in_onset":
                            step = order.index(861) if 861 in order else None
                            if step is not None and not hits[step]:
                                raise ValueError("Case 861 was selected without a collision")
                            case["case_861_paid_step"] = None if step is None else step + 1
                        cases.append(case)
    groups = {"all": np.ones(len(targets), dtype=bool)}
    if platform == "highway":
        groups["in_family"] = np.array([t in IN_FAMILY for t in targets])
        groups["cross_architecture"] = ~groups["in_family"]
    strata = {}
    for scope, mask in groups.items():
        ads = np.asarray(targets)[mask].tolist()
        strata[scope] = summarize(values[mask], ads, methods, (False, False, True, True, True, False, True))
        strata[scope + "_checkpoints"] = summarize(snapshots[mask], ads, methods, (True, True, False))
    strata["sparse"] = summarize(np.where(sparse[:, :, None, None, None], values, np.nan), targets,
                                 methods, (False, False, True, True, True, False, True))
    strata["sparse_checkpoints"] = summarize(np.where(sparse[:, :, None, None, None, None], snapshots, np.nan),
                                             targets, methods, (True, True, False))
    return json_ready({"targets": targets, "scenes": scenes, "seeds": seeds, "methods": methods,
                       "metrics": METRICS, "checkpoints": ev.CHECKPOINTS, "checkpoint_metrics": SNAPSHOTS,
                       "bootstrap": {"unit": "ADS", "replicates": 10000, "seed": 1301,
                                     "interval": "pointwise percentile 95%"},
                       "task_metrics": values, "task_checkpoints": snapshots, "sparse_mask": sparse,
                       "positive_gain": "improvement in the stated metric direction",
                       "strata": strata, "online_mc_ppo": cases,
                       **({"discovery_resources": resources} if resources else {})})


def difference(row, index):
    a, b = row["method_mean"][index], row["reference_mean"][index]
    if a is None or b is None:
        return "未定义"
    delta = a - b
    return f"{delta:+.5f}"


def gate_evidence(reports):
    checks = {}
    for platform, threshold in (("highway", -2.0), ("metadrive", -1.0)):
        report = reports[platform]
        row = report["strata"]["all"]["joint"]
        delta = {m: a - b for m, a, b in zip(METRICS, row["method_mean"], row["reference_mean"], strict=True)}
        checks[platform] = {"delta": delta, "discovery_floor": threshold,
                            "discovery_pass": delta["c_budget"] >= threshold,
                            "all_three_nll_improve": all(delta[m] <= 0 for m in
                                                         ("few_shot_nll", "prior_nll", "sparse_nll"))}
    # The protocol gives no numerical margin for a small NLL increase.
    # A decrease in all three losses resolves U1 without choosing such a margin.
    if not all(row["discovery_pass"] for row in checks.values()):
        decision = "stop"
    elif all(row["all_three_nll_improve"] for row in checks.values()):
        decision = "advance"
    else:
        decision = "review_nll"
    return {"gate": "U1", "decision": decision, "checks": checks, "seeds": [11],
            "completed_replays": sum(len(r["targets"]) * len(r["scenes"]) * len(EXPERIMENTS)
                                     for r in reports.values()),
            "new_physical_calls": 0, "models_retrained": 0, "blind_target_accessed": False}


def report_markdown(reports):
    labels = {"joint": "Two-Stage", "target_only_fair_joint": "Target-only GP (Fair Joint)",
              "pooled_history": "Pooled GP"}
    scopes = {"all": "全量", "in_family": "同范式", "cross_architecture": "跨架构", "sparse": "稀疏"}
    lines = ["# 单模型单种子配对结果", "",
             "种子为 11。表中差值均为 HRT-JF 减对照。发现数、Discovery AUC 和召回越高越好，"
             "NLL 与 Brier 越低越好。先在同一 ADS 内对场景等权，再对 ADS 等权。稀疏任务的封存碰撞率低于 10%。",
             "", "少反馈 NLL 和稀疏召回取 K = 5、10、20、50 的均值。K = 0 与各少反馈检查点共用固定留出集。"
             "Discovery AUC 是逐查询累计碰撞数的预算内均值。", ""]
    gate = gate_evidence(reports)
    if gate["decision"] == "advance":
        lines.extend(["**Gate U1 通过。** 两个平台的平均发现数差值均高于各自容忍下界"
                      "（HighwayEnv −2.0，MetaDrive −1.0），全量少反馈、零反馈先验及稀疏任务的 NLL 均下降。"
                      "双平台五种子确认需另行授权。[裁决凭据](gate.json)", ""])
    for platform, report in reports.items():
        name = "HighwayEnv" if platform == "highway" else "MetaDrive"
        top = 100 if platform == "highway" else 50
        lines.extend([f"## {name}", "",
                      f"{len(report['targets'])} 个 ADS，{len(report['scenes'])} 个场景，"
                      f"预算 {ev.BUDGET[platform]}，{int(np.sum(report['sparse_mask']))} 项稀疏任务。", "",
                      "| 范围 | 对照 | ΔC(B) ↑ | ΔAUC ↑ | Δ少反馈 NLL ↓ | Δ先验 NLL ↓ |"
                      f" Δ稀疏 NLL ↓ | Δ稀疏 Recall@{top} ↑ |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for scope, title in scopes.items():
            for method, row in report["strata"].get(scope, {}).items():
                metrics = " | ".join(difference(row, n) for n in range(6))
                lines.append(f"| {title} | {labels[method]} | {metrics} |")
        lines.extend(["", "| 范围 | K | 对照 | ΔNLL ↓ | ΔBrier ↓ | ΔRecall ↑ |",
                      "|---|---:|---|---:|---:|---:|"])
        for scope, title in scopes.items():
            for method, row in report["strata"].get(scope + "_checkpoints", {}).items():
                for k, count in enumerate(report["checkpoints"]):
                    sub = {key: row[key][k] for key in ("method_mean", "reference_mean")}
                    metrics = " | ".join(difference(sub, n) for n in range(3))
                    lines.append(f"| {title} | {count} | {labels[method]} | {metrics} |")
        lines.extend(["", f"[逐任务数据、配对区间与有效样本数]({platform}.json)", ""])
    lines.extend(["## OnlineMC PPO 切入案例 #861", "",
                  "| 方法 | 确认碰撞的付费查询序号 | 八个同范式 ADS 均碰撞区 | 部分碰撞区 | 均安全区 |",
                  "|---|---:|---:|---:|---:|"])
    for row in reports["highway"]["online_mc_ppo"]:
        if "case_861_paid_step" in row:
            counts = " | ".join(str(row["region_collisions"][key]) for key in REGIONS)
            step = row["case_861_paid_step"] or "预算内未查询"
            lines.append(f"| {labels.get(row['method'], 'HRT-JF')} | {step} | {counts} |")
    lines.extend(["", "区域列为该方法在切入场景 200 次查询中发现的碰撞数，"
                  "完整四场景区域统计及留出区域校准见 HighwayEnv 数据文件。", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    reports = {}
    for platform in ev.SCENES:
        reports[platform] = score_platform(platform, (11,), METHODS)
        write_json(OUTPUT / "single_seed_probe" / f"{platform}.json", reports[platform])
    (OUTPUT / "single_seed_probe/paired_results.md").write_text(report_markdown(reports), encoding="utf-8")
    write_json(OUTPUT / "single_seed_probe/gate.json", gate_evidence(reports))
