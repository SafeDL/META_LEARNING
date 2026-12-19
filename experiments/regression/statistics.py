"""Exact within-suite contrasts and descriptive policy ranges for the four E04 repair chains."""

from collections import defaultdict
from statistics import mean

METRICS = ("q90", "auc_500", "new_in_first_100")


def contrasts(rows, method):
    differences = []
    by_policy = defaultdict(list)
    for row in rows:
        if method not in row["metrics"]:
            continue
        ours, reference = row["metrics"]["unified"], row["metrics"][method]
        values = {key: None if ours[key] is None or reference[key] is None else ours[key] - reference[key]
                  for key in METRICS}
        differences.append({**{k: row[k] for k in ("policy", "scene", "version")}, "delta": values})
        by_policy[row["policy"]].append((row["scene"], values))
    policy_means = {}
    for policy, pairs in by_policy.items():
        policy_means[policy] = {}
        for metric in METRICS:
            by_scene = defaultdict(list)
            for scene, delta in pairs:
                if delta[metric] is not None:
                    by_scene[scene].append(delta[metric])
            policy_means[policy][metric] = mean(mean(v) for v in by_scene.values()) if by_scene else None
    summaries = {}
    for metric in METRICS:
        policy_values = [v[metric] for v in policy_means.values() if v[metric] is not None]
        task_values = [p["delta"][metric] for p in differences if p["delta"][metric] is not None]
        summaries[metric] = {"paired_tasks": len(task_values), "paired_policies": len(policy_values),
                             "mean_delta": mean(policy_values) if policy_values else None,
                             "policy_range": [min(policy_values), max(policy_values)] if policy_values else None,
                             "worse_tasks": sum(d > 0 if metric == "q90" else d < 0 for d in task_values)}
    return {"paired_tasks": len(differences), "paired_policies": len(policy_means),
            "policy_means": policy_means, "metrics": summaries, "task_deltas": differences}


def summarize(rows, policies, scenes, versions, external):
    expected = {(p, s, v) for p in policies for s in scenes for v in versions}
    ids = [(r["policy"], r["scene"], r["version"]) for r in rows]
    if len(ids) != len(expected) or set(ids) != expected:
        raise ValueError("The four-policy report requires each registered policy, scene and round exactly once")
    extras = ("global_weighting", "legacy_localrel", "two_stage")
    reused = {(r["policy"], r["scene"], r["version"]) for r in rows if r["reused_stage1"]}
    if reused != {("ppo", s, "R0") for s in ("car_following_braking_onset", "cut_in_onset")}:
        raise ValueError("The two registered smoke receipts must be present in the final matrix")
    for row in rows:
        methods = {"unified", *external}
        if row["policy"] != "continuous_sac":
            methods.update(extras)
        if set(row["metrics"]) != methods or set(row["receipts"]) != methods:
            raise ValueError("Missing or unexpected control for a registered suite")
    rows = sorted(rows, key=lambda r: (policies.index(r["policy"]), scenes.index(r["scene"]), versions.index(r["version"])))
    groups = {}
    for name, changed in (("all", None), ("updated", True), ("fixed", False)):
        paired = [r for r in rows if changed is None or r["checkpoint_changed"] == changed]
        groups[name] = {"tasks": len(paired), "policies": sorted({r["policy"] for r in paired}),
                        "contrasts": {m: contrasts(paired, m) for m in (*external, *extras)
                                      if any(m in r["metrics"] for r in paired)}}
    return {"scope": "Stage 4B fixed-suite ledger replay", "tasks": len(rows), "reused_stage1": len(reused),
            "new_unified_replays": len(rows) - len(reused),
            "new_sac_external_replays": sum(r["policy"] == "continuous_sac" for r in rows) * len(external),
            "new_physical_calls": 0, "models_retrained": 0,
            "suite_size": 2000, "termination": "later of Q90 and 500 paid queries",
            "delta": "HRT-JF minus comparator; lower Q90 and higher AUC@500 and new_in_first_100 are better",
            "aggregation": "equal rounds within scene, equal defined scenes within policy, equal policies",
            "range": "minimum and maximum of the observed policy means",
            "groups": groups, "rows": rows}


def markdown(report):
    lines = ["# 四策略固定套件复测", "",
             "四种策略分别在四个场景经历三次复测。每项任务的 2,000 个坐标固定，所有方法共用 20 次初始查询。",
             "达到 90% 当前碰撞召回且完成至少 500 次付费查询时结束。零碰撞套件的 Q90 与 AUC@500 记为未定义。",
             "", "表中差值为 HRT-JF 减对照。同一策略内先按场景平均各轮差值，再对有效场景和策略分别等权平均。",
             "方括号给出各策略均值的最小值与最大值。权重是否更新由相邻两版策略的检查点摘要判定。",
             "", "| 范围 | 对照 | 配对任务 | 策略 | ΔQ90 ↓ | ΔAUC@500 ↑ | Δ前100次新增碰撞 ↑ |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name, title in (("all", "全部"), ("updated", "权重更新"), ("fixed", "权重固定")):
        for method, comparison in report["groups"][name]["contrasts"].items():
            cells = []
            for metric in METRICS:
                values = comparison["metrics"][metric]
                if values["mean_delta"] is None:
                    cells.append("未定义")
                    continue
                low, high = values["policy_range"]
                digits = 4 if metric == "auc_500" else 2
                cells.append(f"{values['mean_delta']:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]")
            lines.append(f"| {title} | {method} | {comparison['paired_tasks']} | {comparison['paired_policies']} | "
                         + " | ".join(cells) + " |")
    lines.extend(["", "四项固定套件基线覆盖所有策略。Global weighting、Legacy LocalRel 与 Two-Stage 对照覆盖原三种策略。",
                  "逐策略、逐场景、逐轮的原始值、配对差值、较差任务数及账本身份见[结果矩阵](paired_results.json)。", ""])
    return "\n".join(lines)
