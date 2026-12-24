"""Adjudicate Gate U2 from both platforms' paired five-seed receipts."""

import numpy as np

from experiments.comparisons.diagnostics.timing import validate_timing
from experiments.comparisons.evaluation.cohort_scoring import (
    METHODS,
    METRICS,
    SNAPSHOTS,
    score_platform,
)
from experiments.comparisons.evaluation.replay import (
    EXPERIMENTS,
    OUTPUT,
    PHASE_DIRECTORIES,
    cohort,
    load_base_models,
    model_registry,
    paid_directory,
)
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.history import model_version
from experiments.prediction_metrics import finite_mean
from experiments.storage import read_json, write_json

CONFIRMATION_METHODS = (*METHODS, "unified_collision_only")
TARGET_ONLY, POOLED = METHODS[2:]
PRIMARY = METRICS[:3]
CORE = METRICS[:6]
LOWER = {"few_shot_nll", "prior_nll", "sparse_nll", "decision_s_per_query"}
FLOORS = {"highway": -1.0, "metadrive": -0.5}
OUT = OUTPUT / "five_seed_confirmation"


def audit_inventory():
    expected = {1: set(), 2: set()}
    counts = {}
    for platform, scenes in ev.SCENES.items():
        for scene in scenes:
            for target in cohort(platform):
                for seed in ev.SEEDS:
                    for mode in ("joint", "collision_only"):
                        phase = 1 if mode == "joint" and seed == 11 else 2
                        for experiment in EXPERIMENTS:
                            path = paid_directory(platform, scene, target, seed, experiment, mode)
                            expected[phase].update(path / f"{mode}{suffix}.json.gz" for suffix in ("", "_ledger"))
                            key = f"{platform}/{mode}/phase{phase}"
                            counts[key] = counts.get(key, 0) + 1
    for phase, names in expected.items():
        actual = set((OUTPUT / PHASE_DIRECTORIES[phase]).glob("*/paid/**/*.json.gz"))
        if actual != names:
            raise ValueError(f"Phase {phase}: {len(names - actual)} missing and {len(actual - names)} extra files")
    return counts


def base_models(platform):
    registry = model_registry()
    versions, correlations = {}, {}
    for scene in ev.SCENES[platform]:
        for mode, base, _ in load_base_models(platform, scene, registry, ("joint", "collision_only")):
            versions[scene, mode] = model_version(base)
            if mode == "joint":
                correlations[scene] = float(base.correlation)
    return versions, correlations


def oriented(row, metric):
    i = METRICS.index(metric)
    return np.array([row[key][i] for key in ("gain", "gain_ci_low", "gain_ci_high")], dtype=float)


def validate_task_report(platform, report, *, targets=None):
    targets = tuple(cohort(platform) if targets is None else targets)
    scenes = ev.SCENES[platform]
    for name, expected in (("targets", targets), ("scenes", scenes), ("seeds", ev.SEEDS),
                           ("methods", CONFIRMATION_METHODS), ("metrics", METRICS),
                           ("checkpoints", ev.CHECKPOINTS), ("checkpoint_metrics", SNAPSHOTS)):
        if tuple(report[name]) != expected:
            raise ValueError(f"Incomplete or unexpected {platform} {name}")
    shape = (len(targets), len(scenes), len(ev.SEEDS), len(CONFIRMATION_METHODS))
    values = np.asarray(report["task_metrics"], dtype=float)
    checkpoints = np.asarray(report["task_checkpoints"], dtype=float)
    sparse = np.asarray(report["sparse_mask"])
    if (values.shape != (*shape, len(METRICS))
            or checkpoints.shape != (*shape, len(ev.CHECKPOINTS), len(SNAPSHOTS))
            or sparse.shape != shape[:2] or sparse.dtype != bool):
        raise ValueError(f"Incomplete {platform} task matrix")
    if not np.isfinite(values[..., [0, 1, 2, 3, 6]]).all() or not np.isfinite(checkpoints[..., :2]).all():
        raise ValueError(f"Missing discovery, prediction or archived timing metric in {platform}")
    recall = np.isfinite(checkpoints[..., 2])
    if not np.all(recall == recall[..., :1, :1]):
        raise ValueError(f"Methods or checkpoints disagree on defined holdout recall in {platform}")
    if (np.isinf(values).any() or np.isinf(checkpoints).any()
            or not np.all(np.isfinite(values[..., 4]) == sparse[:, :, None, None])
            or not np.all(np.isfinite(values[..., 5]) == (sparse[:, :, None, None] & recall[..., 0]))):
        raise ValueError(f"Incomplete sparse metrics in {platform}")
    scopes = ["all", "sparse"]
    if platform == "highway":
        scopes.extend(("in_family", "cross_architecture"))
    for scope in scopes:
        for name in (scope, scope + "_checkpoints"):
            if set(report["strata"][name]) != set(CONFIRMATION_METHODS[1:]):
                raise ValueError(f"Incomplete {platform} comparison for {name}")
    cells = {(target, scene, seed, method) for target in targets for scene in scenes
             for seed in ev.SEEDS for method in CONFIRMATION_METHODS}
    for rec in report["discovery_resources"]:
        cell = (rec["target"], rec["scene"], rec["seed"], rec["method"])
        if cell not in cells:
            raise ValueError(f"Unexpected or duplicate resource record for {cell}")
        cells.remove(cell)
        costs = np.array([rec[key] for key in ("decision_s", "equivalent_execution_s",
                                               "sampled_peak_cpu_bytes", "peak_cuda_allocated_bytes")], dtype=float)
        if not np.isfinite(costs).all() or (costs < 0).any():
            raise ValueError(f"Invalid archived resource record for {cell}")
    if cells:
        raise ValueError(f"Missing {len(cells)} {platform} resource records")


def transfer_by_target(report):
    # Compare each checkpoint choice against the same from-scratch baseline.
    values = np.asarray(report["task_metrics"], dtype=float)[..., :3]
    single, current, target_only = (report["methods"].index(m) for m in ("unified", "joint", TARGET_ONLY))
    direction = np.array([1, 1, -1])
    gains = (values - values[:, :, :, target_only:target_only + 1]) * direction
    means = gains.mean(axis=2).mean(axis=1)
    result = {}
    for i, target in enumerate(report["targets"]):
        old, new = means[i, current], means[i, single]
        result[target] = {"two_stage_gain": dict(zip(PRIMARY, old)), "unified_gain": dict(zip(PRIMARY, new)),
                          "new_negative": [m for m, a, b in zip(PRIMARY, old, new) if a >= 0 and b < 0]}
    return result


def platform_checks(platform, report, correlations):
    validate_task_report(platform, report)
    if set(correlations) != set(ev.SCENES[platform]) or not np.isfinite(list(correlations.values())).all():
        raise ValueError(f"Incomplete base correlations in {platform}")
    full = report["strata"]["all"]
    current = full["joint"]
    lower_intervals = [m for m in CORE if oriented(current, m)[2] < 0]
    discovery = float(oriented(current, "c_budget")[0])
    rss = full["unified_collision_only"]
    # The registered MetaDrive §3.5 subset is limited to two topologies.
    if platform == "metadrive":
        for scene, sparse in zip(report["scenes"], np.asarray(report["sparse_mask"]).T, strict=True):
            if scene not in ("ramp_merge", "roundabout_yield") and sparse.any():
                raise ValueError("Recompute §3.5 using its registered topology subset")
    for comparison, metrics in ((current, CORE), (rss, ev.METRICS),
                                (full[TARGET_ONLY], PRIMARY), (full[POOLED], PRIMARY)):
        if any(not np.isfinite(oriented(comparison, m)).all() for m in metrics):
            raise ValueError(f"Undefined primary interval in {platform}")
    positives = [m for m in ev.METRICS if oriented(rss, m)[1] > 0]
    negatives = [m for m in ev.METRICS if oriented(rss, m)[2] < 0]
    rho = float(np.median(np.abs(list(correlations.values()))))
    baseline_failures = {}
    for reference in (TARGET_ONLY, POOLED):
        failed = []
        for m in PRIMARY:
            gain, low, _ = oriented(full[reference], m)
            point_only = platform == "metadrive" and reference == TARGET_ONLY and m == "c_budget"
            if (gain if point_only else low) <= 0:
                failed.append(m)
        baseline_failures[reference] = failed
    transfer = transfer_by_target(report)
    # The user confirmed the entire MetaDrive roster for the per-system gate.
    audited = [t for t in report["targets"] if t not in ev.IN_FAMILY] if platform == "highway" else report["targets"]
    new_negative = {t: transfer[t]["new_negative"] for t in audited if transfer[t]["new_negative"]}
    return {
        "two_stage_comparison": {"pass": discovery >= FLOORS[platform] and not lower_intervals,
                                 "discovery_gain": discovery, "discovery_floor": FLOORS[platform],
                                 "negative_intervals": lower_intervals},
        "rss": {"pass": bool(rho >= 0.1 and positives and not negatives),
                "base_rho_by_scene": correlations, "median_abs_rho": rho,
                "positive_intervals": positives, "negative_intervals": negatives},
        "external_baselines": {"pass": not any(baseline_failures.values()) and not new_negative,
                               "failed_metrics": baseline_failures, "audited_targets": audited,
                               "new_negative": new_negative, "per_target": transfer},
    }


def interval(row, metric):
    gain, lo, hi = oriented(row, metric)
    if metric in LOWER:
        gain, lo, hi = -gain, -hi, -lo
    if metric == "sparse_recall":
        gain, lo, hi = 100 * gain, 100 * lo, 100 * hi
    decimals = 4 if "nll" in metric else 2
    return f"{gain:+.{decimals}f} [{lo:+.{decimals}f}, {hi:+.{decimals}f}]"


def seed_details(report, platform):
    values = np.asarray(report["task_metrics"], dtype=float)
    delta = values[:, :, :, 0, :6] - values[:, :, :, 1, :6]
    targets = report["targets"]
    selected = [t for t in targets if t not in ev.IN_FAMILY] if platform == "highway" else ["target_linear_mpc"]
    groups = {target: finite_mean(delta[targets.index(target)], axis=0) for target in selected}
    if platform == "metadrive":
        sparse = np.asarray(report["sparse_mask"])
        subset = np.where(sparse[:, :, None, None], delta, np.nan)
        groups["稀疏子集"] = finite_mean(finite_mean(subset, axis=1), axis=0)
    lines = ["| 系统或子集 | 种子 | ΔC(B) | ΔAUC | Δ少反馈 NLL | Δ先验 NLL | Δ稀疏 NLL | Δ稀疏召回 (pp) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group, rows in groups.items():
        for seed, row in zip(report["seeds"], rows, strict=True):
            data = [v * 100 if i == 5 else v for i, v in enumerate(row)]
            cells = [f"{v:+.4f}" if np.isfinite(v) else "—" for v in data]
            lines.append(f"| {group} | {seed} | " + " | ".join(cells) + " |")
    return lines


def report_markdown(reports, gate):
    names = {"joint": "Two-Stage", "unified_collision_only": "HRT-JF (collision only)",
             TARGET_ONLY: "Target-only GP (Fair Joint)", POOLED: "Pooled GP"}
    titles = {"highway": "HighwayEnv", "metadrive": "MetaDrive"}
    scopes = {"all": "全量", "in_family": "同范式", "cross_architecture": "跨架构", "sparse": "稀疏"}
    efficiency = gate["efficiency"]
    protocol = efficiency["protocol"]
    costs = efficiency["totals_s"]
    samples = protocol["samples_per_arm"]
    lines = ["# 两阶段 LOSO 迁移精调消融", "", f"**Gate U2 裁决为 {gate['decision']}。**",
             "", "复用单种子联合模式的 118 次回放，补齐联合模式 472 次和纯碰撞模式 590 次。"
             "每个任务使用 5 个共同初始化种子，发现与预测各运行一次。"
             "每个对照与 HRT-JF 共享候选库、各实验内的初始化前缀和预测留出集。",
             "", "表内差值为 HRT-JF 联合模式减对照。先在每个场景内配对取五种子均值，再对场景和 ADS 分别等权平均。"
             "方括号为按 ADS 整块重采样 10,000 次的逐指标百分位 95% 区间，重采样种子为 1301。"
             "稀疏指候选库碰撞率低于 10%。少反馈指标平均 K = 5、10、20、50 四个检查点。"
             "召回为 HighwayEnv 的 Recall@100 或 MetaDrive 的 Recall@50，零阳性留出集的召回记为未定义。",
             "", "| 平台 | 六项指标与发现数下界 | §3.5 联合反馈 | 外部对照与新增负迁移 |",
             "|---|---|---|---|"]
    for platform, checks in gate["platforms"].items():
        cells = ["通过" if x["pass"] else "未通过" for x in checks.values()]
        lines.append(f"| {titles[platform]} | " + " | ".join(cells) + " |")
    lines.extend(["", f"单模型的 §3.5 裁决为 `{gate['rss_decision']}`。封存双阶段版本的五种子裁决为 "
                  f"`{gate['sealed_rss_decision']}`，其 HighwayEnv 队列含 12 个 ADS，本次回顾队列含 11 个。"
                  " [双阶段裁决](../../lifelong_transfer/joint_likelihood/rss_gate_replication.json)",
                  "", "### 条件 4 计算效率", "",
                  f"全局效率判定为{'通过' if efficiency['pass'] else '未通过'}。"
                  f"在同一台机器上以 CPU 单进程交替串行测量两种配置。测速覆盖 HighwayEnv 四个场景，"
                  f"目标均为 `{protocol['target']}`，种子为 {protocol['seed']}。每个场景先使用 "
                  f"{protocol['warmup_queries']} 条共同初始反馈，再计入第 {protocol['window'][0]} 至 "
                  f"{protocol['window'][1]} 次主动查询。使用 `{protocol['timer']}` 记录每次决策的 "
                  f"`{protocol['clock']}`，每个配置共 "
                  f"{samples} 次决策。 [同负载测速明细](timing.json)", "",
                  "| 配置 | 选择与适配总耗时 (s) | 每次决策耗时 (s) |",
                  "|---|---:|---:|",
                  f"| HRT-JF | {costs['unified']:.4f} | {costs['unified'] / samples:.6f} |",
                  f"| Two-Stage | {costs['two_stage']:.4f} | {costs['two_stage'] / samples:.6f} |", "",
                  f"HRT-JF / Two-Stage 耗时比为 {efficiency['ratio']:.6f}，预登记通过上限为 "
                  f"{efficiency['threshold']:.2f}。离线建模使用协议估计，阶段一约 57 秒，"
                  "阶段二额外约 4 小时。HRT-JF 直接复用阶段一封存权重。"
                  " [条件 4 登记](gate.json)"])
    if gate["decision"] == "No-Go":
        lines.extend(["", "按预登记规则，主方法保留 Two-Stage，Phase 3 在 Gate U2 终止。"
                      "双平台五种子配对统计作为 E03 的两阶段 LOSO 迁移精调消融。"])
    for platform, r in reports.items():
        checks = gate["platforms"][platform]
        lines.extend(["", f"## {titles[platform]}", "",
                      f"{len(r['targets'])} 个 ADS，{len(r['scenes'])} 个场景，预算 {ev.BUDGET[platform]}，"
                      f"其中 {int(np.sum(r['sparse_mask']))} 个 ADS–场景组合符合稀疏条件。",
                      "", "| 范围 | 对照 | ΔC(B) ↑ | ΔAUC ↑ | Δ少反馈 NLL ↓ | Δ先验 NLL ↓ | Δ稀疏 NLL ↓ | Δ稀疏召回 (pp) ↑ |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for key, scope in scopes.items():
            for ref, row in r["strata"].get(key, {}).items():
                cells = [interval(row, m) if row["gain"][METRICS.index(m)] is not None else "—" for m in CORE]
                lines.append(f"| {scope} | {names[ref]} | " + " | ".join(cells) + " |")
        lines.extend(["", f"单模型跨通道相关系数绝对值中位数为 {checks['rss']['median_abs_rho']:.3f}。"
                      "下表按主动发现账本汇总原运行时段的资源消耗。", "",
                      "| 主动发现资源 | 账本数 | 决策时间总和 (s) | 等效仿真总时长 (s) | 单进程峰值主存 (MiB) | 峰值 CUDA 分配 (MiB) |",
                      "|---|---:|---:|---:|---:|---:|"])
        for method in r["methods"]:
            records = [rec for rec in r["discovery_resources"] if rec["method"] == method]
            elapsed = sum(rec["decision_s"] for rec in records)
            simulated = sum(rec["equivalent_execution_s"] for rec in records)
            memory = max(rec["sampled_peak_cpu_bytes"] for rec in records) / 2**20
            cuda = max(rec["peak_cuda_allocated_bytes"] for rec in records) / 2**20
            lines.append(f"| {names.get(method, 'HRT-JF')} | {len(records)} | {elapsed:.1f} | "
                         f"{simulated:.1f} | {memory:.1f} | {cuda:.1f} |")
        lines.extend(["",
                      "### 逐种子差值", "", *seed_details(r, platform), "",
                      "### 相对纯目标学习的逐系统迁移收益", "",
                      "按发现数、AUC、少反馈 NLL 的有利方向列出旧配置和统一配置的增益。"
                      "同一 ADS 的五种子场景均值从非负变为负记作新增负迁移。"
                      + ("HighwayEnv 的门控对象为三个登记的跨架构回顾目标。"
                         if platform == "highway" else
                         "按用户确认的裁决范围，MetaDrive 的全部五个目标均计入此项门控。"), "",
                      "| ADS | 旧配置 ΔC / ΔAUC / NLL 降幅 | 统一配置 ΔC / ΔAUC / NLL 降幅 | 新转负指标 |",
                      "|---|---:|---:|---|"])
        for target, row in checks["external_baselines"]["per_target"].items():
            cols = [" / ".join(f"{v:+.4f}" for v in row[k].values()) for k in ("two_stage_gain", "unified_gain")]
            lines.append(f"| {target} | " + " | ".join(cols) + " | " + (", ".join(row["new_negative"]) or "无") + " |")
        lines.extend(["", f"[逐任务指标、检查点、资源与有效样本数]({platform}.json)"
                      + ("。`online_mc_ppo` 字段列出逐种子的 #861 确认步数与区域分解。" if platform == "highway" else "")])
    lines.extend(["", "[逐项裁决凭据](gate.json)", ""])
    return "\n".join(lines)


def main():
    timing = validate_timing(read_json(OUT / "timing.json"))
    counts = audit_inventory()
    reports, checks = {}, {}
    for platform in ev.SCENES:
        versions, correlations = base_models(platform)
        report = score_platform(platform, ev.SEEDS, CONFIRMATION_METHODS, model_versions=versions)
        checks[platform] = platform_checks(platform, report, correlations)
        reports[platform] = report
    passed = timing["pass"] and all(criterion["pass"] for criteria in checks.values() for criterion in criteria.values())
    gate = {"gate": "U2", "decision": "Go" if passed else "No-Go", "platforms": checks,
            "rss_decision": "retain_joint" if all(c["rss"]["pass"] for c in checks.values()) else "collision_only_fallback",
            "sealed_rss_decision": read_json(ev.OUTPUT / "rss_gate_replication.json")["decision"],
            "seeds": ev.SEEDS, "receipt_counts": counts, "new_physical_calls": 0, "models_retrained": 0,
            "new_replays": sum(n for key, n in counts.items() if key.endswith("/phase2")),
            "reused_replays": sum(n for key, n in counts.items() if key.endswith("/phase1")),
            "new_paid_queries": sum(n * ev.BUDGET[key.split("/")[0]] for key, n in counts.items()
                                    if key.endswith("/phase2")),
            "blind_target_accessed": False,
            "efficiency": {"source": "timing.json", "scope": "one shared Gate U2 criterion",
                           "methods": {"unified": "Unified-Base", "two_stage": "Two-Stage"},
                           **{key: timing[key] for key in ("protocol", "totals_s", "ratio", "threshold", "pass")}},
            "archived_resource_measurements": "descriptive totals from each original run",
            "offline_cost_basis": {"source": "docs/unified_model_experiment_plan.md",
                                   "stage_one_estimate_s": 57, "stage_two_estimate_h": 4,
                                   "used_single_stage_checkpoint_in_every_unified_run": True}}
    markdown = report_markdown(reports, gate)
    for platform, report in reports.items():
        write_json(OUT / f"{platform}.json", report)
    (OUT / "paired_results.md").write_text(markdown, encoding="utf-8")
    write_json(OUT / "gate.json", gate)
    print("Gate U2", gate["decision"], flush=True)


if __name__ == "__main__":
    main()
