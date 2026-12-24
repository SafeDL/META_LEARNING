"""Audit Stage 3 ledgers and score the two registered HRT-JF cohorts."""

import argparse

import numpy as np

from experiments.comparisons.evaluation import ablation_replay as ablation
from experiments.comparisons.evaluation import blind_target
from experiments.comparisons.evaluation import fair_controls as fair_replay
from experiments.comparisons.evaluation import metadrive_summary as md_summary
from experiments.comparisons.evaluation.cohort_scoring import PAIR_KEYS
from experiments.comparisons.evaluation.replay import OUTPUT
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.comparisons.joint_likelihood.highway import TARGETS
from experiments.paired_statistics import json_ready, paired_summary
from experiments.parallel import initialize_worker
from experiments.prediction_metrics import finite_mean
from experiments.storage import read_json, write_json
from testing_methods.baselines.response_baselines.standardized_gp import POOLED, TARGET
from testing_methods.history_transfer.joint_likelihood import raw_kernel

SEALED_CONTROLS = (ev.FAIR[0], "pooled_history", "random", "static_prior", "scenario_fuzz",
                   "paired_system_active_evaluation")
METRICS = ("c_budget", "discovery_auc", "prior_nll", "few_shot_nll", "few_shot_brier", "few_shot_recall")
LOWER = md_summary.LOWER
NAMES = {"joint": "HRT-JF", "joint_pretrained_collision_online": "Joint pretrained, collision online",
         "joint_greedy": "Joint greedy", "joint_frozen": "Frozen source weights",
         "collision_only": "Collision only", ev.FAIR[0]: "Target-only GP (Fair Joint)", "pooled_history": "Pooled GP",
         TARGET: "Target-only GP (Unfrozen, 50-step)", POOLED: "Standardized Pooled GP", "random": "Random",
         "static_prior": "Static prior", "scenario_fuzz": "ScenarioFuzz",
         "paired_system_active_evaluation": "Paired-system active evaluation"}


def observations(platform, scene, target, bank):
    if platform == "metadrive":
        return bank[4](), md_summary.execution_durations(scene, target, bank)
    labels, durations = [], []
    for candidate in bank[0]:
        episode = bank[3](candidate)
        trace = episode.trajectory
        if (not trace or trace[0]["time_s"] != 0 or episode.feedback.scenario_id != candidate.scenario_id
                or bool(trace[-1]["collision"]) != episode.feedback.collision):
            raise ValueError(f"Invalid native trajectory {scene}/{target}/{candidate.scenario_id}")
        labels.append(episode.feedback.collision)
        durations.append(trace[-1]["time_s"])
    return np.asarray(labels, dtype=bool), np.asarray(durations, dtype=float)


def directory_for(platform, scene, target, seed, experiment, method):
    if platform == "metadrive" and method not in ablation.MODES:
        return md_summary.receipt_directory(scene, target, seed, experiment, method)[0], True
    if platform == "highway":
        if method in ("joint", "collision_only"):
            return blind_target.directory(platform, scene, target, seed, experiment, method), True
        if method in SEALED_CONTROLS:
            return ev.ROOTS[platform] / "paid" / experiment / scene / target / f"seed_{seed}", True
    return ablation.OUT / platform / "paid" / experiment / scene / target / f"seed_{seed}", False


def paired(values, targets, methods, reference, directions=LOWER):
    return paired_summary(values, ads_ids=targets, ads_families=targets, methods=methods,
                          baseline=reference, lower_better=directions)


def rss_gate(values, sparse, correlations, targets):
    # The four registered gate metrics are distinct from the all-task prediction metrics.
    gate = values[:, :, :, :2, :][:, :, :, :, [0, 1, 3, 5]].copy()
    gate[..., 2:] = np.where(sparse[:, :, None, None, None], gate[..., 2:], np.nan)
    pair = paired(gate, targets, ("joint", "collision_only"), "collision_only", (False, False, True, False))
    row = pair["paired"]
    mean, lo, hi = (row[k][0] for k in ("gain", "gain_ci_low", "gain_ci_high"))
    if not np.isfinite([mean, lo, hi]).all() or not np.isfinite(list(correlations.values())).all():
        raise ValueError("The registered RSS decision requires finite paired estimates and base correlations")
    positive = [m for m, v in zip(ev.METRICS, lo, strict=True) if v > 0]
    negative = [m for m, v in zip(ev.METRICS, hi, strict=True) if v < 0]
    ads_gain = row["ads_gain"][:, 0]
    draws = np.random.default_rng(1301).integers(0, len(targets), (10000, len(targets)))
    samples = finite_mean(ads_gain[draws], axis=1)
    tail = 0.05 / (2 * 8)
    simultaneous = np.nanquantile(samples, (tail, 1 - tail), axis=0)
    rho = np.median(np.abs(list(correlations.values())))
    return {"passes": bool(rho >= 0.1 and positive and not negative), "rho_by_scene": correlations,
            "median_absolute_rho": rho, "metrics": ev.METRICS, "gain": mean, "ci_low": lo, "ci_high": hi,
            "bonferroni_8_sensitivity": {"ci_low": simultaneous[0], "ci_high": simultaneous[1],
                                         "valid_bootstrap_draws": np.isfinite(samples).sum(axis=0)},
            "valid_ads": row["valid_ads"][0], "positive_intervals": positive, "negative_intervals": negative}


def interval(row, index, metric):
    gain, low, high = (float(row[key][index, metric]) for key in ("gain", "gain_ci_low", "gain_ci_high"))
    if not np.isfinite(gain):
        return "—"
    if LOWER[metric]:
        gain, low, high = -gain, -high, -low
    digits = 2 if metric < 2 else 4
    return f"{gain:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def report(platform):
    previous = read_json(OUTPUT / "metadrive_extension/paired_results.json")
    prior_receipts = {r["file"]: (r["sha256"], r["paid_feedback_hash"]) for r in previous["receipts"]}
    if (not previous["complete"] or previous["missing"]
            or not len(previous["receipts"]) == len(prior_receipts) == 1680):
        raise ValueError("Stage 2 must have a complete verified MetaDrive matrix")
    targets = list(TARGETS) if platform == "highway" else previous["targets"]
    scenes = ablation.SCENES[platform]
    methods = ("joint", "collision_only", *ablation.MODES, TARGET, POOLED)
    if platform == "highway":
        methods += SEALED_CONTROLS
    values = np.full((len(targets), len(scenes), len(ev.SEEDS), len(methods), len(METRICS)), np.nan)
    sparse = np.zeros(values.shape[:2], dtype=bool)
    counts, receipts, rho = {}, [], {}
    for s, scene in enumerate(scenes):
        history, banks, _ = ablation.scene_inputs(platform, scene)
        if set(banks) != set(targets):
            raise ValueError(f"Target roster changed in {platform}/{scene}")
        base, spec = ablation.joint_model(platform, scene, history)
        rho[scene] = float(base.correlation)
        gp_identities = {POOLED: fair_replay.control_identity(platform, scene, POOLED, base, spec),
                         TARGET: fair_replay.control_identity(platform, scene, TARGET, raw_kernel(base, joint=True), spec)}
        version = gp_identities[POOLED]["initial_model"]
        for a, target in enumerate(targets):
            bank = banks[target]
            labels, durations = observations(platform, scene, target, bank)
            counts[f"{scene}/{target}"] = int(labels.sum())
            sparse[a, s] = (labels.mean() < 0.1 and
                            (platform == "highway" or scene in ("ramp_merge", "roundabout_yield")))
            for k, seed in enumerate(ev.SEEDS):
                split = ev.split_candidates(bank[0], seed, budget=ev.BUDGET[platform])
                references = {
                    e: read_json(ablation.reference_path(platform, scene, target, seed, e))["specification"]
                    for e in ablation.EXPERIMENTS
                }
                if any((r["source_model"], r["target_model"]) != (version, version) for r in references.values()):
                    raise ValueError(f"HRT-JF does not use the frozen joint kernel at {scene}/{target}/{seed}")
                for m, method in enumerate(methods):
                    discovery_only = method == "joint_greedy" or method in SEALED_CONTROLS[2:]
                    for experiment in (("discovery",) if discovery_only else ablation.EXPERIMENTS):
                        directory, reused = directory_for(platform, scene, target, seed, experiment, method)
                        reference = references[experiment]
                        expected = None
                        if method in ablation.MODES:
                            expected = ablation.paired_identity(reference, method)
                        elif method in gp_identities:
                            expected = {**{key: reference[key] for key in PAIR_KEYS}, **gp_identities[method]}
                        v, ident = md_summary.check_receipt(scene, target, seed, experiment, method, bank, labels,
                                                            durations, split, directory=directory,
                                                            platform=platform, reused=reused, expected_spec=expected)
                        if platform == "metadrive" and reused and prior_receipts.get(ident["file"]) != (
                                ident["sha256"], ident["paid_feedback_hash"]):
                            raise ValueError(f"MetaDrive receipt differs from Stage 2 at {ident['file']}")
                        span = slice(0, 2) if experiment == "discovery" else slice(2, None)
                        values[a, s, k, m, span] = v
                        receipts.append(ident)
        print(platform, scene, "verified", flush=True)
    if len({r["file"] for r in receipts}) != len(receipts) or not np.isfinite(values[..., :2]).all():
        raise ValueError("Missing or duplicate discovery ledgers")
    comparisons = {m: paired(values[:, :, :, [0, i]], targets, ("joint", m), m) for i, m in enumerate(methods) if i}
    greedy = methods.index("joint_greedy")
    acquisition_matched = {m: paired(values[:, :, :, [greedy, methods.index(m)], :2], targets,
                                     ("joint_greedy", m), m, (False, False))["paired"] for m in (TARGET, POOLED)}
    gate = rss_gate(values, sparse, rho, targets)
    result = {"platform": platform, "targets": targets, "scenes": scenes, "seeds": ev.SEEDS, "methods": methods,
              "metrics": METRICS, "recall_cutoff": 100 if platform == "highway" else 50,
              "sparse_mask": sparse, "native_collisions": counts, "task_metrics": values, "rss_gate": gate,
              "comparisons": {m: c["paired"] for m, c in comparisons.items()},
              "greedy_vs_fair_gp_discovery": acquisition_matched, "receipts": receipts,
              "new_physical_calls": 0, "models_retrained": 0}
    if platform == "highway":
        result["simultaneous_discovery"] = ev.simultaneous_discovery({"comparisons": comparisons}, "joint")
        cases = read_json(OUTPUT / "blind_validation/highway.json")["online_mc_ppo"]
        regional = {}
        for stored, label in (("unified", "joint"), (ev.FAIR[0], ev.FAIR[0])):
            rows = [r for r in cases if r["method"] == stored]
            if {(r["scene"], r["seed"]) for r in rows} != {(s, k) for s in scenes for k in ev.SEEDS} or len(rows) != 20:
                raise ValueError("Incomplete OnlineMC PPO regional evidence")
            regional[label] = np.mean([r["region_collisions"]["none_in_family"] for r in rows])
        result["online_mc_ppo_none_in_family"] = regional
    output = ablation.OUT / platform
    write_json(output / "paired_results.json", json_ready(result))
    title = "HighwayEnv" if platform == "highway" else "MetaDrive"
    budget = ev.BUDGET[platform]
    lines = [f"# {title} 单模型配对结果", "",
             f"{len(targets)} 个目标 ADS、{len(scenes)} 个场景、每个任务五个共同种子。"
             "表格给出 HRT-JF 减各对照的差值和 ADS 整块 bootstrap 逐指标 95% 区间。"
             "少反馈 NLL 平均第 5、10、20、50 次查询后的留出集指标。",
             "", f"| 对照 | ΔC({budget}) ↑ | Δ发现 AUC ↑ | Δ少反馈 NLL ↓ |", "|---|---:|---:|---:|"]
    for method, summary in comparisons.items():
        lines.append(f"| {NAMES[method]} | " + " | ".join(interval(summary["paired"], 0, m) for m in (0, 1, 3)) + " |")
    lines.extend(["", "两项公平 GP 都按碰撞后验均值选例。以下发现差值使用同样按均值选例的 Joint greedy。",
                  "", f"| 对照 | ΔC({budget}) ↑ | Δ发现 AUC ↑ |", "|---|---:|---:|"])
    for method, row in acquisition_matched.items():
        lines.append(f"| {NAMES[method]} | " + " | ".join(interval(row, 0, m) for m in (0, 1)) + " |")
    lines.extend(["", "### §3.5 联合反馈", "",
                  f"联合核的绝对相关系数中位数为 {gate['median_absolute_rho']:.3f}。"
                  "预登记门控读取四项逐指标 95% 区间。敏感性分析按两平台共八项比较作 Bonferroni 校正。"
                  "表中差值按改善方向取正，稀疏召回以比例计。",
                  "", "| 指标 | 平均增益 | 逐指标 95% 区间 | 八项同时区间 | 有效 ADS |", "|---|---:|---:|---:|---:|"])
    corrected = gate["bonferroni_8_sensitivity"]
    for i, metric in enumerate(ev.METRICS):
        lines.append(f"| {metric} | {gate['gain'][i]:+.4f} | [{gate['ci_low'][i]:+.4f}, {gate['ci_high'][i]:+.4f}]"
                     f" | [{corrected['ci_low'][i]:+.4f}, {corrected['ci_high'][i]:+.4f}] | {gate['valid_ads'][i]} |")
    if platform == "highway":
        lines.extend(["", "### 发现指标的多重比较", "",
                      "六个预登记对照各含两项发现指标。下表按 12 项 Bonferroni 校正给出同时区间，"
                      "两项新增公平 GP 的逐指标区间列在上表。", "",
                      f"| 对照 | ΔC({budget}) ↑ | Δ发现 AUC ↑ |", "|---|---:|---:|"])
        bands = result["simultaneous_discovery"]
        for i, method in enumerate(bands["comparisons"]):
            cells = [f"{bands['mean_gain'][i][m]:+.2f} [{bands['ci_low'][i][m]:+.2f}, {bands['ci_high'][i][m]:+.2f}]"
                     for m in (0, 1)]
            lines.append(f"| {NAMES[method]} | " + " | ".join(cells) + " |")
        lines.extend(["", "在八个同范式 ADS 均未碰撞的候选区域，OnlineMC PPO 每个场景与种子平均发现"
                      f" {regional['joint']:.2f} 起碰撞，Target-only GP (Fair Joint) 为 {regional[ev.FAIR[0]]:.2f} 起。",
                      "", "HighwayEnv 的背景车辆按设定轨迹行驶（`reactive=False`）。"])
    else:
        lines.extend(["", "MetaDrive 配置 `traffic_density=0`，交互来自场景脚本中的交通参与者。"
                      "洁净子集与八项外部对照见[敏感性分析](sensitivity.md)。"])
    lines.extend(["", "[逐任务指标、§3.5 门控与资源计量](paired_results.json)", ""])
    (output / "paired_results.md").write_text("\n".join(lines), encoding="utf-8")


def finalize():
    gates, provenance, increments = {}, {}, {}
    for platform, (expected, new_count) in {"highway": (5040, 2160), "metadrive": (1560, 600)}.items():
        path = ablation.OUT / platform / "paired_results.json"
        data = read_json(path)
        rows = data["receipts"]
        added = sum(not r["from_sealed_archive"] for r in rows)
        if (list(ev.SEEDS) != data["seeds"] or data["scenes"] != list(ablation.SCENES[platform])
                or len(set(r["file"] for r in rows)) != expected or len(rows) != expected or added != new_count
                or data["models_retrained"] != 0 or data["new_physical_calls"] != 0):
            raise ValueError(f"Incomplete Stage 3 cohort for {platform}")
        gates[platform] = data["rss_gate"]
        provenance[platform] = ev.digest(path)
        increments[platform] = added
    path = ablation.OUT / "metadrive/sensitivity.json"
    sensitivity = read_json(path)
    statics = sensitivity["static_receipts"]
    if (sensitivity["stage2_report_sha256"] != ev.digest(OUTPUT / "metadrive_extension/paired_results.json")
            or len(statics) != 120 or len({r["file"] for r in statics}) != 120
            or sum(r["from_stage2"] for r in statics) != 30):
        raise ValueError("Missing the four-topology static-prior comparison")
    increments["metadrive_unified_static_prior"] = 90
    provenance["metadrive_sensitivity"] = ev.digest(path)
    decision = "retain_joint" if all(g["passes"] for g in gates.values()) else "collision_only_fallback"
    write_json(ablation.OUT / "rss_gate.json", {"decision": decision, "platforms": gates,
               "seeds": list(ev.SEEDS), "report_sha256": provenance, "incremental_replays": increments,
               "new_physical_calls": 0, "models_retrained": 0})
    print("Stage 3", decision, sum(increments.values()), "incremental replays", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=(*ablation.SCENES, "finalize"))
    platform = parser.parse_args().platform
    if platform == "finalize":
        finalize()
    else:
        initialize_worker()
        report(platform)
