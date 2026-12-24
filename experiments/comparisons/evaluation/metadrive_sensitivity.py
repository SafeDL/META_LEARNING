"""Audit HRT-JF static ordering and summarize the registered MetaDrive sensitivity cohorts."""

import numpy as np

from experiments.comparisons.evaluation import ablation_replay
from experiments.comparisons.evaluation import metadrive_replay as md
from experiments.comparisons.evaluation import metadrive_summary as stage2
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.history import model_version
from experiments.paired_statistics import json_ready, paired_summary
from experiments.prediction_metrics import finite_mean
from experiments.storage import read_json, write_json
from testing_methods.baselines.static_prior import static_order
from testing_methods.common.response import archive_fingerprints

OUT = ablation_replay.OUT / "metadrive"
EXTERNAL = (stage2.TARGET, stage2.POOLED, *stage2.TREE_AND_FUZZ, "random", "static_prior")
METHODS = ("joint", *EXTERNAL)
OUT_OF_ROAD = ("di_drive_macro_dqn", "roundabout_yield")
ZERO = {("shielded_policy", "ramp_merge"), (md.AIM, "ramp_merge"), ("target_linear_mpc", md.CURVE)}
ALL_COLLISION = {("md_idm_policy", md.CURVE)}


def verify_static(saved, prediction, candidates, expected_spec, version):
    """Rebuild the entire static order from the main method's unpaid snapshot, including ties."""
    spec, result = saved["specification"], saved["result"]
    reference = prediction["specification"]
    if (any(spec.get(k) != v for k, v in expected_spec.items())
            or any(spec[k] != reference[k] for k in ("platform", "scene", "target", "seed", "bank", "budget", "initial"))
            or reference["mode"] != "joint" or reference["experiment"] != "prediction"
            or prediction["result"]["selected_indices"][:len(spec["initial"])] != spec["initial"]
            or (reference["source_model"], reference["target_model"]) != (version, version)):
        raise ValueError("Static prior and the main prediction do not share the registered model, bank and prefix")
    snapshots = [s for s in prediction["result"]["prediction_snapshots"] if s["paid_queries"] == 0]
    if len(snapshots) != 1 or snapshots[0]["observed_indices"] != []:
        raise ValueError("Expected one unpaid snapshot from the main method")
    p = np.asarray(snapshots[0]["probabilities"], dtype=float)
    if p.shape != (len(candidates),) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("The unpaid snapshot must give a collision probability for every public candidate")
    order = static_order(candidates, p, reference["initial"], reference["budget"])
    queries = result["queries"]
    if (result["target_feedback_updates"] is not False or result["selected_indices"] != order
            or result["fixed_order"] != order or [q["index"] for q in queries] != order
            or any(q["conditioning_queries"] != 0 for q in queries)
            or not np.allclose([q["prequery_probability"] for q in queries], p[order], rtol=0, atol=1e-12)):
        raise ValueError("Static selections or probabilities differ from the main method's fixed K=0 ordering")
    return p


def summarize(values, targets, methods, keep, *, replicates=10000):
    masked = np.where(keep[:, :, None, None, None], values, np.nan)
    result = paired_summary(masked, ads_ids=targets, ads_families=targets, methods=methods,
                            baseline="joint", lower_better=False, replicates=replicates, seed=1301)["paired"]
    comparisons = {}
    for i, method in enumerate(methods[1:], 1):
        comparisons[method] = {
            "ours_mean": result["reference_mean"][i], "comparator_mean": result["method_mean"][i],
            "ours_minus_comparator": -result["gain"][i],
            "ci_low": -result["gain_ci_high"][i], "ci_high": -result["gain_ci_low"][i],
            **{k: result[k][i] for k in ("valid_tasks", "valid_seed_runs", "valid_ads",
                                         "valid_bootstrap_replicates")},
        }
    return {"tasks": int(keep.sum()), "seed_runs": int(keep.sum()) * values.shape[2],
            "topologies_per_ads": dict(zip(targets, keep.sum(axis=1), strict=True)), "comparisons": comparisons}


def sensitivity(values, targets, scenes, collisions, road_count, *, replicates=10000):
    cells = {(t, s) for t in targets for s in scenes}
    zero = {(t, s) for t, s in cells if collisions[f"{s}/{t}"] == 0}
    all_collision = {(t, s) for t, s in cells if collisions[f"{s}/{t}"] == 1000}
    if zero != ZERO or all_collision != ALL_COLLISION or road_count != 576:
        raise ValueError("Registered extreme-collision or out-of-road tasks differ from the physical audit")
    excluded = {"zero_collisions": zero, "all_collisions": all_collision, "high_out_of_road": {OUT_OF_ROAD}}
    drop = set.union(*excluded.values())
    subsets = {"full": set(), **{f"without_{k}": v for k, v in excluded.items()}, "clean": drop}
    cohorts = {}
    for name, omit in subsets.items():
        keep = np.array([[(t, s) not in omit for s in scenes] for t in targets])
        cohorts[name] = summarize(values, targets, METHODS, keep, replicates=replicates)
    excluded_tasks = {}
    for category, tasks in excluded.items():
        for t, s in sorted(tasks):
            cell = values[targets.index(t), scenes.index(s)]
            excluded_tasks[f"{s}/{t}"] = {
                "category": category, "native_collisions_per_1000": collisions[f"{s}/{t}"],
                **({"out_of_road_per_1000": road_count} if category == "high_out_of_road" else {}),
                "ours_minus_comparator": {m: finite_mean(cell[:, 0] - cell[:, i], axis=0)
                                          for i, m in enumerate(EXTERNAL, 1)},
            }
    return cohorts, excluded_tasks


def stage2_matrix(report, targets, scenes):
    if (report["complete"] is not True or report["missing"] or len(report["receipts"]) != 1680
            or len({r["file"] for r in report["receipts"]}) != 1680
            or tuple(report["scenes"]) != scenes or tuple(report["targets"]) != targets
            or tuple(report["seeds"]) != tuple(ev.SEEDS) or tuple(report["methods"]) != stage2.METHODS
            or tuple(report["metrics"]) != stage2.METRICS):
        raise ValueError("Stage 3 requires the completed four-topology Stage 2 paired report")
    values = np.asarray(report["task_metrics"], dtype=float)
    if (values.shape != (6, 4, 5, len(stage2.METHODS), len(stage2.METRICS))
            or not np.isfinite(values[..., :2]).all()):
        raise ValueError("Incomplete Stage 2 discovery matrix")
    return values[:, :, :, [stage2.METHODS.index(m) for m in METHODS], :].copy()


def replace_static(values, report, targets, scenes):
    index = {r["file"]: r["sha256"] for r in report["receipts"]}
    root = ev.md.ROOT.parents[1]
    static_idx = METHODS.index("static_prior")
    receipts = []
    for s, scene in enumerate(scenes):
        history, banks, _ = ablation_replay.scene_inputs("metadrive", scene)
        candidates = banks[targets[0]][0]
        if any(bank[0] != candidates for bank in banks.values()):
            raise ValueError(f"All targets must share the frozen candidates at {scene}")
        topology_prior = None
        base, _ = ablation_replay.joint_model("metadrive", scene, history)
        version = model_version(base)
        path = (md.curve_model_path("joint") if scene == md.CURVE else
                ev.ROOTS["metadrive"] / "models" / scene / "joint/target_kernel.pt")
        expected_spec = {"model_sha256": ev.digest(path), "prior_identity": "Unified-Base K=0",
                         "history": archive_fingerprints(history),
                         "protocol_sha256": report["scenario_fuzz_classifiers"][scene]["protocol_sha256"]}
        for a, target in enumerate(targets):
            bank = banks[target]
            labels = bank[4]()
            if len(labels) != 1000 or int(labels.sum()) != report["native_collisions_per_1000"][f"{scene}/{target}"]:
                raise ValueError(f"Stage 2 collision count differs from physical data for {scene}/{target}")
            durations = stage2.execution_durations(scene, target, bank)
            for k, seed in enumerate(ev.SEEDS):
                source_root = md.OUT / "metadrive" if scene == md.CURVE else OUT
                directory = source_root / "paid/discovery" / scene / target / f"seed_{seed}"
                split = ev.split_candidates(bank[0], seed, budget=ev.BUDGET["metadrive"])
                scores, receipt = stage2.check_receipt(scene, target, seed, "discovery", "static_prior",
                                                       bank, labels, durations, split, directory=directory)
                prediction = ablation_replay.reference_path("metadrive", scene, target, seed, "prediction")
                digest = ev.digest(prediction)
                if index[prediction.relative_to(root).as_posix()] != digest:
                    raise ValueError(f"Main prediction differs from its Stage 2 receipt at {prediction}")
                static = directory / "static_prior.json.gz"
                p = verify_static(read_json(static), read_json(prediction), candidates, expected_spec, version)
                if topology_prior is None:
                    topology_prior = p
                elif not np.allclose(p, topology_prior, rtol=0, atol=1e-12):
                    raise ValueError(f"Unpaid predictions differ across targets or seeds at {scene}")
                if scene == md.CURVE and (index[receipt["file"]] != receipt["sha256"]
                                          or not np.array_equal(values[a, s, k, static_idx, :2], scores)):
                    raise ValueError(f"Reused curve static prior differs from the completed Stage 2 report at {static}")
                values[a, s, k, static_idx, :2] = scores
                receipts.append({**receipt, "scene": scene, "target": target, "seed": seed,
                                 "from_stage2": scene == md.CURVE, "joint_prediction_sha256": digest})
    return receipts


def render(report):
    names = {stage2.TARGET: "Target-only GP（解冻，50 步）", stage2.POOLED: "Standardized Pooled GP",
             "scenario_fuzz": "ScenarioFuzz", "gbdt": "GBDT", "random_forest": "Random Forest",
             "source_mean_ensemble": "Source-mean ensemble", "random": "Random", "static_prior": "Static prior"}
    lines = ["# MetaDrive 外部对照与敏感性分析", "",
             "差值为 HRT-JF 减对照。先在任务内平均五个种子，再对同一 ADS 的保留拓扑取均值，"
             "最后等权平均六个 ADS。方括号为按 ADS 整块重采样 10,000 次的逐指标 95% 区间。"
             "AIM 教师与带护栏策略共享基础 actor。"]

    def interval(row, i, digits=2):
        x, lo, hi = (row[k][i] for k in ("ours_minus_comparator", "ci_low", "ci_high"))
        return "—" if x is None else f"{x:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"

    for name, title in (("full", "全部 24 项任务"), ("clean", "洁净子集 19 项任务")):
        lines.extend(["", f"## {title}", "", "| 对照 | ΔC(100) ↑ | Δ发现 AUC ↑ | Δ少反馈 NLL ↓ |",
                      "|---|---:|---:|---:|"])
        for m, row in report["cohorts"][name]["comparisons"].items():
            lines.append(f"| {names[m]} | {interval(row, 0)} | {interval(row, 1)} | {interval(row, 3, 4)} |")
    lines.extend(["", "## 分别剔除单类任务", "",
                  "匝道的带护栏策略、AIM 教师及弯道 MPC 的原生碰撞均为 0/1,000，弯道 IDM 为 1,000/1,000。"
                  "环岛宏动作 DQN 有 576/1,000 次越界。下表为不同剔除规则下的 ΔC(100)。", "",
                  "| 对照 | 剔除三项零碰撞 | 剔除一项全碰撞 | 剔除一项高越界 |", "|---|---:|---:|---:|"])
    for m in EXTERNAL:
        entries = [interval(report["cohorts"][scope]["comparisons"][m], 0)
                   for scope in ("without_zero_collisions", "without_all_collisions", "without_high_out_of_road")]
        lines.append(f"| {names[m]} | " + " | ".join(entries) + " |")
    lines.extend(["", "## 原三拓扑的静态先验", "",
                  "| 静态策略 | ΔC(100) ↑ | Δ发现 AUC ↑ |", "|---|---:|---:|"])
    for key, label in (("legacy", "封存静态先验"), ("unified", "HRT-JF 零反馈排序")):
        row = report["static_prior_original_topologies"][key]["comparisons"]["static_prior"]
        lines.append(f"| {label} | {interval(row, 0)} | {interval(row, 1)} |")
    lines.extend(["", "零阳性留出集的召回率记为未定义。逐任务发现差值、各指标有效任务数、"
                  "Brier、Recall@50 和静态选例回执见 [统计数据](sensitivity.json)。", ""])
    return "\n".join(lines)


def main():
    source = md.OUT / "paired_results.json"
    report = read_json(source)
    targets = (*ev.admitted_profiles(*ev.metadrive_design()), md.AIM)
    scenes = (*ev.SCENES["metadrive"], md.CURVE)
    values = stage2_matrix(report, targets, scenes)
    static = METHODS.index("static_prior")
    original = np.ones((len(targets), len(scenes) - 1), dtype=bool)

    def original_static():
        return summarize(values[:, :-1, :, [0, static], :], targets, ("joint", "static_prior"), original)

    legacy = original_static()
    receipts = replace_static(values, report, targets, scenes)
    audit_path = ev.md.ROOT / "physical/audit.json"
    audit = read_json(audit_path)
    target, scene = OUT_OF_ROAD
    rows = [r for r in audit["rows"] if r["scene"] == scene and r["profile"] == target]
    if (len(rows) != 1 or rows[0]["records"] != 1000 or audit["design_sha256"] != ev.metadrive_design()[1]
            or rows[0]["collisions"] != report["native_collisions_per_1000"][f"{scene}/{target}"]):
        raise ValueError("Out-of-road sensitivity requires the registered native audit")
    cohorts, exclusions = sensitivity(values, targets, scenes, report["native_collisions_per_1000"],
                                      rows[0]["out_of_road"])
    output = json_ready({"targets": targets, "scenes": scenes, "seeds": ev.SEEDS, "methods": METHODS,
                         "metrics": stage2.METRICS, "task_metrics": values, "cohorts": cohorts,
                         "excluded_tasks": exclusions, "stage2_report_sha256": ev.digest(source),
                         "out_of_road_audit_sha256": ev.digest(audit_path), "static_receipts": receipts,
                         "static_prior_original_topologies": {"legacy": legacy, "unified": original_static()},
                         "bootstrap": {"unit": "ADS", "replicates": 10000, "seed": 1301, "level": 0.95},
                         "delta": "ours minus comparator in natural metric direction"})
    write_json(OUT / "sensitivity.json", output)
    (OUT / "sensitivity.md").write_text(render(output), encoding="utf-8")


if __name__ == "__main__":
    main()
