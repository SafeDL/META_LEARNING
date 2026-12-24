"""Pair the expanded MetaDrive cohort with sealed tasks and independently score its ledgers."""

import numpy as np

from experiments.collection.metadrive.external_baselines import METHODS as TREE_AND_FUZZ
from experiments.collection.metadrive.external_baselines import OUTPUT as ORIGINAL_OUTPUT
from experiments.collection.metadrive.external_baselines import SEALED_PROTOCOL_SOURCES
from experiments.collection.metadrive.idm_extension import admitted_profiles
from experiments.comparisons.evaluation import metadrive_replay as md
from experiments.comparisons.evaluation.metadrive_controls import classifier as load_classifier
from experiments.comparisons.evaluation.metadrive_controls import paid_quality
from experiments.comparisons.evaluation.replay import paid_directory
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.paired_statistics import json_ready, paired_summary
from experiments.parallel import initialize_worker
from experiments.resume import paid_feedback_hash
from experiments.storage import read_json, write_json
from testing_methods.baselines.response_baselines.standardized_gp import POOLED, TARGET
from testing_methods.baselines.scenario_fuzz import model as fuzz
from testing_methods.baselines.scenario_fuzz.pool import probabilities as fuzz_probabilities
from testing_methods.common.response import archive_fingerprints, shared_domain
from testing_methods.history_transfer.inference import TARGET_PARAMETERS

PREDICTORS = ("joint", "collision_only", TARGET, POOLED)
METHODS = (*PREDICTORS, *TREE_AND_FUZZ, "random", "static_prior")
METRICS = ("c_budget", "discovery_auc", "prior_nll", "few_shot_nll", "few_shot_brier", "few_shot_recall_50")
LOWER = (False, False, True, True, True, False)
FAIR_GP_PARAMETERS = {
    POOLED: set(TARGET_PARAMETERS),
    TARGET: {*TARGET_PARAMETERS, "raw_shared_fraction", "log_collision_lengthscale",
             "log_rss_lengthscale", "raw_margin_noise"},
}


def receipt_directory(scene, target, seed, experiment, method):
    if scene == md.CURVE or target == md.AIM or method in (TARGET, POOLED):
        return md.paid_directory(scene, target, seed, experiment), False
    if method in md.MODES:
        return paid_directory("metadrive", scene, target, seed, experiment, method), True
    return ev.ROOTS["metadrive"] / "paid" / experiment / scene / target / f"seed_{seed}", True


def execution_durations(scene, target, bank):
    root = md.OUT / md.CURVE if scene == md.CURVE else (md.OUT if target == md.AIM else ev.md.ROOT)
    steps = []
    for i, expected in enumerate(bank[2]["blocks"]):
        path = root / "physical/target" / scene / target / f"block_{i:02d}.json.gz"
        if ev.digest(path) != expected:
            raise ValueError(f"Unrecognized physical execution durations at {path}")
        steps.extend(r["steps"] for r in read_json(path)["records"])
    if len(steps) != len(bank[0]):
        raise ValueError("Physical durations do not cover the candidate library")
    return np.array(steps) * 0.1


def scenario_fuzz_evidence(scene, history, design_hash, archived):
    original = ev.ROOTS["metadrive"] / "external_baseline_protocol.json"
    if ev.digest(original) != archived["protocol_sha256"]:
        raise ValueError("The published MetaDrive comparator protocol has changed")
    protocol_path = md.OUT / "metadrive" / scene / original.name if scene == md.CURVE else original
    protocol = read_json(protocol_path)
    if protocol != {**read_json(original), "design_sha256": design_hash}:
        raise ValueError(f"ScenarioFuzz protocol differs from the frozen design or settings for {scene}")

    directory = (md.OUT / "models/scenario_fuzz" if scene == md.CURVE else ORIGINAL_OUTPUT / "models/scenario_fuzz") / scene
    graph_hash = SEALED_PROTOCOL_SOURCES["fuzz_graphs.py"]
    routes_hash = ev.digest(directory / "public_routes.json")
    definition = f"MetaDrive public conflict routes: {routes_hash}; graph: {graph_hash}"
    path = directory / "classifier.pt"
    fingerprint = ev.digest(path)
    if scene != md.CURVE and fingerprint != archived["scenario_fuzz_checkpoints"][scene]:
        raise ValueError(f"The sealed ScenarioFuzz weights have changed for {scene}")
    _, checkpoint = fuzz.load(path)
    history_hashes = archive_fingerprints(history)
    config = protocol["scenario_fuzz"]["training"]
    coordinates, groups = np.unique(np.concatenate([a.x for a in history]), axis=0, return_inverse=True)
    order = np.random.default_rng(config["seed"]).permutation(len(coordinates))
    held = order[:max(1, round(0.2 * len(order)))]
    validation = np.isin(groups, held)
    losses = np.array([r["historical_validation_focal_loss"] for r in checkpoint["curve"]])
    if (protocol["sources"]["fuzz_graphs.py"] != graph_hash or checkpoint["format"] != "scenariofuzz-public-graph"
            or checkpoint["graph_definition"] != definition or checkpoint["config"] != config
            or checkpoint["parameter_definition"] != shared_domain(history).to_dict()
            or checkpoint["history_fingerprints"] != history_hashes or any(a.role != "history" for a in history)
            or checkpoint["history_ids"] != [a.source_id for a in history]
            or [r["epoch"] for r in checkpoint["curve"]] != list(range(1, config["epochs"] + 1))
            or checkpoint["training_rows"] != int((~validation).sum()) or checkpoint["validation_rows"] != int(validation.sum())
            or checkpoint["training_device"] != "cpu" or checkpoint["training_threads"] != 1
            or checkpoint["held_family"] is not None or not np.isfinite(losses).all()
            or not np.isfinite(checkpoint["training_s"]) or checkpoint["training_s"] <= 0):
        raise ValueError(f"ScenarioFuzz weights differ from the public graph, historical archives or protocol for {scene}")
    return {"classifier_sha256": fingerprint, "protocol_sha256": ev.digest(protocol_path), "history": history_hashes,
            "public_routes_sha256": routes_hash, "graph_builder_sha256": graph_hash, "epochs": config["epochs"],
            "training_coordinates": len(order) - len(held), "validation_coordinates": len(held),
            "best_epoch": int(losses.argmin() + 1), "best_validation_focal_loss": float(losses.min()),
            **{k: checkpoint[k] for k in ("training_s", "training_device", "training_threads",
                                           "training_rows", "validation_rows")}}


def check_receipt(scene, target, seed, experiment, method, bank, labels, durations, split, *,
                  classifier=None, directory=None, platform="metadrive", reused=False, fuzz_responses=None,
                  expected_spec=None):
    if directory is None:
        directory, reused = receipt_directory(scene, target, seed, experiment, method)
    path = directory / f"{method}.json.gz"
    saved = read_json(path)
    ledger = read_json(directory / f"{method}_ledger.json.gz")
    spec, result = saved["specification"], saved["result"]
    if expected_spec is not None and any(spec.get(k) != v for k, v in expected_spec.items()):
        raise ValueError(f"Receipt differs from the registered model or comparison at {path}")
    if platform == "metadrive" and method == "scenario_fuzz":
        if classifier is None:
            raise ValueError(f"ScenarioFuzz requires independently verified classifier evidence for {scene}")
        for field in ("classifier_sha256", "protocol_sha256", "history"):
            if spec.get(field) != classifier[field]:
                raise ValueError(f"ScenarioFuzz {field} differs from the verified input at {path}")
        if fuzz_responses is not None:
            risks, quality = fuzz_responses
            for query in result["queries"]:
                i = query["index"]
                if (not 0 <= i < len(risks) or query["prequery_probability"] != float(risks[i])
                        or query["feedback"]["safety"]["driving_quality_score"] != quality(i)):
                    raise ValueError(f"ScenarioFuzz risk or paid driving quality differs at {path}, index {i}")
    records = ledger["query_ledger"]
    budget = ev.BUDGET[platform]
    if (any(spec[k] != v for k, v in {"platform": platform, "scene": scene, "target": target,
                                       "mode": method, "seed": seed, "budget": budget, "bank": bank[2]}.items())
            or spec.get("experiment", "discovery") != experiment or saved["new_physical_calls"] != 0
            or ledger["status"] != "complete" or len(records) != budget
            or ledger["specification"]["task"] != spec or ledger["paid_feedback_hash"] != saved["paid_feedback_hash"]
            or paid_feedback_hash(records) != ledger["paid_feedback_hash"]):
        raise ValueError(f"Unpaired task, response bank or paid ledger at {path}")
    order = result["selected_indices"]
    ids = split["candidate_ids"]
    initial = (ev.initial_indices(len(labels), ev.INIT, seed) if platform == "highway" and experiment == "discovery"
               else split["query_order"][:ev.INIT])
    if (order[:ev.INIT] != initial or spec["initial"] != initial or len(set(order)) != budget
            or [r["index"] for r in records] != order or len(order) != budget
            or any(not 0 <= i < len(labels) or r["status"] != "complete" or r["call"] != j+1
                   or r["scenario_id"] != ids[i] or r["feedback"]["scenario_id"] != ids[i]
                   or r["feedback"]["collision"] != labels[i] or r["feedback"] != q["feedback"]
                   for j, (r, q, i) in enumerate(zip(records, result["queries"], order, strict=True)))):
        raise ValueError(f"Corrupt paid sequence or mismatched native outcomes at {path}")
    if experiment == "discovery":
        curve = labels[order].cumsum()
        if saved.get("metrics", {}).get("curve", curve.tolist()) != curve.tolist():
            raise ValueError(f"Published discovery curve differs from native outcomes at {path}")
        values = [int(curve[-1]), float(curve.mean())]
    else:
        checkpoints = (*ev.CHECKPOINTS, *((100,) if platform == "highway" else ()), budget)
        if order != split["query_order"] or spec["query_order"] != order:
            raise ValueError(f"Prediction query order differs from the registered sequence at {path}")
        ev.validate_result(result, split, checkpoints=checkpoints)
        recall = "recall_100" if platform == "highway" else "recall_50"
        k_shot = []
        for row in result["prediction_snapshots"]:
            if method in FAIR_GP_PARAMETERS:
                parameters = row["target_parameters"]
                if (parameters.keys() != FAIR_GP_PARAMETERS[method]
                        or not np.isfinite(list(parameters.values())).all()):
                    raise ValueError(f"Invalid fair GP adaptation parameters at {path}")
            k = row["paid_queries"]
            metrics, _ = ev.prediction_metrics(row["probabilities"], labels, ids, split["evaluation_indices"],
                                               top=(50, 100))
            old = saved["metrics"]["predictions"][str(k)]
            if any(old[key] != metrics[key] for key in ("nll", "brier", recall)):
                raise ValueError(f"Published prediction score differs from the fixed holdout at {path}")
            if k == 0:
                prior = metrics["nll"]
            elif k in ev.CHECKPOINTS:
                k_shot.append([metrics["nll"], metrics["brier"], metrics[recall]])
        values = [prior, *np.mean(np.asarray(k_shot, dtype=float), axis=0)]
    costs = result["resources"]
    resources = {"equivalent_simulated_s": float(durations[order].sum()),
                 "paid_physical_wall_s": sum(r["feedback"]["execution_s"] for r in records),
                 "query_selection_adaptation_s": sum(q.get("selection_s", 0) + q.get("adaptation_s", 0)
                                                     for q in result["queries"]),
                 "classifier_inference_s": result.get("model_inference_s", 0),
                 "selector_wall_s": costs["wall_s"], "peak_cpu_bytes": costs["sampled_peak_cpu_bytes"],
                 "peak_cuda_bytes": costs["peak_cuda_allocated_bytes"]}
    if not all(np.isfinite(value) and value >= 0 for value in resources.values()):
        raise ValueError(f"Invalid time or memory measurement at {path}")
    if expected_spec is not None and "device" in expected_spec:
        device = expected_spec["device"]
        if costs["device"] != device or (resources["peak_cuda_bytes"] > 0) != (device == "cuda"):
            raise ValueError(f"GP hardware measurements differ from the registered device at {path}")
    return values, {"file": path.relative_to(ev.md.ROOT.parents[1]).as_posix(),
                    "sha256": ev.digest(path), "paid_feedback_hash": ledger["paid_feedback_hash"],
                    "from_sealed_archive": reused, "experiment": experiment, "method": method, **resources}


def contrasts(values, targets):
    paired = {}
    for i, method in enumerate(METHODS[1:], 1):
        rows = paired_summary(values[:, :, :, [0, i]], ads_ids=targets, ads_families=targets,
                              methods=("joint", method), baseline=method, lower_better=LOWER)["paired"]
        paired[method] = {k: v[0] for k, v in rows.items() if k not in ("ads_gain", "valid_scenes_per_ads")}
    return paired


def paired_table(report):
    names = {"joint": "HRT-JF", "collision_only": "Collision only", POOLED: "Standardized Pooled GP",
             TARGET: "Target-only GP (Unfrozen, 50-step)", "gbdt": "GBDT", "random_forest": "Random Forest",
             "source_mean_ensemble": "Source-mean ensemble", "random": "Random", "static_prior": "Static prior",
             "scenario_fuzz": "ScenarioFuzz"}
    lines = ["# MetaDrive 四拓扑五种子配对结果", "",
             "每个目标与拓扑组合使用同一组 1,000 个候选和五个配对种子，预算为 100 次查询。"
             "差值为 HRT-JF 减对照，先在任务内平均五个种子，再在每个 ADS 内等权平均拓扑。"
             "方括号给出对六个目标 ADS 整块重采样 10,000 次的逐指标 95% 区间。"
             "AIM 教师和带护栏策略共用基础 actor。",
             "", "| 对照 | 拓扑 | ΔC(100) ↑ | Δ发现 AUC ↑ | Δ少反馈 NLL ↓ |",
             "|---|---|---:|---:|---:|"]
    comparisons = [(names[m], "原三拓扑" if m == "scenario_fuzz" and report["missing"] else "全部", r)
                   for m, r in report["comparisons"].items()]
    comparisons.extend([("Static prior", "原三拓扑", report["static_prior_by_scope"]["original_three_topologies"]),
                        ("Static prior", "弯道", report["static_prior_by_scope"]["curve_unified_base"])])
    for name, scope, r in comparisons:
        cells = []
        for k in (0, 1, 3):
            point, lo, hi = (r[v][k] for v in ("gain", "gain_ci_low", "gain_ci_high"))
            if point is None or not np.isfinite(point):
                cells.append("—")
                continue
            if LOWER[k]:
                point, lo, hi = -point, -hi, -lo
            d = 4 if k == 3 else 2
            cells.append(f"{point:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]")
        lines.append(f"| {name} | {scope} | " + " | ".join(cells) + " |")
    curve_classifier = report.get("scenario_fuzz_classifiers", {}).get(md.CURVE)
    if curve_classifier:
        lines.extend(["", f"弯道 ScenarioFuzz 图模型以 {curve_classifier['training_rows']} 条历史执行记录训练，"
                      f"以 {curve_classifier['validation_rows']} 条历史执行记录验证。"
                      f"{curve_classifier['training_device'].upper()} 上完成 {curve_classifier['epochs']} 轮"
                      f"离线训练，共 {curve_classifier['training_s'] / 3600:.2f} 小时。"
                      "六个目标 ADS 的五种子测试共用该模型。"])
    lines.extend(["", "少反馈 NLL 平均 K = 5、10、20、50 的固定留出结果。"
                  "四项非 GP、Random 和 Static prior 只参加主动发现。"
                  "原三拓扑的静态先验沿用封存模型，弯道静态先验使用 HRT-JF 的零反馈排序。",
                  "", "| 目标 ADS | " + " | ".join(report["scenes"]) + " |",
                  "|---|" + "---:|" * len(report["scenes"])])
    for t in report["targets"]:
        lines.append("| " + t + " | " + " | ".join(str(report["native_collisions_per_1000"][f"{s}/{t}"])
                                                     for s in report["scenes"]) + " |")
    lines.extend(["", "表中为每个 1,000 点物理库的原生碰撞总数。留出集零阳性时，召回记为未定义。",
                  "", "[逐任务指标、区间与账本索引](paired_results.json)", ""])
    return "\n".join(lines)


def main():
    initialize_worker()
    design = ev.metadrive_design()
    archived = read_json(ev.ROOTS["metadrive"] / "external_baselines.json")
    sealed = {(r["scene"], r["target"], r["seed"], r["method"]): r["ledger_sha256"]
              for r in archived["rows"]}
    targets = (*admitted_profiles(*design), md.AIM)
    scenes = (*ev.SCENES["metadrive"], md.CURVE)
    if len(targets) != 6 or len(scenes) != 4:
        raise ValueError("The expanded design requires 6 ADS and 4 topologies")
    values = np.full((len(targets), len(scenes), len(ev.SEEDS), len(METHODS), len(METRICS)), np.nan)
    receipts, counts = [], {}
    classifiers = {}
    for s, scene in enumerate(scenes):
        history, banks, design_hash = md.scene_inputs(scene)
        classifiers[scene] = scenario_fuzz_evidence(scene, history, design_hash, archived)
        if scene != md.CURVE:
            banks.update({t: ev.make_bank("metadrive", scene, t, design) for t in targets if t != md.AIM})
        if set(banks) != set(targets):
            raise ValueError(f"Incomplete target roster at {scene}")
        risk = None
        if scene == md.CURVE:
            model, _ = load_classifier(scene, history, train_curve=False)
            candidates = banks[targets[0]][0]
            if any(bank[0] != candidates for bank in banks.values()):
                raise ValueError("Curve ScenarioFuzz tasks do not share the frozen public coordinates")
            risk = fuzz_probabilities(model["classifier"], candidates, graph_fn=model["graph_fn"])
            coordinates = md.curve_design()[0]["coordinates"][scene]["target"]
        for a, target in enumerate(targets):
            bank = banks[target]
            labels = bank[4]()
            durations = execution_durations(scene, target, bank)
            fuzz_responses = None if risk is None else (risk, paid_quality(scene, target, coordinates, bank))
            counts[f"{scene}/{target}"] = int(labels.sum())
            for k, seed in enumerate(ev.SEEDS):
                split = ev.split_candidates(bank[0], seed, budget=ev.BUDGET["metadrive"])
                for m, method in enumerate(METHODS):
                    for experiment in (md.EXPERIMENTS if method in PREDICTORS else ("discovery",)):
                        v, identity = check_receipt(scene, target, seed, experiment, method, bank, labels,
                                                    durations, split, classifier=classifiers.get(scene),
                                                    fuzz_responses=fuzz_responses)
                        if identity["from_sealed_archive"] and method not in md.MODES:
                            if identity["sha256"] != sealed[scene, target, seed, method]:
                                raise ValueError(f"External comparator differs from its sealed report: {identity['file']}")
                        which = slice(0, 2) if experiment == "discovery" else slice(2, None)
                        values[a, s, k, m, which] = v
                        receipts.append(identity)
        print(scene, "paired", flush=True)
    if (len(receipts) != 1680 or len({r["file"] for r in receipts}) != 1680
            or not np.isfinite(values[..., :2]).all()):
        raise ValueError("Duplicate or incomplete comparison")
    resources = {}
    for experiment in md.EXPERIMENTS:
        for method in METHODS if experiment == "discovery" else PREDICTORS:
            runs = [r for r in receipts if r["experiment"] == experiment and r["method"] == method]
            resources[f"{experiment}/{method}"] = {
                "runs": len(runs), **{k: sum(r[k] for r in runs) for k in
                                     ("selector_wall_s", "equivalent_simulated_s", "paid_physical_wall_s",
                                      "query_selection_adaptation_s", "classifier_inference_s")},
                **{k: max(r[k] for r in runs) for k in ("peak_cpu_bytes", "peak_cuda_bytes")}}
    comparisons = contrasts(values, targets)
    del comparisons["static_prior"]  # Original and curve checkpoints implement different K=0 priors.
    report = {"targets": targets, "scenes": scenes, "seeds": ev.SEEDS, "methods": METHODS, "metrics": METRICS,
              "native_collisions_per_1000": counts, "task_metrics": values, "comparisons": comparisons,
              "static_prior_by_scope": {"original_three_topologies": contrasts(values[:, :3], targets)["static_prior"],
                                        "curve_unified_base": contrasts(values[:, 3:], targets)["static_prior"]},
              "complete": True, "missing": [], "resources": resources, "receipts": receipts,
              "scenario_fuzz_classifiers": classifiers,
              "reused": sum(r["from_sealed_archive"] for r in receipts),
              "static_prior_construction": {s: "Unified-Base K=0" if s == md.CURVE else "sealed legacy prior"
                                            for s in scenes},
              "bootstrap": {"unit": "ADS", "replicates": 10000, "seed": 1301},
              "missing_recall": "undefined when the fixed holdout has no native collision"}
    write_json(md.OUT / "paired_results.json", json_ready(report))
    (md.OUT / "paired_results.md").write_text(paired_table(report), encoding="utf-8")


if __name__ == "__main__":
    main()
