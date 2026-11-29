"""Replay the two-platform RSS comparison through isolated paid ledgers."""

import argparse
import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
import torch
from filelock import FileLock

from experiments.budget.protocol import LIMITS
from experiments.history import model_version
from experiments.initialization import initial_indices
from experiments.k_shot import prediction_metrics, split_candidates, validate_result
from experiments.lifelong import iteration_baselines as baseline
from experiments.lifelong.iteration_calibration import OUTPUT, calibrate, highway_history
from experiments.history_transfer_experiment import freeze
from experiments.lifelong_transfer import IN_FAMILY, TARGETS, bank_for
from experiments.metadrive_transfer import evaluate as md
from experiments.metadrive_transfer.incremental import admitted_profiles
from experiments.metadrive_transfer.scene_design import validate_design
from experiments.paired_statistics import json_ready, paired_summary
from experiments.parallel import METHOD_WORKERS, initialize_worker, prepare_processes
from experiments.query import PaidExecution, run_isolated
from experiments.resume import ResumableLedger, paid_feedback_hash
from experiments.scenarios import FORMAL_SCENARIOS
from experiments.schema import QueryFeedback, SafetyMeasurements
from experiments.storage import compact_feedback, compact_result, read_json, write_json
from testing_methods.history_transfer import joint_selection
from testing_methods.history_transfer.joint_learning import contract, train
from testing_methods.history_transfer.joint_likelihood import build_sources, raw_kernel
from testing_methods.history_transfer.lifelong_reliability import risk_beta

BUDGET = {"highway": 200, "metadrive": 100}
SCENES = {"highway": tuple(FORMAL_SCENARIOS), "metadrive": tuple(md.MAPS)}
ROOTS = {"highway": OUTPUT, "metadrive": md.ROOT / "joint_likelihood"}
INIT = 20
SEEDS = (11, 23, 37, 53, 71)
CHECKPOINTS = (0, 5, 10, 20, 50)
ABLATIONS = ("joint", "joint_pretrained_collision_online", "collision_only")
FAIR = ("target_only_fair_joint", "target_only_fair_joint_50", "target_only_collision_only")
METRICS = ("c_budget", "discovery_auc", "sparse_nll", "sparse_recall")
PREDICTION_METRICS = ("nll", "brier", "recall")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadrive_design():
    design = read_json(md.DESIGN)
    validate_design(design)
    return design, digest(md.DESIGN)


def construct(job, *, destination=None):
    platform, scene, mode, lambda_r, lambda_w = job
    if platform == "highway":
        archives = highway_history(scene)
    else:
        archives = md.histories(scene, *metadrive_design())
    directory = destination or ROOTS[platform] / "models" / scene / mode
    joint = mode == "joint"
    base, encoder, scale = train(archives, directory, joint=joint,
                                 lambda_r=lambda_r if joint else 0.0,
                                 lambda_w=lambda_w if joint else 0.0)
    return platform, scene, mode, {
        "target_rho": float(base.correlation), "encoder_rho": float(encoder.correlation),
        "target_noise": float(base.margin_noise) if joint else None,
        "encoder_noise": float(encoder.margin_noise) if joint else None,
        "margin_scale": None if scale is None else asdict(scale),
        "model_sha256": {name: digest(directory / name)
                         for name in ("target_kernel.pt", "historical_encoder.pt")},
    }


def prefetch_metadrive_model(job):
    platform, scene, mode, _, _ = job
    root = ROOTS[platform]
    directory = root / "models" / scene / mode
    if directory.exists():
        return platform, scene, mode, None
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="construction_", dir=root) as temporary:
        checkpoint = Path(temporary) / "model"
        result = construct(job, destination=checkpoint)
        directory.parent.mkdir(parents=True, exist_ok=True)
        try:
            checkpoint.rename(directory)
        except FileExistsError:
            # The normal construction owns the destination if its first stage already arrived.
            return platform, scene, mode, None
        return result


def prefetch_metadrive(workers):
    weights = calibrate(workers)
    prepare_processes()
    jobs = [("metadrive", scene, mode, weights["lambda_r"], weights["lambda_w"])
            for scene in SCENES["metadrive"] for mode in ("collision_only", "joint")]
    with FileLock(OUTPUT / "metadrive_construction.lock", timeout=0):
        with ProcessPoolExecutor(max_workers=min(4, workers), mp_context=mp.get_context("spawn"),
                                 initializer=initialize_worker) as pool:
            for platform, scene, mode, model in pool.map(prefetch_metadrive_model, jobs):
                print(platform, scene, mode, "constructed" if model is not None else "regular construction owns destination", flush=True)


def cached_labels(candidates, native):
    lock = Lock()
    labels = None

    def collect():
        nonlocal labels
        with lock:
            if labels is None:
                labels = np.asarray([native(case).feedback.collision for case in candidates], dtype=bool)
            return labels

    return collect


def make_bank(platform, scene, target, md_design=None):
    if platform == "highway":
        bank = bank_for(scene, target)
        if len(bank.candidates) != 2000 or bank.manifest["environment_seed"] != 81001:
            raise ValueError("Invalid sealed HighwayEnv target bank")
        return bank.candidates, bank.domain, bank.snapshot_fingerprint, bank, cached_labels(bank.candidates, bank)
    design, fingerprint = md_design
    candidates, records, digests, _ = md.physical_feedback(
        scene, target, "target", design["coordinates"][scene]["target"], fingerprint,
    )
    lookup = {case.scenario_id: i for i, case in enumerate(candidates)}

    def reveal(case):
        return md.bank_feedback(case, records[lookup[case.scenario_id]])

    return (candidates, md.public_domain(scene), {"design": fingerprint, "blocks": digests}, reveal,
            cached_labels(candidates, reveal))


def predictor_options(mode, context, weights):
    joint = mode in ("joint", *FAIR[:2], "joint_greedy", "joint_frozen")
    raw_only = mode in FAIR
    trained_joint = mode not in ("collision_only", "target_only_collision_only",
                                 "collision_greedy", "collision_frozen")
    base, sources, scale = context["joint" if trained_joint else "collision_only"]
    if raw_only:
        base = raw_kernel(base, joint=joint)
    return {"pretrained": base, "sources": None if raw_only else sources, "margin_scale": scale,
            "lambda_r": weights["lambda_r"] if joint else 0.0,
            "lambda_w": weights["lambda_w"] if joint and not raw_only else 0.0,
            "joint_online": joint, "raw_only": raw_only,
            "raw_steps": 50 if mode == FAIR[1] else 10,
            "ucb": not raw_only and not mode.endswith("_greedy"),
            "update_source_weights": not mode.endswith("_frozen")}


def validate_ledger(result, ledger, initial, spec):
    rows = compact_feedback(result["queries"])
    paid = compact_feedback(ledger.records)
    idx = result["selected_indices"]
    if (idx[:len(initial)] != initial or len(idx) != ledger.budget or len(set(idx)) != len(idx)
            or idx != [row["index"] for row in paid] or len(idx) != len(rows)
            or paid_feedback_hash([q["feedback"] for q in rows]) !=
            paid_feedback_hash([r["feedback"] for r in paid])):
        raise ValueError("Selection differs from the paid ledger or initialization")
    score = None
    settings = spec.get("settings", {})
    for step, row in enumerate(rows):
        if "prequery_within_variance" not in row:
            continue
        w = np.asarray(row["prequery_component_weights"])
        p = np.asarray(row["prequery_component_probabilities"])
        v = np.asarray(row["prequery_component_epistemic_variances"])
        if (np.any(w < 0) or not np.isclose(w.sum(), 1, atol=1e-12, rtol=0) or
                np.any((p < 0) | (p > 1) | (v < 0)) or row["conditioning_queries"] != step):
            raise ValueError("Invalid prequery component distribution or conditioning prefix")
        if score is None:
            score = np.log(w)
        normalized = np.exp(score - np.logaddexp.reduce(score))
        if not np.allclose(w, normalized, atol=1e-12, rtol=0):
            raise ValueError("Prequery mixture weights differ from preceding joint likelihoods")
        likelihood = np.log(np.clip(p if row["feedback"]["collision"] else 1 - p, 1e-15, None))
        if settings["joint_online"]:
            mean_rss = np.asarray(row["prequery_rss_means"])
            var_rss = np.asarray(row["prequery_rss_variances"])
            scale = spec["margin_scale"]
            margin = (row["feedback"]["safety"]["rss_margin"] - scale["mean"]) / scale["std"]
            likelihood -= 0.5 * settings["lambda_w"] * (
                np.log(2 * np.pi * var_rss) + (margin - mean_rss)**2 / var_rss)
        if not np.allclose(likelihood, row["prequery_log_likelihood"], atol=1e-10, rtol=1e-12):
            raise ValueError("Prequery joint likelihood failed independent recomputation")
        if result["source_weight_updates"]:
            score += likelihood
            score -= np.logaddexp.reduce(score)
        if not np.allclose(np.exp(score), row["component_weights_after_query"], atol=1e-12, rtol=0):
            raise ValueError("Source reliability update differs from the paid likelihood")
        mean = w @ p
        within = w @ v
        between = w @ (p - mean)**2
        expected_beta = (risk_beta(step + 1, ledger.budget, len(initial), float(np.clip(w[:-2].sum(), 0, 1)))
                         if settings["ucb"] and step >= len(initial) else 0.0)
        acquisition = mean + expected_beta * np.sqrt(within + between)
        recomputed = [mean, within, between, expected_beta, acquisition]
        keys = ("prequery_probability", "prequery_within_variance",
                "prequery_disagreement_variance", "risk_beta", "prequery_acquisition")
        if not np.allclose(recomputed, [row[k] for k in keys], atol=1e-12, rtol=0):
            raise ValueError("A paid prediction failed independent mixture recomputation")


def evaluate_mode(platform, scene, target, seed, mode, experiment, bank, context, weights,
                  *, destination=None, ancestry=None):
    candidates, domain, fingerprint, native, truth = bank
    budget = BUDGET[platform]
    split = split_candidates(candidates, seed, budget=budget)
    prediction = experiment == "prediction"
    initial = split["query_order"][:INIT] if prediction or platform == "metadrive" else (
        initial_indices(len(candidates), INIT, seed)
    )
    checkpoints = (*CHECKPOINTS, *((100,) if budget == 200 else ()), budget) if prediction else (0,)
    spec = {"platform": platform, "scene": scene, "target": target, "seed": seed, "mode": mode,
            "experiment": experiment, "bank": fingerprint, "budget": budget, "initial": initial,
            "checkpoints": list(checkpoints), "query_order": split["query_order"] if prediction else None,
            "source_ancestry": ancestry}
    order = spec["query_order"]
    if mode in baseline.DISCOVERY_METHODS[platform]:
        legacy = context["legacy"]
        implementation, options = baseline.selector(mode, legacy, domain, seed, order, checkpoints)
        spec["legacy_contract"] = baseline.identity(mode, legacy, implementation)
        joint_online = mode in baseline.PREDICTION_METHODS
    else:
        implementation = joint_selection.select
        options = predictor_options(mode, context, weights)
        train_spec = options["pretrained"]
        source = options["sources"]
        joint_online = options["joint_online"]
        spec.update(target_model=None if options["raw_only"] else model_version(train_spec),
                    source_model=None if source is None else source["encoder_version"],
                    margin_scale=None if options["margin_scale"] is None else asdict(options["margin_scale"]),
                    settings={k: options[k] for k in ("lambda_r", "lambda_w", "joint_online", "raw_steps",
                                                       "ucb", "update_source_weights")},
                    training_contract=contract(type(train_spec)),
                    selector_sha256=digest(Path(joint_selection.__file__)))
        options.update(domain=domain, query_order=order, snapshot_counts=checkpoints)
    directory = destination or ROOTS[platform] / "paid" / experiment / scene / target / f"seed_{seed}"
    path = directory / f"{mode}.json.gz"

    def reveal(case):
        paid = native(case)
        if not joint_online:
            feedback = QueryFeedback(paid.feedback.scenario_id, paid.feedback.collision,
                                     SafetyMeasurements(float("inf"), float("inf")),
                                     paid.feedback.execution_s)
            return PaidExecution(feedback, [])
        return paid

    ledger = ResumableLedger(
        candidates, budget, reveal, checkpoint_path=directory / f"{mode}_ledger.json.gz",
        specification=spec, paid_execution=lambda i: reveal(candidates[i]), domain=domain,
        joint_feedback=platform == "highway" and joint_online, allow_registration=False,
    )
    if path.exists():
        saved = read_json(path)
        if (saved["specification"] != spec or saved["paid_feedback_hash"] !=
                paid_feedback_hash(compact_feedback(ledger.records))):
            raise ValueError(f"Saved result uses another registered task or ledger: {path}")
        validate_ledger(saved["result"], ledger, initial, spec)
        return saved["metrics"]
    inputs = {"candidates": candidates, "initial_indices": initial, "budget": budget, **options}
    result = run_isolated(implementation, inputs, ledger, wall_limit_s=LIMITS["wall_s"],
                          memory_limit_bytes=LIMITS["child_memory_bytes"])
    validate_ledger(result, ledger, initial, spec)
    ledger.finish()
    labels = truth()
    metrics = {"candidate_count": len(labels), "candidate_collisions": int(labels.sum())}
    if prediction:
        validate_result(result, split, checkpoints=checkpoints)
        metrics["predictions"] = {}
        for snapshot in result["prediction_snapshots"]:
            row, calibration = prediction_metrics(snapshot["probabilities"], labels, split["candidate_ids"],
                                                  split["evaluation_indices"], top=(50, 100))
            metrics["predictions"][str(snapshot["paid_queries"])] = {**row, "calibration": calibration}
        probability = [q.get("prequery_probability") for q in result["queries"]]
        if all(value is not None for value in probability):
            p = np.clip(probability, 1e-12, 1 - 1e-12)
            y = labels[result["selected_indices"]]
            metrics["common_feedback_nll"] = np.where(y, -np.log(p), -np.log1p(-p)).tolist()
            metrics["common_feedback_brier"] = ((p - y)**2).tolist()
    else:
        selected = result["selected_indices"]
        curve = labels[selected].cumsum()
        ids = [candidate.scenario_id for candidate in candidates]
        remainder = sorted(set(range(len(labels))) - set(initial))
        snapshots = result.get("prediction_snapshots", ())
        k0 = {} if not snapshots else prediction_metrics(snapshots[0]["probabilities"], labels, ids, remainder)[0]
        probability = [q.get("prequery_probability") for q in result["queries"]]
        nll, brier = None, None
        if all(value is not None for value in probability):
            p = np.clip(probability, 1e-12, 1 - 1e-12)
            y = labels[selected]
            nll, brier = np.where(y, -np.log(p), -np.log1p(-p)).tolist(), ((p - y)**2).tolist()
        metrics.update(c_budget=int(curve[-1]), discovery_auc=float(curve.mean()), curve=curve.tolist(),
                       k0_nll=k0.get("nll"), k0_recall_50=k0.get("recall_50"), prequery_nll=nll,
                       prequery_brier=brier, resources=result["resources"],
                       equivalent_execution_s=sum(r["feedback"]["execution_s"] for r in ledger.records),
                       decision_s=sum(q.get("selection_s", 0) + q.get("adaptation_s", 0) for q in result["queries"]))
    write_json(path, {"specification": spec, "result": compact_result(result), "metrics": metrics,
                     "paid_feedback_hash": paid_feedback_hash(compact_feedback(ledger.records)),
                     "new_physical_calls": 0})
    return metrics


def context_for(platform, scene, candidates, archives, weights):
    context = {}
    for mode in ("joint", "collision_only"):
        joint = mode == "joint"
        directory = ROOTS[platform] / "models" / scene / mode
        base, encoder, scale = train(archives, directory, joint=joint,
                                     lambda_r=weights["lambda_r"] if joint else 0.0,
                                     lambda_w=weights["lambda_w"] if joint else 0.0)
        sources = build_sources(encoder, archives, candidates, scale)
        sources["encoder_version"] = model_version(encoder)
        context[mode] = (base, sources, scale)
    return context


def gate_protocol(weights):
    return {"scenes": {p: list(s) for p, s in SCENES.items()}, "seeds": list(SEEDS),
            "budget": BUDGET, "initial_count": INIT, "modes": list(ABLATIONS),
            "highway_roster": list(TARGETS), "metadrive_roster": list(admitted_profiles(*metadrive_design())),
            "checkpoints": list(CHECKPOINTS), "sparse_rule": "<10% candidate collisions; MetaDrive merge or roundabout",
            "gate_metrics": list(METRICS), "gate_rho": "separate platform medians of absolute encoder correlation",
            "gate_min_rho": 0.10, "gate_retention": "at least one positive and no negative interval on each platform",
            "lambda_r": weights["lambda_r"], "lambda_w": weights["lambda_w"],
            "bootstrap": {"unit": "ADS", "replicates": 10000, "seed": 1301},
            "new_physical_calls": 0, "result_contract": digest(Path(__file__)),
            "selection_contract": digest(Path(joint_selection.__file__))}


def platform_matrix(platform, weights, seeds, methods, workers):
    design = None if platform == "highway" else metadrive_design()
    targets = TARGETS if design is None else admitted_profiles(*design)
    rows = {}
    ROOTS[platform].mkdir(exist_ok=True)
    matrix_lock = FileLock(ROOTS[platform] / "matrix.lock")
    with matrix_lock, ThreadPoolExecutor(max_workers=workers) as pool, ThreadPoolExecutor(max_workers=1) as cuda:
        for scene in SCENES[platform]:
            archives = highway_history(scene) if design is None else md.histories(scene, *design)
            banks = {target: make_bank(platform, scene, target, design) for target in targets}
            candidates = banks[targets[0]][0]
            if any(bank[0] != candidates for bank in banks.values()):
                raise ValueError("Target ADSs do not share the same frozen coordinates")
            context = context_for(platform, scene, candidates, archives, weights)
            if set(methods).intersection(baseline.DISCOVERY_METHODS[platform]):
                context["legacy"] = baseline.historical_inputs(platform, scene, archives, candidates)
            jobs = {}
            for target in targets:
                for seed in seeds:
                    for mode in methods:
                        for experiment in ("prediction", "discovery"):
                            if experiment == "prediction" and (mode.endswith("_greedy") or
                                    (mode in baseline.DISCOVERY_METHODS[platform] and mode not in baseline.PREDICTION_METHODS)):
                                continue
                            key = scene, target, seed, mode, experiment
                            executor = cuda if mode == "pooled_history" else pool
                            future = executor.submit(evaluate_mode, platform, *key, banks[target], context, weights)
                            jobs[future] = key
            for future in as_completed(jobs):
                row = jobs[future]
                rows[row] = future.result()
                print(platform, *row, "complete", flush=True)
    return targets, rows


def matrix_statistics(platform, targets, rows, seeds, methods):
    values = np.full((len(targets), len(SCENES[platform]), len(seeds), len(methods), len(METRICS)), np.nan)
    recall = "recall_100" if platform == "highway" else "recall_50"
    sparse = []
    for i, target in enumerate(targets):
        for j, scene in enumerate(SCENES[platform]):
            for k, seed in enumerate(seeds):
                for l, mode in enumerate(methods):
                    active = rows[scene, target, seed, mode, "discovery"]
                    predictions = rows.get((scene, target, seed, mode, "prediction"), {}).get("predictions")
                    values[i, j, k, l, :2] = active["c_budget"], active["discovery_auc"]
                    if active["candidate_collisions"] / active["candidate_count"] < 0.10 and (
                        platform == "highway" or scene in ("ramp_merge", "roundabout_yield")
                    ):
                        if k == l == 0:
                            sparse.append([scene, target])
                        if predictions is None:
                            continue
                        metrics = [predictions[str(n)] for n in CHECKPOINTS[1:]]
                        values[i, j, k, l, 2] = np.mean([m["nll"] for m in metrics])
                        if all(m[recall] is not None for m in metrics):
                            values[i, j, k, l, 3] = np.mean([m[recall] for m in metrics])
    baselines = [method for method in methods if method not in ("joint", "joint_pretrained_collision_online")]
    families = (["In-Family" if t in IN_FAMILY else "Cross-Architecture" for t in targets]
                if platform == "highway" else targets)
    comparisons = {reference: paired_summary(values, ads_ids=targets, ads_families=families,
                                            methods=methods, baseline=reference,
                                            lower_better=(False, False, True, False))
                   for reference in baselines}
    return json_ready({"metrics": METRICS, "sparse_tasks": sparse, "seeds": seeds,
                       "comparisons": comparisons})


def replication_details(platform, targets, rows, methods):
    scenes = SCENES[platform]
    recall = "recall_100" if platform == "highway" else "recall_50"
    checkpoints = (*CHECKPOINTS, *((100,) if platform == "highway" else ()), BUDGET[platform])
    shape = len(targets), len(scenes), len(SEEDS), len(methods)
    prediction = np.full((*shape, len(checkpoints), len(PREDICTION_METRICS)), np.nan)
    calibration = np.full((*shape, len(checkpoints) - 1, 2), np.nan)
    resources = []
    for key, metrics in rows.items():
        scene, target, seed, method, experiment = key
        i = (targets.index(target), scenes.index(scene), SEEDS.index(seed), methods.index(method))
        if experiment == "prediction":
            prediction[i] = [[metrics["predictions"][str(k)][m] for m in ("nll", "brier", recall)]
                             for k in checkpoints]
            if "common_feedback_nll" in metrics:
                calibration[i] = [[np.mean(metrics[f"common_feedback_{metric}"][:k]) for metric in ("nll", "brier")]
                                  for k in checkpoints[1:]]
        else:
            resources.append({"scene": scene, "target": target, "seed": seed, "method": method,
                              "decision_s": metrics["decision_s"],
                              "equivalent_execution_s": metrics["equivalent_execution_s"], **metrics["resources"]})
    strata = {"all": np.arange(len(targets))}
    if platform == "highway":
        strata.update(in_family=np.arange(len(IN_FAMILY)), cross_architecture=np.arange(len(IN_FAMILY), len(targets)))
    summaries = {}
    for scope, subset in strata.items():
        ads = [targets[i] for i in subset]
        families = ["In-Family" if t in IN_FAMILY else "Cross-Architecture" for t in ads] if platform == "highway" else ads
        references = ("collision_only", "global_weighting", "pooled_history", *FAIR)
        summaries[scope] = {reference: {
            "prediction": paired_summary(prediction[subset], ads_ids=ads, ads_families=families, methods=methods,
                                         baseline=reference, lower_better=(True, True, False)),
            "calibration": paired_summary(calibration[subset], ads_ids=ads, ads_families=families, methods=methods,
                                          baseline=reference, lower_better=True),
        } for reference in references}
    return json_ready({"checkpoints": checkpoints, "prediction_metrics": PREDICTION_METRICS,
                       "calibration_metrics": ("nll", "brier"), "scopes": summaries,
                       "resources": resources})


def simultaneous_discovery(report, mode):
    references = (FAIR[0], "pooled_history", "random", "static_prior", "scenario_fuzz",
                  "paired_system_active_evaluation")
    comparisons = report["comparisons"]
    design = comparisons[references[0]]["design"]
    index = design["methods"].index(mode)
    differences = np.stack([np.asarray(comparisons[r]["paired"]["ads_gain"])[:, index, :2] for r in references], axis=1)
    count = len(design["ads_ids"])
    values = differences.astype(float)
    if not np.isfinite(values).all():
        raise ValueError("E02 simultaneous comparisons require all six baselines for every ADS")
    choices = np.random.default_rng(1301).integers(0, count, (10000, count))
    alpha = 0.05 / (2 * len(references))
    interval = np.quantile(values[choices].mean(axis=1), (alpha / 2, 1 - alpha / 2), axis=0)
    return json_ready({"method": mode, "comparisons": list(references), "family_size": 12,
                       "metrics": METRICS[:2], "mean_gain": values.mean(axis=0),
                       "ci_low": interval[0], "ci_high": interval[1]})


def verdict(models, reports):
    checks = {}
    for platform, scenes in SCENES.items():
        model_rho = np.abs([models[platform, scene, "joint"]["encoder_rho"] for scene in scenes])
        stats = reports[platform]["comparisons"]["collision_only"]
        index = stats["design"]["methods"].index("joint")
        lows, highs = (stats["paired"][f"gain_ci_{side}"][index] for side in ("low", "high"))
        checks[platform] = {"encoder_abs_rho_median": float(np.median(model_rho)),
                            "positive_intervals": [m for m, low in zip(METRICS, lows) if low is not None and low > 0],
                            "negative_intervals": [m for m, high in zip(METRICS, highs) if high is not None and high < 0]}
    keep = all(c["encoder_abs_rho_median"] >= 0.1 and c["positive_intervals"] and
               not c["negative_intervals"] for c in checks.values())
    return {"decision": "retain_joint" if keep else "collision_only_fallback", "checks": checks}


def run(action, workers):
    OUTPUT.mkdir(exist_ok=True)
    lock = f"{action}.lock" if action.startswith("construct_") else "evaluation.lock"
    with FileLock(OUTPUT / lock, timeout=0):
        if action == "construct_collision":
            weights = {"lambda_r": 0.0, "lambda_w": 0.0}
            modes = ("collision_only",)
        else:
            weights = calibrate(workers)
            modes = ("joint",) if action == "construct_joint" else ("collision_only", "joint")
        prepare_processes()
        initialize_worker()
        jobs = [(platform, scene, mode, weights["lambda_r"], weights["lambda_w"])
                for platform, scenes in SCENES.items() for scene in scenes for mode in modes]
        models = {}
        with ProcessPoolExecutor(max_workers=min(4, workers), mp_context=mp.get_context("spawn"),
                                 initializer=initialize_worker) as pool:
            for platform, scene, mode, row in pool.map(construct, jobs):
                models[platform, scene, mode] = row
        if action.startswith("construct_"):
            return
        freeze(OUTPUT / "evaluation_protocol.json", gate_protocol(weights))
        write_json(OUTPUT / "models.json", [{"platform": p, "scene": s, "mode": m, **d}
                                            for (p, s, m), d in models.items()])
        gate = OUTPUT / "rss_gate.json"
        initial_gate = read_json(gate) if gate.exists() else None
        if action == "replicate" and initial_gate is None:
            raise ValueError("The 5-seed replication requires the completed seed-11 RSS gate")
        seeds = SEEDS if action == "replicate" else SEEDS[:1]
        reports = {}
        for platform in SCENES:
            methods = ABLATIONS
            if action == "replicate":
                methods = (*methods, *FAIR, "joint_greedy", "joint_frozen", "collision_greedy", "collision_frozen",
                           *baseline.DISCOVERY_METHODS[platform])
            targets, rows = platform_matrix(platform, weights, seeds, methods, workers)
            reports[platform] = matrix_statistics(platform, targets, rows, seeds, methods)
            if action == "replicate":
                details = replication_details(platform, targets, rows, methods)
                write_json(ROOTS[platform] / "prediction_and_calibration.json", details)
            write_json(ROOTS[platform] / ("rss_replication.json" if action == "replicate" else "rss_seed_gate.json"),
                       reports[platform])
        decision = {**verdict(models, reports), "seeds": list(seeds), "new_physical_calls": 0}
        if action == "replicate":
            mode = "joint" if decision["decision"] == "retain_joint" else "collision_only"
            write_json(OUTPUT / "discovery_simultaneous.json", simultaneous_discovery(reports["highway"], mode))
            decision["seed_11_decision"] = initial_gate["decision"]
            decision["agreement"] = initial_gate["decision"] == decision["decision"]
            write_json(OUTPUT / "rss_gate_replication.json", decision)
        else:
            write_json(gate, decision)
        print(decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("construct_collision", "construct_joint", "prefetch_metadrive", "gate", "replicate"))
    parser.add_argument("--workers", type=int, default=METHOD_WORKERS)
    args = parser.parse_args()
    if args.action == "prefetch_metadrive":
        prefetch_metadrive(args.workers)
    else:
        run(args.action, args.workers)
