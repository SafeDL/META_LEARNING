"""Evaluate HRT-JF with isolated paid ledgers and inspect sealed controls."""

import hashlib
from dataclasses import asdict
from pathlib import Path
from threading import Lock

import numpy as np

from experiments.collection.metadrive import banks as md
from experiments.collection.metadrive.idm_extension import admitted_profiles as admitted_profiles
from experiments.collection.metadrive.scene_design import validate_design
from experiments.comparisons.joint_likelihood.calibration import OUTPUT
from experiments.comparisons.joint_likelihood.highway import IN_FAMILY as IN_FAMILY
from experiments.comparisons.joint_likelihood.highway import bank_for
from experiments.history import model_version
from experiments.initialization import initial_indices
from experiments.paired_statistics import json_ready
from experiments.prediction_metrics import prediction_metrics, split_candidates, validate_result
from experiments.protocol import LIMITS
from experiments.query import PaidExecution, run_isolated
from experiments.resume import ResumableLedger, paid_feedback_hash
from experiments.scenarios import FORMAL_SCENARIOS
from experiments.schema import QueryFeedback, SafetyMeasurements
from experiments.source_registration import specification_matches
from experiments.storage import compact_feedback, compact_result, read_json, write_json
from testing_methods.baselines import joint_selection
from testing_methods.history_transfer.joint_learning import contract
from testing_methods.history_transfer.joint_likelihood import raw_kernel, risk_beta

BUDGET = {"highway": 200, "metadrive": 100}
SCENES = {"highway": tuple(FORMAL_SCENARIOS), "metadrive": tuple(md.MAPS)}
ROOTS = {"highway": OUTPUT, "metadrive": md.ROOT / "joint_likelihood"}
INIT = 20
SEEDS = (11, 23, 37, 53, 71)
CHECKPOINTS = (0, 5, 10, 20, 50)
ABLATIONS = ("joint", "joint_pretrained_collision_online", "collision_only")
FAIR = ("target_only_fair_joint", "target_only_fair_joint_50", "target_only_collision_only")
METRICS = ("c_budget", "discovery_auc", "sparse_nll", "sparse_recall")
SELECTOR_SOURCE = {"selector_sha256": "testing_methods/baselines/joint_selection.py"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadrive_design():
    design = read_json(md.DESIGN)
    validate_design(design)
    return design, digest(md.DESIGN)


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
    trained_joint = mode not in ("collision_only", "target_only_collision_only")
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
                  *, destination, ancestry=None):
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
    path = destination / f"{mode}.json.gz"
    ledger_path = destination / f"{mode}_ledger.json.gz"
    if any(root in destination.resolve().parents or destination.resolve() == root for root in ROOTS.values()):
        raise ValueError("Sealed two-stage archives are read-only")
    saved = read_json(path) if path.is_file() else None
    registered = (saved["specification"] if saved is not None else
                  read_json(ledger_path)["specification"]["task"] if ledger_path.is_file() else None)
    if registered is not None:
        expected = spec.copy()
        if registered["training_contract"] == contract(type(train_spec), sealed=True):
            expected["training_contract"] = registered["training_contract"]
        if not specification_matches(registered, expected, source_fields=SELECTOR_SOURCE):
            raise ValueError(f"Saved result uses another registered task or selector: {path}")
        spec = registered

    def reveal(case):
        paid = native(case)
        if not joint_online:
            feedback = QueryFeedback(paid.feedback.scenario_id, paid.feedback.collision,
                                     SafetyMeasurements(float("inf"), float("inf")),
                                     paid.feedback.execution_s)
            return PaidExecution(feedback, [])
        return paid

    ledger = ResumableLedger(
        candidates, budget, reveal, checkpoint_path=ledger_path,
        specification=spec, paid_execution=lambda i: reveal(candidates[i]), domain=domain,
        joint_feedback=platform == "highway" and joint_online, allow_registration=False,
    )
    if saved is not None:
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
