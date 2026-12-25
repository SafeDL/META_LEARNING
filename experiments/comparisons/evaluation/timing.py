"""Measure warm early discovery on one retrospective HighwayEnv ADS, once per arm and scene."""

import math
import platform
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch

from experiments.comparisons.evaluation.replay import OUTPUT, load_base_models, model_registry
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.comparisons.joint_likelihood.calibration import highway_history
from experiments.history import model_version
from experiments.initialization import initial_indices
from experiments.parallel import initialize_worker
from experiments.query import QueryLedger, run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback, read_json, write_json
from testing_methods.baselines import joint_selection
from testing_methods.history_transfer.joint_learning import load
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources

DESTINATION = OUTPUT / "five_seed_confirmation/timing.json"
ARMS = ("unified", "two_stage")
THRESHOLD = 1.05
SEED = 1301
TARGET = "target_idm_mobil"
WARMUP = 20
STOP_QUERY = 51
PROTOCOL = {
    "platform": "highway", "target": TARGET, "seed": SEED, "selector_budget": 200,
    "warmup_queries": WARMUP, "window": [WARMUP + 1, STOP_QUERY - 1], "ledger_stop_query": STOP_QUERY,
    "samples_per_arm": 120, "candidate_count": 2000, "scope": "early active discovery",
    "clock": "selection_s + adaptation_s", "timer": "time.perf_counter", "device": "cpu",
    "compute_threads": 1, "precision": "float64", "lambda_r": 0.1, "lambda_w": 0.1,
    "adaptation_steps": 10, "snapshot_counts": [0], "query_order": None,
}


def run_arm(bank, initial, options):
    candidates, domain, _, native, _ = bank
    ledger = QueryLedger(candidates, STOP_QUERY, native, domain=domain,
                         joint_feedback=True, allow_registration=False)
    task = dict(candidates=candidates, domain=domain, initial_indices=initial, query_order=None,
                budget=PROTOCOL["selector_budget"], snapshot_counts=(0,), **options)
    result = run_isolated(joint_selection.select, task, ledger, signal_evaluator_stop=True,
                          wall_limit_s=ev.LIMITS["wall_s"], memory_limit_bytes=ev.LIMITS["child_memory_bytes"])
    if (result["termination"] != "evaluator_stop" or result["actual_queries"] != STOP_QUERY
            or result["maximum_queries"] != task["budget"] or result["feedback_used"] != "joint"
            or not result["source_weight_updates"] or result["selected_indices"][:WARMUP] != initial):
        raise ValueError("Selector did not run the registered discovery task through the stop query")
    samples = [
        {key: row[key] for key in ("query", "index", "conditioning_queries", "selection_s", "adaptation_s")}
        for row in result["queries"][WARMUP:-1]
    ]
    feedback = [row["feedback"] for row in compact_feedback(ledger.records[:WARMUP])]
    selection = math.fsum(row["selection_s"] for row in samples)
    adaptation = math.fsum(row["adaptation_s"] for row in samples)
    return {"selected_indices": result["selected_indices"], "prefix_feedback_sha256": paid_feedback_hash(feedback),
            "selection_s": selection, "adaptation_s": adaptation, "total_s": selection + adaptation,
            "samples": samples}


def arm_options(scene, candidates, registry, weights):
    history = highway_history(scene)
    _, base, spec = next(load_base_models("highway", scene, registry, ("joint",)))
    hashes = registry["highway", scene, "joint"]["model_sha256"]
    path = ev.ROOTS["highway"] / "models" / scene / "joint/historical_encoder.pt"
    if ev.digest(path) != hashes[path.name]:
        raise ValueError(f"Unrecognized historical checkpoint {path}")
    encoder, encoder_spec = load(path)
    if encoder_spec["margin_scale"] != spec["margin_scale"]:
        raise ValueError(f"Historical RSS scale differs across checkpoints in {scene}")
    scale = MarginScale(**spec["margin_scale"])
    # Materialize both sets of history-only candidate priors before spawning either timed selector.
    options = {}
    for arm, source_model in (("unified", base), ("two_stage", encoder)):
        sources = build_sources(source_model, history, candidates, scale)
        sources["encoder_version"] = model_version(source_model)
        options[arm] = ev.predictor_options("joint", {"joint": (base, sources, scale)}, weights)
    return options


def run_scene(scene, order, registry, weights):
    bank = ev.make_bank("highway", scene, TARGET)
    candidates = bank[0]
    initial = initial_indices(len(candidates), WARMUP, SEED)
    options = arm_options(scene, candidates, registry, weights)
    pair = {"order": list(order), "candidate_count": len(candidates), "initial": initial,
            "bank_sha256": bank[2], "model_sha256": registry["highway", scene, "joint"]["model_sha256"]}
    for arm in order:
        pair[arm] = run_arm(bank, initial, options[arm])
        print(scene, arm, "finished", flush=True)
    pair["ratio"] = pair["unified"]["total_s"] / pair["two_stage"]["total_s"]
    return pair


def validate_timing(receipt):
    """Recompute a saved decision from the 240 per-query clocks without opening any execution bank."""
    if (receipt["protocol"] != PROTOCOL or receipt["threshold"] != THRESHOLD
            or receipt["new_physical_calls"] != 0 or receipt["models_retrained"] != 0
            or receipt["blind_target_accessed"] is not False or tuple(receipt["scenes"]) != ev.SCENES["highway"]):
        raise ValueError("Timing receipt differs from the fixed comparison")
    totals = {arm: [] for arm in ARMS}
    expected_initial = initial_indices(PROTOCOL["candidate_count"], WARMUP, SEED)
    for i, pair in enumerate(receipt["scenes"].values()):
        order = ARMS if i % 2 == 0 else ARMS[::-1]
        if (tuple(pair["order"]) != order or pair["initial"] != expected_initial
                or pair["candidate_count"] != PROTOCOL["candidate_count"]
                or pair["unified"]["prefix_feedback_sha256"] != pair["two_stage"]["prefix_feedback_sha256"]):
            raise ValueError("Timing pair differs in order, initialization or common feedback")
        for arm in ARMS:
            data = pair[arm]
            indices = data["selected_indices"]
            if (len(indices) != STOP_QUERY or len(set(indices)) != STOP_QUERY or indices[:WARMUP] != expected_initial
                    or not all(0 <= idx < pair["candidate_count"] for idx in indices)
                    or len(data["samples"]) != STOP_QUERY - 1 - WARMUP):
                raise ValueError("Unexpected paid population or timing sample count")
            for query, row in enumerate(data["samples"], start=WARMUP + 1):
                if (row["query"] != query or row["index"] != indices[query - 1] or row["conditioning_queries"] != query - 1
                        or any(not math.isfinite(row[k]) or row[k] <= 0 for k in ("selection_s", "adaptation_s"))):
                    raise ValueError("Invalid query timing or conditioning prefix")
            for key in ("selection_s", "adaptation_s"):
                if data[key] != math.fsum(row[key] for row in data["samples"]):
                    raise ValueError(f"Incorrect {arm} {key}")
            total = data["selection_s"] + data["adaptation_s"]
            if data["total_s"] != total:
                raise ValueError(f"Incorrect {arm} total")
            totals[arm].append(total)
        if pair["ratio"] != totals["unified"][-1] / totals["two_stage"][-1]:
            raise ValueError("Incorrect paired timing ratio")
    summed = {arm: math.fsum(values) for arm, values in totals.items()}
    ratio = summed["unified"] / summed["two_stage"]
    if (receipt["totals_s"] != summed or receipt["ratio"] != ratio
            or receipt["pass"] is not (ratio <= THRESHOLD)):
        raise ValueError("Timing decision differs from measured costs")
    return receipt


def benchmark():
    if DESTINATION.exists():
        return validate_timing(read_json(DESTINATION))
    initialize_worker()
    if ev.INIT != WARMUP or ev.BUDGET["highway"] != PROTOCOL["selector_budget"] or SEED in ev.SEEDS:
        raise ValueError("Conflicting production discovery configuration")
    weights = read_json(ev.OUTPUT / "evidence_weights.json")
    if (weights["lambda_r"], weights["lambda_w"]) != (PROTOCOL["lambda_r"], PROTOCOL["lambda_w"]):
        raise ValueError("Sealed weights differ from the timing protocol")
    registry = model_registry()
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also prevents silently repeating an interrupted official attempt.
    claim = DESTINATION.with_suffix(".in_progress")
    with claim.open("x", encoding="utf-8") as stream:
        started = datetime.now(timezone.utc).isoformat()
        stream.write(started)
    proc = psutil.Process()
    allowed = proc.cpu_affinity()
    core = min(allowed)
    scenes = {}
    try:
        proc.cpu_affinity([core])
        for i, scene in enumerate(ev.SCENES["highway"]):
            order = ARMS if i % 2 == 0 else ARMS[::-1]
            print(scene, "preparing sealed inputs", flush=True)
            scenes[scene] = run_scene(scene, order, registry, weights)
    finally:
        proc.cpu_affinity(allowed)
    totals = {arm: math.fsum(pair[arm]["total_s"] for pair in scenes.values()) for arm in ARMS}
    ratio = totals["unified"] / totals["two_stage"]
    receipt = {
        "protocol": PROTOCOL, "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "machine": {"platform": platform.platform(), "processor": platform.processor(), "logical_cpu": core,
                    "torch_version": str(torch.__version__), "python_version": platform.python_version()},
        "selector_sha256": ev.digest(Path(joint_selection.__file__)), "scenes": scenes, "totals_s": totals,
        "ratio": ratio, "threshold": THRESHOLD, "pass": ratio <= THRESHOLD,
        "new_physical_calls": 0, "models_retrained": 0, "blind_target_accessed": False,
    }
    validate_timing(receipt)
    write_json(DESTINATION, receipt)
    claim.unlink()
    return receipt


if __name__ == "__main__":
    receipt = benchmark()
    print("Unified / Two-Stage =", receipt["ratio"], "pass =", receipt["pass"])
