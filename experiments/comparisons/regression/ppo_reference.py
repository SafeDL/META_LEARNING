"""Replay the two registered PPO R0 smoke tasks against their sealed Two-Stage ledgers."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from filelock import FileLock

from experiments.comparisons.evaluation.replay import OUTPUT
from experiments.comparisons.joint_likelihood.calibration import OUTPUT as SEALED
from experiments.comparisons.joint_likelihood.decision import replay_settings
from experiments.comparisons.joint_likelihood.evaluation import SELECTOR_SOURCE
from experiments.comparisons.joint_likelihood.policy_regression import checked_order
from experiments.comparisons.regression.fixed_inputs import (
    reference_history,
    reference_root,
    scene_root,
    version_directory,
)
from experiments.comparisons.regression.fixed_replay import FixedReplayLedger
from experiments.comparisons.regression.fixed_report import score
from experiments.history import model_version
from experiments.parallel import initialize_worker
from experiments.protocol import ROOT
from experiments.query import run_isolated
from experiments.schema import Scenario
from experiments.source_registration import specification_matches
from experiments.storage import read_json, write_json
from experiments.storage import sha256_file as sha
from testing_methods.baselines import joint_selection
from testing_methods.common.response import archive_fingerprints, shared_domain
from testing_methods.history_transfer.joint_learning import load
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources

SCENES = ("car_following_braking_onset", "cut_in_onset")
DESTINATION = OUTPUT / "blind_validation/policy_regression"
METRICS = ("q90", "auc_500", "new_in_first_100")


def replay_scene(scene):
    registration = read_json(scene_root(scene) / "registration.json")
    original_suite = read_json(ROOT / registration["h0_bank"] / "manifest.json")
    if registration["candidates"] != original_suite["scenarios"]:
        raise ValueError("E04 coordinates differ from the original registered physical suite")
    candidates = [Scenario(**row) for row in registration["candidates"]]
    ids = [s.scenario_id for s in candidates]
    initial = registration["initial_indices"]
    current_path = version_directory(scene, "truth", "R0") / "sealed.json"
    previous_path = version_directory(scene, "truth", "h0") / "sealed.json"
    current, previous = read_json(current_path), read_json(previous_path)
    if len(set(ids)) != 2000 or any(
        [row["scenario_id"] for row in truth["feedback"]] != ids
        or truth["checkpoint_sha256"] != registration["checkpoints"][version]["sha256"]
        for truth, version in ((current, "R0"), (previous, "h0"))
    ):
        raise ValueError("Fixed suite or registered checkpoints changed")
    sealed_dir = SEALED / "policy_regression/ppo" / scene
    sealed_path = sealed_dir / current_path.parent.name / "result.json.gz"
    control = read_json(sealed_path)
    control_order = checked_order(control, current, initial)
    spec = control["specification"]
    history = reference_history(scene, read_json(reference_root(scene) / "protocol.json"), candidates)
    model_path = sealed_dir / "models/target_kernel.pt"
    base, model_spec = load(model_path)
    family, weights = replay_settings()
    identity = {
        "method": family, "policy": "ppo", "version": "R0", "scenario": scene,
        "budget": len(ids), "archive_fingerprints": archive_fingerprints(history),
        "initial_indices": initial, "previous_file_sha256": sha(previous_path),
        "truth_file_sha256": sha(current_path), "margin_scale": model_spec["margin_scale"],
        "training_contract": model_spec["training_contract"],
        "selector_sha256": sha(Path(joint_selection.__file__)),
        "evidence_gradient": "implicit_at_converged_mode", **weights,
    }
    digest = model_version(base)
    if (family != "joint" or spec["models"][0] != digest or not specification_matches(
        {key: spec[key] for key in identity}, identity, source_fields=SELECTOR_SOURCE
    )):
        raise ValueError("Frozen paired replay contract differs from the smoke inputs")
    current_labels = [row["collision"] for row in current["feedback"]]
    previous_labels = [row["collision"] for row in previous["feedback"]]
    control_metrics = score(previous_labels, current_labels, control_order)
    if control_metrics != read_json(sealed_path.parent / "paired_metrics.json")["metrics"]["ours"]:
        raise ValueError("Two-Stage paired metrics differ from its paid ledger")

    task_spec = {**spec, "method": "Unified-Base", "models": [digest, digest],
                 "checkpoint_file_sha256": sha(model_path), "two_stage_result_sha256": sha(sealed_path)}
    directory = DESTINATION / "ppo" / scene / current_path.parent.name
    path = directory / "result.json.gz"
    if path.is_file():
        saved = read_json(path)
        if not specification_matches(saved["specification"], task_spec, source_fields=SELECTOR_SOURCE):
            raise ValueError("Existing HRT-JF replay belongs to a different task")
    else:
        scale = MarginScale(**model_spec["margin_scale"])
        sources = build_sources(base, history, candidates, scale)
        ledger = FixedReplayLedger(current["feedback"], initial, directory, task_spec)
        options = {"candidates": candidates, "pretrained": base, "sources": sources,
                   "domain": shared_domain(history), "initial_indices": initial, "budget": len(ids),
                   "margin_scale": scale, "joint_online": True, "implicit_evidence": True, **weights}
        result = run_isolated(joint_selection.select, options, ledger, signal_evaluator_stop=True)
        saved = ledger.publish(result)
    new_order = checked_order(saved, current, initial)
    new_metrics = score(previous_labels, current_labels, new_order)
    row = {
        "scene": scene, "policy": "ppo", "version": "R0",
        "Two-Stage": {key: control_metrics[key] for key in METRICS},
        "Unified-Base": {key: new_metrics[key] for key in METRICS},
        "unified_minus_two_stage": {key: new_metrics[key] - control_metrics[key] for key in METRICS},
    }
    write_json(directory / "paired_metrics.json", row)
    print(row, flush=True)
    return row


def run():
    initialize_worker()
    DESTINATION.mkdir(parents=True, exist_ok=True)
    with FileLock(DESTINATION / "run.lock", timeout=0), ThreadPoolExecutor(len(SCENES)) as pool:
        rows = list(pool.map(replay_scene, SCENES))
        write_json(DESTINATION / "paired_results.json", {
            "rows": rows, "new_physical_calls": 0, "models_retrained": 0,
            "both_q90_nonincreasing": all(row["unified_minus_two_stage"]["q90"] <= 0 for row in rows),
        })


if __name__ == "__main__":
    run()
