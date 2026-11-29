"""Re-evaluate the frozen E04 suites with the RSS-gated algorithm."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from filelock import FileLock

from experiments.history import model_version
from experiments.joint_likelihood.decision import replay_settings
from experiments.lifelong.iteration_calibration import OUTPUT
from experiments.lifelong_seals import sha
from experiments.paired_statistics import json_ready, paired_summary
from experiments.parallel import METHOD_WORKERS, initialize_worker, prepare_processes
from experiments.protocol import ROOT
from experiments.query import run_isolated
from experiments.regression.audit import verify_execution
from experiments.regression.execution import ATTENTION, response_archive
from experiments.regression.fixed_inputs import (
    SEED, VERSIONS, methods_for, paid_reference_records, query_directory, reference_history,
    reference_root, scene_root, version_directory,
)
from experiments.regression.fixed_replay import FixedReplayLedger
from experiments.regression.fixed_report import score
from experiments.regression.lifelong_replay import POLICIES, ROOT as LEGACY, TARGET_VERSIONS, _checked_order
from experiments.regression.preflight import DQN_CONTINUAL
from experiments.resume import paid_feedback_hash
from experiments.scenarios import FORMAL_SCENARIOS
from experiments.schema import QueryFeedback, SafetyMeasurements, Scenario
from experiments.storage import compact_result, read_json, write_json
from testing_methods.common.response import archive_fingerprints, shared_domain
from testing_methods.history_transfer import joint_selection
from testing_methods.history_transfer.joint_learning import contract, source_subset, train
from testing_methods.history_transfer.joint_likelihood import build_sources


class CollisionReplayLedger(FixedReplayLedger):
    def query(self, index, *, purpose):
        feedback = super().query(index, purpose=purpose)
        return QueryFeedback(feedback.scenario_id, feedback.collision,
                             SafetyMeasurements(float("inf"), float("inf")), feedback.execution_s)


def reference_inputs(scene, policy, candidates, registration):
    root = reference_root(scene, policy)
    plan = read_json(root / "protocol.json")
    if policy == DQN_CONTINUAL:
        from experiments.regression.dqn_evaluation import prepare_regression

        _, archives, _, reference, _ = prepare_regression(scene, through=TARGET_VERSIONS[-1])
    else:
        if policy == ATTENTION:
            records = []
            for i, case in enumerate(plan["history"]):
                record = read_json(root / "history" / f"{i:04d}.json.gz")
                verify_execution(record, case, registration["checkpoints"]["h0"]["sha256"])
                if record["purpose"] != "history":
                    raise ValueError("Invalid attention historical feedback purpose")
                records.append(record)
            archives = [response_archive("h0", records, policy)]
        else:
            archives = reference_history(scene, plan, candidates, policy)
        reference = [paid_reference_records(root, plan, i, registration["checkpoints"][v]["sha256"])
                     for i, v in enumerate(TARGET_VERSIONS[:-1], 1)]
    return archives, reference


def run_scene(job):
    policy, scene, family, lambda_r, lambda_w = job
    directory = OUTPUT / "policy_regression" / policy / scene
    registration = read_json(scene_root(scene, policy) / "registration.json")
    candidates = [Scenario(**s) for s in registration["candidates"]]
    if len(candidates) != 2000:
        raise ValueError("E04 requires 2,000 fixed public coordinates")
    initial = registration["initial_indices"]
    history, reference = reference_inputs(scene, policy, candidates, registration)
    training = history
    if len(history) == 1:
        indices = np.random.default_rng(SEED).permutation(len(history[0].scenarios))
        training = [replace(source_subset(history[0], fold), source_id=f"h0_training_fold_{i}")
                    for i, fold in enumerate(np.split(indices, 2))]
    base, encoder, scale = train(training, directory / "models", joint=family == "joint",
                                 lambda_r=lambda_r, lambda_w=lambda_w)
    domain = shared_domain(history)
    rows = []
    for i, version in enumerate(TARGET_VERSIONS):
        current_path = version_directory(scene, "truth", version, policy) / "sealed.json"
        previous_path = version_directory(scene, "truth", VERSIONS[i], policy) / "sealed.json"
        truth, previous = read_json(current_path), read_json(previous_path)
        ids = [s.scenario_id for s in candidates]
        if any([item["scenario_id"] for item in bank["feedback"]] != ids for bank in (truth, previous)):
            raise ValueError("Current and previous responses must share the fixed suite")
        sources = build_sources(encoder, history, candidates, scale)
        controls = {method: query_directory(scene, version, method, policy) / "result.json.gz"
                    for method in methods_for(policy)}
        controls["legacy_localrel"] = LEGACY / policy / scene / current_path.parent.name / "result.json.gz"
        spec = {"method": family, "policy": policy, "scenario": scene, "version": version,
                "truth_sha256": truth["execution_sha256"], "checkpoint_sha256": truth["checkpoint_sha256"],
                "truth_file_sha256": sha(current_path), "previous_file_sha256": sha(previous_path),
                "models": [model_version(base), model_version(encoder)],
                "archive_fingerprints": archive_fingerprints(history), "initial_indices": initial,
                "budget": len(candidates), "margin_scale": None if scale is None else asdict(scale),
                "lambda_r": lambda_r, "lambda_w": lambda_w, "training_contract": contract(type(base)),
                "evidence_gradient": "implicit_at_converged_mode",
                "selector_sha256": sha(Path(joint_selection.__file__)),
                "controls": {method: sha(path) for method, path in controls.items()}}
        target_dir = directory / version_directory(scene, "truth", version, policy).name
        result_path = target_dir / "result.json.gz"
        if result_path.exists():
            saved = read_json(result_path)
            if saved["specification"] != spec:
                raise ValueError("E04 replay changed after registration")
        else:
            ledger_type = FixedReplayLedger if family == "joint" else CollisionReplayLedger
            ledger = ledger_type(truth["feedback"], initial, target_dir, spec)
            options = {"candidates": candidates, "pretrained": base, "sources": sources, "domain": domain,
                       "initial_indices": initial, "budget": len(candidates), "margin_scale": scale,
                       "joint_online": family == "joint", "lambda_r": lambda_r, "lambda_w": lambda_w,
                       "implicit_evidence": True}
            result = run_isolated(joint_selection.select, options, ledger, signal_evaluator_stop=True)
            ledger.finish()
            records = json_ready(ledger.records)
            saved = {"specification": spec, "result": compact_result(result), "query_ledger": records,
                     "paid_feedback_hash": paid_feedback_hash(records), "new_physical_calls": 0}
            write_json(result_path, saved)
        orders = {method: _checked_order(read_json(path), truth, initial) for method, path in controls.items()}
        orders["ours"] = _checked_order(saved, truth, initial)
        left, right = ([item["collision"] for item in x["feedback"]] for x in (previous, truth))
        metrics = {method: score(left, right, order) for method, order in orders.items()}
        changed = previous["checkpoint_sha256"] != truth["checkpoint_sha256"]
        rows.append({"policy": policy, "scene": scene, "version": version,
                     "checkpoint_changed": changed, "metrics": metrics})
        write_json(target_dir / "paired_metrics.json", rows[-1])
        if i < len(reference):
            history.append(response_archive(f"paid_policy_{i + 1}", reference[i], policy))
    return rows


def run(workers=METHOD_WORKERS):
    root = OUTPUT / "policy_regression"
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / "run.lock", timeout=0):
        family, weights = replay_settings()
        jobs = [(policy, scene, family, weights["lambda_r"], weights["lambda_w"])
                for policy in POLICIES for scene in FORMAL_SCENARIOS]
        prepare_processes()
        all_rows = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=initialize_worker) as pool:
            for rows in pool.map(run_scene, jobs):
                all_rows.extend(rows)
        summary = {"algorithm": family, "tasks": len(all_rows), "new_physical_calls": 0, "groups": {}}
        methods = ("ours", *methods_for(POLICIES[0]), "legacy_localrel")
        metrics = ("q90", "auc_500", "new_in_first_100")
        for name, subset in (("updated", [r for r in all_rows if r["checkpoint_changed"]]),
                             ("fixed", [r for r in all_rows if not r["checkpoint_changed"]])):
            policies = tuple(dict.fromkeys(r["policy"] for r in subset))
            slots = tuple(dict.fromkeys((r["scene"], r["version"]) for r in subset))
            values = np.full((len(policies), len(slots), 1, len(methods), len(metrics)), np.nan)
            for row in subset:
                a, s = policies.index(row["policy"]), slots.index((row["scene"], row["version"]))
                values[a, s, 0] = [[row["metrics"][m][k] for k in metrics] for m in methods]
            comparisons = {control: paired_summary(values, ads_ids=policies, ads_families=policies,
                                                   methods=methods, baseline=control,
                                                   lower_better=(True, False, False))
                           for control in methods[1:]} if policies else {}
            summary["groups"][name] = {"tasks": len(subset), "metrics": metrics, "comparisons": comparisons}
        write_json(root / "summary.json", json_ready({**summary, "rows": all_rows}))


if __name__ == "__main__":
    run()
