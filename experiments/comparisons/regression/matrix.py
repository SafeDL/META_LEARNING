"""Replay HRT-JF on the 48 registered same-lineage regression suites."""

import argparse
import inspect
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from filelock import FileLock

from driving_envs.highway.repair_env import physical_coordinate
from experiments.comparisons.evaluation.replay import OUTPUT
from experiments.comparisons.joint_likelihood import policy_regression as sealed
from experiments.comparisons.joint_likelihood.calibration import OUTPUT as SEALED_OUTPUT
from experiments.comparisons.joint_likelihood.decision import replay_settings
from experiments.comparisons.joint_likelihood.evaluation import SELECTOR_SOURCE
from experiments.comparisons.regression import fixed_inputs as fi
from experiments.comparisons.regression import fixed_replay as fixed
from experiments.comparisons.regression import ppo_reference as smoke
from experiments.comparisons.regression.execution import response_archive
from experiments.comparisons.regression.fixed_report import score
from experiments.comparisons.regression.statistics import markdown, summarize
from experiments.history import model_version
from experiments.parallel import METHOD_WORKERS, initialize_worker
from experiments.query import run_isolated
from experiments.scenarios import FORMAL_SCENARIOS
from experiments.schema import Scenario
from experiments.source_registration import specification_matches
from experiments.storage import read_json, write_json
from experiments.storage import sha256_file as sha
from testing_methods.baselines import joint_selection
from testing_methods.common.response import archive_fingerprints, shared_domain
from testing_methods.history_transfer.joint_learning import load, source_subset
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources

SAC = "continuous_sac"
ALL_POLICIES = (*sealed.POLICIES, SAC)
CONTROLS = ("detour", "birchler", "sdc_scissor", "spectre")
OUT = OUTPUT / "fixed_suite_regression"


def scene_tasks(policy, scene):
    if policy == SAC:
        from experiments.comparisons.regression import sac_regression as sac

        root = sac.OUTPUT / scene
        model_path = root / "models/target_kernel.pt"
    else:
        root = fi.scene_root(scene, policy)
        model_path = SEALED_OUTPUT / "policy_regression" / policy / scene / "models/target_kernel.pt"
    registration = read_json(root / "registration.json")
    candidates = [Scenario(**r) for r in registration["candidates"]]
    coordinates = {physical_coordinate(c) for c in candidates}
    if (len(coordinates) != fi.SUITE_SIZE or len({c.scenario_id for c in candidates}) != fi.SUITE_SIZE
            or registration["initial_indices"] != fi.initial_indices(len(candidates))):
        raise ValueError(f"Invalid fixed suite or common prefix for {policy}/{scene}")
    if policy == SAC:
        h0 = sac.history_inputs(scene, "R0")
        by_round = [h0, *(sac.history_inputs(scene, v) for v in sealed.TARGET_VERSIONS[1:])]
    else:
        h0, reference = sealed.reference_inputs(scene, policy, candidates, registration)
        additions = [response_archive(f"paid_policy_{i}", records, policy) for i, records in enumerate(reference, 1)]
        by_round = [[*h0, *additions[:i]] for i in range(len(sealed.TARGET_VERSIONS))]
    for i, history in enumerate(by_round):
        if (len(history) != len(h0) + i or any(a.role != "history" for a in history)
                or any(physical_coordinate(c) in coordinates for a in history for c in a.scenarios)):
            raise ValueError("Invalid or overlapping historical response archives")
    base, model_spec = load(model_path)
    training = h0
    if len(h0) == 1:
        indices = np.random.default_rng(fi.SEED).permutation(len(h0[0].scenarios))
        training = [replace(source_subset(h0[0], fold), source_id=f"h0_training_fold_{i}")
                    for i, fold in enumerate(np.split(indices, 2))]
    if (model_spec["history_fingerprints"] != archive_fingerprints(training) or model_spec["scenario"] != scene
            or model_spec["lambda_r"] != 0.1):
        raise ValueError(f"Frozen checkpoint differs from the original h0 training inputs at {model_path}")
    for version, history in zip(sealed.TARGET_VERSIONS, by_round, strict=True):
        yield (policy, scene, version, root, registration, candidates, history, model_path, base, model_spec)


def sac_controls(truth, current, initial, history, candidates, directory, scene, version):
    paths = {}
    for mode in CONTROLS:
        folder = directory / "controls" / mode
        path = folder / "result.json.gz"
        spec = {"policy": SAC, "scenario": scene, "method": mode, "version": version,
                "checkpoint_sha256": truth["checkpoint_sha256"], "truth_sha256": truth["execution_sha256"],
                "truth_file_sha256": sha(current), "history": {} if mode == "birchler" else archive_fingerprints(history),
                "initial_indices": initial, "budget": len(candidates), "source_snapshot": None}
        algorithm = {"detour": fixed.detour, "birchler": fixed.greedy,
                     "sdc_scissor": fixed.sdc_scissor, "spectre": fixed.spectre}[mode]
        implementation = Path(inspect.getsourcefile(algorithm))
        runner = Path(fixed.__file__)
        spec["implementation_sha256"] = sha(implementation)
        spec["runner_sha256"] = sha(runner)
        public = {"candidates": candidates, "method": mode, "initial_indices": initial}
        if mode in ("detour", "sdc_scissor"):
            public["history"] = [(s, bool(y)) for a in history for s, y in zip(a.scenarios, a.collision, strict=True)]
        if mode == "spectre":
            public["history"] = history
            spec["selector_settings"] = fixed.spectre.SETTINGS
        if mode == "sdc_scissor":
            spec["selector_settings"] = fixed.sdc_scissor.SETTINGS
        if not path.is_file():
            ledger = fixed.FixedReplayLedger(truth["feedback"], initial, folder, spec)
            result = run_isolated(fixed.fixed_selector, public, ledger, signal_evaluator_stop=True)
            ledger.publish(result)
        if not specification_matches(read_json(path)["specification"], spec, source_fields={
            "implementation_sha256": implementation.relative_to(fi.ROOT).as_posix(),
            "runner_sha256": runner.relative_to(fi.ROOT).as_posix(),
        }):
            raise ValueError(f"Different fixed-suite control at {path}")
        paths[mode] = path
    return paths


def audited_metrics(path, truth, previous, initial, duration=None):
    saved = read_json(path)
    order = sealed.checked_order(saved, truth, initial)
    for i, (row, q) in enumerate(zip(saved["query_ledger"], saved["result"]["queries"], strict=True)):
        if (q["query"] != i + 1 or q["index"] != order[i] or q["feedback"] != row["feedback"]
                or row["scenario_id"] != truth["feedback"][order[i]]["scenario_id"] or row["account"] != "target"
                or row["purpose"] != ("initial" if i < len(initial) else "target")):
            raise ValueError(f"Selector observations differ from the paid feedback at {path}")
    if saved["new_physical_calls"] != 0:
        raise ValueError(f"Unexpected physical call during replay at {path}")
    # score verifies that the paid sequence ends exactly at max(500, Q90), including the zero-collision case.
    metrics = score([r["collision"] for r in previous["feedback"]], [r["collision"] for r in truth["feedback"]], order)
    if duration is not None:
        result = saved["result"]
        metrics["resources"] = {**result["resources"], "equivalent_simulated_s": sum(duration(i) for i in order),
                                "paid_physical_wall_s": sum(r["feedback"]["execution_s"] for r in saved["query_ledger"]),
                                "selection_s": sum(q.get("selection_s", 0) for q in result["queries"]),
                                "adaptation_s": sum(q.get("adaptation_s", 0) for q in result["queries"]),
                                "ranking_s": result.get("ranking_s")}
    return {k: v for k, v in metrics.items() if k != "cumulative_collisions"}


def run_case(task):
    policy, scene, version, root, registration, candidates, history, model_path, base, model_spec = task
    dirname = fi.VERSION_DIRECTORIES[version]
    prior_version = fi.VERSIONS[fi.VERSIONS.index(version) - 1]
    current = root / "truth" / dirname / "sealed.json"
    previous = root / "truth" / fi.VERSION_DIRECTORIES[prior_version] / "sealed.json"
    truth, prior = read_json(current), read_json(previous)
    ids = [c.scenario_id for c in candidates]
    for bank, v in ((truth, version), (prior, prior_version)):
        if ([r["scenario_id"] for r in bank["feedback"]] != ids or bank["checkpoint_sha256"] !=
                registration["checkpoints"][v]["sha256"] or bank["version"] != v
                or sum(r["collision"] for r in bank["feedback"]) != bank["collisions"]):
            raise ValueError(f"Fixed-suite coordinates or policy identity changed for {policy}/{scene}/{v}")
    initial = registration["initial_indices"]
    directory = OUT / "paid" / policy / scene / dirname
    base_id = model_version(base)
    model_sha = sha(model_path)
    family, weights = replay_settings()
    if family != "joint" or weights != {"lambda_r": 0.1, "lambda_w": 0.1}:
        raise ValueError("E04 requires the calibrated joint response model")
    kwargs = {"policy": policy, "scenario": scene, "version": version, "truth_sha256": truth["execution_sha256"],
              "checkpoint_sha256": truth["checkpoint_sha256"], "truth_file_sha256": sha(current),
              "previous_file_sha256": sha(previous), "archive_fingerprints": archive_fingerprints(history),
              "initial_indices": initial, "budget": len(candidates), "margin_scale": model_spec["margin_scale"],
              "training_contract": model_spec["training_contract"], "selector_sha256": sha(Path(joint_selection.__file__)),
              "evidence_gradient": "implicit_at_converged_mode", **weights}
    if policy == SAC:
        controls = sac_controls(truth, current, initial, history, candidates, directory, scene, version)
        spec = {**kwargs, "method": "Unified-Base", "checkpoint_file_sha256": model_sha, "models": [base_id, base_id],
                "controls": {method: sha(path) for method, path in controls.items()}}
    else:
        controls = {m: fi.query_directory(scene, version, m, policy) / "result.json.gz" for m in fi.methods_for(policy)}
        controls["legacy_localrel"] = sealed.LOCALREL_OUTPUT / policy / scene / dirname / "result.json.gz"
        two_stage = SEALED_OUTPUT / "policy_regression" / policy / scene / dirname / "result.json.gz"
        old = read_json(two_stage)["specification"]
        if (old["method"] != family or old["models"][0] != base_id or not specification_matches(
                {key: old[key] for key in kwargs}, kwargs, source_fields=SELECTOR_SOURCE)
                or old["controls"] != {m: sha(p) for m, p in controls.items()}):
            raise ValueError(f"Old E04 controls do not match the frozen task at {two_stage}")
        controls["two_stage"] = two_stage
        controls["global_weighting"] = controls.pop("full")
        spec = {**old, "method": "Unified-Base", "models": [base_id, base_id],
                "checkpoint_file_sha256": model_sha, "two_stage_result_sha256": sha(two_stage)}
    reused = policy == "ppo" and scene in smoke.SCENES and version == "R0"
    path = (smoke.DESTINATION / policy / scene / dirname if reused else directory) / "result.json.gz"
    if reused and not path.is_file():
        raise FileNotFoundError(f"Stage 1 smoke receipt is required at {path}")
    if not path.is_file():
        scale = MarginScale(**model_spec["margin_scale"])
        sources = build_sources(base, history, candidates, scale)
        ledger = fixed.FixedReplayLedger(truth["feedback"], initial, directory, spec)
        public = {"candidates": candidates, "domain": shared_domain(history), "pretrained": base, "sources": sources,
                  "initial_indices": initial, "budget": len(candidates), "margin_scale": scale, "joint_online": True,
                  "implicit_evidence": True, **weights}
        result = run_isolated(joint_selection.select, public, ledger, signal_evaluator_stop=True)
        ledger.publish(result)
    if not specification_matches(read_json(path)["specification"], spec, source_fields=SELECTOR_SOURCE):
        raise ValueError(f"Single-model receipt differs from its paired fixed suite at {path}")
    paths = {"unified": path, **controls}

    @lru_cache(maxsize=None)
    def duration(i):
        if policy == SAC:
            if len(truth["simulated_seconds"]) != len(candidates):
                raise ValueError("SAC duration ledger does not cover the fixed suite")
            return truth["simulated_seconds"][i]
        native = read_json(current.parent / f"{i:06d}.json.gz")
        if (native["scenario"]["scenario_id"] != ids[i] or native["checkpoint_sha256"] != truth["checkpoint_sha256"]
                or native["feedback"] != truth["feedback"][i]):
            raise ValueError("Physical execution time belongs to a different suite response")
        return native["trajectory"][-1]["time_s"]

    metrics = {m: audited_metrics(p, truth, prior, initial, duration) for m, p in paths.items()}
    return {"policy": policy, "scene": scene, "version": version, "checkpoint_changed":
            truth["checkpoint_sha256"] != prior["checkpoint_sha256"], "reused_stage1": reused,
            "metrics": metrics, "receipts": {m: {"path": p.relative_to(fi.ROOT).as_posix(), "sha256": sha(p)}
                                            for m, p in paths.items()}}


def replay_cases(policies, workers):
    task_list = [task for policy in policies for scene in FORMAL_SCENARIOS
                 for task in scene_tasks(policy, scene)]
    if policies == sealed.POLICIES:
        old_rows = read_json(SEALED_OUTPUT / "policy_regression/summary.json")["rows"]
        previous_cost = {(r["policy"], r["scene"], r["version"]): r["metrics"]["ours"]["logical_queries"]
                         for r in old_rows}
        task_list.sort(key=lambda task: previous_cost.get(task[:3], fi.SUITE_SIZE), reverse=True)
    rows = []
    with ThreadPoolExecutor(workers) as pool:
        tasks = {pool.submit(run_case, task): task[:3] for task in task_list}
        for future in as_completed(tasks):
            rows.append(future.result())
            print(*tasks[future], "verified", flush=True)
    return rows


def main(workers, *, sealed_only=False):
    initialize_worker()
    OUT.mkdir(parents=True, exist_ok=True)
    if not read_json(smoke.DESTINATION / "paired_results.json")["both_q90_nonincreasing"]:
        raise ValueError("Stage 1 E04 smoke gate did not pass")
    sac_rows = []
    if not sealed_only:
        # SAC uses separate task directories and can finish while the original policies run.
        with FileLock(OUT / "regression_sac.lock"):
            sac_rows = replay_cases((SAC,), workers)
    with FileLock(OUT / "regression_matrix.lock", timeout=0 if sealed_only else -1):
        rows = replay_cases(sealed.POLICIES, workers)
        if sealed_only:
            print("Sealed-policy E04 replay verified", len(rows), "tasks", flush=True)
            return
        report = summarize([*rows, *sac_rows], ALL_POLICIES, tuple(FORMAL_SCENARIOS), sealed.TARGET_VERSIONS, CONTROLS)
        write_json(OUT / "paired_results.json", report)
        (OUT / "paired_results.md").write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, METHOD_WORKERS + 1), default=METHOD_WORKERS)
    parser.add_argument("--sealed-only", action="store_true",
                        help="Replay the three policies with already sealed physical suites and response models.")
    args = parser.parse_args()
    main(args.workers, sealed_only=args.sealed_only)
