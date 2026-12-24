"""Fixed-suite termination and small-cohort summaries must survive the E04 extension."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from filelock import FileLock

from experiments.comparisons.joint_likelihood.policy_regression import POLICIES, TARGET_VERSIONS
from experiments.comparisons.regression import matrix as regression_matrix
from experiments.comparisons.regression.matrix import (
    ALL_POLICIES,
    CONTROLS,
    FORMAL_SCENARIOS,
    audited_metrics,
)
from experiments.comparisons.regression.statistics import contrasts, summarize
from experiments.resume import paid_feedback_hash
from experiments.storage import write_json


def test_fixed_suite_rejects_an_extra_debit_after_q90(tmp_path):
    feedback = [{"scenario_id": str(i), "collision": i == 500} for i in range(502)]
    truth = {"execution_sha256": "truth", "checkpoint_sha256": "checkpoint", "feedback": feedback}
    previous = {"feedback": [{**row, "collision": False} for row in feedback]}
    path = tmp_path / "result.json.gz"
    initial = list(range(20))

    def save(length):
        rows = [{"call": i + 1, "query": i + 1, "index": i, "status": "complete", "account": "target", "scenario_id": str(i),
                 "purpose": "initial" if i < 20 else "target", "feedback": feedback[i]}
                for i in range(length)]
        write_json(path, {"specification": {"truth_sha256": "truth", "checkpoint_sha256": "checkpoint"},
                          "query_ledger": rows, "new_physical_calls": 0, "paid_feedback_hash": paid_feedback_hash(rows),
                          "result": {"selected_indices": list(range(length)), "queries": rows}})

    save(501)
    assert audited_metrics(path, truth, previous, initial)["q90"] == 501
    save(502)
    with pytest.raises(ValueError, match="later of Q90"):
        audited_metrics(path, truth, previous, initial)


def test_policy_ranges_keep_adverse_pairs_and_undefined_recall():
    def pair(policy, scene, version, q90, auc):
        return {"policy": policy, "scene": scene, "version": version, "metrics": {
            "unified": {"q90": q90, "auc_500": auc, "new_in_first_100": 0},
            "legacy_localrel": {"q90": 20 if q90 is not None else None,
                                "auc_500": 0.5 if auc is not None else None, "new_in_first_100": 1}}}

    rows = [pair("a", "s1", "R0", 18, .5), pair("a", "s1", "R1", 18, .5),
            pair("a", "s2", "R0", 22, .25), pair("b", "s2", "R0", 30, .25),
            pair("c", "s1", "R0", None, None)]
    out = contrasts(rows, "legacy_localrel")
    assert out["metrics"]["q90"] == {"mean_delta": 5, "policy_range": [0, 10], "worse_tasks": 2,
                                      "paired_tasks": 4, "paired_policies": 2}
    assert out["metrics"]["new_in_first_100"]["mean_delta"] == -1
    assert out["task_deltas"][-1]["delta"]["q90"] is None


def test_four_policy_matrix_keeps_sac_out_of_unavailable_old_controls():
    rows = []
    scenes = tuple(FORMAL_SCENARIOS)
    for p in ALL_POLICIES:
        methods = ("unified", *CONTROLS) if p == "continuous_sac" else (
            "unified", *CONTROLS, "two_stage", "legacy_localrel", "global_weighting")
        for s in scenes:
            for v in TARGET_VERSIONS:
                rows.append({"policy": p, "scene": s, "version": v, "checkpoint_changed": v == "R1",
                             "reused_stage1": p == "ppo" and v == "R0" and s in scenes[:2],
                             "metrics": {k: {"q90": None, "auc_500": None, "new_in_first_100": 0} for k in methods},
                             "receipts": dict.fromkeys(methods)})
    report = summarize(rows, ALL_POLICIES, scenes, TARGET_VERSIONS, CONTROLS)
    assert report["new_unified_replays"] == 46
    assert report["groups"]["all"]["contrasts"]["detour"]["paired_tasks"] == 48
    assert report["groups"]["all"]["contrasts"]["legacy_localrel"]["paired_tasks"] == 36
    with pytest.raises(ValueError, match="exactly once"):
        summarize([*rows[:-1], rows[0]], ALL_POLICIES, scenes, TARGET_VERSIONS, CONTROLS)


def test_sealed_replay_excludes_sac_until_the_full_matrix(tmp_path, monkeypatch):
    seen = []

    def sealed_tasks(policy, scene):
        assert policy in POLICIES
        return [(policy, scene, version) for version in TARGET_VERSIONS]

    monkeypatch.setattr(regression_matrix, "OUT", tmp_path)
    monkeypatch.setattr(regression_matrix, "initialize_worker", lambda: None)
    monkeypatch.setattr(regression_matrix, "read_json", lambda path: {"both_q90_nonincreasing": True, "rows": []})
    monkeypatch.setattr(regression_matrix, "scene_tasks", sealed_tasks)
    monkeypatch.setattr(regression_matrix, "run_case", seen.append)

    regression_matrix.main(2, sealed_only=True)

    assert len(seen) == 36
    assert set(seen) == {(p, s, v) for p in POLICIES for s in FORMAL_SCENARIOS for v in TARGET_VERSIONS}
    assert not (tmp_path / "paired_results.json").exists()


def test_sac_replays_can_run_while_the_original_matrix_is_locked(tmp_path, monkeypatch):
    sac_started = Event()
    original_started = Event()

    def replay(policies, workers):
        if policies == (regression_matrix.SAC,):
            sac_started.set()
        else:
            assert policies == POLICIES
            original_started.set()
        return list(policies)

    monkeypatch.setattr(regression_matrix, "OUT", tmp_path)
    monkeypatch.setattr(regression_matrix, "initialize_worker", lambda: None)
    monkeypatch.setattr(regression_matrix, "read_json", lambda path: {"both_q90_nonincreasing": True})
    monkeypatch.setattr(regression_matrix, "replay_cases", replay)
    monkeypatch.setattr(regression_matrix, "summarize", lambda rows, *args: {"policies": rows})
    monkeypatch.setattr(regression_matrix, "markdown", lambda report: "\n".join(report["policies"]))

    with ThreadPoolExecutor(1) as pool:
        with FileLock(tmp_path / "regression_matrix.lock"):
            future = pool.submit(regression_matrix.main, 2)
            assert sac_started.wait(5)
            assert not original_started.is_set()
            assert not (tmp_path / "paired_results.json").exists()
        future.result(timeout=5)

    assert original_started.is_set()
    assert (tmp_path / "paired_results.md").read_text(encoding="utf-8").splitlines() == list(ALL_POLICIES)
