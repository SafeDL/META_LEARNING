from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.adaptive_transfer import reactive_replay as replay
from experiments.query import PaidExecution
from experiments.scenarios import features
from experiments.schema import QueryFeedback, SafetyMeasurements, Scenario
from experiments.storage import read_json, sha256_file, write_json
from testing_methods.adaptive_transfer import online
from testing_methods.adaptive_transfer.spatial import build_source_priors
from testing_methods.common.response import ResponseArchive
from testing_methods.history_transfer.joint_likelihood import MarginScale, StandardizedJointKernel


def test_replay_uses_only_paid_scalars_and_authenticates_resume(tmp_path, monkeypatch):
    scene = "cut_out_rear_gap"
    cases = [Scenario(str(i), scene, {"ego_speed_mps": 25, "rear_gap_m": 20 + i,
                                     "obstacle_distance_m": 150, "lateral_duration_s": 2})
             for i in range(4)]
    observed = []

    class Bank:
        candidates = cases
        indices = {case.scenario_id: i for i, case in enumerate(cases)}
        snapshot_fingerprint = "test-bank"

        def __call__(self, case):
            observed.append(case.scenario_id)
            collision = case.scenario_id == "2"
            return PaidExecution(QueryFeedback(case.scenario_id, collision, SafetyMeasurements(1, 2), 0.3),
                                 [{"time_s": 0, "collision": False}, {"time_s": 1, "collision": collision}])

    monkeypatch.setattr(replay, "ROOT", tmp_path)
    monkeypatch.setattr(replay.ev, "INIT", 2)
    monkeypatch.setattr(replay.ev, "BUDGET", {"highway": 3})
    monkeypatch.setattr(replay.ev, "initial_indices", lambda *args: [0, 1])

    def selector(*, initial_indices, candidates, budget, domain, oracle):
        assert (initial_indices, candidates, budget) == ([0, 1], cases, 3)
        rows = []
        for index in range(budget):
            feedback = oracle.query(index, purpose="initial" if index < 2 else "target")
            assert feedback.trajectory is None and feedback.safety.rss_margin is None
            rows.append({"index": index, "feedback": feedback.to_dict()})
        return {"selected_indices": [0, 1, 2], "queries": rows}

    def run_once(implementation, public, ledger, **_):
        return implementation(oracle=ledger, **public)

    monkeypatch.setattr(replay, "run_isolated", run_once)
    bank = Bank()
    identity = scene, "fixture", 11, "scripted", "selector"
    args = tmp_path, identity, bank, bank, {"selector": (selector, {}, "collision")}, "registration"
    _, first = replay.replay_task(*args)
    assert first["metrics"]["curve"] == [0, 0, 1]
    assert observed == ["0", "1", "2"]

    def unexpected_replay(*args, **kwargs):
        pytest.fail("A sealed selector was run again")

    monkeypatch.setattr(replay, "run_isolated", unexpected_replay)
    _, resumed = replay.replay_task(*args)
    assert resumed == first
    assert observed == ["0", "1", "2"] * 2
    path = tmp_path / first["path"]
    saved = read_json(path)
    saved["metrics"]["c_budget"] = 2
    write_json(path, saved)
    with pytest.raises(ValueError, match="differs from the paid ledger"):
        replay.replay_task(*args)


def test_rss_disclosure_reads_the_selected_trace_and_strips_it():
    candidate = SimpleNamespace(scenario_id="paid")
    feedback = QueryFeedback("paid", False, SafetyMeasurements(2, 3, rss_margin=0.4), 1,
                             rss_contract=replay.measurement_contract())
    trace = [{"time_s": 0, "collision": False}, {"time_s": 1, "collision": False}]
    paid = replay.disclose(lambda _: PaidExecution(feedback, trace), candidate, "rss")
    assert paid.trajectory is trace and paid.feedback.trajectory is None
    assert paid.feedback.safety.rss_margin == 0.4
    assert paid.feedback.safety.min_ttc_s == float("inf")
    with pytest.raises(ValueError, match="Unregistered reactive replay feedback channel"):
        replay.disclose(lambda _: pytest.fail("A malformed channel read native feedback"), candidate, "unknown")


@pytest.mark.parametrize("mode", [replay.methods.MAIN, replay.methods.FROZEN])
def test_isolated_transfer_reconstructs_weights_from_paid_collision_data(tmp_path, monkeypatch, mode):
    scene = "cut_out_rear_gap"
    domain = replay.DOMAINS[scene]
    cases = [Scenario(str(i), scene, {"ego_speed_mps": 25, "rear_gap_m": 20 + i,
                                     "obstacle_distance_m": 150, "lateral_duration_s": 2}) for i in range(5)]
    history = [replace(case, scenario_id=f"history:{case.scenario_id}",
                       parameters={**case.parameters, "rear_gap_m": 50 + i}) for i, case in enumerate(cases)]
    contract = replay.measurement_contract()
    source = ResponseArchive("source", "fixture", "source", "history", history,
                             np.array([True, False, False, True, False]), np.full((5, 2), np.inf),
                             rss_margin=np.linspace(-0.6, 0.8, 5), rss_contract=contract, domain=domain)
    model = StandardizedJointKernel(features(cases, domain=domain).shape[1]).requires_grad_(False)
    scale = MarginScale.historical([source])
    options = {"pretrained": model, "source_priors": build_source_priors(model, [source], cases, scale),
               "margin_scale": scale, "settings": online.Settings(0.4, frozen_weights=mode == replay.methods.FROZEN,
                                                                  shrink_history=False)}

    class Bank:
        candidates = cases
        indices = {case.scenario_id: i for i, case in enumerate(cases)}
        snapshot_fingerprint = "synthetic-bank"

        def __call__(self, case):
            index = self.indices[case.scenario_id]
            collision = index % 2 == 0
            safety = SafetyMeasurements(1, 2, rss_margin=(index - 2) / 4)
            trace = [{"time_s": 0, "collision": False}, {"time_s": 1, "collision": collision}]
            return PaidExecution(QueryFeedback(case.scenario_id, collision, safety, 0, contract), trace)

    monkeypatch.setattr(replay, "ROOT", tmp_path)
    monkeypatch.setattr(replay.ev, "INIT", 2)
    monkeypatch.setattr(replay.ev, "BUDGET", {"highway": 3})
    monkeypatch.setattr(replay.ev, "initial_indices", lambda *_: [0, 1])
    bank = Bank()
    identity = scene, "fixture", 23, "scripted", mode
    args = tmp_path, identity, bank, bank, {mode: (online.select, options, "rss")}, "registration"
    _, outcome = replay.replay_task(*args)
    assert outcome["maximum_weight_audit_residual"] < 1e-10
    assert outcome["metrics"]["native_simulated_s"] == 3
    assert outcome["metrics"]["native_execution_wall_s"] == 0
    assert outcome["metrics"]["resources"]["sampled_peak_cpu_bytes"] > 0
    path = tmp_path / outcome["path"]
    data = read_json(path)
    assert data["specification"]["sources"] == ["source"]
    assert data["result"]["selected_indices"][:2] == [0, 1]
    assert all("trajectory" not in row["feedback"] for row in data["result"]["queries"])
    data["result"]["queries"][0]["prequery_log_likelihood"][0] += 0.1
    write_json(path, data)
    with pytest.raises(ValueError, match="likelihood differs"):
        replay.replay_task(*args)


def test_pairing_preserves_direction_and_ads_blocks(monkeypatch):
    monkeypatch.setattr(replay, "TARGETS", ("driver_a", "driver_b"))
    monkeypatch.setattr(replay, "SCENES", ("cut_in_onset",))
    monkeypatch.setattr(replay.ev, "SEEDS", (11, 23))
    monkeypatch.setattr(replay.methods, "METHODS", (replay.methods.MAIN, "baseline"))
    records = {}
    for scene, target, seed, mode in product(replay.SCENES, replay.TARGETS, replay.ev.SEEDS, replay.methods.METHODS):
        extra = 1 if target == "driver_a" else 3
        scripted = 5 if mode == "baseline" else 8
        reactive = scripted + extra * (2 if mode == replay.methods.MAIN else 1)
        for arm, value in (("scripted", scripted), ("reactive", reactive)):
            records[scene, target, seed, arm, mode] = {"metrics": {"c_budget": value, "discovery_auc": value}}
    score = replay.score(records)
    assert score["hrt_jf_minus_comparator"]["scripted"]["paired"]["gain"][1, 0] == 3
    assert score["reactive_minus_scripted"][replay.methods.MAIN]["paired"]["gain"][1, 0] == 4
    assert score["change_in_hrt_jf_advantage"]["paired"]["gain"][1, 0] == 2
    records.pop(next(iter(records)))
    with pytest.raises(ValueError, match="Incomplete task count"):
        replay.score(records)


def test_missing_formal_banks_prevent_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "DESTINATION", tmp_path)
    with pytest.raises(ValueError, match="formal reactive collection"):
        replay.run(1)
    assert not (tmp_path / "replay").exists()


def test_original_control_is_bound_to_the_sealed_comparison(tmp_path, monkeypatch):
    methods = replay.methods
    output = tmp_path / "unified_ablation"
    receipt = tmp_path / "archived" / "random.json.gz"
    paired = output / "comparative_evaluation/highway/paired_results.json"
    spec = {"platform": "highway", "scene": "cut_in_onset", "target": "fixture", "seed": 23,
            "mode": "random", "experiment": "discovery"}
    payload = {"specification": spec, "new_physical_calls": 0, "metrics": {"c_budget": 3}}
    write_json(receipt, payload)
    row = {"file": receipt.relative_to(tmp_path).as_posix(), "experiment": "discovery",
           "method": "random", "sha256": sha256_file(receipt)}
    write_json(paired, {"receipts": [row]})
    write_json(output / "completion.json",
               {"artifacts": {paired.relative_to(tmp_path).as_posix(): sha256_file(paired)}})
    monkeypatch.setattr(methods, "ROOT", tmp_path)
    monkeypatch.setattr(methods.cohort_results, "OUTPUT", output)
    monkeypatch.setattr(methods.cohort_results, "directory_for", lambda *_: (receipt.parent, True))

    assert methods.original_receipt("cut_in_onset", "fixture", 23, "random") == (payload, row["sha256"])
    write_json(receipt, {**payload, "metrics": {"c_budget": 4}})
    with pytest.raises(ValueError, match="differs from its sealed comparison"):
        methods.original_receipt("cut_in_onset", "fixture", 23, "random")
    methods.sealed_discovery_receipts.cache_clear()
    write_json(paired, {"receipts": [{**row, "sha256": sha256_file(receipt)}]})
    with pytest.raises(ValueError, match="differs from its sealed manifest"):
        methods.original_receipt("cut_in_onset", "fixture", 23, "random")
