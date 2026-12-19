from dataclasses import asdict
from types import SimpleNamespace

import pytest

from experiments.adaptive_transfer import reactive_collection as study
from experiments.schema import QueryFeedback, SafetyMeasurements, Scenario
from experiments.storage import read_json, write_json


def test_trace_requires_native_clock_collision_and_geometry():
    actor = {"actor_id": "ego", "x": 0, "y": 4, "speed": 20, "heading": 0, "length": 5, "width": 2}
    trace = [{"time_s": tick * study.PHYSICS_DT, "actors": [actor], "collision": tick == 4,
              "native_background_collisions": [("guard_rear", "lead")] if tick == 2 else []}
             for tick in range(5)]
    stats = study.trace_stats(trace, True, [0], 10, ())
    assert stats["simulated_s"] == 0.2
    assert stats["native_background_collisions"] == [("guard_rear", "lead")]
    with pytest.raises(ValueError, match="decision clock"):
        study.trace_stats(trace, True, [1], 10, ())
    with pytest.raises(ValueError, match="terminal event"):
        study.trace_stats(trace, False, [0], 10, ())
    trace[1]["time_s"] = 0.06
    with pytest.raises(ValueError, match="physics clock"):
        study.trace_stats(trace, True, [0], 10, ())


def test_pilot_blocks_spawn_changes_background_collisions_and_degenerate_rates():
    candidates = list(range(study.PILOT_COUNT))
    banks = {}
    for scene in study.SCENES:
        for target in study.TARGETS:
            for arm in study.CONDITIONS:
                banks[scene, target, arm] = SimpleNamespace(
                    candidates=candidates.copy(), indices=dict(enumerate(candidates)), snapshot_fingerprint="fixture",
                    manifest={"environment_seed": 81001, "collection": {
                        "episodes": len(candidates), "collisions": 15, "background_collision_episodes": 0,
                        "geometry_sha256": "spawn",
                    }},
                )
    assert study.pilot_gate(banks)["passed"]
    scene = study.SCENES[0]
    for target in study.TARGETS[:3]:
        banks[scene, target, "reactive"].manifest["collection"].update(
            collisions=0, background_collision_episodes=1, geometry_sha256="different",
        )
    report = study.pilot_gate(banks)
    assert not report["passed"]
    assert not any(report["checks"][scene].values())
    assert all(report["checks"][study.SCENES[1]].values())
    banks[scene, study.TARGETS[0], "reactive"].candidates.reverse()
    with pytest.raises(ValueError, match="incomplete or unpaired"):
        study.pilot_gate(banks)


def test_formal_geometry_audit_uses_native_frames_for_each_candidate():
    candidates = [SimpleNamespace(scenario_id="a"), SimpleNamespace(scenario_id="b")]
    ego = {"actor_id": "ego", "x": 0, "y": 4, "speed": 20, "heading": 0, "length": 5, "width": 2}
    guard = {**ego, "actor_id": "guard_rear", "x": -20}

    class Bank:
        def __init__(self, fingerprint, actors):
            self.candidates = candidates
            self.manifest = {"environment_seed": 81001}
            self.snapshot_fingerprint = fingerprint
            self.actors = actors

        def __call__(self, candidate):
            frame = {"time_s": 0, "actors": self.actors[candidate.scenario_id]}
            return SimpleNamespace(feedback=SimpleNamespace(scenario_id=candidate.scenario_id), trajectory=[frame])

    scripted = Bank("scripted", {"a": [ego, guard], "b": [ego, guard]})
    reactive = Bank("reactive", {"a": [guard, ego], "b": [ego, guard]})
    proof = study.paired_initial_geometry(scripted, reactive)
    assert proof["episodes"] == 2
    assert proof["scripted_bank_sha256"] == "scripted"
    assert proof["reactive_bank_sha256"] == "reactive"
    reactive.actors["b"] = [ego, {**guard, "x": -21}]
    with pytest.raises(ValueError, match="initial geometry differs for b"):
        study.paired_initial_geometry(scripted, reactive)


def test_formal_refuses_to_create_missing_pilot_banks(tmp_path, monkeypatch):
    scene = study.SCENES[0]
    monkeypatch.setattr(study, "DESTINATION", tmp_path / "reactive")
    monkeypatch.setattr(study, "SCENES", (scene,))
    monkeypatch.setattr(study, "preflight", lambda **_: {"scenes": {scene: {"environment_seed": 81001}}})
    monkeypatch.setattr(study, "scene_inputs", lambda _: ({}, [], {}, {}))
    monkeypatch.setattr(study, "prepare_processes", lambda: None)

    def unexpected_collection(*_):
        pytest.fail("Formal collection reached the worker without a pilot")

    monkeypatch.setattr(study, "collect_bank", unexpected_collection)
    with pytest.raises(ValueError, match="Complete the paired pilot"):
        study.collect("formal")


def test_collection_resumes_from_receipts_after_failure(tmp_path, monkeypatch):
    cases = [Scenario(str(index), "cut_out_rear_gap", {"ego_speed_mps": 25, "rear_gap_m": gap,
                                                       "obstacle_distance_m": 120, "lateral_duration_s": 2})
             for index, gap in enumerate((20, 30))]
    submitted = []

    def fake_collect(destination, target, pending, condition, seed, registration, rows):
        submitted.append([index for index, _, _ in pending])
        index, case, output = pending[0]
        feedback = QueryFeedback(case.scenario_id, False, SafetyMeasurements(5, 3, rss_margin=1), 0.2,
                                 rss_contract=study.measurement_contract())
        stats = {"simulated_s": 10, "native_background_collisions": [], "initial_geometry_sha256": str(index),
                 "wall_s": 0.3, "execution_s": 0.2, "collision": False, "rss_margin": 1}
        write_json(output, {"registration": registration, "index": index, "scenario": asdict(case),
                            "feedback": feedback.to_dict(), "trajectory": [], "stats": stats})
        rows[index] = stats
        if len(submitted) == 1:
            raise RuntimeError("interrupted after first receipt")

    monkeypatch.setattr(study, "collect_pending", fake_collect)
    args = tmp_path, "target_uct", cases, "reactive", 81001, "registration"
    with pytest.raises(RuntimeError, match="interrupted"):
        study.collect_bank(*args)
    assert not (tmp_path / "manifest.json").exists()
    bank = study.collect_bank(*args)
    assert bank.manifest["candidate_count"] == 2
    assert study.collect_bank(*args).snapshot_fingerprint == bank.snapshot_fingerprint
    assert submitted == [[0, 1], [1]]

    receipt = bank.execution_path(0)
    payload = read_json(receipt)
    write_json(receipt, {**payload, "registration": "different"})
    with pytest.raises(ValueError, match="another registration"):
        study.collect_bank(*args)
