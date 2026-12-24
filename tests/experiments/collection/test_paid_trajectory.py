import json
import time
from dataclasses import replace

import pytest

from controllers.highway.control import Control
from driving_envs.highway.collision_env import execute
from experiments.query import QueryLedger, run_isolated
from experiments.scenarios import sample
from experiments.schema import QueryFeedback, SafetyMeasurements


class Brake:
    def act(self, world):
        return Control(-8, 0)


def trajectory_selector(oracle, *, candidates):
    queries = []
    for index in (0, 1):
        feedback = oracle.query(index, purpose="initial" if index == 0 else "target")
        assert feedback.scenario_id == candidates[index].scenario_id
        assert feedback.trajectory
        queries.append({"index": index, "feedback": feedback.to_dict()})
    return {"queries": queries, "selected_indices": [0, 1]}


def slow_selector(oracle, *, candidates):
    time.sleep(5)
    raise AssertionError("The resource monitor should terminate this process")


def test_query_worker_stops_at_registered_wall_limit_without_executing_candidates():
    scenes = sample("car_following", 1, "new", replicate=82)
    ledger = QueryLedger(scenes, 1, lambda _: pytest.fail("No paid execution is expected"))
    with pytest.raises(TimeoutError, match="wall limit"):
        run_isolated(slow_selector, {"candidates": scenes}, ledger, wall_limit_s=0.1)
    assert not ledger.records


def test_only_paid_executions_disclose_their_actual_trajectory_across_processes():
    scenes = sample("car_following", 3, "new", replicate=83)
    calls = []

    def execute_paid(scene):
        calls.append(scene.scenario_id)
        if scene == scenes[2]:
            raise AssertionError("Unqueried execution was read")
        return execute(Brake(), scene, duration_s=0.2)

    ledger = QueryLedger(scenes, 2, execute_paid, joint_feedback=True)
    assert not calls and not ledger.trajectories
    result = run_isolated(trajectory_selector, {"candidates": scenes}, ledger)
    assert calls == [s.scenario_id for s in scenes[:2]]
    for query, trace in zip(result["queries"], ledger.trajectories):
        assert query["feedback"]["trajectory"] == trace
        assert [f["time_s"] for f in trace] == pytest.approx([0, 0.05, 0.1, 0.15, 0.2])
        assert all("control" in f and "visible_ids" in f for f in trace)


def test_feedback_trace_cannot_mutate_evaluator_evidence():
    scene = sample("car_following", 1, "new", replicate=84)[0]
    execution = execute(Brake(), scene, duration_s=0.2)
    ledger = QueryLedger([scene], 1, lambda _: execution, joint_feedback=True)
    feedback = ledger.query(0)
    restored = QueryFeedback.from_dict(json.loads(json.dumps(feedback.to_dict())))
    assert restored == feedback
    original = execution.trajectory[0]["actors"][0]["x"]
    feedback.trajectory[0]["actors"][0]["x"] = original + 1000
    assert ledger.trajectories[0][0]["actors"][0]["x"] == original
    assert ledger.records[0]["feedback"]["trajectory"][0]["actors"][0]["x"] == original


def test_old_scalar_feedback_shape_and_trace_validation():
    feedback = QueryFeedback("scene", False, SafetyMeasurements(10, 5), 0)
    assert "trajectory" not in feedback.to_dict()
    assert QueryFeedback.from_dict(feedback.to_dict()) == feedback
    with pytest.raises(ValueError, match="timestamps"):
        replace(feedback, trajectory=[{"time_s": 1, "collision": False}] * 2)
    with pytest.raises(ValueError, match="disagree"):
        replace(feedback, trajectory=[{"time_s": 0, "collision": True}])
