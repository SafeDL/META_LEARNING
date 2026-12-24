import numpy as np
import pytest

from experiments.comparisons.joint_likelihood import decision, evaluation
from experiments.comparisons.joint_likelihood.calibration import held_fold
from experiments.query import PaidExecution
from experiments.rss import measurement_contract
from experiments.scenarios import features, sample
from experiments.schema import QueryFeedback, SafetyMeasurements
from experiments.storage import write_json
from testing_methods.common.response import ResponseArchive
from testing_methods.history_transfer.joint_likelihood import (
    CollisionKernel,
    MarginScale,
    StandardizedJointKernel,
)


@pytest.mark.parametrize("verdict,method,weight", [
    ("retain_joint", "joint", 0.1),
    ("collision_only_fallback", "collision_only", 0.0),
])
def test_downstream_replays_use_the_five_seed_method(tmp_path, monkeypatch, verdict, method, weight):
    monkeypatch.setattr(decision, "OUTPUT", tmp_path)
    gate_path = tmp_path / "rss_gate_replication.json"
    write_json(tmp_path / "evidence_weights.json", {"lambda_r": 0.1, "lambda_w": 0.25})
    write_json(gate_path, {"seeds": [11], "decision": verdict})
    with pytest.raises(ValueError, match="five"):
        decision.replay_settings()
    write_json(gate_path, {"seeds": list(evaluation.SEEDS), "decision": verdict})
    assert decision.replay_settings() == (
        method, {"lambda_r": weight, "lambda_w": 0.25 if method == "joint" else 0.0}
    )


def test_history_validation_fold_excludes_held_ads_and_coordinates():
    scenarios = sample("car_following", 60, "history")
    history = [ResponseArchive(str(i), "rule", str(i), "history", scenarios,
                               np.zeros(60, dtype=bool), np.full((60, 2), np.inf),
                               rss_margin=np.linspace(-0.9, 0.5, 60) + 0.01 * i,
                               rss_contract=measurement_contract()) for i in range(8)]
    held, order, training = held_fold(history, 2)
    assert held is history[2]
    assert len(training) == 7
    assert len(set(order)) == 51
    coordinates = {held.scenarios[i].coordinate() for i in order}
    assert all(a.source_id != held.source_id for a in training)
    assert not coordinates.intersection(s.coordinate() for a in training for s in a.scenarios)
    scale = MarginScale.historical(training)
    standardized = scale.transform(np.concatenate([a.continuous_margin for a in training]))
    assert standardized.mean() == pytest.approx(0)
    assert standardized.std() == pytest.approx(1)


@pytest.mark.parametrize("mode", [evaluation.FAIR[0], *evaluation.ABLATIONS])
def test_match_paid_and_evaluator_ledgers_across_resume(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(evaluation, "BUDGET", {"metadrive": 4})
    monkeypatch.setattr(evaluation, "INIT", 2)
    monkeypatch.setattr(evaluation, "CHECKPOINTS", (0, 2))
    cases = sample("car_following", 6, "new")
    labels = np.arange(len(cases)) % 2 == 0

    def native(case):
        index = cases.index(case)
        feedback = QueryFeedback(case.scenario_id, bool(labels[index]),
                                 SafetyMeasurements(float("inf"), float("inf"), rss_margin=0.2 * index - 1),
                                 0.01, measurement_contract())
        return PaidExecution(feedback, [])

    dimension = features(cases).shape[1]
    model = StandardizedJointKernel(dimension).requires_grad_(False)
    collision = CollisionKernel(dimension).requires_grad_(False)
    sources = {"names": ["source_a", "source_b"], "weights": np.full(2, 0.5),
               "means": np.tile([[-1.6, 0.4], [-1.2, -0.2]], (len(cases), 1, 1)).transpose(1, 0, 2),
               "blocks": np.tile(np.eye(2) * 0.1, (2, len(cases), 1, 1)), "encoder_version": "synthetic"}
    context = {"joint": (model, sources, MarginScale(-0.5, 0.5)), "collision_only": (collision, sources, None)}
    bank = (cases, None, "synthetic", native, lambda: labels)
    weights = {"lambda_r": 0.1, "lambda_w": 0.1}
    args = ("metadrive", "test_scene", "test_target", 11, mode, "prediction", bank, context, weights)
    result = evaluation.evaluate_mode(*args, destination=tmp_path)
    assert set(result["predictions"]) == {"0", "2", "4"}
    assert len(result["common_feedback_nll"]) == 4
    assert evaluation.evaluate_mode(*args, destination=tmp_path) == result
