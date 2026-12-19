from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.query import PaidExecution, QueryLedger
from experiments.rss import measurement_contract
from experiments.scenarios import features, sample
from experiments.schema import QueryFeedback, SafetyMeasurements
from testing_methods.history_transfer.joint_learning import adapt
from testing_methods.history_transfer.joint_likelihood import (
    CollisionKernel,
    MarginScale,
    StandardizedJointKernel,
    posterior,
)
from testing_methods.history_transfer.joint_selection import adapt_implicit, select
from testing_methods.history_transfer.supplemental_selection import select as supplemental_select


def test_standardized_kernel_has_monotone_loading_and_observation_noise():
    model = StandardizedJointKernel(2, deep=False)
    x = torch.tensor([[0.0, 0.5], [0.8, 1.0]], dtype=torch.float64)
    covariance = model.kernel(x)
    assert torch.linalg.eigvalsh(covariance).min() > 0
    assert -1 < model.shared_loading < 0
    assert 0.1 < model.margin_noise < 1.0
    state = posterior(model, model.point_mean(2), covariance, [True, False], [-1.0, 1.0])
    torch.testing.assert_close(state.r_factor @ state.r_factor.T,
                               covariance[1::2, 1::2] + torch.eye(2) * model.margin_noise.square())
    assert model.margin_mean == model.log_margin_scale == 0
    assert CollisionKernel(2, deep=False).kernel(x)[::2, 1::2].count_nonzero() == 0


@pytest.mark.parametrize("joint_online", [True, False])
def test_fair_raw_selector_uses_only_preceding_paid_responses(joint_online):
    candidates = sample("car_following", 6, "new")
    base = StandardizedJointKernel(features(candidates).shape[1])

    def evaluate(case):
        value = candidates.index(case)
        safety = SafetyMeasurements(float("inf"), float("inf"), rss_margin=(0.3 * value - 1))
        return PaidExecution(QueryFeedback(case.scenario_id, value % 2 == 0, safety, 0,
                                           measurement_contract()), [])

    options = dict(candidates=candidates, pretrained=base, sources=None, domain=None,
                   initial_indices=[2, 0], budget=4, raw_only=True, joint_online=joint_online,
                   lambda_r=0.25, lambda_w=0.1, margin_scale=MarginScale(-0.25, 0.5),
                   query_order=[2, 0, 3, 1], snapshot_counts=(0, 2, 4))
    original = select(oracle=QueryLedger(candidates, 4, evaluate), **options)

    def changed(case):
        execution = evaluate(case)
        old = execution.feedback
        margin = 1.0 if case == candidates[3] else old.safety.rss_margin
        return PaidExecution(replace(old, safety=replace(old.safety, rss_margin=margin)), [])

    altered = select(oracle=QueryLedger(candidates, 4, changed), **options)
    assert original["selected_indices"] == [2, 0, 3, 1]
    assert [q["conditioning_queries"] for q in original["queries"]] == [0, 1, 2, 3]
    assert original["prediction_snapshots"][:2] == altered["prediction_snapshots"][:2]
    same_last = original["prediction_snapshots"][-1] == altered["prediction_snapshots"][-1]
    assert same_last == (not joint_online)


def test_implicit_online_updates_reproduce_direct_evidence_gradient():
    base = StandardizedJointKernel(2, deep=False).requires_grad_(False)
    x = torch.tensor([[0.0, 0.0], [0.3, 0.2], [0.9, 0.7]], dtype=torch.float64)
    inputs = (base, base.features(x), [True, False, True], [-1.1, 0.7, -0.3], 0.1)
    direct = adapt(*inputs, learning_rate=0.01)
    implicit = adapt_implicit(*inputs, learning_rate=0.01)
    for parameter, other in zip(direct.parameters(), implicit.parameters(), strict=True):
        torch.testing.assert_close(parameter, other, atol=1e-10, rtol=0)


def test_supplemental_quota_forces_a_low_support_query_without_truth():
    candidates = sample("car_following", 18, "new")
    base = StandardizedJointKernel(features(candidates).shape[1])
    coverage = np.linspace(0.0, 1.0, len(candidates))
    sources = {
        "names": ["history"],
        "means": np.zeros((1, len(candidates), 2)),
        "blocks": np.tile(np.eye(2), (1, len(candidates), 1, 1)),
        "weights": np.ones(1),
    }

    def evaluate(case):
        index = candidates.index(case)
        safety = SafetyMeasurements(0.0, 0.0, rss_margin=index / 10)
        return PaidExecution(QueryFeedback(case.scenario_id, index % 2 == 0, safety, 0,
                                           measurement_contract()), [])

    ledger = QueryLedger(candidates, 10, evaluate)
    result = supplemental_select(
        candidates, ledger, pretrained=base, sources=sources, domain=None, initial_indices=[0, 1],
        budget=10, margin_scale=MarginScale(0.0, 1.0), lambda_r=0.1, lambda_w=0.1,
        joint_online=True, coverage=coverage, coverage_policy="quota",
    )
    assert result["selected_indices"] == [row["index"] for row in ledger.records]
    forced = [q for q in result["queries"] if q["forced_coverage"]]
    assert [q["query"] for q in forced] == [10]
    assert coverage[forced[0]["index"]] >= np.quantile(coverage, 0.75)
