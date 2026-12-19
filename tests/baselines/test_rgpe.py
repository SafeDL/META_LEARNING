from types import SimpleNamespace

import numpy as np

from experiments.domain import Domain
from experiments.schema import Scenario
from testing_methods.baselines import rgpe
from tests.fixtures.feedback import Oracle


def test_objective_orders_collision_before_rss():
    scores = rgpe.objective([False, False, True, True], [4, -4, 4, -4])
    assert np.all(np.diff(scores) > 0)


def test_closed_form_loo_matches_explicit_refits_at_fixed_fitted_parameters():
    x = np.array([[0.0], [0.15], [0.34], [0.55], [0.82], [1.0]])
    y = rgpe.objective([False, False, True, True, False, True], [2, 0, -2, -1, 0.5, -0.5])
    target = rgpe.GaussianProcess(x, y)
    assert not np.allclose(target.parameters, rgpe.INITIAL)
    mean, variance, _ = target.leave_one_out()
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        refit = rgpe.GaussianProcess(x[keep], y[keep], parameters=target.parameters)
        prediction, projection = refit.predictions(x[[i]])
        np.testing.assert_allclose(mean[i], prediction[0], atol=1e-12)
        np.testing.assert_allclose(variance[i], refit.variance - (projection[:, 0] ** 2).sum(),
                                   atol=1e-12)


def test_ranked_ensemble_uses_the_common_paid_prefix_and_unique_queries():
    domain = Domain({"gap": (0, 7)}, {"gap": 1}, {})
    cases = [Scenario(f"case-{i}", "car_following", {"gap": i}) for i in range(8)]
    x = domain.features(cases)
    collision = np.array([False] * 4 + [True] * 4)
    margins = np.linspace(1, -1, len(x))
    history = [
        SimpleNamespace(x=x, collision=collision, continuous_margin=margins),
        SimpleNamespace(x=x, collision=~collision, continuous_margin=-margins),
    ]
    oracle = Oracle(cases, collision, margins)
    prefix = [0, 5, 3]

    result = rgpe.select(cases, oracle, history=history, domain=domain, initial_indices=prefix,
                         budget=6, seed=11)

    assert oracle.queried == result["selected_indices"]
    assert oracle.queried[:len(prefix)] == prefix
    assert len(set(oracle.queried)) == 6
    for row in result["queries"][len(prefix):]:
        assert len(row["rank_weights"]) == len(history) + 1
        np.testing.assert_allclose(sum(row["rank_weights"]), 1.0)
        assert np.isfinite(row["expected_improvement"])
