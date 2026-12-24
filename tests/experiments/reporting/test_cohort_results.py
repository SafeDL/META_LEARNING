import numpy as np

from experiments.comparisons.evaluation.cohort_results import rss_gate


def test_rss_gate_uses_sparse_tasks_for_predictions_and_all_tasks_for_discovery():
    targets = ("first", "second")
    values = np.zeros((2, 2, 5, 2, 6))
    values[:, :, :, 0, 0] = 3
    values[:, 0, :, 0, 3] = 20
    values[:, 1, :, 1, 3] = 2
    values[:, 1, :, 0, 5] = 0.25
    sparse = np.array([[False, True], [False, True]])
    result = rss_gate(values, sparse, {"s1": 0.2, "s2": -0.6}, targets)
    assert result["passes"]
    assert np.allclose(result["gain"], [3, 0, 2, 0.25])
    assert np.allclose(result["bonferroni_8_sensitivity"]["ci_low"], result["gain"])
    assert result["valid_ads"].tolist() == [2, 2, 2, 2]
    values[0, 1, :, :, 5] = np.nan
    result = rss_gate(values, sparse, {"s1": 0.05, "s2": -0.10}, targets)
    assert result["valid_ads"][-1] == 1
    assert not result["passes"]
