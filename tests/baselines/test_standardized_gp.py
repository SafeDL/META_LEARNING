import numpy as np
import pytest
import torch

from testing_methods.baselines.response_baselines.grouped_gp import (
    GroupedJointPosterior,
    group_responses,
)
from testing_methods.baselines.response_baselines.standardized_gp import forecast
from testing_methods.history_transfer.joint_likelihood import StandardizedJointKernel, posterior


def test_standardized_pool_uses_learned_noise_and_counts_all_replicates():
    torch.set_num_threads(1)
    model = StandardizedJointKernel(1, deep=False).double()
    with torch.no_grad():
        model.raw_margin_noise.fill_(1.4)
    x = np.array([[0.1], [0.1], [0.7], [0.7]])
    labels, margins = [True, False, True, True], [0.2, 0.9, -1.1, -0.4]
    data = group_responses(x, labels, margins)
    dense = posterior(model, model.point_mean(len(x)), model.kernel(x), labels, margins)
    grouped = GroupedJointPosterior(model.point_mean(2), model.kernel(data.x), data,
                                    margin_noise=float(model.margin_noise.detach()))
    assert float(grouped.r_nll.detach()) == pytest.approx(float(dense.r_nll.detach()), abs=1e-10)
    assert float(grouped.state.nll.detach()) == pytest.approx(float(dense.state.nll.detach()), abs=1e-5)


def test_target_only_updates_extra_scalars_without_modifying_initial_kernel():
    torch.set_num_threads(1)
    model = StandardizedJointKernel(2, deep=False).double().requires_grad_(False)
    x = np.array([[0.0, 0.8], [0.3, 0.5], [0.9, 0.2]])
    frozen = {n: p.clone() for n, p in model.named_parameters()}
    _, fitted = forecast(model, x, [0, 1, 1], [0.4, -0.2, -0.6], x, pooled=False, lambda_r=0.1)
    assert set(fitted) == set(frozen)
    for name in ("raw_shared_fraction", "raw_margin_noise", "log_rss_lengthscale", "log_collision_lengthscale"):
        assert fitted[name] != pytest.approx(float(frozen[name]))
    assert all(torch.equal(p, frozen[n]) for n, p in model.named_parameters())
