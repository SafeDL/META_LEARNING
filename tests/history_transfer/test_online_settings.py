"""Configured fitting must reproduce development fits and preserve information boundaries."""

import copy

import numpy as np
import pytest
import torch

from testing_methods.baselines.response_baselines.fitting import FitSettings, adapted_online
from testing_methods.baselines.response_baselines.pooled_gp import predict_pooled
from testing_methods.history_transfer.shared_private import SharedPrivateKernel


@pytest.mark.parametrize("backend", ["dense", "grouped"])
def test_formal_pooled_settings_reproduce_the_original_default_path(backend):
    torch.set_num_threads(1)
    base = SharedPrivateKernel(1).double()
    x = np.array([[0.1], [0.3], [0.7], [0.9]])
    labels, margins = np.array([False, False, True, True]), np.array([0.4, 0.2, -0.2, -0.5])
    default = predict_pooled(base, x, labels, margins, x, inference_backend=backend)
    explicit = predict_pooled(
        base,
        x,
        labels,
        margins,
        x,
        inference_backend=backend,
        fit_settings=FitSettings(10, 0.003),
    )
    np.testing.assert_allclose(default[0], explicit[0], atol=1e-12, rtol=0)
    assert default[1] == explicit[1]


def test_pooled_settings_reach_both_backends_without_changing_the_frozen_base():
    torch.set_num_threads(1)
    x = np.array([[0.1], [0.3], [0.7], [0.9]])
    labels, margins = np.array([False, False, True, True]), np.array([0.4, 0.2, -0.2, -0.5])
    base = SharedPrivateKernel(1).double()
    before = copy.deepcopy(base.state_dict())
    for p in base.parameters():
        p.requires_grad_(False)
    settings = FitSettings(10, 0.003)
    dense, parameters, _ = predict_pooled(base, x, labels, margins, x, fit_settings=settings)
    grouped, other, _ = predict_pooled(
        base, x, labels, margins, x, inference_backend="grouped", fit_settings=settings
    )
    np.testing.assert_allclose(dense, grouped, atol=1e-10, rtol=0)
    assert set(parameters) == set(other) == set(settings.parameters)
    for name in parameters:
        assert parameters[name] == pytest.approx(other[name], abs=1e-10)
    assert all(torch.equal(value, before[name]) for name, value in base.state_dict().items())


def test_configured_fitting_rejects_unknown_parameters_and_keeps_empty_prior():
    base = SharedPrivateKernel(1, deep=False).double()
    settings = FitSettings(10, 0.01)
    empty = adapted_online(base, np.empty((0, 1)), [], [], settings)
    assert all(
        torch.equal(value, base.state_dict()[name]) for name, value in empty.state_dict().items()
    )
    with pytest.raises(ValueError, match="Unknown online GP parameter"):
        adapted_online(base, np.empty((0, 1)), [], [], FitSettings(10, 0.01, ("unknown",)))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("single_class", [False, True])
def test_implicit_evidence_preserves_the_fixed_fit(device, single_class):
    torch.set_num_threads(1)
    rng = np.random.default_rng(420)
    x = rng.random((75, 5))
    labels = np.zeros(len(x), dtype=bool) if single_class else rng.random(len(x)) < .2
    margins = rng.uniform(-.9, 1.5, len(x))
    base = SharedPrivateKernel(x.shape[1], deep=False).double().to(device)
    fit = FitSettings(10, 0.01)
    standard = adapted_online(base, x, labels, margins, fit)
    implicit = adapted_online(base, x, labels, margins, fit, implicit_evidence=True)
    assert standard.adaptation_diagnostics["objective"] == pytest.approx(
        implicit.adaptation_diagnostics["objective"], abs=1e-12)
    for name in fit.parameters:
        torch.testing.assert_close(getattr(implicit, name), getattr(standard, name), rtol=0, atol=1e-10)
