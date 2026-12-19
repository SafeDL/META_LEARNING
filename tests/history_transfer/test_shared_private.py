import copy
import math

import numpy as np
import pytest
import torch

from tests.fixtures.inference_reference import logistic_moments, posterior_numpy
from experiments.scenarios import features, sample
from testing_methods.history_transfer.inference import (
    TARGET_PARAMETERS,
    JointPrior,
    adapted_model,
    fit_joint,
    source_tensors,
)
from testing_methods.history_transfer.joint_likelihood import (
    CollisionKernel,
    StandardizedJointKernel,
    component_predictions,
    components,
)
from testing_methods.history_transfer.shared_private import SharedPrivateKernel


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(1)
    torch.manual_seed(1301)


def sources(count):
    rng = np.random.default_rng(19)
    return {
        "names": ["a", "b"],
        "weights": np.array([0.5, 0.5]),
        "means": rng.normal(size=(2, count, 2)),
        "blocks": np.tile(np.array([[0.4, -0.1], [-0.1, 0.2]]), (2, count, 1, 1)),
    }


def test_covariance_matches_independent_three_latent_construction():
    x = np.array([[0, 0.1], [0.2, 0.3], [0.8, 0.7], [0.9, 0.95]])
    model = SharedPrivateKernel(2, deep=False).double()
    with torch.no_grad():
        model.log_lengthscale.fill_(math.log(0.3))
        model.log_collision_lengthscale.fill_(math.log(0.8))
        model.log_rss_lengthscale.fill_(math.log(0.1))
        model.log_scale.fill_(math.log(1.4))
        model.log_margin_scale.fill_(math.log(0.6))
        model.raw_correlation.fill_(math.atanh(0.4))
    loadings = np.array(
        [[1.4 * np.sqrt(0.5), 1.4 * np.sqrt(0.5), 0], [0.6 * 0.4, 0, 0.6 * np.sqrt(1 - 0.4**2)]]
    )
    distance = np.sqrt(np.sum((x[:, None] - x[None]) ** 2, axis=2))
    covariance = np.zeros((len(x), 2, len(x), 2))
    for column, length in enumerate((0.3, 0.8, 0.1)):
        scaled = np.sqrt(5) * distance / length
        kernel = (1 + scaled + scaled**2 / 3) * np.exp(-scaled)
        covariance += np.einsum("ij,a,b->iajb", kernel, loadings[:, column], loadings[:, column])
    actual = model.kernel(x).detach().numpy()
    np.testing.assert_allclose(actual, covariance.reshape(8, 8), atol=1e-12)
    assert np.linalg.eigvalsh(actual).min() > -1e-10
    point_blocks = np.stack([actual[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] for i in range(len(x))])
    np.testing.assert_allclose(model.point_covariance(len(x)).detach(), point_blocks, atol=1e-12)


def test_source_contraction_preserves_marginals_psd_and_zero_cross_output():
    model = SharedPrivateKernel(2, deep=False).double()
    matrix = torch.randn(10, 13, dtype=torch.float64)
    covariance = matrix @ matrix.T
    for loading in (0.0, -0.4, 0.8):
        with torch.no_grad():
            model.raw_correlation.fill_(math.atanh(loading))
        actual = model.source_covariance(covariance).detach()
        torch.testing.assert_close(actual[::2, ::2], covariance[::2, ::2])
        torch.testing.assert_close(actual[1::2, 1::2], covariance[1::2, 1::2])
        torch.testing.assert_close(actual[::2, 1::2], abs(loading) * covariance[::2, 1::2])
        assert torch.linalg.eigvalsh(actual).min() > -1e-10


def test_zero_sharing_disconnects_rss_even_with_correlated_sources_and_raw_component():
    x = features(sample("car_following", 11, "history"))
    joint = StandardizedJointKernel(x.shape[1]).double()
    raw_joint = StandardizedJointKernel(x.shape[1], deep=False).double()
    no_sharing = CollisionKernel(x.shape[1]).double()
    raw_no_sharing = CollisionKernel(x.shape[1], deep=False).double()
    tensors = source_tensors(sources(len(x)), joint)
    reference = joint.point_mean(1)[0].detach()
    indices = list(range(len(x)))
    with torch.no_grad():
        for model, physical, expected_change in (
            (joint, raw_joint, True), (no_sharing, raw_no_sharing, False),
        ):
            predictions = [
                components(
                    model, physical, x, tensors, reference, model.features(x),
                    physical.features(x), [0, 4], [False, True], margins, indices,
                )[:, 0]
                for margins in ([-0.8, -0.4], [0.6, 0.9], None)
            ]
            for prediction in predictions[1:]:
                assert torch.allclose(predictions[0], prediction) is not expected_change


def test_zero_loading_separates_rss_from_collision_hyperparameter_optimization():
    x = features(sample("car_following", 8, "history"))
    base = SharedPrivateKernel(x.shape[1]).double()
    with torch.no_grad():
        base.raw_correlation.zero_()
    models = [copy.deepcopy(base) for _ in range(2)]
    for model, rss in zip(models, ([-0.8] * 4, [0.6] * 4)):
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in TARGET_PARAMETERS and name != "raw_correlation")
        fit_joint(model, x[:4], [False, True, False, True], rss, steps=10)
    for name in ("mean", "log_lengthscale", "log_scale"):
        torch.testing.assert_close(
            getattr(models[0], name), getattr(models[1], name), atol=1e-10, rtol=1e-10
        )
    assert not torch.allclose(models[0].margin_mean, models[1].margin_mean)


def test_block_prediction_matches_independent_dense_gaussian_then_bernoulli_reference():
    x = features(sample("car_following", 11, "history"))
    model = StandardizedJointKernel(x.shape[1]).double()
    physical = StandardizedJointKernel(x.shape[1], deep=False).double()
    reference = model.point_mean(1)[0]
    tensors = source_tensors(sources(len(x)), model)
    paid, labels, margins = [0, 4, 7], [False, True, False], [-0.2, -0.8, 0.4]
    priors = [JointPrior(model, x, reference, s) for s in tensors]
    priors += [JointPrior(model, x, reference), JointPrior(physical, x, reference)]
    ids = list(range(len(x)))
    embeddings = {id(kernel): (kernel, kernel.features(x)) for kernel in (model, physical)}
    actual = component_predictions(priors, embeddings, paid, labels, margins, ids, batch_size=3)[:, 0]
    for predicted, prior in zip(actual, priors):
        mean = prior.mean(ids).detach().numpy().reshape(-1)
        covariance = prior.covariance(ids, ids).detach().numpy()
        rss_ids = 2 * np.array(paid) + 1
        cross = covariance[:, rss_ids]
        rr = covariance[np.ix_(rss_ids, rss_ids)] + float(prior.model.margin_noise.detach())**2 * np.eye(len(paid))
        mean = mean + cross @ np.linalg.solve(rr, np.asarray(margins) - mean[rss_ids])
        covariance = covariance - cross @ np.linalg.solve(rr, cross.T)
        pm, pc = posterior_numpy(mean, covariance, [2 * i for i in paid], labels)
        expected = logistic_moments(pm[::2], np.diag(pc)[::2])[0]
        np.testing.assert_allclose(predicted.detach(), expected, atol=2e-7)


def test_only_six_online_scalars_change_and_private_structure_stays_frozen():
    x = features(sample("car_following", 9, "history"))
    model = SharedPrivateKernel(x.shape[1]).double()
    result = adapted_model(model, x[:4], [False, True, False, False], [-0.2, -0.8, 0.3, 0.5])
    changed = [
        name
        for name, value in result.state_dict().items()
        if not torch.equal(value, model.state_dict()[name])
    ]
    assert changed and set(changed).issubset(TARGET_PARAMETERS)
