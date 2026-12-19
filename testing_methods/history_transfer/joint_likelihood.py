"""Standardized RSS, monotone coupling and prequential joint evidence."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from experiments.scenarios import features
from testing_methods.common.classification import NODES, WEIGHTS
from testing_methods.common.response import shared_domain, source_weights

from .inference import JointPosterior, JointPrior, initial_weights, source_tensors
from .model import MARGIN_NOISE
from .shared_private import SharedPrivateKernel

BETA = 0.35
MISMATCH_MULTIPLIER = 1.5


def logistic_moments(mean, variance):
    nodes = torch.as_tensor(NODES, dtype=mean.dtype, device=mean.device)
    weights = torch.as_tensor(WEIGHTS, dtype=mean.dtype, device=mean.device)
    latent = mean[..., None] + (2 * variance.clamp_min(1e-12)).sqrt()[..., None] * nodes
    probability = latent.sigmoid()
    average = probability @ weights
    variance = (probability.square() @ weights - average.square()).clamp_min(0)
    return average, variance


def risk_beta(query, budget, initial_count, historical_mass):
    if not 0 <= initial_count < query <= budget or not 0 <= historical_mass <= 1:
        raise ValueError("Risk-UCB requires an active query and a valid historical weight")
    remaining_fraction = (budget - query) / (budget - initial_count)
    return BETA * remaining_fraction * (1 + MISMATCH_MULTIPLIER * (1 - historical_mass))


@dataclass(frozen=True)
class MarginScale:
    mean: float
    std: float

    @classmethod
    def historical(cls, archives):
        values = np.concatenate([a.continuous_margin for a in archives])
        std = float(values.std())
        if not math.isfinite(std) or std <= 0:
            raise ValueError("Historical margins need positive finite variance")
        return cls(float(values.mean()), std)

    def transform(self, values):
        return (np.asarray(values, dtype=np.float64) - self.mean) / self.std


class StandardizedJointKernel(SharedPrivateKernel):
    source_path = "testing_methods/history_transfer/joint_likelihood.py"

    def __init__(self, dimension, *, deep=True):
        super().__init__(dimension, deep=deep)
        with torch.no_grad():
            self.margin_mean.zero_()
            self.log_margin_scale.zero_()
            self.raw_correlation.zero_()
        self.raw_margin_noise = nn.Parameter(torch.zeros((), dtype=torch.float64))

    @property
    def shared_loading(self):
        return -self.raw_correlation.sigmoid()

    @property
    def margin_noise(self):
        return 0.1 + 0.9 * self.raw_margin_noise.sigmoid()


class CollisionKernel(StandardizedJointKernel):
    @property
    def shared_loading(self):
        return self.raw_correlation * 0


def posterior(model, mean, covariance, labels, margins):
    if margins is not None and len(labels):
        # JointPosterior already adds the legacy noise. Apply the difference to
        # the observed RSS diagonal only, never to latent prediction blocks.
        diagonal = mean.new_tensor([0.0, 1.0]).repeat(len(labels))
        covariance = covariance + torch.diag(diagonal * (model.margin_noise.square() - MARGIN_NOISE**2))
    return JointPosterior(mean, covariance, labels, margins)


def evidence(model, encoded, labels, margins, lambda_r):
    state = posterior(model, model.point_mean(len(encoded)), model.kernel_from_features(encoded),
                      labels, margins)
    return (state.state.nll + lambda_r * state.r_nll) / len(labels)


def raw_kernel(base, *, joint):
    kernel = StandardizedJointKernel if joint else CollisionKernel
    return kernel(base.dimension, deep=False).to(base.mean.device).eval().requires_grad_(False)


def prior_moments(model, archive, query, scale, *, batch_size=128):
    history = model.features(archive.x)
    margins = None if scale is None else scale.transform(archive.continuous_margin)
    state = posterior(model, model.point_mean(len(history)), model.kernel_from_features(history),
                      archive.collision, margins)
    moments = [state.predict(model.point_mean(len(batch)), model.kernel_from_features(batch, history),
                             model.point_covariance(len(batch))) for batch in query.split(batch_size)]
    return tuple(torch.cat(values) for values in zip(*moments, strict=True))


@torch.no_grad()
def build_sources(model, archives, candidates, scale):
    selected = {c.coordinate() for c in candidates}
    if any(selected.intersection(s.coordinate() for s in a.scenarios) for a in archives):
        raise ValueError("Historical and target coordinates must be disjoint")
    query = model.features(features(candidates, domain=shared_domain(archives)))
    moments = [prior_moments(model, archive, query, scale) for archive in archives]
    return {
        "names": [a.source_id for a in archives],
        "means": torch.stack([m for m, _ in moments]).cpu().numpy(),
        "blocks": torch.stack([b for _, b in moments]).cpu().numpy(),
        "weights": source_weights(archives),
    }


def component_predictions(priors, embeddings, paid, labels, margins, indices, *, batch_size=128):
    observed = {key: model.kernel_from_features(z[paid]) for key, (model, z) in embeddings.items()}
    states = [posterior(prior.model, prior.mean(paid),
                        prior.covariance(paid, paid, base_covariance=observed[id(prior.model)]),
                        labels, margins) for prior in priors]
    outputs = [[] for _ in priors]
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        cross = {key: model.kernel_from_features(z[batch], z[paid])
                 for key, (model, z) in embeddings.items()}
        for output, prior, state in zip(outputs, priors, states, strict=True):
            mean, blocks = state.predict(prior.mean(batch), prior.covariance(
                batch, paid, base_covariance=cross[id(prior.model)]), prior.blocks(batch))
            probability, variance = logistic_moments(mean[:, 0], blocks[:, 0, 0])
            rss_variance = blocks[:, 1, 1].clamp_min(0) + prior.model.margin_noise.square()
            output.append(torch.stack((probability, variance, mean[:, 1], rss_variance)))
    return torch.stack([torch.cat(output, dim=1) for output in outputs])


def components(model, raw, x, tensors, reference, encoded, encoded_raw, paid, labels, margins,
               indices, *, raw_only=False):
    priors = [JointPrior(raw, x, reference)] if raw_only else [
        *(JointPrior(model, x, reference, source) for source in tensors),
        JointPrior(model, x, reference), JointPrior(raw, x, reference),
    ]
    embeddings = {id(raw): (raw, encoded_raw)}
    if not raw_only:
        embeddings[id(model)] = (model, encoded)
    return component_predictions(priors, embeddings, paid, labels, margins, indices)


def starting_mixture(sources, base, *, raw_only=False):
    reference = base.point_mean(1)[0].detach().clone()
    return reference, source_tensors(sources, base), initial_weights(sources, reference, raw_only=raw_only)


def response_log_likelihood(moments, collision, margin=None):
    probability, _, mean, variance = moments.unbind(dim=1)
    binary = (probability if collision else 1 - probability).clamp_min(1e-15).log()
    gaussian = None if margin is None else -0.5 * (
        math.log(2 * math.pi) + variance.log() + (margin - mean).square() / variance
    )
    return binary, gaussian


def mixture_components(weights, moments):
    probability, variance = moments[:, :2].unbind(dim=1)
    mean = (weights * probability).sum(0)
    within = (weights * variance).sum(0)
    disagreement = (weights * (probability - mean).square()).sum(0)
    return mean, within, disagreement
