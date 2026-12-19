"""Joint Gaussian-RSS/Bernoulli inference using observed and cross blocks only."""

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch

from testing_methods.common.gp_laplace import laplace, laplace_evidence

from .model import MARGIN_NOISE, JointResponseKernel

TARGET_PARAMETERS = (
    "mean",
    "margin_mean",
    "log_lengthscale",
    "log_scale",
    "log_margin_scale",
    "raw_correlation",
)


class JointPosterior:
    """Condition RSS analytically, then solve the Bernoulli mode once."""

    _evidence = None

    def __init__(self, mean, covariance, labels, margins, *, implicit_evidence=False):
        self.count = len(mean)
        self.r_factor = None
        self.state = None
        self.r_nll = mean.new_zeros(())
        if not self.count:
            self.info = {"iterations": 0, "gradient_max": 0.0, "backtracks": 0}
            return
        collision_mean = mean[:, 0]
        collision_covariance = covariance[::2, ::2]
        if margins is not None:
            values = torch.as_tensor(margins, dtype=mean.dtype, device=mean.device)
            if values.shape != (self.count,) or not torch.isfinite(values).all():
                raise ValueError("Observed RSS must align with paid collision labels")
            rr = covariance[1::2, 1::2]
            self.r_factor = torch.linalg.cholesky(
                rr + MARGIN_NOISE**2 * torch.eye(self.count, dtype=mean.dtype, device=mean.device)
            )
            difference = values - mean[:, 1]
            self.r_alpha = torch.cholesky_solve(difference[:, None], self.r_factor)[:, 0]
            self.r_to_f = torch.cholesky_solve(covariance[1::2, ::2], self.r_factor)
            collision_mean = collision_mean + covariance[::2, 1::2] @ self.r_alpha
            collision_covariance = collision_covariance - covariance[::2, 1::2] @ self.r_to_f
            self.r_nll = (
                0.5 * (difference * self.r_alpha).sum()
                + self.r_factor.diagonal().log().sum()
                + 0.5 * self.count * math.log(2 * math.pi)
            )
        if implicit_evidence:
            self._evidence = laplace_evidence(collision_mean, collision_covariance, labels)
            return
        self.state = laplace(collision_mean, collision_covariance, labels)
        self.info = {
            "iterations": self.state.iterations,
            "gradient_max": self.state.gradient_max,
            "backtracks": self.state.backtracks,
        }

    @property
    def nll(self):
        return self.r_nll + (self.state.nll if self._evidence is None else self._evidence)

    def predict(self, mean, cross, blocks):
        if not self.count:
            return mean, blocks
        flat_mean = mean.reshape(-1)
        cross_f = cross[:, ::2]
        result = blocks
        if self.r_factor is not None:
            cross_r = cross[:, 1::2]
            flat_mean = flat_mean + cross_r @ self.r_alpha
            solved_r = torch.linalg.solve_triangular(self.r_factor, cross_r.T, upper=False)
            solved_r = solved_r.T.reshape(len(mean), 2, self.count)
            result = result - solved_r @ solved_r.transpose(-1, -2)
            cross_f = cross_f - cross_r @ self.r_to_f
        flat_mean = flat_mean + cross_f @ self.state.alpha
        solved = torch.linalg.solve_triangular(
            self.state.factor, self.state.root[:, None] * cross_f.T, upper=False
        ).T.reshape(len(mean), 2, self.count)
        result = result - solved @ solved.transpose(-1, -2)
        return flat_mean.reshape(-1, 2), 0.5 * (result + result.transpose(-1, -2))


def joint_evidence(model, x, labels, margins, *, encoded=None, implicit_evidence=False):
    covariance = model.kernel(x) if encoded is None else model.kernel_from_features(encoded)
    state = JointPosterior(model.point_mean(len(x)), covariance, labels, margins,
                           implicit_evidence=implicit_evidence)
    return state.nll / len(labels)


def fit_joint(model, x, labels, margins, *, steps=10, learning_rate=0.003, encoded=None):
    if not len(labels):
        return
    parameters = [p for p in model.parameters() if p.requires_grad]
    if encoded is None and not any(p.requires_grad for p in model.embedding.parameters()):
        encoded = model.features(x).detach()
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = joint_evidence(model, x, labels, margins, encoded=encoded)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite joint response evidence")
        loss.backward()
        for group in model.adaptation_groups():
            torch.nn.utils.clip_grad_norm_(group, 5)
        optimizer.step()


def adapted_model(base, x, labels, margins, *, learning_rate=0.003, encoded=None):
    # Prefix states own six scalars and reuse the same frozen feature network.
    memo = {}
    if not any(p.requires_grad for p in base.embedding.parameters()):
        memo[id(base.embedding)] = base.embedding
    if hasattr(base, "construction_specification"):
        memo[id(base.construction_specification)] = base.construction_specification
    model = copy.deepcopy(base, memo).double()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in TARGET_PARAMETERS)
    with torch.enable_grad():
        fit_joint(model, x, labels, margins, learning_rate=learning_rate, encoded=encoded)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.eval()


@dataclass
class JointPrior:
    model: JointResponseKernel
    x: np.ndarray
    reference: torch.Tensor
    source: dict | None = None

    def mean(self, indices):
        mean = self.model.point_mean(len(indices))
        if self.source is not None:
            mean = mean + self.source["means"][indices] - self.reference
        return mean

    def covariance(self, left, right, *, base_covariance=None):
        result = (
            self.model.kernel(self.x[left], self.x[right])
            if base_covariance is None
            else base_covariance
        )
        if self.source is not None:
            matches = torch.as_tensor(
                np.asarray(left)[:, None] == np.asarray(right)[None, :], device=result.device
            )
            added = torch.einsum(
                "ij,iab->iajb", matches.to(result.dtype), self.source["blocks"][left]
            )
            result = result + self.model.source_covariance(
                added.reshape(2 * len(left), 2 * len(right))
            )
        return result

    def blocks(self, indices):
        result = self.model.point_covariance(len(indices))
        if self.source is not None:
            result = result + self.model.source_covariance(self.source["blocks"][indices])
        return result


def source_tensors(sources, model):
    if sources is None:
        return []
    count = len(sources["names"])
    if np.shape(sources["means"])[0] != count or np.shape(sources["blocks"]) != (
        *np.shape(sources["means"]),
        2,
    ):
        raise ValueError("Joint source means and 2x2 blocks must align")
    return [
        {
            k: torch.as_tensor(sources[k][i], device=model.mean.device, dtype=torch.float64)
            for k in ("means", "blocks")
        }
        for i in range(count)
    ]


def initial_weights(sources, reference, *, raw_only=False):
    if raw_only:
        return reference.new_ones(1)
    if sources is None:
        return reference.new_tensor([0.9, 0.1])
    weights = torch.as_tensor(sources["weights"], dtype=reference.dtype, device=reference.device)
    historical = torch.cat((0.75 * weights, weights.new_tensor([0.25])))
    return torch.cat((0.9 * historical, weights.new_tensor([0.1])))
