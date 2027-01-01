"""P0-3 historical supervision variants. No change to the registered model contract."""
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from testing_methods.common.response import archive_fingerprints, shared_domain
from . import inference, joint_likelihood
from .joint_learning import contract
from .joint_likelihood import (
    CollisionKernel, StandardizedJointKernel, MarginScale, MARGIN_NOISE,
    posterior, evidence, build_sources,
)
from .training import DEFAULT, optimize, selected_indices, training_contract, validate_model


class ZeroCrossMatchedMarginalKernel(StandardizedJointKernel):
    """Duplicate the shared process independently for RSS, retaining its marginal."""
    @property
    def shared_loading(self):
        return torch.zeros_like(self.raw_correlation)

    def kernel_from_features(self, z, other=None):
        other = z if other is None else other
        distance = torch.cdist(z, other)

        def matern(length):
            d = math.sqrt(5) * distance / length.exp().clamp_min(.01)
            return (1 + d + d.square()/3) * (-d).exp()

        shared = matern(self.log_lengthscale)
        q = self.shared_fraction
        a2 = self.raw_correlation.sigmoid().square()
        ff = self.log_scale.exp().square() * (
            q * shared + (1-q) * matern(self.log_collision_lengthscale))
        rr = self.log_margin_scale.exp().square() * (
            a2 * shared + (1-a2) * matern(self.log_rss_lengthscale))
        zero = torch.zeros_like(ff)
        return torch.stack((torch.stack((ff, zero), -1), torch.stack((zero, rr), -1)),
                           dim=1).reshape(2*len(z), 2*len(other))

    def source_covariance(self, covariance, *, left=None, right=None):
        # SharedPrivateKernel multiplies only cross-channel entries by |loading|.
        return super().source_covariance(covariance, left=left, right=right)


class ZeroCrossZeroLoadingKernel(CollisionKernel):
    """The private RSS kernel alone, optionally supervised."""


class FreeSignMatchedKernel(StandardizedJointKernel):
    @property
    def shared_loading(self):
        return torch.tanh(math.atanh(-.5) - self.raw_correlation/3)


class FreeSignDirectTanhKernel(StandardizedJointKernel):
    @property
    def shared_loading(self):
        return self.raw_correlation.tanh()


KERNELS = {k.__name__: k for k in (
    StandardizedJointKernel, CollisionKernel, ZeroCrossZeroLoadingKernel,
    ZeroCrossMatchedMarginalKernel, FreeSignMatchedKernel, FreeSignDirectTanhKernel)}


@torch.no_grad()
def learned_params(model):
    values = dict(ell_0=model.log_lengthscale.exp(), ell_f=model.log_collision_lengthscale.exp(),
                  ell_r=model.log_rss_lengthscale.exp(), q=model.shared_fraction,
                  rho=model.shared_loading, corr=model.correlation, tau_r=model.margin_noise,
                  s_f=model.log_scale.exp(), s_r=model.log_margin_scale.exp(),
                  mean=model.mean, margin_mean=model.margin_mean, zeta=model.raw_correlation)
    if isinstance(model, ZeroCrossMatchedMarginalKernel):
        values["a"] = model.raw_correlation.sigmoid()
    return {k: float(v) for k, v in values.items()}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def ablation_contract(kernel_cls, use_rss, lambda_r):
    return digest(dict(parent=contract(kernel_cls), kernel=kernel_cls.__name__,
                       use_rss=use_rss, lambda_r=lambda_r,
                       implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


def load_ablation(path, *, expected=None, device="cpu"):
    cp = torch.load(path, map_location="cpu", weights_only=True)
    spec = cp["specification"]
    cls = KERNELS[spec["kernel_cls"]]
    if (spec["ablation_contract"] != ablation_contract(cls, spec["use_rss"], spec["lambda_r"])
            or (expected is not None and expected != spec)):
        raise ValueError(f"Changed P0-3 training specification: {path}")
    model = cls(cp["dimension"]).to(device).double()
    model.load_state_dict(cp["state_dict"])
    validate_model(model)
    if learned_params(model.cpu()) != cp["learned_params"]:
        raise ValueError("Learned kernel scalars differ from saved values")
    return model.to(device).eval().requires_grad_(False), spec


@torch.no_grad()
def check_noise(model):
    tau2 = model.margin_noise.square()
    if (joint_likelihood.MARGIN_NOISE != inference.MARGIN_NOISE
            or MARGIN_NOISE != inference.MARGIN_NOISE
            or not (MARGIN_NOISE**2 + (tau2 - MARGIN_NOISE**2) - tau2).abs() < 1e-15):
        raise ArithmeticError("RSS noise must be added exactly once")


def train_ablation_target(history, path, *, kernel_cls, use_rss, lambda_r, scale=None,
                          config=DEFAULT, device=None):
    if (not history or any(a.role != "history" or len(a.scenarios) < 2 for a in history)
            or len({a.source_id for a in history}) != len(history)
            or len({a.scenarios[0].kind for a in history}) != 1):
        raise ValueError("Expected distinct historical sources for one functional scenario")
    shared_domain(history)
    if (KERNELS.get(kernel_cls.__name__) is not kernel_cls or type(use_rss) is not bool
            or not math.isfinite(lambda_r) or lambda_r < 0 or (not use_rss and lambda_r)):
        raise ValueError("Invalid supervision specification")
    config = replace(config, historical_rss=use_rss, device=str(device or config.device))
    scale = (scale or MarginScale.historical(history)) if use_rss else None
    path = Path(path)
    spec = dict(kernel_cls=kernel_cls.__name__, use_rss=use_rss, lambda_r=lambda_r,
                ablation_contract=ablation_contract(kernel_cls, use_rss, lambda_r),
                training_contract=training_contract(kernel_cls), config=asdict(config),
                scenario=history[0].scenarios[0].kind, sources=[a.source_id for a in history],
                history_fingerprints=archive_fingerprints(history),
                margin_scale=asdict(scale) if scale is not None else None)
    if path.exists():
        return load_ablation(path, expected=spec, device=config.device)[0], scale
    torch.manual_seed(config.seed)
    model = kernel_cls(history[0].x.shape[1]).to(config.device).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    margins = [scale.transform(a.continuous_margin) if use_rss else None for a in history]
    curve, losses = [], []
    for step in range(config.steps):
        visit, source = divmod(step, len(history))
        a = history[source]
        index = selected_indices(a, config, config.seed+source, visit)
        optimizer.zero_grad(set_to_none=True)
        if use_rss:
            check_noise(model)
        loss = evidence(model, model.features(a.x[index]), a.collision[index],
                        margins[source][index] if use_rss else None, lambda_r)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite evidence")
        optimize(model, optimizer, loss)
        losses.append(float(loss.detach()))
        if (step+1) % config.diagnostic_interval == 0 or step+1 == config.steps:
            curve.append(dict(step=step+1, training_evidence=float(np.mean(losses))))
            losses.clear()
    validate_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    model.cpu()
    torch.save(dict(specification=spec, dimension=model.dimension, diagnostics=curve,
                    learned_params=learned_params(model), state_dict=model.state_dict()), temp)
    temp.replace(path)
    return model.to(config.device).eval().requires_grad_(False), scale
