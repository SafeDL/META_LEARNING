"""Single-output Laplace posterior. Branches share two residual kernels."""
import math

import torch

from testing_methods.adaptive_transfer.online import adaptation_due
from testing_methods.common.gp_laplace import PRIOR_JITTER, laplace
from testing_methods.history_transfer.joint_likelihood import raw_kernel


def mv(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def mode(mean, kernel, y, initial):
    """Batched Newton iteration in dual coordinates, damped scalar solver on failure."""
    k = kernel.clone()
    k.diagonal(dim1=-2, dim2=-1).add_(PRIOR_JITTER)
    alpha = torch.nn.functional.pad(initial, (0, y.numel() - initial.size(1)))
    for _ in range(12):
        p = (mean + mv(k, alpha)).sigmoid()
        root = (p * (1 - p)).clamp_min(1e-12).sqrt()
        b = k * root[:, :, None] * root[:, None, :]
        b.diagonal(dim1=-2, dim2=-1).add_(1)
        factor = torch.linalg.cholesky(b)
        residual = y - p - alpha
        if residual.abs().max() < 1e-11:
            return alpha, root, factor
        rhs = root * mv(k, residual)
        alpha = y - p - root * torch.cholesky_solve(rhs.unsqueeze(-1), factor).squeeze(-1)
    states = [laplace(m, c, y) for m, c in zip(mean, kernel, strict=True)]
    return tuple(torch.stack([getattr(s, key) for s in states]) for key in ("alpha", "root", "factor"))


@torch.no_grad()
def derivatives(kernel, y, state):
    """Implicit evidence derivatives, including the mode dependence of log det B."""
    alpha, root, factor = state
    r = torch.cholesky_inverse(factor) * root[:, :, None] * root[:, None, :]
    k = kernel.clone()
    k.diagonal(dim1=-2, dim2=-1).add_(PRIOR_JITTER)
    # diag(K - KRK) = (1 - diag(B^-1)) / W
    p = y - alpha
    g = .5 * (1 - r.diagonal(dim1=-2, dim2=-1) / root.square()) * (1 - 2*p)
    implicit = g - mv(r, mv(k, g))
    return implicit - alpha, .5*r + (implicit - .5*alpha)[:, :, None] * alpha[:, None, :]


def matern(d, length):
    z = math.sqrt(5) * d / length.exp().clamp_min(.01)
    return (1 + z + z.square()/3) * (-z).exp()


class Model:
    def __init__(self, base, x, sources):
        raw = raw_kernel(base, joint=False)
        self.distance = torch.stack([torch.cdist(z, z) for z in (base.features(x), raw.features(x))])
        self.distance.diagonal(dim1=-2, dim2=-1).zero_()
        self.offset = torch.as_tensor(sources["means"], dtype=torch.double)[:, :, 0] - float(base.mean)
        self.extra = torch.as_tensor(sources["blocks"], dtype=torch.double)[:, :, 0, 0].clamp_min(0)
        self.m = len(self.offset)
        self.group = [0] * (self.m + 1) + [1]
        self.shared_params = self.offset.new_tensor(
            [float(base.mean), float(base.log_scale), float(base.log_lengthscale)], requires_grad=True)
        self.raw_params = self.offset.new_tensor(
            [float(raw.mean), float(raw.log_scale), float(raw.log_lengthscale)], requires_grad=True)
        self.q = self.offset.new_tensor([float(model.shared_fraction) for model in (base, raw)])
        self.private = self.offset.new_tensor([float(model.log_collision_lengthscale)
                                               for model in (base, raw)])
        groups = [dict(params=[self.shared_params], lr=.003), dict(params=[self.raw_params], lr=.01)]
        self.optimizer = torch.optim.Adam(groups)
        self.initial = self.offset.new_empty((self.m+2, 0))
        self.last = 0

    def params(self):
        return torch.stack((self.shared_params, self.raw_params))

    def covariance(self, d):
        q = self.q[:, None, None]
        params = self.params()
        return (2*params[:, 1, None, None]).exp() * (
            q*matern(d, params[:, 2, None, None]) + (1-q)*matern(d, self.private[:, None, None]))

    def prior(self, ix):
        loc = self.params()[:, 0, None]
        history = loc[0] + self.offset[:, ix]
        mean = torch.cat((history, loc.expand(2, len(ix))))
        var = torch.nn.functional.pad(self.extra[:, ix], (0, 0, 0, 2))
        return mean, var

    def fit(self, paid, labels, *, warmup):
        n = len(paid)
        if not n:
            return None
        ix = torch.tensor(paid)
        y = self.offset.new_tensor(labels)
        d = self.distance[:, ix[:, None], ix]
        steps = (10 if n == warmup else 1) if adaptation_due(n, self.last, warmup) else 0
        for _ in range(steps):
            mean, extra = self.prior(ix)
            k = self.covariance(d)[self.group] + torch.diag_embed(extra)
            state = mode(mean, k, y, self.initial)
            self.initial = state[0]
            dm, dk = derivatives(k, y, state)
            loss = (mean*dm).sum() + (k*dk).sum()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            tuned = [self.shared_params, self.raw_params]
            torch.nn.utils.clip_grad_norm_(tuned, 5, error_if_nonfinite=True)
            self.optimizer.step()
            self.last = n
        with torch.no_grad():
            mean, extra = self.prior(ix)
            state = mode(mean, self.covariance(d)[self.group]+torch.diag_embed(extra), y, self.initial)
            self.initial = state[0]
            return state

    @torch.no_grad()
    def predict(self, ix, paid, state):
        mean, extra = self.prior(ix)
        var = extra + (2*self.params()[self.group, 1, None]).exp()
        if state is not None:
            alpha, root, factor = state
            cross = self.covariance(self.distance[:, torch.tensor(paid)[:, None], ix])[self.group]
            mean += mv(cross.transpose(1, 2), alpha)
            solved = torch.linalg.solve_triangular(factor, root[:, :, None]*cross, upper=False)
            var -= solved.square().sum(1)
        if not torch.isfinite(mean+var).all() or var.min() < -1e-8:
            raise FloatingPointError("Invalid predictive moments")
        return mean, var.clamp_min(0)
