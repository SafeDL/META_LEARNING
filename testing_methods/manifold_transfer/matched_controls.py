"""In-house capacity and conditioning controls. No access to target outcomes."""
import math
from time import perf_counter

import numpy as np
import torch

from experiments.costs import measure_resources
from experiments.scenarios import features
from testing_methods.adaptive_transfer.online import adaptation_due
from testing_methods.common.classification import torch_moments
from testing_methods.common.gp_laplace import PRIOR_JITTER
from testing_methods.common.response import shared_domain

from .posterior import Model, derivatives, mode
from .selection import decompose

NAMES = dict(B0="Binary-Strict-GP", B1="embed_only", B2="Pooling-Only",
             B3="Discounted-Pool", B4="Static-Source-Avg", B5="CM-SPGP")


def weighted_mode(mu, gram, hits, power):
    """Dual Newton. The gradient in f is alpha - (hits - power*p).

    Evaluate the objective *change* about the current tangent. This avoids
    subtracting two large, nearly identical log posteriors near convergence.
    """
    alpha = torch.zeros_like(mu)
    for _ in range(100):
        f = mu + gram @ alpha
        p = f.sigmoid()
        root = (power*p*(1-p)).sqrt()
        b = root[:, None]*gram*root
        b.diagonal().add_(1)
        factor = torch.linalg.cholesky(b)
        residual = hits - power*p - alpha
        err = float(residual.abs().max())
        if err < 1e-11:
            return alpha, root, factor, err
        rhs = root*(gram @ residual)
        step = residual - root*torch.cholesky_solve(rhs[:, None], factor)[:, 0]
        df = gram @ step
        slope = -residual @ df
        for j in range(50):
            rate = 2.**(-j)
            d = rate*df
            # Bregman remainder of softplus, to roundoff for small d.
            rem = torch.where(d.abs() < 1e-4,
                              p*(1-p)*d.square()*(.5 + d*(1-2*p)/6),
                              torch.logaddexp(f+d, f.new_zeros(()))
                              - torch.logaddexp(f, f.new_zeros(())) - p*d)
            change = rate*(slope + .5*rate*(step @ df)) + power*rem.sum()
            if slope < 0 and change <= 1e-4*rate*slope:
                alpha = alpha + rate*step
                break
        else:
            raise FloatingPointError("No decreasing Newton step")
    raise FloatingPointError(f"Weighted mode did not converge ({err})")


@torch.no_grad()
def pooled_moments(base, archives, x, scale, *, gamma_eff=None, explicit=False, batch_size=128):
    """Power likelihood for all historical observations at fixed hyperparameters."""
    m = len(archives)
    gamma = float(m if gamma_eff is None else gamma_eff)
    if not m or not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("Expected nonempty history and positive finite power")
    same = all(np.array_equal(a.x, archives[0].x) for a in archives)
    folded = same and not explicit
    power = gamma if folded else gamma/m
    inputs = [a.x for a in archives]
    y = [a.collision for a in archives]
    margins = [scale.transform(a.continuous_margin) for a in archives]
    if folded:
        hx, k, r = inputs[0], np.sum(y, axis=0)*(gamma/m), np.mean(margins, axis=0)
    else:
        hx, k, r = np.concatenate(inputs), np.concatenate(y)*power, np.concatenate(margins)
    z = base.features(hx)
    kernel = base.kernel_from_features(z)
    rr, rf = kernel[1::2, 1::2].clone(), kernel[1::2, ::2]
    # Starting with the latent rr block, add the learned observation noise
    # directly, equivalent to joint_likelihood.posterior's corrected diagonal.
    noise = base.margin_noise.square()/power
    rr.diagonal().add_(noise)
    chol = torch.linalg.cholesky(rr)
    r_alpha = torch.cholesky_solve((z.new_tensor(r)-base.margin_mean)[:, None], chol)[:, 0]
    r_to_f = torch.cholesky_solve(rf, chol)
    mu = base.mean + rf.T @ r_alpha
    gram = kernel[::2, ::2] - rf.T @ r_to_f
    if folded:
        gram.diagonal().add_(PRIOR_JITTER)
    else:
        # One jitter per distinct latent, lifted to every pair of repeats.
        # The dual solver needs no inverse of the singular expanded Gram.
        ids = np.unique(hx, axis=0, return_inverse=True)[1].reshape(-1)
        gram += PRIOR_JITTER*z.new_tensor(ids[:, None] == ids)
    alpha, root, factor, error = weighted_mode(mu, gram, z.new_tensor(k), power)
    means, variances = [], []
    for u in base.features(x).split(batch_size):
        cross = base.kernel_from_features(u, z)[::2]
        ur = cross[:, 1::2]
        uf = cross[:, ::2] - ur @ r_to_f
        means.append(base.mean + ur @ r_alpha + uf @ alpha)
        sr = torch.linalg.solve_triangular(chol, ur.T, upper=False)
        sf = torch.linalg.solve_triangular(factor, root[:, None]*uf.T, upper=False)
        variances.append(base.point_covariance(len(u))[:, 0, 0]
                         - sr.square().sum(0) - sf.square().sum(0))
    mean, var = torch.cat(means), torch.cat(variances)
    if not torch.isfinite(mean+var).all() or var.min() < -1e-8:
        raise FloatingPointError("Invalid pooled moments")
    return dict(mean=mean.cpu().numpy(), var=var.clamp_min(0).cpu().numpy(),
                size=len(z), gradient=error, noise=float(noise), gamma_eff=gamma)


def build_pooled_source(base, archives, candidates, scale, **kwargs):
    blocked = {c.coordinate() for c in candidates}
    if any(not blocked.isdisjoint(s.coordinate() for s in a.scenarios) for a in archives):
        raise ValueError("Historical and target cases must be disjoint")
    x = features(candidates, domain=shared_domain(archives))
    return pooled_moments(base, archives, x, scale, **kwargs)


class SingleKernel(Model):
    """One residual kernel, possibly multiple *historical* branches only."""

    def __init__(self, arm, base, x, prior=None):
        raw = arm == "B0"
        assert arm in ("B0", "B2", "B3", "B4", "B5")
        assert (prior is None) == (arm in ("B0", "B5"))
        assert not raw or not base.deep
        z = base.features(x).detach().double()
        self.distance = torch.cdist(z, z).fill_diagonal_(0)[None]
        if prior is None:
            self.offset = self.extra = z.new_zeros((1, len(x)))
        else:
            self.offset = z.new_tensor(prior["mean"]).reshape(-1, len(x)) - float(base.mean)
            self.extra = z.new_tensor(prior["var"]).reshape_as(self.offset).clamp_min(0)
        self.m = len(self.offset)
        assert self.m == 1 or arm == "B4"
        self.loss_scale = 1./self.m
        self.group = [0]*self.m
        self.q = z.new_tensor([float(base.shared_fraction)])
        self.private = z.new_tensor([float(base.log_collision_lengthscale)])
        self.theta = z.new_tensor([float(base.mean), float(base.log_scale),
                                   float(base.log_lengthscale)], requires_grad=True)
        if raw:
            self.raw_params = self.theta
        else:
            self.shared_params = self.theta
        self.optimizer = torch.optim.Adam([self.theta], lr=.01 if raw else .003)
        self.initial = z.new_empty((self.m, 0))
        self.last = 0

    def params(self):
        return self.theta[None]

    def prior(self, ix):
        return self.theta[0] + self.offset[:, ix], self.extra[:, ix]

    def fit(self, paid, labels, *, warmup):
        n = len(paid)
        if not n:
            return None
        ix = torch.tensor(paid)
        y = self.offset.new_tensor(labels)
        d = self.distance[:, ix[:, None], ix]
        steps = (10 if n == warmup else 1) if adaptation_due(n, self.last, warmup) else 0
        for j in range(steps+1):
            with torch.set_grad_enabled(j < steps):
                mean, extra = self.prior(ix)
                k = self.covariance(d)[self.group] + torch.diag_embed(extra)
                state = mode(mean, k, y, self.initial)
                self.initial = state[0]
                if j == steps:
                    return state
                dm, dk = derivatives(k, y, state)
                loss = self.loss_scale*((mean*dm).sum() + (k*dk).sum())
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([self.theta], 5, error_if_nonfinite=True)
                self.optimizer.step()
                self.last = n


def check_binary(feedback):
    assert type(feedback["collision"]) is bool
    assert "rss_margin" not in feedback and "rss_margin" not in feedback["safety"]


@measure_resources
def select(oracle, *, arm, x, base, initial, budget, prior=None):
    torch.set_num_threads(1)
    assert len(initial) == 20 < budget <= len(x)
    if arm == "B1":
        assert prior is None
        empty = dict(means=np.empty((0, len(x), 2)), blocks=np.empty((0, len(x), 2, 2)))
        model = Model(base, x, empty)
    else:
        model = SingleKernel(arm, base, x, prior)
    count = len(model.group)
    pi = torch.full((count,), 1./count, dtype=torch.double)
    w = pi.clone()
    eta = 4/min(budget, 200)
    end = min(500, budget)
    remaining = torch.ones(len(x), dtype=torch.bool)
    paid, labels, queries = [], [], []
    for t in range(1, budget+1):
        start = perf_counter()
        state = model.fit(paid, labels, warmup=20)
        adapted = perf_counter()
        ix = torch.tensor([initial[t-1]]) if t <= 20 else remaining.nonzero().flatten()
        mean, var = model.predict(ix, paid, state)
        center, within, dis = decompose(w[:, None], mean, var)
        if t == 21:
            prob = w @ torch_moments(mean, var)[0].clamp(1e-15, 1-1e-15)
            snapshot = dict(indices=ix.tolist(), probabilities=prob.tolist())
        score = center
        if t > 20:
            z = .5*math.sqrt(max(0, end-t)/max(1, end-20))
            red = within
            if prior is not None:
                red = (w[:, None]*(var-model.extra[:, ix]).clamp_min(0)).sum(0)
            score = center + z*(red+dis).sqrt()
        if not torch.isfinite(score).all():
            raise FloatingPointError("Invalid acquisition")
        j = int(score.argmax())
        i = int(ix[j])
        assert remaining[i]
        p = torch_moments(mean[:, j], var[:, j])[0].clamp(1e-15, 1-1e-15)
        q = dict(query=t, index=i, hits=sum(labels), probability=float(w @ p),
                 center=float(center[j]), within=float(within[j]), dis=float(dis[j]),
                 score=float(score[j]), weights=w.tolist(), component_p=p.tolist(),
                 component_mean=mean[:, j].tolist(), component_var=var[:, j].tolist(),
                 selection_s=perf_counter()-adapted)
        f = oracle.query(i, purpose="initial" if t <= 20 else "target")
        update = perf_counter()
        feedback = f.to_dict()
        check_binary(feedback)
        if arm == "B1":
            ll = (p if f.collision else 1-p).log()
            w = (1-eta)*(w.log()+ll).softmax(0) + eta*pi
        paid.append(i)
        labels.append(f.collision)
        remaining[i] = False
        q.update(feedback=feedback, adaptation_s=adapted-start+(perf_counter()-update))
        queries.append(q)
    return dict(queries=queries, selected_indices=paid, snapshot=snapshot)
