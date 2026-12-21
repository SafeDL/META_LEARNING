"""Long-horizon alternatives. No look-ahead access to the feedback stream."""
from time import perf_counter

import numpy as np
import torch

from experiments.costs import measure_resources
from testing_methods.common.classification import torch_moments
from testing_methods.common.gp_laplace import PRIOR_JITTER

from . import selection
from .ablations import MarginGate
from .posterior import Model, matern, mode, mv
from .search import rank_one

LIMIT = 200
RANK = 160


def woodbury(u, d, rhs):
    """Solve (diag(d) + U U') x = rhs and return the small Cholesky factor."""
    v = u / d.unsqueeze(-1)
    a = u.transpose(-2, -1) @ v
    a.diagonal(dim1=-2, dim2=-1).add_(1)
    factor = torch.linalg.cholesky(a)
    x = rhs / d
    b = mv(u.transpose(-2, -1), x)
    return x - mv(v, torch.cholesky_solve(b.unsqueeze(-1), factor).squeeze(-1)), factor


def pivots(model, paid):
    """Two pivoted Cholesky decompositions on the paid designs only."""
    ix = torch.tensor(paid)
    k = model.covariance(model.distance[:, ix[:, None], ix])
    cols = k.new_zeros(2, len(ix), RANK)
    diag = k.diagonal(dim1=1, dim2=2).clone()
    group = torch.arange(2)
    chosen = []
    for j in range(RANK):
        p = diag.argmax(1)
        chosen.append(ix[p])
        v = cols[:, :, :j]
        col = k[group, :, p] - mv(v, v[group, p])
        cols[:, :, j] = col / diag[group, p, None].clamp_min(1e-14).sqrt()
        diag -= cols[:, :, j].square()
        diag[group, p] = -1
    z = torch.stack(chosen, 1)
    cross = model.covariance(model.distance[group[:, None], z])
    square = cross.gather(2, z[:, None].expand_as(k[:, :RANK, :RANK]))
    square.diagonal(dim1=1, dim2=2).add_(PRIOR_JITTER)
    return torch.linalg.solve_triangular(torch.linalg.cholesky(square), cross, upper=False).transpose(1, 2)


def low_mode(mean, u, d, y, alpha):
    ut = u.transpose(1, 2)
    for step in range(100):
        p = (mean + mv(u, mv(ut, alpha)) + d * alpha).sigmoid()
        root = (p * (1 - p)).clamp_min(1e-12).sqrt()
        residual = y - p - alpha
        rhs = root * (mv(u, mv(ut, residual)) + d * residual)
        solved, factor = woodbury(root[:, :, None] * u, 1 + root.square() * d, rhs)
        if residual.abs().max() < 1e-10:
            return alpha, factor
        alpha += (1 if step < 8 else 0.5) * (residual - root * solved)
    # Damped exact Cholesky fallback on the same diagonal-corrected approximation.
    k = u @ ut + torch.diag_embed(d - PRIOR_JITTER)
    alpha, root, _ = mode(mean, k, y, alpha.new_zeros(alpha.shape))
    _, factor = woodbury(root[:, :, None] * u, 1 + root.square() * d, y.expand_as(d))
    return alpha, factor


class LongFit:
    """Keep hyperparameters at their last exact fit. Cache moments by branch."""
    def __init__(self, model, paid, lazy, lazy_nystrom=False):
        self.model, self.lazy = model, lazy
        self.lazy_nystrom = lazy_nystrom
        self.all = torch.arange(model.distance.size(1))
        self.mean, self.extra = model.prior(self.all)
        self.scale = (2 * model.params()[model.group, 1, None]).exp()
        self.mu, self.var = self.mean.clone(), self.extra + self.scale
        self.alpha = torch.zeros_like(self.mu)
        self.alpha[:, :LIMIT] = model.initial
        self.groups = torch.tensor(model.group)
        self.refresh = self.surprise = 0
        if lazy:
            self.kernel = model.covariance(model.distance)
        else:
            self.z = pivots(model, paid[:LIMIT])

    def update(self, paid, labels, weights, last):
        n, model = len(paid), self.model
        y = self.mean.new_tensor(labels)
        if self.lazy:
            unexpected = labels[-1] and last["probability"] < 0.2
            self.surprise += int(unexpected)
            live = weights >= 1e-3
            if n == LIMIT + 1 or n % 5 == 0 or unexpected or (live & ~self.live).any():
                self.refresh += 1
                self.live = live
                b = torch.where(live)[0]
                self.b = b
                g = self.groups[b]
                ix = torch.tensor(paid)
                k = self.kernel[g[:, None, None], ix[:, None], ix]
                k.diagonal(dim1=1, dim2=2).add_(self.extra[b][:, ix])
                a, root, factor = mode(self.mean[b][:, ix], k, y, self.alpha[b, :n])
                self.alpha[b, :n] = a
                cross = self.kernel[g[:, None], ix]
                self.s = torch.linalg.solve_triangular(factor, root[:, :, None] * cross, upper=False)
                self.mu[b] = self.mean[b] + mv(cross.transpose(1, 2), a)
                self.var[b] = (self.extra[b] + self.scale[b] - self.s.square().sum(1)).clamp_min(0)
                self.sites = []
            else:
                b, i = self.b, paid[-1]
                cross = self.kernel[self.groups[b], i] - mv(self.s.transpose(1, 2), self.s[:, :, i])
                for v in self.sites:
                    cross -= v * v[:, i, None]
                p = self.mu[b, i, None].sigmoid()
                var = self.var[b, i, None]
                w = p * (1 - p)
                self.sites.append(cross * (w / (1 + w * var)).sqrt())
                self.mu[b], self.var[b] = rank_one(self.mu[b], self.var[b], cross, p, var, y[-1])
            return
        if n % 100 == 0:
            self.z = pivots(model, paid)
        if self.lazy_nystrom:
            live = weights >= 1e-3
            unexpected = bool(labels[-1] and last["probability"] < 0.2)
            self.surprise += int(unexpected)
            refresh = n == LIMIT + 1 or n % 5 == 0 or unexpected or (live & ~self.live).any()
            self.live = live
            b = torch.where(live)[0]
            if not refresh:
                # The low-rank posterior covariance is S' S plus a diagonal.
                # Remove dropped branches from every pending site in lockstep.
                keep = live[self.b]
                if not keep.all():
                    self.b = b
                    self.s = self.s[keep]
                    self.sites = [v[keep] for v in self.sites]
                i = paid[-1]
                cross = mv(self.s.transpose(1, 2), self.s[:, :, i])
                for site in self.sites:
                    cross -= site * site[:, i, None]
                p, var = self.mu[b, i, None].sigmoid(), self.var[b, i, None]
                w = p * (1 - p)
                self.sites.append(cross * (w / (1 + w * var)).sqrt())
                self.mu[b], self.var[b] = rank_one(self.mu[b], self.var[b], cross, p, var, y[-1])
                return
            self.refresh += 1
        else:
            b = torch.where((weights >= 1e-3) | (n % 10 == 0) | (n == LIMIT + 1))[0]
        z = self.z[self.groups[b]]
        u = z[:, paid]
        diag = self.scale[b] - u.square().sum(2)
        d = self.extra[b][:, paid] + diag.clamp_min(0) + PRIOR_JITTER
        a, factor = low_mode(self.mean[b][:, paid], u, d, y, self.alpha[b, :n])
        self.alpha[b, :n] = a
        self.mu[b] = self.mean[b] + mv(z, mv(u.transpose(1, 2), a))
        solved = torch.linalg.solve_triangular(factor, z.transpose(1, 2), upper=False)
        if self.lazy_nystrom:
            self.b, self.s, self.sites = b, solved, []
        self.var[b] = self.extra[b] + (self.scale[b] - z.square().sum(2)).clamp_min(0) + solved.square().sum(1)


class SequentialRank(MarginGate):
    """Append one row of the exact RSS Cholesky before updating causal ranks."""
    def initialize(self, distances):
        self.k = []
        for m, d in zip(self.models, distances, strict=True):
            q = m.shared_loading.square()
            k = (2 * m.log_margin_scale).exp() * (
                q * matern(d, m.log_lengthscale) + (1 - q) * matern(d, m.log_rss_lengthscale))
            k.diagonal().add_(m.margin_noise.square())
            self.k.append(k)
        self.k = torch.stack(self.k)
        self.l = torch.zeros_like(self.k)
        self.white = self.k.new_zeros((2, len(self.x)))

    def forecast(self, indices):
        n, i = len(indices) - 1, indices[-1]
        v = self.k[:, i, i].clone()
        m = self.k.new_tensor([float(x.margin_mean) for x in self.models])
        if n:
            a = torch.linalg.solve_triangular(self.l[:, :n, :n], self.k[:, i, indices[:-1], None], upper=False)[:, :, 0]
            self.l[:, n, :n] = a
            v -= a.square().sum(1)
            m += (a * self.white[:, :n]).sum(1)
        self.l[:, n, n] = v.sqrt()
        noise = float(self.models[0].margin_noise) ** 2
        return np.r_[self.sources["means"][:, i, 1], m.numpy()], np.r_[self.sources["blocks"][:, i, 1, 1] + noise, v.numpy()]

    def observe(self, indices, margin):
        ll, info = super().observe(indices, margin)
        n = len(indices) - 1
        self.white[:, n] = (self.observed[-1] - torch.from_numpy(self.forecasts[-1][-2:])) / self.l[:, n, n]
        return ll, info


def fit(model, paid, labels, t0, backend, weights, last):
    if len(paid) <= LIMIT:
        return model.fit(paid, labels, warmup=t0)
    with torch.no_grad():
        backend.update(paid, labels, weights, last)


@measure_resources
def select(oracle, x, base, sources, initial, budget, cfg, arm, scale=None):
    torch.set_num_threads(1)
    if budget <= LIMIT + 1:
        return selection.select.__wrapped__(oracle, x, base, sources, initial, budget, cfg)
    model = Model(base, x, sources)
    gate = selection.Gate(sources["weights"], cfg, budget)
    remaining = torch.ones(len(x), dtype=torch.bool)
    paid, labels, queries = [], [], []
    t0 = len(initial)
    backend = rank = None
    for t in range(1, budget + 1):
        start = perf_counter()
        if len(paid) == LIMIT + 1:
            with torch.no_grad():
                backend = LongFit(model, paid, arm == "lazy_stride", arm == "lazy_nystrom")
        w = gate.weights
        state = fit(model, paid, labels, t0, backend, w, queries[-1] if queries else None)
        adapted = perf_counter()
        ix = torch.tensor([initial[t-1]]) if t <= t0 else remaining.nonzero().flatten()
        if backend is None:
            mean, var = model.predict(ix, paid, state)
        else:
            mean, var = backend.mu[:, ix], backend.var[:, ix]
        moments = selection.decompose(w[:, None], mean, var)
        center, within, dis = moments
        if t == t0 + 1:
            probability = w @ torch_moments(mean, var)[0].clamp(1e-15, 1-1e-15)
            snapshot = dict(indices=ix.tolist(), probabilities=probability.tolist())
        score = selection.acquire(cfg, t, budget, w[:, None], var, moments, model.extra[:, ix], t0=t0)
        assert torch.isfinite(score).all()
        j = int(score.argmax())
        i = int(ix[j])
        p = torch_moments(mean[:, j], var[:, j])[0].clamp(1e-15, 1-1e-15)
        q = dict(query=t, index=i, probability=float(w @ p), hits=sum(labels),
                 center=float(center[j]), within=float(within[j]), dis=float(dis[j]),
                 score=float(score[j]), weights=w.tolist(), component_p=p.tolist(),
                 component_mean=mean[:, j].tolist(), component_var=var[:, j].tolist())
        q["selection_s"] = perf_counter()-adapted
        f = oracle.query(i, purpose="initial" if t <= t0 else "target")
        update = perf_counter()
        remaining[i] = False
        paid.append(i)
        labels.append(f.collision)
        ll = (p if f.collision else 1-p).log()
        if arm == "nystrom_rank_rss" and t > LIMIT:
            if rank is None:
                rank = SequentialRank(base, x, sources, scale, True)
                rank.initialize(model.distance)
                for k, previous in enumerate(queries, 1):
                    rank.observe(paid[:k], previous["feedback"]["safety"]["rss_margin"])
            rss, info = rank.observe(paid, f.safety.rss_margin)
            q.update(info)
            ll += 0.1 * rss
        gate.update(ll)
        q.update(adaptation_s=adapted-start+(perf_counter()-update), feedback=f.to_dict())
        queries.append(q)
        if oracle.stopped:
            break
    return dict(queries=queries, selected_indices=paid, snapshot=snapshot,
                refresh=backend.refresh if backend else 0, surprise=backend.surprise if backend else 0)

