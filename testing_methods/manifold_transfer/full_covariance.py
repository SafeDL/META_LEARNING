"""Exact conditional history propagation on a finite pool (CPU float64)."""
from dataclasses import dataclass
import math
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch

from experiments.costs import measure_resources
from experiments.scenarios import features
from testing_methods.adaptive_transfer.online import adaptation_due
from testing_methods.common.classification import torch_moments
from testing_methods.common.gp_laplace import PRIOR_JITTER, laplace
from testing_methods.common.response import shared_domain
from testing_methods.history_transfer.joint_likelihood import build_sources, MarginScale, StandardizedJointKernel
from .posterior import Model, derivatives, mode, mv
from .selection import Gate, decompose

EPS = 1e-8
TOL = 1e-12


def solve(lower, rhs):
    return torch.linalg.solve_triangular(lower, rhs, upper=False)


@dataclass
class Projection:
    base: StandardizedJointKernel
    u: torch.Tensor
    br: list
    bc: list
    means: torch.Tensor
    diagonal: torch.Tensor
    error: dict

    @torch.no_grad()
    def dense(self):
        # K_ff is a common prior, not a per-source cache in the projection formats.
        prior = torch.cat([self.base.kernel_from_features(z, self.u)[::2, ::2].contiguous()
                           for z in self.u.split(128)])
        # cdist's matrix-product implementation can round d(x,x) away from
        # zero. Evaluate the analytic marginal exactly as JointPosterior does.
        prior.diagonal().copy_(self.base.point_covariance(len(self.u))[:, 0, 0])
        c = prior.new_empty((len(self.br), *prior.shape))
        for dest, r, f in zip(c, self.br, self.bc, strict=True):
            v = prior - r.T @ r - f.T @ f
            dest.copy_((v + v.T)*.5)
        self.error["dense"] = float((c.diagonal(dim1=1, dim2=2)-self.diagonal).abs().max())
        assert self.error["dense"] < TOL, self.error
        return c


@torch.no_grad()
def project(base: StandardizedJointKernel, archives, candidates, scale: MarginScale, *,
            share=True, sources=None):
    """Reuse a Gaussian factor and RSS projection only for byte-identical designs."""
    pool = {s.coordinate() for s in candidates}
    if any(pool.intersection(s.coordinate() for s in a.scenarios) for a in archives):
        raise ValueError("Historical and target concrete scenarios must be disjoint")
    if sources is None:
        sources = build_sources(base, archives, candidates, scale)
    assert sources["names"] == [a.source_id for a in archives]
    u = base.features(features(candidates, domain=shared_domain(archives)))
    cache, br, bc, means = {}, [], [], []
    for a in archives:
        key = a.x.shape, a.x.dtype.str, a.x.tobytes()
        if not share or key not in cache:
            z = base.features(a.x)
            xx = base.kernel_from_features(z)
            rr = xx[1::2, 1::2].clone()
            rr.diagonal().add_(base.margin_noise.square())
            lr = torch.linalg.cholesky(rr)
            mapping = torch.cholesky_solve(xx[1::2, ::2], lr)
            fr = xx[::2, 1::2]
            kc = xx[::2, ::2] - fr @ mapping
            ux = base.kernel_from_features(u, z)[::2]
            ur = ux[:, 1::2].contiguous()
            cross = ux[:, ::2] - ur @ mapping
            r = solve(lr, ur.T)
            if share:
                cache[key] = lr, fr, kc, ur, cross, r
        else:
            lr, fr, kc, ur, cross, r = cache[key]
        residual = u.new_tensor(scale.transform(a.continuous_margin)) - base.margin_mean
        alpha_r = torch.cholesky_solve(residual[:, None], lr)[:, 0]
        state = laplace(base.mean + fr @ alpha_r, kc, a.collision)
        br.append(r)
        bc.append(solve(state.factor, state.root[:, None]*cross.T))
        means.append(base.mean + ur @ alpha_r + cross @ state.alpha)
    means = torch.stack(means)
    diag = torch.as_tensor(sources["blocks"])[:, :, 0, 0]
    projected = torch.stack([base.log_scale.exp().square()-r.square().sum(0)-f.square().sum(0)
                             for r, f in zip(br, bc, strict=True)])
    err = dict(mean=float((means-torch.as_tensor(sources["means"])[:, :, 0]).abs().max()),
               diagonal=float((projected-diag).abs().max()))
    assert all(v < TOL for v in err.values()), err
    return Projection(base, u, br, bc, means, diag, err)


@torch.no_grad()
def innovation(c, eps=EPS):
    """Regularized single-site diagnostic only. Never a covariance for joint predictions."""
    if c.ndim == 3:
        return torch.stack([innovation(matrix, eps) for matrix in c])
    regular = c.clone()
    regular.diagonal().add_(eps)
    inv = torch.cholesky_inverse(torch.linalg.cholesky(regular))
    return torch.minimum(inv.diagonal().reciprocal().clamp_min(0), c.diagonal())


def decomposition(g, h, sg, sh):
    """sg and sh are the two cross kernels whitened by the same posterior factor."""
    var = g + h - (sg + sh).square().sum(1)
    ug = g - sg.square().sum(1)
    uh = h - sh.square().sum(1)
    cross = -(sg*sh).sum(1)
    return var, ug, uh, cross


class Parts(NamedTuple):
    mean: torch.Tensor
    var: torch.Tensor
    ug: torch.Tensor
    uh: torch.Tensor
    cgh: torch.Tensor


class FullModel(Model):
    def __init__(self, base, x, sources, covariance):
        super().__init__(base, x, sources)
        self.c = torch.as_tensor(covariance, dtype=torch.double)
        assert self.c.shape == (self.m, len(x), len(x))
        assert float((self.c.diagonal(dim1=1, dim2=2)-self.extra).abs().max()) < TOL
        self.max_error = 0.

    def fit(self, paid, labels, *, warmup):
        n = len(paid)
        if not n:
            return None
        ix = torch.tensor(paid)
        y = self.offset.new_tensor(labels)
        d = self.distance[:, ix[:, None], ix]
        history = torch.nn.functional.pad(self.c[:, ix[:, None], ix], (0, 0, 0, 0, 0, 2))
        steps = (10 if n == warmup else 1) if adaptation_due(n, self.last, warmup) else 0
        for _ in range(steps):
            mean = self.prior(ix)[0]
            k = self.covariance(d)[self.group] + history
            state = mode(mean, k, y, self.initial)
            self.initial = state[0]
            dm, dk = derivatives(k, y, state)
            loss = (mean*dm).sum() + (k*dk).sum()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([self.shared_params, self.raw_params], 5, error_if_nonfinite=True)
            self.optimizer.step()
            self.last = n
        with torch.no_grad():
            mean = self.prior(ix)[0]
            state = mode(mean, self.covariance(d)[self.group]+history, y, self.initial)
            self.initial = state[0]
            return state

    @torch.no_grad()
    def parts(self, ix, paid, state):
        mean, h = self.prior(ix)
        g = (2*self.params()[self.group, 1, None]).exp()
        if state is None:
            return Parts(mean, g+h, g.expand_as(h), h, torch.zeros_like(h))
        alpha, root, factor = state
        rows = torch.tensor(paid)[:, None]
        kg = self.covariance(self.distance[:, rows, ix])[self.group]
        kh = self.c[:, rows, ix]
        total = kg.clone()
        total[:self.m].add_(kh)
        mean += mv(total.transpose(1, 2), alpha)
        del total
        sg = solve(factor, root[:, :, None]*kg)
        sh = torch.zeros_like(sg)
        sh[:self.m] = solve(factor[:self.m], root[:self.m, :, None]*kh)
        var, ug, uh, cross = decomposition(g, h, sg, sh)
        err = float((var-(ug+uh+2*cross)).abs().max())
        assert err < TOL and ug.min() >= -1e-10, err
        self.max_error = max(err, self.max_error)
        if not torch.isfinite(mean+var).all() or var.min() < -1e-8:
            raise FloatingPointError("Invalid prediction")
        return Parts(mean, var.clamp_min(0), ug, uh, cross)

    def predict(self, ix, paid, state):
        return self.parts(ix, paid, state)[:2]


def bonus(t, budget, t0, cfg):
    end = min(500, budget)
    return cfg.kappa*math.sqrt(max(0, end-t)/max(1, end-t0)) if t > t0 else 0.


@measure_resources
def select(oracle, *, x, base, sources, initial, budget, cfg, covariance, diagnostic, arm):
    torch.set_num_threads(1)
    assert arm in ("C1", "C2", "C3")
    model = FullModel(base, x, sources, covariance)
    gate = Gate(sources["weights"], cfg, budget)
    remaining = torch.ones(len(x), dtype=torch.bool)
    paid, labels, queries = [], [], []
    t0 = len(initial)
    snapshot = None
    if arm == "C3":
        diagnostic = torch.as_tensor(diagnostic)
    for t in range(1, budget+1):
        start = perf_counter()
        state = model.fit(paid, labels, warmup=t0)
        adapted = perf_counter()
        ix = torch.tensor([initial[t-1]]) if t <= t0 else remaining.nonzero().flatten()
        mean, var, ug, uh, cgh = model.parts(ix, paid, state)
        w = gate.weights
        center, within, dis = decompose(w[:, None], mean, var)
        if t == t0+1:
            probability = w @ torch_moments(mean, var)[0].clamp(1e-15, 1-1e-15)
            snapshot = dict(indices=ix.tolist(), probabilities=probability.tolist())
        use = ug if arm == "C1" else var
        if arm == "C3":
            use = var.clone()
            use[:-2] -= diagnostic[:, ix]
        scores = center + bonus(t, budget, t0, cfg)*((w[:, None]*use.clamp_min(0)).sum(0)+dis).sqrt()
        assert torch.isfinite(scores).all()
        j = int(scores.argmax())
        i = int(ix[j])
        assert remaining[i]
        p = torch_moments(mean[:, j], var[:, j])[0].clamp(1e-15, 1-1e-15)
        neg = var[:-2] < model.extra[:, ix]
        q = dict(query=t, index=i, probability=float(w @ p), hits=sum(labels), score=float(scores[j]),
                 center=float(center[j]), within=float(within[j]), dis=float(dis[j]),
                 weights=w.tolist(), component_p=p.tolist(), component_mean=mean[:, j].tolist(),
                 component_var=var[:, j].tolist(), ug=ug[:, j].tolist(), uh=uh[:, j].tolist(),
                 cgh=cgh[:, j].tolist(), params=model.params().detach().tolist(),
                 negative=int(neg.sum()), false_zero=int((neg & (ug[:-2] > 0)).sum()),
                 selected_negative=int(neg[:, j].sum()), sites=neg.numel())
        q["selection_s"] = perf_counter()-adapted
        f = oracle.query(i, purpose="initial" if t <= t0 else "target")
        update = perf_counter()
        gate.update((p if f.collision else 1-p).log())
        remaining[i] = False
        paid.append(i)
        labels.append(f.collision)
        q.update(adaptation_s=adapted-start+(perf_counter()-update), feedback=f.to_dict())
        queries.append(q)
    return dict(queries=queries, selected_indices=paid, snapshot=snapshot, d9=model.max_error)


def spectral(matrix):
    return float(np.max(np.abs(np.linalg.eigvalsh(matrix))))


def probability(m, v):
    from scipy.special import expit
    from testing_methods.common.classification import NODES, WEIGHTS
    return expit(m[..., None]+np.sqrt(2*v.clip(1e-12))[..., None]*NODES) @ WEIGHTS


def perturbation(mean, kernel, c, labels, *, delta=None):
    """§2.5 for one branch, paid rows first. Only K_PP and K_PU are required.

    Both re-fits hold the residual hyperparameters, prior means and paid set
    fixed. The fixed-curvature experiment uses the diagonal mode's sites.
    """
    from scipy.special import expit
    norm = np.linalg.norm
    n = len(labels)
    kg = kernel[:n, n:]
    kh = c[:n, n:]
    g = kernel[:n, :n]
    h = c[:n, :n]
    off = h-np.diag(h.diagonal())
    if delta is None:
        delta = spectral(c-np.diag(c.diagonal()))
    dp = spectral(off)
    dx, kn = norm(kh, axis=0), norm(kg, axis=0)
    assert max(dp, dx.max()) <= delta + TOL
    eye = np.eye(n)
    gd = g + np.diag(h.diagonal()) + PRIOR_JITTER*eye
    gc = g + h + PRIOR_JITTER*eye
    # Solve both logistic fixed points in double precision. mode adds the nugget.
    prior = torch.as_tensor(np.stack((g+np.diag(h.diagonal()), g+h)), dtype=torch.double)
    init = prior.new_empty((2, 0))
    means = prior.new_tensor(mean[:n]).expand(2, -1)
    alpha = mode(means, prior, prior.new_tensor(labels), init)[0].numpy()
    ad, ac = alpha
    fd, fc = mean[:n]+gd@ad, mean[:n]+gc@ac
    pd, pc = expit(fd), expit(fc)
    wd, wc = pd*(1-pd), pc*(1-pc)
    assert min(wd.min(), wc.min()) > 0
    AD, AF, AC = gd+np.diag(1/wd), gc+np.diag(1/wd), gc+np.diag(1/wc)
    aD, aF, aC = [float(np.linalg.eigvalsh(a)[0]) for a in (AD, AF, AC)]
    assert aF >= aD-dp-TOL and min(aD, aF, aC) >= 4+PRIOR_JITTER
    rd, rf, rc = map(np.linalg.inv, (AD, AF, AC))
    b = AD @ ad
    var_g = kernel.diagonal()[n:]
    prior_var = var_g+c.diagonal()[n:]

    def moments(a, r, total):
        mu = mean[n:] + total.T @ a
        var = prior_var - (total*(r @ total)).sum(0)
        u = var_g - (kg*(r @ kg)).sum(0)
        return np.stack((mu, var, u, probability(mu, var)))

    d = moments(ad, rd, kg)
    fixed = moments(rf @ b, rf, kg+kh)
    refit = moments(ac, rc, kg+kh)
    # Secant of logistic, evaluated without subtracting nearly equal probabilities.
    diff = np.abs(fc-fd)
    ratio = np.divide(-np.expm1(-diff), diff, out=np.ones_like(diff), where=diff > 0)
    wbar = expit(np.maximum(fc, fd))*expit(-np.minimum(fc, fd))*ratio
    abar = float(np.linalg.eigvalsh(gc+np.diag(1/wbar))[0])
    dw = np.max(np.abs(wc-wd))
    lip = diff.max()/(6*math.sqrt(3))
    assert dw <= lip+TOL
    change = norm(eye-rc@gc, 2)*norm(eye-gd@rd, 2)
    out = dict(delta=delta, deltaP=dp, dx=dx, aD=aD, aC=aF, aRefit=aC, abar=abar,
               curvature=float(dw), curvature_bound=float(lip), D=d, C=refit)
    for layer, candidate, r, a, em, extra in (
        ("fixed", fixed, rf, aF, (dx/aF + kn*dp/(aF*aD))*norm(b), 0.),
        ("refit", refit, rc, aC, (dx + (kn+dx)*dp/abar)*norm(ad), change*lip)
    ):
        resolvent = dp/(a*aD) + extra
        actual = norm(r-rd, 2)
        assert actual <= resolvent+TOL
        eu = kn**2*resolvent
        ev = eu+(2*kn*dx+dx**2)/a
        dm, dv, du, prob = np.abs(candidate-d)
        ep = dm/4+dv/(12*math.sqrt(3))
        tests = dict(mu=(dm, em), v=(dv, ev), u=(du, eu), p=(prob, ep))
        if layer == "refit":
            global_mu = delta*(1+(kn+delta)/(4+PRIOR_JITTER))*math.sqrt(n)
            tests["global_mu"] = dm, global_mu
            # Also check the sharper measured-curvature form.
            tests["local_u"] = du, kn**2*(dp/(a*aD)+change*dw)
            tests["local_v"] = dv, tests["local_u"][1]+(2*kn*dx+dx**2)/a
        for name, (drift, bound) in tests.items():
            assert np.isfinite(drift+bound).all() and (drift <= bound+TOL).all(), (layer, name)
        out[layer] = tests
        out[layer+"_inverse"] = [float(actual), float(resolvent)]
        out[layer+"_increases"] = int((candidate[1] > d[1]+TOL).sum())
        out[layer+"_max_increase"] = float((candidate[1]-d[1]).max())
    return out
