"""Interventions on prequential gating or acquisition, with unchanged binary GP fits."""

import math
from time import perf_counter

import numpy as np
from scipy.special import ndtri
import torch

from experiments.costs import measure_resources
from testing_methods.common.classification import torch_moments
from testing_methods.history_transfer.joint_likelihood import raw_kernel

from .posterior import Model
from .selection import Gate, acquire, decompose

RSS_ARMS = ("online_rss_gate", "online_rank_rss")


def last_quantile(series):
    """Normal score of the latest entry in each column, using average ranks for ties."""
    a = np.asarray(series)
    return ndtri(((a < a[-1]).sum(0) + 0.5 * (a == a[-1]).sum(0)) / len(a))


def margin_log_likelihood(y, mean, var):
    return -0.5 * (math.log(2 * math.pi) + np.log(var) + (y - mean) ** 2 / var)


class MarginGate:
    """Source priors and two RSS-only target GPs. No response enters the binary fit."""

    def __init__(self, base, x, sources, scale, rank):
        self.x, self.sources, self.scale, self.rank = x, sources, scale, rank
        self.models = (base, raw_kernel(base, joint=True))
        self.observed, self.forecasts = [], []
        self.residual_ss = np.ones(len(sources["names"]) + 2)

    @torch.no_grad()
    def forecast(self, indices):
        # Only the current test and previously paid tests enter these marginal solves.
        i = indices[-1]
        means = list(self.sources["means"][:, i, 1])
        noise = float(self.models[0].margin_noise) ** 2
        variances = list(self.sources["blocks"][:, i, 1, 1] + noise)
        for model in self.models:
            z = model.features(self.x[indices])
            k = model.kernel_from_features(z)[1::2, 1::2].clone()
            k.diagonal().add_(model.margin_noise.square())
            loc = float(model.margin_mean)
            variance = float(k[-1, -1])
            if self.observed:
                coeff = torch.cholesky_solve(k[:-1, -1:], torch.linalg.cholesky(k[:-1, :-1]))[:, 0]
                variance -= float(coeff @ k[:-1, -1])
                loc += float(coeff @ (k.new_tensor(self.observed) - loc))
            means.append(loc)
            variances.append(variance)
        return np.asarray(means), np.asarray(variances)

    def observe(self, indices, margin):
        assert len(indices) == len(self.observed) + 1
        mu, var = self.forecast(indices)
        y = float(self.scale.transform(margin))
        self.observed.append(y)
        self.forecasts.append(mu)
        detail = dict(rss_mean=mu.tolist(), rss_var=var.tolist(), standardized_rss=y)
        if self.rank:
            y, mu = float(last_quantile(self.observed)), last_quantile(self.forecasts)
            # One unit-variance pseudo-observation, then only past nontrivial ranks.
            var = self.residual_ss / max(1, len(indices) - 1)
            detail.update(z_target=y, z_pred=mu.tolist(), rank_var=var.tolist())
            self.residual_ss += (y - mu) ** 2
        ll = margin_log_likelihood(y, mu, var)
        if self.rank and len(indices) == 1:
            ll.fill(0.0)
        detail["rss_ll"] = ll.tolist()
        return torch.from_numpy(ll), detail


def score_for(arm, cfg, t, budget, w, mean, var, moments, extra, t0):
    center, _, dis = moments
    if t <= t0:
        return center
    if arm == "prob_ucb":
        p, slope, _ = torch_moments(mean, var)
        avg = w @ p
        # E[p^2] = E[p] - E[p(1-p)].
        total = (w @ (p - slope) - avg.square()).clamp_min(0)
        end = min(budget, 500)
        return avg + cfg.kappa * math.sqrt(max(0, end - t) / max(1, end - t0)) * total.sqrt()
    if arm == "lse_straddle":
        within = w[:-2] @ (var[:-2] - extra).clamp_min(0) + w[-2:] @ var[-2:]
        return 1.96 * (within + dis).sqrt() - center.abs()
    return acquire(cfg, t, budget, w[:, None], var, moments, extra, t0=t0)


@measure_resources
def select(oracle, x, base, sources, initial, budget, cfg, arm, scale=None):
    torch.set_num_threads(1)
    model = Model(base, x, sources)
    gate = Gate(sources["weights"], cfg, budget)
    margin = MarginGate(base, x, sources, scale, arm == "online_rank_rss") if arm in RSS_ARMS else None
    remaining = torch.ones(len(x), dtype=torch.bool)
    paid, labels, queries = [], [], []
    t0 = len(initial)
    snapshot = None
    for t in range(1, budget + 1):
        start = perf_counter()
        state = model.fit(paid, labels, warmup=t0)
        adapted = perf_counter()
        ix = torch.tensor([initial[t - 1]]) if t <= t0 else remaining.nonzero().flatten()
        mean, var = model.predict(ix, paid, state)
        w = gate.weights
        moments = decompose(w[:, None], mean, var)
        center, within, dis = moments
        if t == t0 + 1:
            probability = w @ torch_moments(mean, var)[0].clamp(1e-15, 1 - 1e-15)
            snapshot = dict(indices=ix.tolist(), probabilities=probability.tolist())
        score = score_for(arm, cfg, t, budget, w, mean, var, moments, model.extra[:, ix], t0)
        if not torch.isfinite(score).all():
            raise FloatingPointError(arm)
        j = int(score.argmax())
        i = int(ix[j])
        p = torch_moments(mean[:, j], var[:, j])[0].clamp(1e-15, 1 - 1e-15)
        q = dict(
            query=t,
            index=i,
            probability=float(w @ p),
            hits=sum(labels),
            center=float(center[j]),
            within=float(within[j]),
            dis=float(dis[j]),
            score=float(score[j]),
            weights=w.tolist(),
            component_p=p.tolist(),
            component_mean=mean[:, j].tolist(),
            component_var=var[:, j].tolist(),
        )
        if arm == "manifold_mismatch":
            q["params"] = model.params().detach().tolist()
        q["selection_s"] = perf_counter() - adapted
        f = oracle.query(i, purpose="initial" if t <= t0 else "target")
        update = perf_counter()
        remaining[i] = False
        paid.append(i)
        labels.append(f.collision)
        ll = (p if f.collision else 1 - p).log()
        if margin is not None:
            rss_ll, detail = margin.observe(paid, f.safety.rss_margin)
            q.update(detail)
            ll = ll + 0.1 * rss_ll
        gate.update(ll)
        q.update(adaptation_s=adapted - start + (perf_counter() - update), feedback=f.to_dict())
        queries.append(q)
    return dict(queries=queries, selected_indices=paid, snapshot=snapshot)
