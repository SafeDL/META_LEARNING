"""Prequential collision-only gating and finite-horizon latent acquisition."""
import math
from dataclasses import dataclass
from time import perf_counter

import torch

from experiments.costs import measure_resources
from testing_methods.common.classification import torch_moments

from .posterior import Model


@dataclass(frozen=True)
class Settings:
    w0: tuple[float, float, float] | None
    share_target: tuple[float, float, float] | None
    k: int
    acquisition: str
    kappa: float


class Gate:
    """Global Fixed-Share with independent initial and transition masses."""

    def __init__(self, source_weights, cfg, budget):
        w = torch.as_tensor(source_weights, dtype=torch.double)

        def expand(masses):
            if masses is None:
                n = len(w) + 2
                return w.new_full((n,), 1/n)
            return torch.cat((masses[0]*w/w.sum(), w.new_tensor(masses[1:])))

        self.weights = expand(cfg.w0)
        self.share_target = expand(cfg.share_target)
        self.eta = cfg.k / min(budget, 200)

    def update(self, log_likelihood):
        posterior = (self.weights.log() + log_likelihood).softmax(0)
        self.weights = (1-self.eta)*posterior + self.eta*self.share_target


def decompose(weights, mean, var):
    center = (weights * mean).sum(0)
    within = (weights * var).sum(0)
    disagreement = (weights * (mean-center).square()).sum(0)
    return center, within, disagreement


def acquire(cfg, t, budget, weights, var, moments, extra, *, t0):
    center, within, dis = moments
    end = min(budget, 500)
    if t <= t0 or cfg.acquisition == "greedy":
        return center
    z = cfg.kappa * math.sqrt(max(0, end-t)/(max(1, end-t0)))
    if cfg.acquisition == "reducible_lq":
        residual = (var[:-2] - extra).clamp_min(0)
        within = (weights * torch.cat((residual, var[-2:]))).sum(0)
    elif cfg.acquisition != "latent_quantile":
        raise ValueError(cfg.acquisition)
    return center + z*(within + dis).sqrt()


@measure_resources
def select(oracle, x, base, sources, initial, budget, cfg):
    torch.set_num_threads(1)
    model = Model(base, x, sources)
    gate = Gate(sources["weights"], cfg, budget)
    remaining = torch.ones(len(x), dtype=torch.bool)
    paid, labels, queries = [], [], []
    t0 = len(initial)
    snapshot = None
    for t in range(1, budget+1):
        start = perf_counter()
        state = model.fit(paid, labels, warmup=t0)
        adapted = perf_counter()
        ix = torch.tensor([initial[t-1]]) if t <= t0 else remaining.nonzero().flatten()
        mean, var = model.predict(ix, paid, state)
        w = gate.weights
        moments = decompose(w[:, None], mean, var)
        center, within, dis = moments
        if t == t0+1:
            probability = w @ torch_moments(mean, var)[0].clamp(1e-15, 1-1e-15)
            snapshot = dict(indices=ix.tolist(), probabilities=probability.tolist())
        extra = model.extra[:, ix] if cfg.acquisition == "reducible_lq" else None
        score = acquire(cfg, t, budget, w[:, None], var, moments, extra, t0=t0)
        if not torch.isfinite(score).all():
            raise FloatingPointError("Invalid acquisition")
        j = int(score.argmax())
        i = int(ix[j])
        if not remaining[i]:
            raise ValueError("Duplicate selection")
        p = torch_moments(mean[:, j], var[:, j])[0].clamp(1e-15, 1-1e-15)
        q = dict(query=t, index=i, probability=float(w @ p), hits=sum(labels),
                 center=float(center[j]), within=float(within[j]), dis=float(dis[j]),
                 score=float(score[j]), weights=w.tolist(), component_p=p.tolist(),
                 component_mean=mean[:, j].tolist(), component_var=var[:, j].tolist())
        q["selection_s"] = perf_counter()-adapted
        f = oracle.query(i, purpose="initial" if t <= t0 else "target")
        update = perf_counter()
        gate.update((p if f.collision else 1-p).log())
        remaining[i] = False
        paid.append(i)
        labels.append(f.collision)
        q.update(adaptation_s=adapted-start+(perf_counter()-update), feedback=f.to_dict())
        queries.append(q)
        if oracle.stopped:
            break
    return dict(queries=queries, selected_indices=paid, snapshot=snapshot)
