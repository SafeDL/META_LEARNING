"""History-only candidate gates and one-step finite-pool active searches."""

import math
from time import perf_counter

import torch

from experiments.costs import measure_resources
from testing_methods.common.classification import torch_moments

from .ablations import MarginGate
from .posterior import Model
from .selection import Gate, acquire, decompose

SEARCHES = ("ens_mixture", "risk_epig", "gp_ids")
GATES = ("sparse_shrink", "bounded_zero_gate", "online_rank_rss")
EPS = 1e-15
SHORTLIST = 32


def likelihood(p, hit, rule, gamma=None):
    ll = (p if hit else 1 - p).log()
    if hit:
        return ll
    if rule == "sparse_shrink":
        ref = ll[-2]
        ll[:-2] = torch.where(ll[:-2] > ref, ref + gamma * (ll[:-2] - ref), ll[:-2])
    elif rule == "bounded_zero_gate":
        ll[:-2] = torch.minimum(ll[:-2], ll[-2:].max())
    return ll


@torch.no_grad()
def residual_cross(model, ix, shortlist, paid, state):
    """Posterior residual covariance, L by N per branch, without diagonal nuggets."""
    distance = model.distance
    prior = model.covariance(distance[:, ix[shortlist, None], ix])[model.group]
    if not paid:
        return prior
    _, root, factor = state
    k = model.covariance(distance[:, torch.tensor(paid)[:, None], ix])[model.group]
    solved = torch.linalg.solve_triangular(factor, root[:, :, None] * k, upper=False)
    return prior - solved[:, :, shortlist].transpose(1, 2) @ solved


def rank_one(mean, var, cross, p, selected_var, y):
    """One Newton site with frozen curvature and fixed previously fitted sites."""
    w = p * (1 - p)
    denom = 1 + w * selected_var
    updated = mean + cross * ((y - p) / denom)
    variance = (var - cross.square() * (w / denom)).clamp_min(0)
    return updated, variance


def entropy(p):
    p = p.clamp(EPS, 1 - EPS)
    return -p * p.log() - (1 - p) * (-p).log1p()


def candidates(mix, uncertainty):
    count = min(len(mix), SHORTLIST)
    hot = mix.topk((count + 1) // 2).indices
    explore = uncertainty.clone()
    explore[hot] = -1
    return torch.cat((hot, explore.topk(count - len(hot)).indices))


@torch.no_grad()
def lookahead(model, ix, paid, state, gate, mean, var, search, horizon):
    p, slope, _ = torch_moments(mean, var)
    p = p.clamp(EPS, 1 - EPS)
    weights = gate.weights
    mix = weights @ p
    if horizon <= 1 or len(ix) == 1:
        j = int(mix.argmax())
        return j, float(mix[j]), dict(greedy=True)
    uncertainty = (weights @ (p - slope) - mix.square()).clamp_min(0).sqrt()
    subset = candidates(mix, uncertainty)
    cross = residual_cross(model, ix, subset, paid, state)
    at = p[:, subset, None]
    self_var = var[:, subset, None]
    keep = subset[:, None] != torch.arange(len(ix))
    risk = mix * keep
    risk = risk / risk.sum(1, keepdim=True)
    ens = search == "ens_mixture"
    count = min(horizon - 1, len(ix) - 1)

    def value(prob):
        if ens:
            return (prob * keep).topk(count, dim=1, sorted=False).values.sum(1)
        return (entropy(prob) * risk).sum(1)

    baseline = value(mix)
    # Anchor the probit approximation at the exact current Gauss-Hermite moments.
    bias = p - (mean / (1 + math.pi / 8 * var).sqrt()).sigmoid()
    future = []
    for y in (0, 1):
        posterior = weights[:, None] * (at[..., 0] if y else 1 - at[..., 0])
        posterior /= posterior.sum(0)
        w = (1 - gate.eta) * posterior + gate.eta * gate.share_target[:, None]
        mu, v = rank_one(mean[:, None], var[:, None], cross, at, self_var, y)
        cond = (mu / (1 + math.pi / 8 * v).sqrt()).sigmoid()
        cond = (cond + bias[:, None]).clamp(EPS, 1 - EPS)
        future.append(value((w[..., None] * cond).sum(0)))
    prob = mix[subset]
    change = future[0] + prob * (future[1] - future[0]) - baseline
    if ens:
        score = prob + change
    elif search == "risk_epig":
        score = -change
    elif search == "gp_ids":
        branch = entropy(prob) - weights @ entropy(p[:, subset])
        upper = (mix + uncertainty).clamp_max(1).max()
        score = -(upper - prob).square() / (branch.clamp_min(0) + (-change).clamp_min(0) + EPS)
    else:
        raise ValueError(search)
    if not torch.isfinite(score).all():
        raise FloatingPointError(search)
    i = int(score.argmax())
    detail = dict(
        greedy=False,
        baseline=float(baseline[i]),
        negative=float(future[0][i]),
        positive=float(future[1][i]),
        shortlist=len(subset),
    )
    if search == "gp_ids":
        detail.update(upper=float(upper), branch=float(branch[i]))
    return int(subset[i]), float(score[i]), detail


@measure_resources
def select(oracle, x, base, sources, initial, budget, cfg, rule, search, scale=None):
    torch.set_num_threads(1)
    model = Model(base, x, sources)
    gate = Gate(sources["weights"], cfg, budget)
    rank = MarginGate(base, x, sources, scale, True) if rule == "online_rank_rss" else None
    remaining = torch.ones(len(x), dtype=torch.bool)
    gamma = None
    if rule == "sparse_shrink":
        mu, v = model.predict(torch.arange(len(x)), [], None)
        mass = torch_moments(mu[:-2], v[:-2])[0].sum(1)
        gamma = mass / (mass + 1)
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
            probability = w @ torch_moments(mean, var)[0].clamp(EPS, 1 - EPS)
            snapshot = dict(indices=ix.tolist(), probabilities=probability.tolist())
        detail = {}
        if t <= t0 or search == "reducible_lq":
            scores = acquire(cfg, t, budget, w[:, None], var, moments, model.extra[:, ix], t0=t0)
            assert torch.isfinite(scores).all()
            j = int(scores.argmax())
            score = float(scores[j])
        else:
            horizon = max(0, min(500, budget) - len(paid))
            j, score, detail = lookahead(model, ix, paid, state, gate, mean, var, search, horizon)
        i = int(ix[j])
        assert remaining[i]
        p = torch_moments(mean[:, j], var[:, j])[0].clamp(EPS, 1 - EPS)
        q = dict(
            query=t,
            index=i,
            probability=float(w @ p),
            hits=sum(labels),
            center=float(center[j]),
            within=float(within[j]),
            dis=float(dis[j]),
            score=score,
            weights=w.tolist(),
            component_p=p.tolist(),
            component_mean=mean[:, j].tolist(),
            component_var=var[:, j].tolist(),
            **detail,
        )
        q["selection_s"] = perf_counter() - adapted
        f = oracle.query(i, purpose="initial" if t <= t0 else "target")
        update = perf_counter()
        remaining[i] = False
        paid.append(i)
        labels.append(f.collision)
        ll = likelihood(p, f.collision, rule, gamma)
        if rank is not None:
            rss, info = rank.observe(paid, f.safety.rss_margin)
            ll += 0.1 * rss
            q.update(info)
        gate.update(ll)
        q.update(feedback=f.to_dict(), adaptation_s=adapted - start + (perf_counter() - update))
        queries.append(q)
    return dict(
        queries=queries,
        selected_indices=paid,
        snapshot=snapshot,
        gamma=gamma.tolist() if gamma is not None else None,
    )
