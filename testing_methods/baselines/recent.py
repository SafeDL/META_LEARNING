"""Registered finite-pool adaptations of Huang BO-RF, HyperBO and ATSLG."""
from math import log, pi, sqrt
from time import perf_counter

import numpy as np
from scipy.special import expit
import torch
from torch import nn

from experiments.costs import measure_resources
from testing_methods.common.classification import torch_moments
from testing_methods.common.gp_laplace import laplace

STEPS = 100
SEED = 202
THRESHOLD = .625
LENGTH = .3


def objective(labels, rss):
    margins = np.asarray(rss, dtype=float)
    z = (margins - margins.mean()) / max(margins.std(), 1e-8)
    return np.asarray(labels, dtype=float) + .25*expit(-z)


def matern(x, y, length):
    r = sqrt(5)*torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist")/length
    return (1+r+r.square()/3)*torch.exp(-r)


class Prior(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mean = nn.Sequential(nn.Linear(dim, 32), nn.Tanh(), nn.Linear(32, 1))
        self.embedding = nn.Sequential(nn.Linear(dim, 32), nn.Tanh(), nn.Linear(32, 8))
        self.log_params = nn.Parameter(torch.tensor([LENGTH, .25, .0025]).log())

    def forward(self, x):
        length, amplitude, noise = self.log_params.exp()
        z = self.embedding(x)
        return self.mean(x).flatten(), amplitude*matern(z, z, length), noise


def negative_log_likelihood(model, x, y):
    # The source designs coincide. A single Cholesky factor serves every independent RHS.
    mean, k, noise = model(x)
    l = torch.linalg.cholesky(k + noise*torch.eye(len(x), dtype=x.dtype))
    z = torch.linalg.solve_triangular(l, y.T-mean[:, None], upper=False)
    return .5*z.square().sum() + len(y)*(l.diag().log().sum()+.5*len(x)*log(2*pi))


def train(history, method):
    if not history or any(a.role != "history" for a in history):
        raise ValueError("Only historical archives are allowed")
    x = torch.as_tensor(history[0].x, dtype=torch.double)
    if any(not np.array_equal(a.x, x.numpy()) for a in history):
        raise ValueError("Source designs differ")
    if method == "atslg":
        # Retain every observation, including discordant responses at identical inputs.
        pooled = x.repeat(len(history), 1)
        y = np.concatenate([a.collision for a in history])
        state = laplace(x.new_zeros(len(y)), 4*matern(pooled, pooled, LENGTH), y)
        return dict(x=x, alpha=state.alpha.reshape(len(history), -1).sum(0),
                    nll=float(state.nll), gradient=state.gradient_max)
    if method != "hyperbo":
        raise ValueError(method)
    y = torch.from_numpy(np.stack([objective(a.collision, a.continuous_margin) for a in history]))
    torch.manual_seed(SEED)
    model = Prior(x.shape[1]).double()
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    losses = []
    for _ in range(STEPS):
        opt.zero_grad()
        loss = negative_log_likelihood(model, x, y)
        losses.append(float(loss.detach()))
        loss.backward()
        opt.step()
    with torch.no_grad():
        losses.append(float(negative_log_likelihood(model, x, y)))
    if not np.isfinite(losses).all():
        raise FloatingPointError("Invalid prior evidence")
    return dict(weights=model.state_dict(), losses=losses)


@torch.no_grad()
def frozen_gp(method, x, prior):
    if method == "hyperbo":
        model = Prior(x.shape[1]).double()
        model.load_state_dict(prior["weights"])
        return model(x)
    if method == "atslg":
        mean = 4*matern(x, prior["x"], LENGTH) @ prior["alpha"]
        return mean, 4*matern(x, x, LENGTH), None
    raise ValueError(method)


def condition(gp, idx, labels, margins):
    mean, k, noise = gp
    sub = k[idx][:, idx]
    if noise is None:
        fit = laplace(mean[idx], sub, labels)
        return fit.alpha, fit.factor, fit.root
    response = torch.from_numpy(objective(labels, margins)) - mean[idx]
    factor = torch.linalg.cholesky(sub + noise*torch.eye(len(idx), dtype=k.dtype))
    return torch.cholesky_solve(response[:, None], factor).flatten(), factor, None


def predict(gp, state, idx, candidates):
    mean, k, noise = gp
    alpha, factor, root = state
    cross = k[idx][:, candidates]
    mu = mean[candidates] + cross.T @ alpha
    rhs = cross if root is None else root[:, None]*cross
    v = torch.linalg.solve_triangular(factor, rhs, upper=False)
    var = (k.diag()[candidates]-v.square().sum(0)).clamp_min(1e-15)
    if noise is not None:
        return mu + var.sqrt(), torch.special.ndtr((mu-THRESHOLD)/var.sqrt())
    # Equal exposure to each concrete test. E[p^2] = E[p] - E[p(1-p)].
    prob, slope, _ = torch_moments(mu, var)
    epistemic = (prob - slope - prob.square()).clamp_min(0)
    return prob + epistemic.sqrt(), prob


def forest(x, idx, labels, margins, seed, snapshot):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    kwargs = dict(n_estimators=100, bootstrap=True, n_jobs=1, random_state=seed)
    model = RandomForestRegressor(**kwargs).fit(x[idx], objective(labels, margins))
    clf = RandomForestClassifier(**kwargs).fit(x[idx], labels) if snapshot else None
    return model, clf


def rf_predict(models, x):
    model, clf = models
    trees = np.stack([tree.predict(x, check_input=False) for tree in model.estimators_])
    p = clf.predict_proba(x) @ clf.classes_.astype(float) if clf is not None else None
    return trees.mean(0) + trees.std(0), p


@measure_resources
def select(oracle, x, initial, budget, method, seed, prior=None):
    torch.set_num_threads(1)
    rf = method == "huang_bo_rf"
    if rf != (prior is None):
        raise ValueError("Incorrect historical inputs")
    x = np.asarray(x, dtype=np.float32 if rf else np.float64)
    remaining = np.ones(len(x), bool)
    idx, labels, margins, queries = [], [], [], []
    t0 = len(initial)
    snapshot = None
    for step in range(budget):
        start = perf_counter()
        if not step and not rf:
            gp = frozen_gp(method, torch.from_numpy(x), prior)
        if step >= t0:
            state = (forest(x, idx, labels, margins, seed, step == t0)
                     if rf else condition(gp, idx, labels, margins))
        ready = perf_counter()
        value = None
        if step < t0:
            i = int(initial[step])
        else:
            pool = np.flatnonzero(remaining)
            if rf:
                scores, p = rf_predict(state, x[pool])
            else:
                scores, p = predict(gp, state, idx, pool)
                scores = scores.numpy()
            if not np.isfinite(scores).all():
                raise FloatingPointError(method)
            if step == t0:
                snapshot = dict(indices=pool.tolist(), probabilities=p.tolist())
            j = int(scores.argmax())
            i, value = int(pool[j]), float(scores[j])
        if not remaining[i]:
            raise ValueError("Repeated test")
        selection_s = perf_counter()-ready
        feedback = oracle.query(i, purpose="initial" if step < t0 else "target")
        update = perf_counter()
        remaining[i] = False
        idx.append(i)
        labels.append(feedback.collision)
        if method != "atslg":
            margins.append(feedback.safety.rss_margin)
        queries.append(dict(query=step+1, index=i, feedback=feedback.to_dict(), score=value,
                            selection_s=selection_s, adaptation_s=ready-start+(perf_counter()-update)))
    return dict(selected_indices=idx, queries=queries, snapshot=snapshot)
