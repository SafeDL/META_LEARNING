"""Canonical archive classes, decoupled Laplace updates and hierarchical sharing."""
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np
import torch

from testing_methods.adaptive_transfer.online import adaptation_due
from .posterior import Model, derivatives, mode


def _get(a, key, default=None):
    return a.get(key, default) if isinstance(a, dict) else getattr(a, key, default)


def _normalize(x):
    if isinstance(x, dict):
        return {k: _normalize(v) for k, v in x.items()
                if k not in ("source_id", "family", "lineage", "provenance", "scenario_id")}
    if isinstance(x, (list, tuple, np.ndarray, torch.Tensor)):
        return [_normalize(v) for v in x]
    if isinstance(x, (float, int, np.number)):
        return float(x) or 0.0
    return x


def _canonical(x):
    return json.dumps(_normalize(x), sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_archive_digest(archive_dict_or_obj):
    """Bind physical rows and semantic column order. Ignore aliases and file provenance."""
    a = archive_dict_or_obj
    cases = _get(a, "scenarios")
    if cases is None:
        cases = _get(a, "parameters", _get(a, "x"))
    y = np.asarray(_get(a, "collision", _get(a, "labels")))
    margin = _get(a, "rss_margin")
    if margin is None:
        margin = _get(a, "continuous_margin", _get(a, "margins"))
    if cases is None or margin is None or y.ndim != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("Missing physical coordinates, binary labels or margins")
    if isinstance(cases, dict):
        cases = [dict(zip(cases, row)) for row in zip(*cases.values(), strict=True)]
    rows = sorted(_canonical([c.coordinate() if hasattr(c, "coordinate") else c, int(label), float(r)])
                  for c, label, r in zip(cases, y, margin, strict=True))
    domain = _get(a, "domain")
    semantic = {k: _get(a, k) for k in ("units", "feature_units", "feature_order",
                                         "semantic_order", "execution_contract", "rss_contract")}
    semantic["domain"] = domain.to_dict() if hasattr(domain, "to_dict") else domain
    return hashlib.sha256(_canonical([semantic, rows]).encode()).hexdigest()


@dataclass(frozen=True)
class Quotient:
    archives: tuple
    digests: tuple
    counts: tuple
    provenance: dict
    weights: tuple


def _classes(keys):
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    return {k: groups[k] for k in sorted(groups)}


def deduplicate_sources(archives):
    """Pass .archives (in this order) to an offline trainer before any fitting."""
    archives = list(archives)
    groups = _classes(map(canonical_archive_digest, archives))
    aliases = {k: tuple(_get(archives[i], "source_id", i) for i in ids)
               for k, ids in groups.items()}
    return Quotient(tuple(archives[v[0]] for v in groups.values()), tuple(groups),
                    tuple(map(len, groups.values())), aliases, tuple(1/len(groups) for _ in groups))


def train_quotient(trainer, archives, *args, **kwargs):
    q = deduplicate_sources(archives)
    if not q.archives:
        raise ValueError("No offline training archives")
    return trainer(list(q.archives), *args, **kwargs), q


def canonical_sources(sources, archives=None):
    """Frozen path. Prefer original archive keys, never infer equivalence from names."""
    means, blocks = (np.asarray(sources[k], dtype=np.float64) for k in ("means", "blocks"))
    n = len(means)
    keys = sources.get("digests")
    if archives is not None:
        keys = list(map(canonical_archive_digest, archives))
    elif keys is None:
        keys = [hashlib.sha256(m.astype("<f8").tobytes()+b.astype("<f8").tobytes()).hexdigest()
                for m, b in zip(means, blocks, strict=True)]
    if len(keys) != n or len(blocks) != n or not all(np.isfinite(v).all() for v in (means, blocks)):
        raise ValueError("Invalid frozen source arrays")
    groups = _classes(keys)
    names = sources.get("names", range(n))
    ids = [g[0] for g in groups.values()]
    for g in groups.values():
        for a in (means, blocks, *([np.asarray(sources["support"])] if "support" in sources else [])):
            if any(not np.array_equal(a[g[0]], a[j]) for j in g[1:]):
                raise ValueError("Inconsistent frozen predictions for equivalent archives")
    result = dict(names=list(groups), digests=list(groups), means=means[ids], blocks=blocks[ids],
                  weights=np.ones(len(ids))/max(1, len(ids)), counts=list(map(len, groups.values())),
                  provenance={k: [names[i] for i in g] for k, g in groups.items()})
    if "support" in sources:
        result["support"] = np.asarray(sources["support"])[ids]
    return result


@torch.no_grad()
def support_scores(base, archives, sources):
    kff = base.log_scale.double().exp().square()
    scores = []
    for archive, blocks in zip(archives, sources["blocks"], strict=True):
        x = np.unique(archive.x[archive.collision], axis=0)
        if not len(x):
            scores.append(0.)
            continue
        z = base.features(x)
        gram = base.kernel_from_features(z)[::2, ::2]
        sd = gram.diagonal().sqrt()
        corr = (gram+gram.T)/(2*sd[:, None]*sd[None, :])
        neff = len(x)**2/corr.sum()
        shrinkage = (1-torch.as_tensor(blocks[:, 0, 0], dtype=torch.double)/kff).clamp(0, 1)
        scores.append(float(neff/(neff+4)*shrinkage.mean()))
    return np.asarray(scores, dtype=np.float64)


def empty_sources(size):
    return dict(means=np.empty((0, size, 2)), blocks=np.empty((0, size, 2, 2)),
                names=[], weights=np.empty(0), support=[])


class HistoryModel(Model):
    """One historical hyperparameter triple, averaged implicit evidence gradients."""

    def __init__(self, base, sources, target):
        self.distance = target.distance[:1]
        self.q, self.private = target.q[:1], target.private[:1]
        self.theta = target.shared_params.detach().clone().requires_grad_()
        self.optimizer = torch.optim.Adam([self.theta], lr=.003)
        self.offset = torch.as_tensor(sources["means"], dtype=torch.double)[:, :, 0]-float(base.mean)
        self.extra = torch.as_tensor(sources["blocks"], dtype=torch.double)[:, :, 0, 0].clamp_min(0)
        self.m = len(self.offset)
        self.group = [0]*self.m
        self.initial = self.offset.new_empty((self.m, 0))
        self.last = 0

    def params(self):
        return self.theta[None]

    def prior(self, ix):
        return self.theta[0]+self.offset[:, ix], self.extra[:, ix]

    def fit(self, paid, labels, *, warmup):
        n = len(paid)
        if not n:
            return None
        ix = torch.tensor(paid)
        y = self.offset.new_tensor(labels)
        d = self.distance[:, ix[:, None], ix]
        steps = (10 if n == warmup else 1) if adaptation_due(n, self.last, warmup) else 0
        for step in range(steps+1):
            with torch.set_grad_enabled(step < steps):
                mean, extra = self.prior(ix)
                k = self.covariance(d)+torch.diag_embed(extra)
                state = mode(mean, k, y, self.initial)
                self.initial = state[0]
                if step == steps:
                    return state
                dm, dk = derivatives(k, y, state)
                loss = ((mean*dm).sum()+(k*dk).sum())/self.m
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([self.theta], 5, error_if_nonfinite=True)
                self.optimizer.step()
                self.last = n


class U1Model:
    """Keep both the Newton stopping test and the optimizer of embed_only isolated."""

    def __init__(self, base, x, sources):
        sources = canonical_sources(sources)
        self.target = Model(base, x, empty_sources(len(x)))
        self.history = HistoryModel(base, sources, self.target) if len(sources["means"]) else None
        self.parts = (self.history, self.target) if self.history else (self.target,)
        self.extra = self.parts[0].extra
        self.m = len(self.extra)

    def fit(self, paid, labels, *, warmup):
        return tuple(m.fit(paid, labels, warmup=warmup) for m in self.parts)

    def predict(self, ix, paid, state):
        rows = [m.predict(ix, paid, s) for m, s in zip(self.parts, state, strict=True)]
        return tuple(torch.cat(c) for c in zip(*rows))


def constrained_mass(posterior, evidence, eta):
    lo = -math.expm1(-max(evidence, 0.))
    hi = math.exp(min(evidence, 0.))
    return (1-eta)*min(hi, max(lo, posterior))+eta*hi/(1+hi)


def transition_matrix(posterior, evidence, eta):
    """Minimal one-way mass transfer for theorem 3. Rows are previous families."""
    clipped = constrained_mass(posterior, evidence, 0.)
    p = np.eye(2)
    if clipped > posterior:
        p[1, 0] = (clipped-posterior)/(1-posterior)
        p[1, 1] = 1-p[1, 0]
    elif clipped < posterior:
        p[0, 0] = clipped/posterior
        p[0, 1] = 1-p[0, 0]
    pi = constrained_mass(posterior, evidence, 1.)
    return (1-eta)*p + eta*np.array([pi, 1-pi])


class U1Gate:
    def __init__(self, support, budget):
        k = len(support)
        self.s = float(np.mean(support)) if k else 0.
        if not 0 <= self.s <= 1 or budget < 4:
            raise ValueError("Invalid support or horizon")
        self.eta = 4/min(budget, 200)
        self.log_odds = math.log((1+2*self.s)/3)
        self.F_H = (1+2*self.s)/(4+2*self.s) if k else 0.
        self.a = torch.full((k,), 1/max(k, 1), dtype=torch.double)
        self.b = torch.full((2,), .5, dtype=torch.double)
        self.window = deque(maxlen=40)
        self.evidence = self.log_odds

    @property
    def weights(self):
        return torch.cat((self.F_H*self.a, (1-self.F_H)*self.b))

    def update(self, p, label):
        p = p.clamp(1e-15, 1-1e-15)
        ll = (p if label else 1-p).log()
        if len(self.a):
            ph, pt = float(self.a @ p[:-2]), float(self.b @ p[-2:])
            lh, lt = (ph, pt) if label else (1-ph, 1-pt)
            lh, lt = [min(1-1e-15, max(1e-15, l)) for l in (lh, lt)]
            numerator = self.F_H*lh
            posterior = numerator/(numerator+(1-self.F_H)*lt)
            self.window.append(math.log(lh)-math.log(lt))
            self.evidence = self.log_odds+math.fsum(self.window)
            self.F_H = constrained_mass(posterior, self.evidence, self.eta)
            self.a = (1-self.eta)*(self.a.log()+ll[:-2]).softmax(0)+self.eta/len(self.a)
        self.b = (1-self.eta)*(self.b.log()+ll[-2:]).softmax(0)+self.eta*.5


def discrepancy(left, right):
    error = float(np.max(np.abs(np.asarray(left)-np.asarray(right)), initial=0.))
    if not error < 1e-12:
        raise ArithmeticError(f"Independent audit drift {error}")
    return error


def audit_u1_v2(queries, support, budget, *, legacy=False, warmup=20):
    """NumPy replay from chosen branch moments and paid bits, including the final update."""
    nodes, quadrature = np.polynomial.hermite.hermgauss(32)
    quadrature /= np.sqrt(np.pi)
    mu, var, extra = [np.array([q[k] for q in queries]) for k in ("mu", "var", "extra")]
    z = mu[..., None]+np.sqrt(2*var.clip(1e-12))[..., None]*nodes
    probs = ((.5+.5*np.tanh(z/2)) @ quadrature).clip(1e-15, 1-1e-15)
    k, eta = mu.shape[1]-2, 4/min(budget, 200)
    a, b = np.ones(k)/max(k, 1), np.ones(2)/2
    prior = np.r_[a*.5, b*.5] if k else b
    odds = (1+2*np.mean(support))/3 if k else 0.
    f = odds/(1+odds)
    ratios = []
    w = prior if legacy else np.r_[f*a, (1-f)*b]
    err = 0.
    for t, (q, p, m, v, e) in enumerate(zip(queries, probs, mu, var, extra), 1):
        c = w @ m
        bonus = w @ ((v-e).clip(0)+(m-c)**2)
        score = c if t <= warmup else c+.5*np.sqrt(
            max(0, min(500, budget)-t)/max(1, min(500, budget)-warmup)*bonus)
        err = max(err, discrepancy(q["weights"], w), discrepancy(q["p"], p),
                  discrepancy(q["probability"], w @ p), discrepancy(q["lq"], score))
        l = p if q["label"] else 1-p
        if legacy:
            w = (1-eta)*w*l/(w @ l)+eta*prior
        else:
            lt = b @ l[-2:]
            if k:
                lh = a @ l[:-2]
                ratios.append(np.log(lh/lt))
                evidence = np.log(odds)+np.sum(ratios[-40:])
                post = f*lh/(f*lh+(1-f)*lt)
                u = np.exp(min(0., evidence))
                low = 1-np.exp(-max(0., evidence))
                f = (1-eta)*np.clip(post, low, u)+eta*u/(1+u)
                a = (1-eta)*a*l[:-2]/lh+eta/k
            b = (1-eta)*b*l[-2:]/lt+eta/2
            w = np.r_[f*a, (1-f)*b]
        err = max(err, discrepancy(q["after"], w))
    return err

