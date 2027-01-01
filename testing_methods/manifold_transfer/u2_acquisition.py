"""Finite-horizon decisions with residual cross-covariances and logistic quadrature."""
from functools import lru_cache
import math

import numpy as np
import torch

from testing_methods.common.classification import torch_moments
from .u1_v2 import discrepancy


@lru_cache(None)
def _rule(n, device):
    x, w = np.polynomial.hermite.hermgauss(n)
    return (torch.as_tensor(x*math.sqrt(2), dtype=torch.double, device=device),
            torch.as_tensor(w/math.sqrt(math.pi), dtype=torch.double, device=device))


def bivariate_logistic_product(mu_i, v_i, mu_j, v_j, cov_ij, n_nodes=32):
    """Tensor product rule. Integrate the conditional second coordinate in parallel."""
    args = (mu_i, v_i, mu_j, v_j, cov_ij)
    device = next((x.device for x in args if torch.is_tensor(x)), torch.device("cpu"))
    a, v, b, w, c = torch.broadcast_tensors(*[
        torch.as_tensor(x, dtype=torch.double, device=device) for x in args])
    if not torch.isfinite(a+b+v+w+c).all() or (v < 0).any() or (w < 0).any():
        raise ValueError("Invalid Gaussian moments")
    limit = (v*w).sqrt()
    if (c.abs() > limit+1e-10).any():
        raise ValueError("Invalid covariance")
    rho = (c/torch.where(limit > 0, limit, torch.ones_like(limit))).clamp(-1+1e-12, 1-1e-12)
    rho = torch.where(limit > 0, rho, 0.)
    x, weights = _rule(n_nodes, device)
    left = (a[..., None]+v.sqrt()[..., None]*x).sigmoid()
    loc = b[..., None]+(rho*w.sqrt())[..., None]*x
    sd = (w*(1-rho.square())).sqrt()
    right = (loc[..., None]+sd[..., None, None]*x).sigmoid() @ weights
    joint = (left*right) @ weights
    # Exact rank-one limit, in particular J(i,i;v_i).
    same = (b[..., None]+(c.sign()*w.sqrt())[..., None]*x).sigmoid()
    return torch.where((limit > 0) & (c.abs() == limit), (left*same) @ weights, joint)


def reference_error(*args):
    return float((bivariate_logistic_product(*args) -
                  bivariate_logistic_product(*args, n_nodes=64)).abs().max())


def reducible_lq(mean, var, extra, weights, t, budget, t0):
    w = weights[:, None]
    center = (w*mean).sum(0)
    if t <= t0:
        return center
    dis = (w*(mean-center).square()).sum(0)
    within = (w*(var-extra).clamp_min(0)).sum(0)
    z = .5*math.sqrt(max(0, min(500, budget)-t)/max(1, min(500, budget)-t0))
    return center+z*(within+dis).sqrt()


@torch.no_grad()
def residual_covariance(model, state, paid, ix):
    """K_SS - (L^-1 W^1/2 K_XS)^T (L^-1 W^1/2 K_XS), without extra."""
    parts, states = (model.parts, state) if hasattr(model, "parts") else ((model,), (state,))
    output = []
    for m, fit in zip(parts, states, strict=True):
        gram = m.covariance(m.distance[:, ix[:, None], ix])[m.group]
        if fit is not None:
            _, root, factor = fit
            cross = m.covariance(m.distance[:, torch.tensor(paid)[:, None], ix])[m.group]
            projection = torch.linalg.solve_triangular(factor, root[..., None]*cross, upper=False)
            gram -= projection.transpose(1, 2) @ projection
        output.append(gram)
    return torch.cat(output)


def risk_difference_squared(weights, mu, var, u, r, p):
    """Two conditionally independent observations per site share only residual variance."""
    if (u < 0).any() or (u > var+1e-10).any() or (r.abs() > u.prod(1).sqrt()+1e-10).any():
        raise ValueError("Invalid reducible covariance")
    j = bivariate_logistic_product(mu[:, [0, 1, 0]], var[:, [0, 1, 0]],
                                   mu[:, [0, 1, 1]], var[:, [0, 1, 1]],
                                   torch.cat((u, r[:, None]), 1))
    d2 = weights @ (j[:, 0]+j[:, 1]-2*j[:, 2])-(p[0]-p[1]).square()
    if not torch.isfinite(d2) or d2 < -1e-12:
        raise ArithmeticError(f"Negative risk variance {float(d2)}")
    return d2.clamp_min(0)


def two_step(p, joint, h):
    """Return the position-weighted Bellman scores and value of information."""
    mask = torch.eye(len(p), dtype=torch.bool, device=p.device)
    best = lambda a: a.masked_fill(mask, -torch.inf).amax(1)
    future = best(joint)+best(p[None, :]-joint)
    voi = future-best(p.expand_as(joint))
    if not torch.isfinite(future).all() or voi.min() < -1e-12:
        raise ArithmeticError("Invalid two-step expectation")
    return p+(h-1)/h*future, voi.clamp_min(0)


def decide(rule, weights, mu, var, extra, t, budget, t0, covariance, kappa0=.5):
    """Indices are relative to the ordered unpaid pool. Covariance is evaluated lazily."""
    if rule not in ("A", "B"):
        raise ValueError(rule)
    lq = reducible_lq(mu, var, extra, weights, t, budget, t0)
    p = weights @ torch_moments(mu, var)[0].clamp(1e-15, 1-1e-15)
    best, latent = int(p.argmax()), int(lq.argmax())
    h = max(0, min(500, budget)-t+1)
    if h <= 1 or len(p) == 1 or (rule == "A" and best == latent):
        return dict(index=best, p=p, lq=lq, score=p, local=None)
    if rule == "A":
        local = torch.tensor([latent, best])
    else:
        top = lambda v: v.argsort(descending=True, stable=True)[:4]
        local = torch.cat((top(p), top(lq))).unique(sorted=True)
    gram = covariance(local)
    m, v, q = mu[:, local], var[:, local], p[local]
    u = (v-extra[:, local]).clamp_min(0)
    if not torch.allclose(gram.diagonal(dim1=1, dim2=2), u, rtol=0, atol=1e-10):
        raise ArithmeticError("Residual marginal mismatch")
    result = dict(p=p, lq=lq, local=local, gram=gram)
    if rule == "A":
        d2 = risk_difference_squared(weights, m, v, u, gram[:, 0, 1], q)
        threshold = kappa0*math.sqrt((h-1)/max(1, min(500, budget)-t0))*d2.sqrt()
        score = torch.stack((q[0]+threshold, q[1]))
        result.update(d2=d2, index=latent if q[1]-q[0] <= threshold else best, score=score)
    else:
        i, j = torch.triu_indices(len(local), len(local), 1)
        pairs = bivariate_logistic_product(m[:, i], v[:, i], m[:, j], v[:, j], gram[:, i, j])
        joint = q.new_zeros((len(q), len(q)))
        joint[i, j] = joint[j, i] = weights @ pairs
        score, voi = two_step(q, joint, h)
        result.update(index=int(local[score.argmax()]), score=score, voi=voi, joint=joint)
    return result


@lru_cache(None)
def _numpy_rule():
    x, w = np.polynomial.hermite.hermgauss(32)
    return x*np.sqrt(2), w/np.sqrt(np.pi)


def _sigmoid(z):
    return .5+.5*np.tanh(z*.5)


def _numpy_joint(a, v, b, w, c):
    x, wt = _numpy_rule()
    limit = np.sqrt(v*w)
    rho = np.divide(c, limit, where=limit > 0, out=np.zeros_like(c)).clip(-1+1e-12, 1-1e-12)
    rho = np.where(np.abs(c) == limit, np.sign(c), rho)
    left = _sigmoid(a[..., None]+np.sqrt(v)[..., None]*x)
    z = rho[..., None, None]*x[:, None]+np.sqrt(1-rho**2)[..., None, None]*x
    right = _sigmoid(b[..., None, None]+np.sqrt(w)[..., None, None]*z)
    return np.sum(wt*left*np.sum(right*wt, axis=-1), axis=-1)


def audit_u2(result, rule, weights, mu, var, extra, t, budget, t0, kappa0=.5):
    """Independent NumPy integration, pool ranking, local set and decision replay."""
    w, m, v, e = map(np.asarray, (weights, mu, var, extra))
    x, wt = _numpy_rule()
    end = min(budget, 500)
    p = w @ (_sigmoid(m[..., None]+np.sqrt(2*v.clip(1e-12))[..., None]*(x/np.sqrt(2))) @ wt).clip(
        1e-15, 1-1e-15)
    center = w @ m
    red = np.maximum(v-e, 0)
    z = .5*np.sqrt(max(0, end-t)/max(1, end-t0)) if t > t0 else 0.
    lq = center+z*np.sqrt(w @ (red+(m-center)**2))
    err = max(discrepancy(result["p"], p), discrepancy(result["lq"], lq))
    h = max(0, end-t+1)
    best, latent = p.argmax(), lq.argmax()
    selected, scores = best, p
    if h > 1 and len(p) > 1 and (rule == "B" or latent != best):
        local = np.array([latent, best]) if rule == "A" else np.union1d(
            np.argsort(-p, kind="stable")[:4], np.argsort(-lq, kind="stable")[:4])
        if not np.array_equal(result["local"], local):
            raise ArithmeticError("Local set mismatch")
        gram = np.asarray(result["gram"])
        q, m, v = p[local], m[:, local], v[:, local]
        if rule == "A":
            diag = _numpy_joint(m, v, m, v, red[:, local])
            off = _numpy_joint(m[:, 0], v[:, 0], m[:, 1], v[:, 1], gram[:, 0, 1])
            d2 = w @ (diag.sum(1)-2*off)-np.diff(q)[0]**2
            err = max(err, discrepancy(result["d2"], d2))
            tolerance = kappa0*np.sqrt((h-1)*max(d2, 0.)/max(1, end-t0))
            scores = [q[0]+tolerance, q[1]]
            selected = latent if q[1]-q[0] <= tolerance else best
        else:
            i, j = np.triu_indices(len(q), 1)
            joint = np.zeros((len(q), len(q)))
            joint[i, j] = w @ _numpy_joint(m[:, i], v[:, i], m[:, j], v[:, j], gram[:, i, j])
            joint += joint.T.copy()
            err = max(err, discrepancy(result["joint"], joint))
            future = [max(np.delete(row, k))+max(np.delete(q-row, k)) for k, row in enumerate(joint)]
            scores = q+(h-1)/h*np.array(future)
            selected = local[np.argmax(scores)]
    if result["index"] != selected:
        raise ArithmeticError("Acquisition mismatch")
    return max(err, discrepancy(result["score"], scores))
