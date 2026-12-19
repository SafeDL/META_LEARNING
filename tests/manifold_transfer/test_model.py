from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.schema import QueryFeedback, SafetyMeasurements
from testing_methods.common.gp_laplace import laplace, laplace_evidence
from testing_methods.history_transfer.joint_likelihood import StandardizedJointKernel
from testing_methods.manifold_transfer.posterior import Model, derivatives, mode
from testing_methods.manifold_transfer.selection import Gate, Settings, acquire, decompose, select

CFG = Settings((2/3, 1/6, 1/6), (.5, .25, .25), 4, "latent_quantile", .5)
torch.set_num_threads(1)


def test_variance():
    rng = torch.Generator().manual_seed(113)
    w, m, v = torch.randn(3, 10, 120, generator=rng, dtype=torch.double)
    w = w.softmax(0)
    center, a, b = decompose(w, m, v.square())
    err = (a+b+center.square() - (w*(m.square()+v.square())).sum(0)).abs().max()
    print("variance error", float(err))
    assert err < 1e-12


def test_modes_and_implicit_gradients():
    torch.manual_seed(7)
    m = torch.randn(3, 22, dtype=torch.double, requires_grad=True)
    z = torch.randn(3, 22, 4, dtype=torch.double)
    k = (z @ z.mT/4).requires_grad_()
    y = (m[0].detach() > 0).double()
    state = mode(m, k, y, m.new_empty(3, 0))
    dm, dk = derivatives(k, y, state)
    for i in range(3):
        ref = laplace(m[i], k[i], y)
        torch.testing.assert_close(state[0][i], ref.alpha, atol=1e-8, rtol=1e-8)
        laplace_evidence(m[i], k[i], y).backward()
    torch.testing.assert_close(dm, m.grad, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(dk+dk.mT, k.grad+k.grad.mT, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("budget", [180, 200, 2000])
def test_gate(budget):
    g = Gate([1., 4.], CFG, budget)
    assert type(g).__bases__ == (object,)
    assert g.eta == 4/min(budget, 200)
    torch.testing.assert_close(g.weights, g.weights.new_tensor([2/15, 8/15, 1/6, 1/6]))
    torch.testing.assert_close(g.share_target, g.weights.new_tensor([.1, .4, .25, .25]))
    other = Gate([1., 4.], replace(CFG, share_target=CFG.w0), budget)
    assert torch.equal(other.weights, g.weights) and not torch.equal(other.share_target, g.share_target)
    for i in range(500):
        likelihood = g.weights.new_tensor([.01, .6, .95, .05])
        posterior = g.weights * (likelihood if i % 2 else 1-likelihood)
        g.update((likelihood if i % 2 else 1-likelihood).log())
        expected = (1-g.eta)*posterior/posterior.sum()+g.eta*g.share_target
        assert abs(g.weights.sum()-1) < 1e-12 and (g.weights >= g.eta*g.share_target).all()
        assert (g.weights-expected).abs().max() < 1e-12


@pytest.mark.parametrize("count", [1, 3, 7])
def test_flat_uniform(count):
    gate = Gate(np.arange(1, count+1), replace(CFG, w0=None, share_target=None), 200)
    flat = torch.full((count+2,), 1/(count+2), dtype=torch.double)
    assert torch.equal(gate.weights, flat) and torch.equal(gate.share_target, flat)
    gate.update(flat.log())
    torch.testing.assert_close(gate.weights, flat, rtol=0, atol=1e-15)


def score(name, w, m, v, t=21, budget=200, extra=None):
    cfg = replace(CFG, acquisition=name)
    return acquire(cfg, t, budget, w, v, decompose(w, m, v), extra, t0=20)


@pytest.mark.parametrize("budget", [180, 200, 2000])
def test_schedule(budget):
    end = min(budget, 500)
    m = torch.tensor([[1.], [2.], [7.]], dtype=torch.double)
    w, v = torch.ones_like(m)/3, m.square()
    center, a, b = decompose(w, m, v)
    for t in (end, end+1, budget):
        assert score("latent_quantile", w, m, v, t, budget) == center
        assert score("reducible_lq", w, m, v, t, budget, v[:1]) == center
    assert score("greedy", w, m, v, 21, budget) == center
    z = .5*np.sqrt((end-21)/(end-20))
    assert abs(score("latent_quantile", w, m, v, 21, budget)-center-z*(a+b).sqrt()) < 1e-12


def test_reducible_only_changes_acquisition():
    w = torch.tensor([[.5], [.25], [.25]], dtype=torch.double)
    m = w.new_tensor([[1., 4.], [2., 3.], [4., 1.]])
    residual = m.square()
    expected = score("latent_quantile", w, m, residual)
    for scale in (1, 1e6):
        extra = scale*m[:1]
        var = residual.clone()
        var[:1] += extra
        original = var.clone()
        assert (var[:1]-extra >= 0).all()
        actual = score("reducible_lq", w, m, var, extra=extra)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-14)
        assert torch.equal(original, var)
    residual[0] = 0
    clipped = score("reducible_lq", w, m, var, extra=var[:1]+1)
    assert torch.equal(clipped, score("latent_quantile", w, m, residual))


@pytest.mark.parametrize("t0", [17, 20])
def test_sparse_prefix(t0):
    torch.manual_seed(4)
    base = StandardizedJointKernel(2).double().requires_grad_(False)
    x = np.random.default_rng(12).normal(size=(40, 2))
    sources = dict(weights=[1.], means=x[None], blocks=np.zeros((1, 40, 2, 2)))

    def query(i, purpose):
        return QueryFeedback(str(i), i == 2, SafetyMeasurements(1., 1.), .1)

    result = select(SimpleNamespace(query=query, stopped=False), x, base, sources, list(range(t0)), 26, CFG)
    assert len(set(result["selected_indices"])) == 26
    assert result["snapshot"]["indices"] == list(range(t0, 40))
    q = result["queries"][t0]
    z = .5*np.sqrt((26-t0-1)/(26-t0))
    assert q["score"] == pytest.approx(q["center"]+z*np.sqrt(q["within"]+q["dis"]))
    for q in result["queries"]:
        assert np.isfinite(q["score"])
    model = Model(base, x, sources)
    assert [g["lr"] for g in model.optimizer.param_groups] == [.003, .01]
