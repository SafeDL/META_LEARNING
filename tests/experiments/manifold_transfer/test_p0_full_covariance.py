"""P0-4 regression and perturbation checks with deterministic CPU float64 inputs."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.manifold_transfer import p0_full_covariance as exp
from experiments.rss import measurement_contract
from experiments.scenarios import features, sample
from testing_methods.common.gp_laplace import PRIOR_JITTER
from testing_methods.common.response import ResponseArchive
from testing_methods.history_transfer.joint_likelihood import (
    MarginScale, StandardizedJointKernel, build_sources, posterior as joint,
)
from testing_methods.manifold_transfer import full_covariance as fc, posterior, selection

torch.set_num_threads(1)


def close(a, b):
    assert np.max(np.abs(np.asarray(a)-np.asarray(b))) < 1e-12


@pytest.fixture
def example():
    torch.manual_seed(24)
    rng = np.random.default_rng(14)
    cases = sample("cut_in", 64, "new")
    old = sample("cut_in", 32, "history")
    sources = [ResponseArchive(str(i), "family", str(i), "history", old,
                               rng.random(32) < .4, np.zeros((32, 2)),
                               rss_margin=rng.uniform(-1, 1, size=32), rss_contract=measurement_contract())
               for i in range(2)]
    base = StandardizedJointKernel(features(cases).shape[1]).double().eval().requires_grad_(False)
    return base, sources, cases, MarginScale.historical(sources)


def test_projection_and_shared_design(example):
    base, archives, cases, scale = example
    src = build_sources(*example)
    shared = fc.project(*example)
    separate = fc.project(*example, share=False)
    assert shared.br[0] is shared.br[1] and separate.br[0] is not separate.br[1]
    c = shared.dense()
    close(c, separate.dense())
    close(shared.means, separate.means)
    close(c.diagonal(dim1=1, dim2=2), src["blocks"][:, :, 0, 0])
    close(shared.means, src["means"][:, :, 0])
    u = base.features(features(cases))
    for i, a in enumerate(archives):
        z = base.features(a.x)
        post = joint(base, base.point_mean(len(z)), base.kernel_from_features(z),
                     a.collision, scale.transform(a.continuous_margin))
        cross = base.kernel_from_features(u, z)[::2]
        fr = cross[:, 1::2]
        ff = cross[:, ::2] - fr @ post.r_to_f
        state = post.state
        ref = base.kernel_from_features(u)[::2, ::2] - fr @ torch.cholesky_solve(fr.T, post.r_factor)
        rhs = state.root[:, None]*ff.T
        close(ref - rhs.T @ torch.cholesky_solve(rhs, state.factor), c[i])
        close(base.mean + fr @ post.r_alpha + ff @ state.alpha, shared.means[i])
    with pytest.raises(ValueError, match="disjoint"):
        fc.project(base, archives, cases + archives[0].scenarios[:1], scale)
    archives[1].x[0, 0] += .001
    mixed = fc.project(*example)
    assert mixed.br[0] is not mixed.br[1]
    close(mixed.dense(), fc.project(*example, share=False).dense())


def test_diagonal_limit(example):
    base, _, cases, _ = example
    x, src = features(cases), build_sources(*example)
    d = torch.diag_embed(torch.from_numpy(src["blocks"][:, :, 0, 0]))
    old = posterior.Model(base, x, src)
    new = fc.FullModel(base, x, src, d)
    for n in range(25):
        paid, y, ix = list(range(n)), [i % 4 == 1 for i in range(n)], torch.arange(n, len(x))
        a = old.fit(paid, y, warmup=20)
        b = new.fit(paid, y, warmup=20)
        if n:
            for left, right in zip(a, b, strict=True):
                assert torch.equal(left, right)
        m, v = old.predict(ix, paid, a)
        r = new.parts(ix, paid, b)
        close(m, r.mean)
        close(v, r.var)
        close(r.ug[:-2], v[:-2] - old.extra[:, ix])
        close(r.ug[-2:], v[-2:])
        assert torch.equal(old.params(), new.params())
    args = dict(x=x, base=base, sources=src, initial=list(range(20)), budget=38, cfg=exp.CONFIG)
    left = selection.select(oracle(), **args)
    right = fc.select(oracle(), **args, covariance=d, diagnostic=None, arm="C1")
    assert left["selected_indices"] == right["selected_indices"]
    for key in ("component_p", "component_var", "component_mean", "weights", "probability"):
        assert [q[key] for q in left["queries"]] == [q[key] for q in right["queries"]]
    close([q["score"] for q in left["queries"]], [q["score"] for q in right["queries"]])


def oracle():
    return SimpleNamespace(stopped=False, query=lambda i, purpose: SimpleNamespace(
        collision=i % 4 == 1, to_dict=lambda: dict(collision=i % 4 == 1, safety={})))


@pytest.mark.parametrize("arm", ["C1", "C2", "C3"])
def test_variance_identity_and_replay(example, arm):
    base, _, cases, _ = example
    c = fc.project(*example).dense()
    args = dict(base=base, x=features(cases), sources=build_sources(*example), covariance=c,
                diagnostic=fc.innovation(c), budget=40, initial=list(range(20)), arm=arm, cfg=exp.CONFIG)
    result = fc.select(oracle(), **args)
    for q in result["queries"]:
        close(q["component_var"], np.array(q["ug"])+q["uh"]+2*np.array(q["cgh"]))
        assert min(q["ug"]) >= -1e-10
    assert exp.numpy_audit(result, args) < 1e-12
    result["queries"][-1]["score"] += 1e-8
    with pytest.raises(AssertionError):
        exp.numpy_audit(result, args)


def test_single_paid_counterexample():
    # Exact W=1/4, without a numerical nugget.
    k = torch.eye(2, dtype=torch.double)
    c = k.new_tensor([[10., 9.], [9., 10.]])
    scale = (k[0, 0]+c[0, 0]+4).rsqrt()
    v, ug, uh, cross = fc.decomposition(k[1:, 1:], c[1:, 1:],
                                       (k[:1, 1:]*scale)[None], (c[:1, 1:]*scale)[None])
    close(v, 5.6)
    close(v-c[1, 1], -4.4)
    close(ug, 1.)
    close(v, ug+uh+2*cross)


def test_diagnostic(example):
    c = fc.project(*example).dense()
    d = fc.innovation(c)
    diag = c.diagonal(dim1=1, dim2=2)
    assert ((0 <= d) & (d <= diag)).all()
    close(fc.innovation(torch.diag_embed(diag)), diag)
    expected = np.linalg.inv(c.numpy()+1e-8*np.eye(c.size(-1)))
    close(d, np.minimum(1/np.diagonal(expected, axis1=1, axis2=2), diag.numpy()))


@pytest.mark.parametrize("seed", [5, 12, 73, 91])
def test_t1(seed):
    rng = np.random.default_rng(seed)
    n, size = 11, 27
    x, h = rng.normal(size=(2, size, 7))
    k, c = x @ x.T/7, h @ h.T/4
    mean = rng.normal(size=size)
    for y in (np.zeros(n), np.ones(n), rng.integers(0, 2, n)):
        r = fc.perturbation(mean, k, c, y)
        for key in ("aC", "aRefit"):
            assert r[key] >= 4 + PRIOR_JITTER
        assert r["aC"] >= r["aD"] - r["deltaP"] - 1e-12
        for layer in ("fixed", "refit"):
            for key in ("mu", "v", "u", "p"):
                measured, bound = r[layer][key]
                assert (measured <= bound+1e-12).all()
        diag = fc.perturbation(mean, k, np.diag(c.diagonal()), y)
        for key in ("mu", "v", "u", "p"):
            close(diag["refit"][key][0], 0.)
