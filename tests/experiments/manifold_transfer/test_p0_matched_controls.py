"""Numerical, feedback and replay contracts for the six in-house controls."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.manifold_transfer import mechanism_calibration as old
from experiments.manifold_transfer import p0_matched_controls as run
from experiments.storage import read_json
from testing_methods.history_transfer.joint_likelihood import (
    MarginScale, StandardizedJointKernel, posterior, raw_kernel,
)
from testing_methods.manifold_transfer import matched_controls as mc


@pytest.fixture
def data():
    torch.set_num_threads(1)
    torch.manual_seed(71)
    base = StandardizedJointKernel(3).double().eval().requires_grad_(False)
    rng = np.random.default_rng(23)
    x, u = rng.random((7, 3)), rng.random((34, 3))
    archives = [SimpleNamespace(x=x, collision=rng.random(7) < .4,
                                continuous_margin=rng.normal(size=7)) for _ in range(3)]
    return base, archives, u, MarginScale.historical(archives)


@pytest.mark.parametrize("gamma", [None, .25, .5, 1., 2.])
def test_repeated_observations_and_power(data, gamma):
    base, archives, u, scale = data
    folded = mc.pooled_moments(*data, gamma_eff=gamma)
    direct = mc.pooled_moments(*data, gamma_eff=gamma, explicit=True, batch_size=3)
    assert folded["size"] == 7 and direct["size"] == 21
    for k in ("mean", "var"):
        assert np.max(np.abs(folded[k] - direct[k])) < 1e-12
    assert max(folded["gradient"], direct["gradient"]) < 1e-11
    if gamma is None:
        full = mc.pooled_moments(*data, gamma_eff=len(archives))
        for k in ("mean", "var"):
            np.testing.assert_array_equal(folded[k], full[k])
    archives[1].x = archives[1].x + .01
    assert mc.pooled_moments(*data, gamma_eff=gamma)["size"] == 21


def test_single_rss_noise_and_overlap(data, monkeypatch):
    base, archives, u, scale = data
    a = archives[0]
    z, q = base.features(a.x), base.features(u)
    state = posterior(base, base.point_mean(len(z)), base.kernel_from_features(z),
                      a.collision, scale.transform(a.continuous_margin))
    mean, blocks = state.predict(base.point_mean(len(q)), base.kernel_from_features(q, z),
                                 base.point_covariance(len(q)))
    kernel = base.kernel_from_features(z)
    rr = kernel[1::2, 1::2] + base.margin_noise.square()*torch.eye(len(z), dtype=z.dtype)
    torch.testing.assert_close(state.r_factor @ state.r_factor.T, rr, atol=1e-12, rtol=0)
    solve = mc.weighted_mode

    def check_conditioning(mu, gram, hits, power):
        rf = kernel[::2, 1::2]
        expected = kernel[::2, ::2] - rf @ state.r_to_f
        expected.diagonal().add_(mc.PRIOR_JITTER)
        torch.testing.assert_close(mu, base.mean + rf @ state.r_alpha, atol=1e-12, rtol=0)
        torch.testing.assert_close(gram, expected, atol=1e-12, rtol=0)
        return solve(mu, gram, hits, power)

    monkeypatch.setattr(mc, "weighted_mode", check_conditioning)
    for gamma in (None, 1.):
        p = mc.pooled_moments(base, [a], u, scale, gamma_eff=gamma)
        assert p["noise"] == float(base.margin_noise.square())
        # The legacy whitened Laplace solver stops at 1e-10. Compare its
        # prediction to that tolerance, independently of the RSS check above.
        np.testing.assert_allclose(p["mean"], mean[:, 0], atol=1e-10, rtol=0)
        np.testing.assert_allclose(p["var"], blocks[:, 0, 0], atol=1e-10, rtol=0)
    a.scenarios = [SimpleNamespace(coordinate=lambda: (7,))]
    with pytest.raises(ValueError, match="disjoint"):
        mc.build_pooled_source(base, [a], a.scenarios, scale)


def test_single_branch_and_loss(data):
    base, archives, u, scale = data
    model = mc.SingleKernel("B5", base, u)
    assert model.group == [0] and not hasattr(model, "raw_params")
    assert not model.extra.any() and not model.offset.any()
    assert model.shared_params.numel() == 3 and model.optimizer.param_groups[0]["lr"] == .003
    model.fit(list(range(20)), [False]*20, warmup=20)
    assert model.optimizer.state[model.shared_params]["step"] == 10
    raw = raw_kernel(base, joint=False)
    assert not raw.deep
    rng = torch.get_rng_state()
    b0 = mc.SingleKernel("B0", raw, u)
    assert torch.equal(rng, torch.get_rng_state())
    assert b0.group == [0] and not hasattr(b0, "shared_params")
    assert b0.optimizer.param_groups[0]["lr"] == .01
    assert torch.equal(b0.distance[0], torch.cdist(raw.features(u), raw.features(u)).fill_diagonal_(0))
    with pytest.raises(AssertionError):
        mc.check_binary({"safety": {"rss_margin": 0.0}, "collision": False})
    prior = dict(mean=np.ones((3, len(u))), var=np.full((3, len(u)), .7))
    b4 = mc.SingleKernel("B4", base, u, prior)
    assert b4.group == [0]*3 and b4.loss_scale == 1/3 and not hasattr(b4, "raw_params")


def test_six_isolated_numpy_audits(data):
    base, archives, u, scale = data
    from experiments.schema import Scenario
    cases = [Scenario(scenario_id=str(i), kind="test", parameters={}) for i in range(len(u))]
    task = dict(cases=cases, x=u, base=base, budget=26,
                rows=[dict(collision=i % 3 == 0, wall_s=0.) for i in range(len(u))])
    pooled = mc.pooled_moments(*data)
    discounted = mc.pooled_moments(*data, gamma_eff=.5)
    task["priors"] = dict(B2=pooled, B3=discounted,
                          B4=dict(mean=np.stack([pooled["mean"], discounted["mean"]]),
                                  var=np.stack([pooled["var"], discounted["var"]])))
    calls = [run.call(task, a, list(range(20))) for a in mc.NAMES]
    assert not calls[0][1]["base"].deep
    rows = run.replay(task, calls)
    for (r, account), (_, public, _) in zip(rows, calls, strict=True):
        assert not account.allow_registration
        assert max(run.numpy_audit(r, public).values()) < 1e-12
        if public["arm"] == "B4":
            assert all(q["weights"] == [.5, .5] for q in r["queries"])
        r["queries"][-1]["score"] += 1e-6
        with pytest.raises(AssertionError):
            run.numpy_audit(r, public)


def test_embed_only_sealed_trajectory():
    task = next(old.cohort_tasks("low"))
    initial, _ = old.orders(task, 11)
    path = old.seed_path(task, 11, "mechanism_isolation", "low")
    entry = read_json(path)["arms"][old.ARMS[0]]
    (r, account), = run.replay(task, [run.call(task, "B1", initial)])
    ref = old.study_replay.verify(entry, account, initial, entry["specification"])
    assert ref["selected_indices"] == r["selected_indices"]
    for k in ("weights", "component_mean", "component_var", "component_p",
              "probability", "center", "within", "dis", "score"):
        assert np.max(np.abs(np.array([q[k] for q in ref["queries"]]) -
                             np.array([q[k] for q in r["queries"]]))) < 1e-12
    assert ref["snapshot"] == r["snapshot"]


def test_normalized_static_loss_matches_single_copy(data):
    base, _, u, _ = data
    p = dict(mean=np.linspace(-.5, .5, len(u)), var=np.full(len(u), .4))
    single = mc.SingleKernel("B2", base, u, p)
    multi = mc.SingleKernel("B4", base, u, {k: np.tile(v, (3, 1)) for k, v in p.items()})
    for model in (single, multi):
        model.fit(list(range(20)), [True, False]*10, warmup=20)
    torch.testing.assert_close(single.theta, multi.theta, atol=1e-12, rtol=0)
    for field in ("exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(single.optimizer.state[single.theta][field],
                                   multi.optimizer.state[multi.theta][field], atol=1e-12, rtol=0)


def test_exact_sign_enumeration_and_io_guards():
    assert run.exact_p([1.]*20) == 2/2**20
    assert run.exact_p([0.]*20) == 1
    assert run.exact_p([1., 1., 0.]) == .5
    for path in ("results/manifold_transfer/paid/A/x", "natural_dataset/x",
                 str(run.ROOT / "full/B0/x"), "results/manifold_transfer/history/../paid/x"):
        for guard in (run.selector_io, run.history_only):
            with pytest.raises(PermissionError):
                guard("open", (path, "r", 0))
    run.history_only("open", ("results/manifold_transfer/history/x", "r", 0))
    with pytest.raises(PermissionError):
        run.history_only("open", ("results/manifold_transfer/history/x", "w", 0))

