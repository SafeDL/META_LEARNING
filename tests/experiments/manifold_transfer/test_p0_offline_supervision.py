"""Exercise the offline supervision variants on synthetic histories in pytest temp paths."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.manifold_transfer import p0_offline_supervision as run
from experiments.manifold_transfer import study_replay
from experiments.parallel import initialize_worker
from experiments.rss import measurement_contract
from experiments.scenarios import sample
from testing_methods.common.response import ResponseArchive
from testing_methods.history_transfer import joint_learning as original
from testing_methods.history_transfer import supervision_ablations as ab
from testing_methods.manifold_transfer.posterior import Model

initialize_worker()
CFG = replace(ab.DEFAULT, steps=6, initial_count=2, budget=9, diagnostic_interval=2)


def archive(i):
    cases = sample("cut_in", 14, "history")
    x = np.arange(len(cases))
    return ResponseArchive(f"synthetic-{i}", "family", "lineage", "history", cases,
                           (x+i) % 3 == 0, np.ones((len(x), 2)),
                           rss_margin=np.sin(x+i), rss_contract=measurement_contract())


def fit(history, tmp_path, cls, rss=True, weight=.1):
    return ab.train_ablation_target(history, tmp_path / (cls.__name__+".pt"),
                                    kernel_cls=cls, use_rss=rss, lambda_r=weight, config=CFG)


def equal(a, b):
    assert a.state_dict().keys() == b.state_dict().keys()
    for name, p in a.state_dict().items():
        torch.testing.assert_close(p, b.state_dict()[name], atol=1e-12, rtol=0)


def test_d1_collision(tmp_path):
    history = [archive(0), archive(1)]
    base, _ = original.train_target(history, tmp_path/"old.pt", lambda_r=0., joint=False, config=CFG)
    model, scale = fit(history, tmp_path, ab.ZeroCrossZeroLoadingKernel, False, 0.)
    assert scale is None
    equal(base, model)
    dual, _ = fit(history, tmp_path/"dual", ab.ZeroCrossZeroLoadingKernel)
    assert dual.raw_margin_noise != 0 and dual.shared_loading == 0


def psd(k):
    torch.testing.assert_close(k, k.T, rtol=0, atol=1e-14)
    assert torch.linalg.eigvalsh(k).min() >= 0


def test_matched_marginal():
    a = ab.StandardizedJointKernel(3).double()
    b = ab.ZeroCrossMatchedMarginalKernel(3).double()
    with torch.no_grad():
        a.raw_correlation.fill_(.74)
        a.log_rss_lengthscale.fill_(-.4)
        a.log_collision_lengthscale.fill_(-1.9)
    b.load_state_dict(a.state_dict(), strict=True)
    z = torch.randn(14, 3, dtype=torch.double, generator=torch.Generator().manual_seed(19))
    k = b.kernel_from_features(z)
    psd(k)
    assert b.shared_loading == b.correlation == 0
    assert not torch.count_nonzero(k[::2, 1::2])
    ref = a.kernel_from_features(z)
    assert torch.equal(k, b.source_covariance(ref))
    assert torch.equal(k[:6, 6:], b.kernel_from_features(z[:3], z[3:]))
    k[1, 3].backward()
    assert b.raw_correlation.grad.abs() > 0


@pytest.mark.parametrize("cls", [ab.FreeSignMatchedKernel, ab.FreeSignDirectTanhKernel])
def test_free_sign(cls):
    m = cls(2).double()
    z = torch.linspace(-1, 1, 16, dtype=torch.double).reshape(-1, 2)
    def rho(x):
        with torch.no_grad():
            m.raw_correlation.fill_(x)
        return float(m.shared_loading.detach())
    assert m.raw_correlation == 0
    if cls is ab.FreeSignMatchedKernel:
        assert abs(rho(0)+.5) < 1e-15
        assert abs((rho(1e-5)-rho(-1e-5))/2e-5+.25) < 1e-7
    else:
        assert rho(0) == 0
    for x in (-4, 0, 4):
        rho(x)
        psd(m.kernel_from_features(z))
    assert rho(-4)*rho(4) < 0


@pytest.mark.parametrize("n", [1, 2])
def test_registered_training(n, tmp_path):
    history = [archive(i) for i in range(n)]
    m, scale = fit(history, tmp_path, ab.StandardizedJointKernel)
    if n == 2:
        orig, s = original.train_target(history, tmp_path/"registered.pt", lambda_r=.1, config=CFG)
        assert scale == s
    else:
        # The legacy specification rejects a singleton. Run its exact learning loop.
        torch.manual_seed(CFG.seed)
        a = history[0]
        orig = ab.StandardizedJointKernel(a.x.shape[1]).double()
        optimizer = torch.optim.Adam(orig.parameters(), lr=CFG.learning_rate)
        for t in range(CFG.steps):
            ix = original.selected_indices(a, CFG, CFG.seed, t)
            optimizer.zero_grad(set_to_none=True)
            loss = original.evidence(orig, orig.features(a.x[ix]), a.collision[ix],
                                     scale.transform(a.continuous_margin)[ix], .1)
            original.optimize(orig, optimizer, loss)
    equal(m, orig)
    equal(m, fit(history, tmp_path, ab.StandardizedJointKernel)[0])
    with pytest.raises(ValueError):
        fit(history, tmp_path, ab.StandardizedJointKernel, weight=0.)


def test_noise():
    m = ab.StandardizedJointKernel(2).double()
    z = torch.eye(2, dtype=torch.double)
    for v in (-3., 0., 3.):
        with torch.no_grad():
            m.raw_margin_noise.fill_(v)
        k = m.kernel_from_features(z)
        state = ab.posterior(m, m.point_mean(2), k, [True, False], [.5, .2])
        diff = state.r_factor @ state.r_factor.T - k[1::2, 1::2]
        assert (diff - m.margin_noise.square()*z).abs().max() < 1e-15


def test_noise_guard_rejects_unmatched_legacy_constant(monkeypatch):
    m = ab.StandardizedJointKernel(2).double()
    ab.check_noise(m)
    monkeypatch.setattr(ab.inference, "MARGIN_NOISE", .125)
    with pytest.raises(ArithmeticError):
        ab.check_noise(m)


def test_rss_conditioning_survives_zero_weight(tmp_path):
    a = archive(0)
    b = replace(a, rss_margin=-a.continuous_margin)
    m, _ = fit([a], tmp_path/"a", ab.StandardizedJointKernel, weight=0.)
    other, _ = fit([b], tmp_path/"b", ab.StandardizedJointKernel, weight=0.)
    assert not torch.equal(m.mean, other.mean)
    for history in ([], [a, a]):
        with pytest.raises(ValueError):
            fit(history, tmp_path, ab.StandardizedJointKernel)


def test_static_prior_and_registered_defaults():
    for name, value in run.DEFAULTS.items():
        assert run.candidate_cfg(name, value) == run.CONFIG
    for value in run.GRID["pi_H"]:
        cfg = run.candidate_cfg("pi_H", value)
        assert cfg.w0 == cfg.share_target == (value, (1-value)/2, (1-value)/2)
        assert cfg.k == run.CONFIG.k and cfg.kappa == run.CONFIG.kappa
    assert run.CONFIG.w0 == run.CONFIG.share_target == (.5, .25, .25)
    assert run.WORKERS == 8


def public_task():
    a = archive(0)
    cases = sample("cut_in", 32, "history", replicate=4)
    x = run.features(cases)
    m = ab.StandardizedJointKernel(x.shape[1]).double().eval().requires_grad_(False)
    m.log_scale.fill_(.89)
    m.log_lengthscale.fill_(-1.7)
    m.raw_shared_fraction.fill_(.5)
    m.log_collision_lengthscale.fill_(-.3)
    sources = ab.build_sources(m, [a], cases, ab.MarginScale.historical([a]))
    pub = dict(x=x, base=m, sources=sources, initial=list(range(20)), budget=24, cfg=run.CONFIG)
    task = dict(cases=cases, rows=[dict(collision=i%3 == 0, wall_s=0.) for i in range(len(x))])
    return pub, task


def test_distance_only():
    p, _ = public_task()
    args = p["base"], p["x"], p["sources"]
    ref, raw = Model(*args), run.distance_only(*args)
    assert not torch.equal(ref.distance[0], raw.distance[0])
    assert torch.equal(raw.distance, ref.distance[1:].expand_as(raw.distance))
    for k in ("shared_params", "raw_params", "q", "private", "offset", "extra"):
        assert torch.equal(getattr(ref, k).view(torch.int64), getattr(raw, k).view(torch.int64))


def test_audits():
    pub, task = public_task()
    transport = study_replay.Transport(task, pub["budget"], [(run.select_distance, pub, False)])
    r = run.run_isolated(run.isolated, dict(calls=[(run.select_distance, pub)]), transport)["rows"][0]
    account = transport.ledgers[0]
    assert run.ledger.audit(r, account.records, task["cases"], account.execute, pub) < 1e-12
    r["queries"][20]["score"] += .01
    with pytest.raises(AssertionError):
        run.ledger.audit(r, account.records, task["cases"], account.execute, pub)
    for guard in (run.historical_io, run.history_only, run.selector_io):
        for target in ("results/k_shot_adaptation/physical/target/data.json",
                       "results/manifold_transfer/naturalistic_gmm/banks/x/target/trials.json.gz"):
            with pytest.raises(PermissionError):
                guard("open", (target, "rb", 0))
