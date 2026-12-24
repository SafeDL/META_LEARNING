"""Causal, channel, model provenance and prefix invariants of the supplemental studies."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.special import ndtri

from experiments.comparisons.joint_likelihood.highway import bank_for
from experiments.low_rate import confirmation_bank
from experiments.manifold_transfer import study_replay as replay
from experiments.manifold_transfer import subset_training as training
from experiments.manifold_transfer.evaluate import frozen
from experiments.manifold_transfer.folds import BANKS, histories
from experiments.manifold_transfer.lock import CONFIG
from experiments.manifold_transfer.study_audit import common_exclusions, intervention
from experiments.manifold_transfer.study_inputs import original
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.scenarios import features, sample
from experiments.storage import read_json
from testing_methods.baselines import recent, rgpe
from testing_methods.common.classification import torch_moments
from testing_methods.history_transfer.joint_learning import load, source_subset
from testing_methods.history_transfer.joint_likelihood import (
    CollisionKernel,
    MarginScale,
    StandardizedJointKernel,
    build_sources,
)
from testing_methods.manifold_transfer.ablations import last_quantile, score_for
from testing_methods.manifold_transfer.posterior import Model
from testing_methods.manifold_transfer.selection import decompose

initialize_worker()


def toy():
    torch.manual_seed(7)
    cases = sample("cut_in", 35, "history")
    x = features(cases)
    base = StandardizedJointKernel(x.shape[1]).double().eval().requires_grad_(False)
    sources = dict(
        names=["a", "b"], weights=[0.5, 0.5], means=np.zeros((2, 35, 2)), blocks=np.zeros((2, 35, 2, 2))
    )
    sources["means"][:, :, 1] = [x[:, 0], -x[:, 0]]
    sources["blocks"][:, :, 0, 0] = np.linspace(0.01, 1, 35)
    rows = [dict(collision=i % 4 == 2, rss=i / 35, wall_s=0.1) for i in range(len(cases))]
    return dict(cases=cases, rows=rows, x=x, base=base, sources=sources, scale=MarginScale(0.0, 1.0))


def isolated(task, arms, budget):
    calls = [replay.inputs(task, arm, list(range(5)), budget, 11) for arm in arms]
    ledgers = replay.Transport(task, budget, calls)
    result = run_isolated(replay.batch, dict(calls=[c[:2] for c in calls]), ledgers)
    for r, (_, args, rss), ledger in zip(result["rows"], calls, ledgers.ledgers, strict=True):
        assert not ledger.allow_registration and len(ledger.records) == budget
        assert r["selected_indices"][:5] == list(range(5))
        assert all(("rss_margin" in q["feedback"]["safety"]) == rss for q in r["queries"])
        if "arm" in args:
            assert intervention(r, args) < 1e-12
    return result["rows"]


def test_rank_causality_and_arms():
    task = toy()
    rank, absolute, probability, boundary, mismatch, frozen_run = isolated(
        task,
        ["online_rank_rss", "online_rss_gate", "prob_ucb", "lse_straddle", "manifold_mismatch", "manifold"],
        12,
    )
    seen = set(rank["selected_indices"][:9])
    for i, row in enumerate(task["rows"]):
        if i not in seen:
            row["rss"] = 1 - row["rss"]
    (changed,) = isolated(task, ["online_rank_rss"], 12)
    assert changed["selected_indices"][:10] == rank["selected_indices"][:10]
    assert changed["snapshot"] == rank["snapshot"]
    for a, b in zip(rank["queries"][:9], changed["queries"][:9], strict=True):
        for k in ("z_target", "z_pred", "rss_ll", "rank_var", "weights", "score", "index"):
            assert a[k] == b[k]
    assert rank["queries"][0]["rss_ll"] == [0.0] * 4
    assert last_quantile([1, 2, 2]) == ndtri(2 / 3)
    assert mismatch["selected_indices"] == frozen_run["selected_indices"]
    assert mismatch["snapshot"] == frozen_run["snapshot"] == probability["snapshot"] == boundary["snapshot"]
    for q in (absolute, rank):
        assert q["queries"][4]["component_p"] == frozen_run["queries"][4]["component_p"]


def test_probability_second_moment_and_straddle():
    w = torch.tensor([0.5, 0.25, 0.25], dtype=torch.double)
    m = torch.tensor([[-1.0], [2.0], [0.0]], dtype=torch.double)
    v = torch.ones_like(m)
    moments = decompose(w[:, None], m, v)
    extra = v[:1] * 0.75
    p, slope, _ = torch_moments(m, v)
    expected = w @ p + 0.5 * np.sqrt(94 / 95) * ((w @ (p - slope)) - (w @ p) ** 2).sqrt()
    for arm, ref in [("prob_ucb", expected), ("lse_straddle", 1.96 * (0.625 + moments[2]).sqrt())]:
        value = score_for(arm, CONFIG, 6, 100, w, m, v, moments, extra, 5)
        torch.testing.assert_close(value, ref, atol=1e-14, rtol=0)


def test_collision_checkpoint_and_binary_model():
    scene = "cut_in_onset"
    history, _ = histories(scene)
    bank = bank_for(scene, "target_ppo")
    cases = bank.candidates[:10]
    data = original(scene, history, cases, True)
    assert data["scale"] is None and isinstance(data["base"], CollisionKernel)
    assert float(data["base"].shared_loading) == 0.0
    x = features(cases, domain=bank.domain)
    before = Model(data["base"], x, data["sources"])
    data["sources"]["means"][:, :, 1] = 1000.0
    data["sources"]["blocks"][:, :, 1, :] = -50.0
    after = Model(data["base"], x, data["sources"])
    for key in ("offset", "extra", "distance"):
        assert torch.equal(getattr(before, key), getattr(after, key))


def test_cold_holdout_preserves_order_and_excludes_all_arms():
    order = [12, 3, 17, 11, 4, 15]
    results = dict(a=dict(selected_indices=order[:5]+[2, 0]), b=dict(selected_indices=order[:5]+[2, 1]))
    assert common_exclusions(order, results) == order+[0, 1, 2]


def test_six_cold_snapshots():
    task = toy()
    history, _ = histories("cut_in_onset")
    train = [source_subset(a, np.arange(20)) for a in history[:2]]
    cases = bank_for("cut_in_onset", "target_ppo").candidates[:35]
    task.update(
        x=features(cases, domain=train[0].domain),
        cases=cases,
        domain=train[0].domain,
        fitted_history=rgpe.fit_history(train),
        priors={a: ("", recent.train(train, a)) for a in ("hyperbo", "atslg")},
    )
    task["base"] = StandardizedJointKernel(task["x"].shape[1]).double().eval().requires_grad_(False)
    for row in isolated(task, replay.COLD, 7):
        if "snapshot" in row:
            assert row["snapshot"]["indices"] == list(range(5, 35))
            assert len(row["snapshot"]["probabilities"]) == 30
        else:
            (snap,) = row["prediction_snapshots"]
            assert snap["paid_queries"] == 5 and snap["observed_indices"] == list(range(5))
            assert len(snap["probabilities"]) == 35


def test_offline_guard_and_single_source(tmp_path):
    root = BANKS[2]
    paths = [
        root / "target/trials.json.gz",
        Path("results/public_ads/physical/target/x"),
        Path("results/k_shot_adaptation/physical/history/../target/x"),
        Path("trials.json.gz"),
        Path("results/manifold_transfer/evaluation.json.gz"),
    ]
    with ProcessPoolExecutor(1, initializer=training.isolate) as pool:
        for blocked in paths:
            with pytest.raises(PermissionError):
                pool.submit(Path.read_bytes, blocked).result()
        history, _ = histories(root.name)
        train = training.subset(root.name, "learning", history)
        assert [a.source_id for a in train] == ["target_linear_mpc"]
        cfg = replace(training.config(root.name), steps=2)
        path = tmp_path / "target_kernel.pt"
        pool.submit(training.singleton, train, path, cfg).result()
    base, spec = load(path)
    assert list(spec["history_fingerprints"]) == ["target_linear_mpc"]
    _, cases = confirmation_bank.public(read_json(root / "registration.json"), "target")
    data = build_sources(base, train, cases[:12], MarginScale(**spec["margin_scale"]))
    assert data["means"].shape == (1, 12, 2)
    assert np.array_equal(data["weights"], [1.0])


def test_release_frozen():
    digest, settings = frozen()
    assert digest == "05755dd67dbec6cf14c5da093aed877fb79da63dc682ed6b4da9f2f27057001a"
    assert settings == CONFIG
