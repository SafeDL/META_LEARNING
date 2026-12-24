"""Numerical and isolation checks for the history-only competition."""

import subprocess
import sys

import numpy as np
import pytest
import torch

from experiments.manifold_transfer import study_replay
from experiments.manifold_transfer import upgrade_contest as contest
from experiments.manifold_transfer.dilution_stress import collapsed_atslg, contaminated
from experiments.manifold_transfer.lock import CONFIG
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.rss import measurement_contract
from experiments.scenarios import features, sample
from testing_methods.baselines import recent
from testing_methods.common.gp_laplace import PRIOR_JITTER, laplace
from testing_methods.common.response import ResponseArchive
from testing_methods.history_transfer.joint_likelihood import MarginScale, StandardizedJointKernel
from testing_methods.manifold_transfer import search
from testing_methods.manifold_transfer.posterior import Model
from testing_methods.manifold_transfer.selection import Gate

initialize_worker()


def toy():
    torch.manual_seed(9)
    cases = sample("cut_in", 40, "history")
    x = features(cases)
    base = StandardizedJointKernel(x.shape[1]).double().eval().requires_grad_(False)
    src = dict(
        names=["a", "b"],
        weights=[0.5, 0.5],
        means=np.zeros((2, 40, 2)),
        blocks=np.zeros((2, 40, 2, 2)),
    )
    src["blocks"][:, :, 0, 0] = np.linspace(0.01, 1, 40)
    src["means"][:, :, 0] = np.stack((x[:, 0], -x[:, 0]))
    src["means"][:, :, 1] = np.stack((x[:, 1], x[:, 2]))
    rows = [dict(collision=i % 6 == 1, rss=i / 40, wall_s=0.0) for i in range(40)]
    return dict(cases=cases, rows=rows, x=x, base=base, sources=src, scale=MarginScale(0.0, 1.0))


def test_nugget_only_affects_self_and_leverage():
    t = toy()
    model = Model(t["base"], t["x"], t["sources"])
    paid, ix = [0, 1, 2], torch.arange(3, 12)
    state = model.fit(paid, [0, 1, 0], warmup=20)
    cross = search.residual_cross(model, ix, torch.arange(9), paid, state)
    _, var = model.predict(ix, paid, state)
    model.extra[:, ix] += 20
    _, changed = model.predict(ix, paid, state)
    assert torch.equal(cross, search.residual_cross(model, ix, torch.arange(9), paid, state))
    assert torch.allclose(changed[:-2], var[:-2] + 20)
    assert contest.nugget_error() == 0
    assert torch.allclose(cross.diagonal(dim1=-2, dim2=-1)[:-2] + model.extra[:, ix], changed[:-2])


def test_woodbury_matches_dense_newton_and_full_laplace_sites():
    torch.manual_seed(22)
    x = torch.randn(9, 4, dtype=torch.double)
    k = x @ x.T + torch.eye(9, dtype=torch.double)
    mu = x[:, 0]
    y = (mu > 0).double()
    fit = laplace(mu, k, y)
    prior = k + torch.eye(9, dtype=k.dtype) * PRIOR_JITTER
    p = (mu + prior @ fit.alpha).sigmoid()
    precision = torch.linalg.inv(prior)
    dense = torch.linalg.inv(precision + torch.diag(fit.root.square()))
    # Insert the last site into the frozen set of converged Laplace sites.
    old = torch.linalg.inv(
        precision + torch.diag(torch.cat((fit.root[:-1].square(), p.new_zeros(1))))
    )
    gradient = torch.zeros_like(p)
    gradient[-1] = y[-1] - p[-1]
    updated, var = search.rank_one(mu, old.diag(), old[:, -1], p[-1], old[-1, -1], y[-1])
    torch.testing.assert_close(updated, mu + dense @ gradient, atol=1e-12, rtol=0)
    torch.testing.assert_close(var, dense.diag(), atol=1e-12, rtol=0)
    z = torch.linalg.solve_triangular(fit.factor, fit.root[:, None] * prior, upper=False)
    torch.testing.assert_close(var, (prior - z.T @ z).diag(), atol=1e-12, rtol=0)


@pytest.mark.parametrize("rule", search.GATES[:2])
def test_asymmetric_gate(rule):
    p = torch.tensor([1e-8, 0.92, 0.25, 0.35], dtype=torch.double)
    gamma = torch.tensor([0.01, 0.95], dtype=p.dtype)
    for hit in (True, False):
        gates = [Gate([0.5, 0.5], CONFIG, 200) for _ in range(2)]
        for gate, name in zip(gates, ("binary", rule), strict=True):
            gate.update(search.likelihood(p, hit, name, gamma))
            assert abs(gate.weights.sum() - 1) < 1e-14
        if hit:
            assert torch.equal(gates[0].weights, gates[1].weights)
        else:
            assert gates[1].weights[0] < gates[0].weights[0]
            assert gates[1].weights[-2:].sum() > gates[0].weights[-2:].sum()


def test_history_only_blocks_target_files():
    code = """
import sys
from pathlib import Path
from experiments.manifold_transfer.upgrade_contest import history_only, CACHE
sys.addaudithook(history_only)
for path in ["results/low_rate/pilot/ramp_arrival_strata/target/trials.json.gz",
             "results/k_shot_adaptation/physical/target/a",
             "results/manifold_transfer/platform_b_expansion/native/a",
             "results/manifold_transfer/evaluation.json.gz", CACHE / "../../measurements/a"]:
    try:
        open(path, "rb")
    except PermissionError:
        continue
    raise AssertionError(path)
with open("results/manifold_transfer/history/protocol.json","rb") as stream:
    assert stream.read(1)
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_replicated_laplace_and_nested_noise():
    cases = sample("cut_in", 40, "history")
    archive = ResponseArchive(
        "source",
        "synthetic",
        "lineage",
        "history",
        cases,
        np.arange(40) % 5 == 0,
        np.zeros((40, 2)),
        rss_margin=np.arange(40),
        rss_contract=measurement_contract(),
    )
    history = contaminated("cut_in_onset", [archive], "full", 4)
    large = contaminated("cut_in_onset", [archive], "full", 8)
    assert history[1].collision.sum() == archive.collision.sum()
    np.testing.assert_array_equal(history[2].collision, ~archive.collision)
    for a, b in zip(history, large):
        np.testing.assert_array_equal(a.collision, b.collision)
    full = recent.train(history, "atslg")
    compact = collapsed_atslg(history)
    torch.testing.assert_close(full["alpha"], compact["alpha"], atol=1e-12, rtol=0)


def test_searches_replay_and_final_greedy():
    task = toy()
    names = [*search.SEARCHES, *search.GATES[:2], "online_rank_rss+ens_mixture"]
    public = dict(
        x=task["x"], base=task["base"], sources=task["sources"], initial=list(range(20)), budget=25
    )
    calls = [contest.inputs(name, public, task["scale"]) for name in names] * 2
    ledgers = study_replay.Transport(task, 25, calls)
    rows = run_isolated(study_replay.batch, dict(calls=[c[:2] for c in calls]), ledgers)["rows"]
    for n, (name, row) in enumerate(zip(names, rows[: len(names)], strict=True)):
        idx = row["selected_indices"]
        assert len(set(idx)) == len(idx) == 25
        assert rows[n + len(names)]["selected_indices"] == idx
        assert contest.candidate_audit(row, calls[n][1]) < 1e-12
        q = row["queries"][-1]
        if name not in search.GATES:
            assert q["greedy"] and abs(q["score"] - q["probability"]) < 1e-12
            assert all(np.isfinite(v["score"]) for v in row["queries"])
