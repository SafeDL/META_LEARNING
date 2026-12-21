"""Independent numerical and isolation checks for the four closed-bank experiments."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.low_rate.matrix import paid
from experiments.manifold_transfer import high_dim_stress as stress
from experiments.manifold_transfer import naturalistic_exposure as natural
from experiments.manifold_transfer import noise_robustness as noise
from experiments.manifold_transfer.lock import CONFIG
from experiments.manifold_transfer.robustness_reports import paired
from experiments.manifold_transfer.statistics import endpoints
from experiments.parallel import initialize_worker
from experiments.query import QueryLedger
from experiments.schema import Scenario
from testing_methods.common.gp_laplace import PRIOR_JITTER
from testing_methods.history_transfer.joint_likelihood import (
    MarginScale,
    StandardizedJointKernel,
)
from testing_methods.manifold_transfer import scaling, selection
from testing_methods.manifold_transfer.ablations import MarginGate
from testing_methods.manifold_transfer.posterior import Model, mode

initialize_worker()


def problem(n=205):
    rng = np.random.default_rng(3)
    torch.manual_seed(5)
    base = StandardizedJointKernel(4).double().eval().requires_grad_(False)
    x = rng.uniform(size=(n, 4))
    sources = dict(
        names=["u", "v"],
        weights=[0.5, 0.5],
        means=rng.normal(size=(2, n, 2)),
        blocks=np.tile(np.eye(2) * 0.1, (2, n, 1, 1)),
    )
    return base, x, sources


def test_exact_dispatch_including_200_and_first_long_decision():
    base, x, sources = problem()
    cases = [Scenario(str(i), "toy", {"p": float(i)}) for i in range(len(x))]

    def reveal(c):
        i = int(c.scenario_id)
        return paid(c, dict(collision=i % 4 == 0, rss=0.1 * i, wall_s=0.0), "strict")

    def run(fn, **kwargs):
        ledger = QueryLedger(cases, 202, reveal, allow_registration=False)
        ledger.stopped = False
        r = fn(ledger, x, base, sources, list(range(20)), 202, CONFIG, **kwargs)
        return [
            {
                k: v
                for k, v in q.items()
                if k not in ("selection_s", "adaptation_s")
                and k
                in (
                    "index",
                    "probability",
                    "component_mean",
                    "component_var",
                    "score",
                    "weights",
                    "component_p",
                )
            }
            for q in r["queries"][:201]
        ]

    ref = run(selection.select)
    for arm in ("lazy_stride", "nystrom_laplace", "nystrom_rank_rss"):
        assert run(scaling.select, arm=arm, scale=MarginScale(0, 1)) == ref


def test_woodbury_solve_and_low_rank_laplace():
    torch.manual_seed(53)
    u = torch.randn(2, 240, 160, dtype=torch.double) / 16
    d = 0.15 + torch.rand(2, 240, dtype=torch.double)
    y = torch.randn(2, 240, dtype=torch.double)
    k = u @ u.transpose(1, 2) + torch.diag_embed(d)
    actual, _ = scaling.woodbury(u, d, y)
    ref = torch.linalg.solve(k, y)
    assert torch.linalg.norm(actual - ref) / torch.linalg.norm(ref) < 1e-10
    alpha, _ = scaling.low_mode(y, u, d, (y[0] > 0).double(), torch.zeros_like(y))
    exact, _, _ = mode(
        y,
        k - PRIOR_JITTER * torch.eye(240, dtype=y.dtype),
        (y[0] > 0).double(),
        torch.zeros_like(y),
    )
    torch.testing.assert_close(alpha, exact, atol=1e-10, rtol=0)


def test_sequential_forecast_causal_equivalence():
    base, x, s = problem(40)
    model = Model(base, x, s)
    args = base, x, s, MarginScale(0.0, 1.0), True
    ref = MarginGate(*args)
    rank = scaling.SequentialRank(*args)
    rank.initialize(model.distance)
    seq = np.random.default_rng(56).permutation(40).tolist()
    for n in range(1, 36):
        value = np.sin(n)
        a, info = rank.observe(seq[:n], value)
        b, expected = ref.observe(seq[:n], value)
        np.testing.assert_allclose(
            info["rss_mean"], expected["rss_mean"], atol=1e-12, rtol=0
        )
        torch.testing.assert_close(a, b, atol=1e-12, rtol=0)


def test_obstacle_marginal_is_constant_and_recorder_split():
    rng = np.random.default_rng(202)
    data = np.column_stack(
        (np.arange(100) % 5, np.minimum(np.arange(100) % 5, 2), rng.random((100, 3)))
    )
    bounds = np.tile([0.0, 1.0], (4, 1))
    pool = rng.random((60, 4))
    pool[1::2] = pool[::2]
    pool[1::2, 2] = 1.0
    w, meta = natural.exposure("cut_out_rear_gap", pool, bounds, [None, None, data])
    assert np.array_equal(w[1::2], w[::2])
    assert 0 < natural.ess(w) <= len(w) and 0 < meta["fraction"] <= 1
    groups = natural.check_split(data[:, 0], data[:, 1])
    assert not (set(groups[0] + groups[1]) & set(groups[2]))
    with pytest.raises(AssertionError):
        natural.check_split(np.array([1, 2, 1]), np.arange(3))


def test_noise_and_clean_evaluation_are_separate():
    r = np.arange(10) * 0.05
    assert np.all(np.diff(noise.flip_probability(r, 0.2)) < 0)
    np.testing.assert_array_equal(
        noise.flip_probability(r, 0.2), noise.flip_probability(-r, 0.2)
    )
    u, z = noise.random_fields("s", "p", 53, 240)
    u2, z2 = noise.random_fields("s", "p", 53, 240)
    assert np.array_equal(u, u2) and np.array_equal(z, z2)
    truth = np.arange(240) % 5 == 0
    task = Scenario("id", "toy", {})
    execution = paid(task, dict(collision=True, rss=0.1, wall_s=0.0), "binary")
    changed = noise.perturb(execution, 0.1, 0.01, 0.2, "boundary")
    assert execution.feedback.collision and not changed.feedback.collision
    order = list(range(200))
    clean, _ = endpoints(order, truth, np.zeros_like(truth))
    assert clean["hits100"] == 20 and truth[0]
    with pytest.raises(AssertionError):
        noise.calibration([SimpleNamespace(role="target")])


def test_feature_invariance_and_norm_formula():
    x = np.random.default_rng(0).random((200, 6))
    z = stress.augment(x)
    assert z.shape == (200, 21) and np.array_equal(z[:, :6], x)
    assert np.array_equal(stress.augment(x[::-1]), z[::-1])
    assert ((z[:, 6:] >= 0) & (z[:, 6:] <= 1)).all()
    with pytest.raises(ValueError):
        stress.transform([SimpleNamespace(role="target")], 21)
    model = StandardizedJointKernel(21).double()
    model.embedding = torch.nn.Sequential(
        torch.nn.Linear(21, 2, bias=False, dtype=torch.double)
    )
    with torch.no_grad():
        model.embedding[0].weight[:, :6].fill_(2.0)
        model.embedding[0].weight[:, 6:].fill_(0.5)
    for result in stress.sensitivity(model, z).values():
        assert result["ratio"] == pytest.approx(0.25)
        assert result["contraction"] == pytest.approx(0.75)


def test_subtraction_precedes_task_and_block_averages():
    rows = [
        dict(
            ads=str(i),
            scene="same",
            version="",
            methods={"a": {"x": v + 1}, "b": {"x": v}},
        )
        for i in (1, 2)
        for v in (1e15, 1e15 + 1, 1e15 + 3)
    ]
    stat = paired(rows, "a", "b", "x")
    assert stat["estimate"] == 1 and stat["interval"] == [1, 1] and stat["n_ads"] == 2
