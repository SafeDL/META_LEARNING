"""Wave 3A numerical, observation and disclosure contracts."""
import numpy as np
import pytest
import torch

from experiments.low_rate.matrix import paid
from experiments.manifold_transfer import exposure_tilt as tilt
from experiments.manifold_transfer import lazy_nystrom_scaling as fixed
from experiments.manifold_transfer import metadrive_regression as md
from experiments.manifold_transfer.ledger import fixed_metrics
from experiments.manifold_transfer.lock import CONFIG
from experiments.parallel import initialize_worker
from experiments.query import QueryLedger
from experiments.schema import Scenario
from testing_methods.history_transfer.joint_likelihood import StandardizedJointKernel
from testing_methods.manifold_transfer import scaling, selection

initialize_worker()


def problem(n):
    torch.manual_seed(202)
    base = StandardizedJointKernel(4).double().eval().requires_grad_(False)
    rng = np.random.default_rng(202)
    x = rng.random((n, 4))
    sources = dict(names=["source"], weights=[1.], means=rng.normal(size=(1, n, 2)),
                   blocks=np.tile(.05*np.eye(2), (1, n, 1, 1)))
    return dict(base=base, x=x, sources=sources, initial=list(range(20)), cfg=CONFIG, budget=n-4)


def run(args, selector, change_after=None, **kwargs):
    cases = [Scenario(str(i), "toy", {"p": float(i)}) for i in range(len(args["x"]))]

    def reveal(c):
        label = int(c.scenario_id) % 4 == 0
        # QueryLedger has already registered the running call.
        if change_after is not None and len(ledger.records) > change_after:
            label = not label
        return paid(c, dict(collision=label, wall_s=0.), "binary")

    ledger = QueryLedger(cases, args["budget"], reveal, allow_registration=False)
    ledger.stopped = False
    return selector(ledger, **args, **kwargs)


def numeric(r, n):
    return [{k: v for k, v in q.items() if k not in ("feedback", "adaptation_s", "selection_s")}
            for q in r["queries"][:n]]


def test_lazy_prefix_and_no_lookahead():
    args = problem(215)
    lazy = run(args, scaling.select, arm=fixed.ARM)
    other = run(args, scaling.select, 205, arm=fixed.ARM)
    ref = run(args, selection.select)
    assert ref["snapshot"] == lazy["snapshot"]
    assert numeric(ref, 201) == numeric(lazy, 201)
    assert numeric(lazy, 206) == numeric(other, 206)
    assert lazy["queries"][205]["feedback"]["collision"] != other["queries"][205]["feedback"]["collision"]
    assert lazy["refresh"] >= 3
    for q in lazy["queries"][201:]:
        assert np.isfinite([q["score"], q["probability"], *q["component_var"]]).all()


def test_low_rank_refresh_recovery_and_surprise():
    args = problem(210)
    model = selection.Model(args["base"], args["x"], args["sources"])
    model.initial = torch.zeros(3, 200, dtype=torch.double)
    with torch.no_grad():
        fit = scaling.LongFit(model, list(range(201)), False, True)
        for n, weights, y, p, count in [(201, [.5, .3, .2], 0, .1, 1), (202, [0., .5, .5], 0, .1, 1),
                                        (203, [.1, .4, .5], 0, .1, 2), (204, [.1, .4, .5], 1, .1, 3)]:
            fit.update(list(range(n)), [0]*(n-1)+[y], torch.tensor(weights), dict(probability=p))
            assert fit.refresh == count
            assert len(fit.b) == sum(w >= 1e-3 for w in weights)
        assert fit.surprise == 1


def test_tilt_zero_and_predictive_invariance():
    args = problem(40)
    y = np.arange(40) % 4 == 0
    ref = run(args, selection.select)
    weights = np.geomspace(.1, 5., len(y))
    for b in tilt.BETAS:
        r = run(args, tilt.select, weights=weights, beta=b)
        if not b:
            assert numeric(r, 36) == numeric(ref, 36)
        assert r["snapshot"] == ref["snapshot"]
        assert fixed_metrics(r, args["initial"], y) == fixed_metrics(ref, args["initial"], y)


@pytest.mark.parametrize("family", md.FAMILIES)
def test_checkpoint_dimensions_and_determinism(family):
    x = np.random.default_rng(202).random(259, dtype=np.float32)
    for v, path in enumerate(md.checkpoints()[family]):
        if family == md.SB and v and not path.exists():
            continue
        width, _ = md.network(family, v)
        assert width == (259 if family in (md.SB, md.TS) else 91)
        left, right = md.actor(family, v), md.actor(family, v)
        for t in range(3):
            a = left(x, t)
            assert a.shape == (2,) and np.isfinite(a).all() and np.max(abs(a)) <= 1
            np.testing.assert_array_equal(a, right(x, t))
        with pytest.raises(AssertionError):
            left(x[:-1], 0)


def test_banks_and_private_labels():
    for bank in md.platform.BANKS:
        _, h, t = md.pools(bank)
        assert not {c.coordinate() for c in h}.intersection(c.coordinate() for c in t)
    args = problem(40)
    task = dict(args, cases=t, previous=object(), labels=object(), history=[], domain=None, hyperbo={})
    for name in fixed.ARMS:
        _, public = fixed.public_inputs(task, name, 11, args["initial"])
        assert not {"previous", "labels", "rows", "digest", "hashes"} & public.keys()
        assert all(x is not task["previous"] for x in public.values())


def test_rss_and_admission():
    from driving_envs.metadrive.scenario.route_geometry import RoutePolyline
    from experiments.collection.metadrive.feedback import rss_margin

    route = RoutePolyline((("A", "B", 0),), np.array([[0., 0.], [100., 0.]]),
                          np.array([0., 100.]), (100.,))
    trace = [dict(ego=[0., 0., 10., 0., 0., 4., 2.], car=[17., 0., 5., 0., 0., 4., 2.])]
    margin = rss_margin([(f["ego"], f["car"]) for f in trace], route)
    assert md.rss_error(trace, {"car": margin}, route) < 1e-12
    h = [dict(collision=i < 5) for i in range(800)]
    p = [dict(collision=i < 5) for i in range(1200)]
    c = [dict(collision=i < 15) for i in range(1200)]
    assert md.admission(h, p, c, True)["admitted"]
    assert not md.admission(h, p, c, False)["admitted"]
    assert not md.admission(h, c, c, True)["admitted"]
