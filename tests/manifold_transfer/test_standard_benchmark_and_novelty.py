"""Wave 3B release, separation and native admission tests."""

import numpy as np
import pytest
import torch

from experiments.low_rate.matrix import paid
from experiments.manifold_transfer import regression_novelty as novelty
from experiments.manifold_transfer.ledger import fixed_metrics
from experiments.parallel import initialize_worker
from experiments.query import QueryLedger
from experiments.schema import Scenario
from testing_methods.history_transfer.joint_likelihood import StandardizedJointKernel
from testing_methods.manifold_transfer import selection


def test_change_aware_invariance_and_no_audit_reads(monkeypatch):
    initialize_worker()
    torch.manual_seed(202)
    rng = np.random.default_rng(202)
    n = 52
    cases = [Scenario(str(i), "toy", {"p": float(i)}) for i in range(n)]
    y = np.arange(n) % 3 == 1

    class Archive(dict):
        def __getitem__(self, key):
            assert key in ("means", "blocks", "weights")
            return super().__getitem__(key)

    def forbidden(*args, **kwargs):
        pytest.fail("audit read in selector")

    src = Archive(weights=[1., 3.], means=rng.normal(size=(2, n, 2)),
                  blocks=np.tile(.07*np.eye(2), (2, n, 1, 1)))
    args = dict(x=rng.random((n, 4)), sources=src, cfg=novelty.CONFIG, budget=42,
                initial=list(range(20)), base=StandardizedJointKernel(4).double().eval().requires_grad_(False))

    def run(selector, **kwargs):
        ledger = QueryLedger(cases, 42, lambda c: paid(c, dict(collision=bool(y[int(c.scenario_id)]),
                                                               wall_s=0.), "binary"), allow_registration=False)
        ledger.stopped = False
        result = selector(ledger, **args, **kwargs)
        if kwargs:
            assert novelty.check(result, ledger.records, ledger, dict(args, **kwargs)) < 1e-12
        return result

    def numeric(result):
        return [{k: v for k, v in row.items() if k not in ("adaptation_s", "selection_s")}
                for row in result["queries"]]

    ref = run(selection.select)
    monkeypatch.setattr(novelty, "read_json", forbidden)
    monkeypatch.setattr(novelty, "score", forbidden)
    for g in novelty.GRID:
        r = run(novelty.select, gamma=g, proxy=False)
        assert ref["snapshot"] == r["snapshot"]
        assert fixed_metrics(r, args["initial"], y) == fixed_metrics(ref, args["initial"], y)
        if g == 0:
            assert numeric(r) == numeric(ref)
        else:
            assert r["queries"][20]["score"] > ref["queries"][20]["score"]
    np.testing.assert_array_equal(novelty.previous_mean(src, False), src["means"][-1, :, 0])
    np.testing.assert_allclose(novelty.previous_mean(src, True),
                               [.25, .75] @ src["means"][:, :, 0])


def test_proxy_rule_including_fallback():
    curve = {g: dict(loss=g*.03, uu100=g) for g in novelty.GRID}
    assert novelty.choose(curve) == .5
    for g in novelty.GRID[1:]:
        curve[g]["loss"] += .016
    assert novelty.choose(curve) == .25


@pytest.mark.parametrize("lib", ["A", "B"])
def test_rectangles_and_disjoint_source_counts(lib):
    from itertools import product

    from experiments.manifold_transfer import standard_benchmark as bench

    size, scenes = (2, bench.A) if lib == "A" else (3, bench.B)
    h, t = [{k: v[:size] for k, v in choices[lib].items()} for choices in (bench.HISTORY, bench.CANDIDATES)]
    cells = list(product(sum(t.values(), []), scenes))
    assert bench.rectangle(lib, h, t, cells) == 24
    for incomplete in (cells[:-1], cells[:-1]+[cells[0]]):
        with pytest.raises(ValueError):
            bench.rectangle(lib, h, t, incomplete)
    for k in h:
        with pytest.raises(ValueError):
            bench.rectangle(lib, dict(h, **{k: h[k][1:]}), t, cells)


def test_screen_requires_common_roster_and_rejects_early_exits():
    from experiments.manifold_transfer import standard_benchmark as bench

    names = set(sum(bench.HISTORY["B"].values(), []) + sum(bench.CANDIDATES["B"].values(), []))
    panel = {s: {k: {a: dict(empty_ok=True, background=0, hits=11, stage="screen")
                     for a in names} for k in bench.LEVELS} for s in bench.B[:2]}
    for scene, blocked in zip(bench.B, [(0, 1), (2, 3)]):
        for table in panel[scene].values():
            for i in blocked:
                table[bench.CANDIDATES["B"]["learning"][i]]["empty_ok"] = False
        assert bench.admit("B", {scene: panel[scene]}, False) is not None
    assert bench.admit("B", panel, False) is None


def test_native_case_separation_and_margin_rejection():
    from experiments.manifold_transfer import standard_benchmark as bench

    assert bench.disjoint([(0, 1)], [(1, 2)], [(2, 3)]) == 3
    with pytest.raises(ValueError):
        bench.disjoint([(0, 1)], [(1, 2)], [(0, 1)])
    assert bench.margins_error(.1, .1+2e-15) < 1e-12
    for invalid in (1e-12, np.inf, np.nan):
        with pytest.raises(ValueError):
            bench.margins_error(0., invalid)


def test_roundabout_recorder_split_and_unobserved_obstacle():
    from experiments.manifold_transfer import standard_benchmark as bench
    from experiments.manifold_transfer.naturalistic_exposure import check_split

    rng = np.random.default_rng(202)
    records = np.repeat(np.arange(24), 18)
    split = np.choose(np.minimum(records % 5, 2), [2, 1, 0])
    groups = check_split(records, split)
    assert list(map(len, groups)) == [14, 5, 5]
    data = np.column_stack((records, split, rng.random((len(records), 4))))
    pool = rng.random((120, 6))
    bounds = np.array([[0., 1.]]*6)
    w, audit = bench.exposure("Roundabout", pool, bounds, {"Roundabout": data})
    assert np.isfinite(w).all() and 0 < audit["ess"] <= len(pool)
    assert abs(1/(w@w) - audit["ess"]) < 1e-12
    bad = split.copy()
    bad[1] = 0
    with pytest.raises(AssertionError):
        check_split(records, bad)
    bounds[2] = [80., 180.]
    pool[:, 2] = rng.uniform(80., 180., len(pool))
    source = {"Cut-Out": data[:, :5]}
    w, audit = bench.exposure("Cut-Out", pool[:, :4], bounds[:4], source)
    pool[:, 2] = 80.
    other, _ = bench.exposure("Cut-Out", pool[:, :4], bounds[:4], source)
    np.testing.assert_array_equal(w, other)
    assert audit["uniform_obstacle_density"] == .01


def test_registered_native_evidence_when_present():
    from experiments.manifold_transfer import standard_benchmark as bench
    from experiments.storage import read_json

    if not bench.REG.exists():
        pytest.skip("No locally registered blind screen")
    protocol = read_json(bench.REG)
    assert bench.disjoint(*protocol["recordings"]["rounD"]) == 24
    for scene, entry in protocol["designs"].items():
        old = bench.old_bank(scene) if scene in bench.A else set()
        sets = [list(map(lambda x: bench.identity(scene, x), level[part]))
                for level in entry["levels"].values() for part in ("screen", "history", "evaluation")]
        assert all(None not in group for group in sets)
        assert bench.disjoint(old, *sets) == len(old)+3*(bench.N+600+bench.SIZES["A" if scene in bench.A else "B"])
    if bench.AUDIT.exists():
        audit = read_json(bench.AUDIT)
        assert audit["max_error"] < 1e-12 and audit["method_scores_read"] == 0
