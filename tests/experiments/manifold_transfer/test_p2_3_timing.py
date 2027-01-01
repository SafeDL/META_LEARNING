"""No production receipts are created by these contract tests."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.manifold_transfer import p2_3_timing as bench
from experiments.schema import Scenario
from testing_methods.history_transfer.joint_likelihood import StandardizedJointKernel


def fixture():
    torch.manual_seed(11)
    x = np.random.default_rng(11).normal(size=(25, 3))
    model = StandardizedJointKernel(3).double().eval().requires_grad_(False)
    y = np.arange(len(x)) % 3 == 0
    cases = [Scenario(str(i), "toy", dict(x=float(i))) for i in range(len(x))]
    history = [SimpleNamespace(x=x[:5], scenarios=[Scenario("h"+str(i), "toy", dict(x=-1.-i))
                                                  for i in range(5)],
                               collision=y[:5], continuous_margin=x[:5, 0])]
    src = dict(weights=np.ones(1), means=np.zeros((1, len(x), 2)), blocks=np.zeros((1, len(x), 2, 2)))
    return dict(x=x, history=history, cases=cases, labels=y, sources=src, base=model, seed=11,
                key=("RQ1", "A", "toy", "PPO", ""), prefix=list(range(20)), budget=23,
                durations=np.ones(len(x)), rows=[dict(collision=bool(v), wall_s=.2, rss=.3) for v in y])


def test_contract():
    assert bench.cpu_contract(fixture()["base"]) == bench.CONTRACT


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_devices():
    t = fixture()
    x = t["x"]
    r = bench.compare_forecast(t["base"], x[:20], t["labels"][:20], x[:20, 0], x)
    assert r["cpu_s"] > 0 and r["cuda_s"] > 0
    assert 0 <= r["mean_p"] <= r["max_p"]
    assert r["pass"] == (max(r["max_p"], r["max_theta"]) < 1e-12)


@pytest.mark.parametrize("arm", bench.CORE)
def test_isolation(arm):
    t = fixture()
    r = bench.trajectory(t, arm)
    assert r["new_physical_calls"] == r["nonfinite"] == r["rss_leaks"] == 0
    assert r["error"] < 1e-12 and r["indices"][:20] == t["prefix"]
    assert len(set(r["indices"])) == len(r["query_ledger"]) == 23
    assert all("rss_margin" not in q["feedback"]["safety"] for q in r["query_ledger"])
    assert r["decision_s"] == r["adaptation_s"]+r["selection_s"]


def test_journal_rebuild():
    task = fixture()
    def fresh():
        ledger, = bench.study_replay.Transport(task, 23, [(None, {}, False)]).ledgers
        return bench.Journal(ledger, task["prefix"], None, None)
    first = fresh()
    f = first.query(0, purpose="initial")
    second = fresh()
    second.saved = first.records
    second.account.query = lambda *a, **kw: pytest.fail("duplicate charge")
    assert second.query(0, purpose="initial") == f
    with pytest.raises(AssertionError):
        fresh().query(1, purpose="initial")
    with pytest.raises(AssertionError):
        bench.require_binary(dict(f.to_dict(), rss_contract={}))
    with pytest.raises(PermissionError):
        bench.selector_io("open", ("results/private", "rb"))


def method(costs, curve):
    return dict(times=[[x, 0., .5] for x in costs], curve=curve, hits=curve[-1], **dict.fromkeys(
        (*bench.METRICS, "execution_s", "equivalent_s"), sum(costs)))


def test_crossing_endpoints_and_no_win():
    m = dict(manifold=method([2., 1., 0.], [1, 1, 1]), hyperbo=method([0., 0., 0.], [0, 0, 0]))
    assert bench.common_window(m)["manifold"]["completed"] == 0
    assert bench.common_window(m, 1.)["manifold"]["hits"] == 1
    b = [dict(scene="a", methods=m)]
    assert bench.break_even(b, "manifold", "hyperbo")["intervals"] == [[1., 1000., True, True]]
    assert bench.break_even(b, "hyperbo", "manifold")["status"] == "未翻正"
    assert bench.break_even(b, "manifold", "hyperbo", 2., 5.)["status"] == "始终领先"
    assert bench.break_even(b, "hyperbo", "manifold", 2., 5.)["status"] == "始终落后"
    m["hyperbo"] = method([3.], [0])
    m["manifold"] = method([0., 1.], [0, 1])
    assert bench.break_even(b, "manifold", "hyperbo")["intervals"] == [[.1, 2., True, True]]


def test_payback():
    assert bench.payback(10, 1, 4) == 3
    assert bench.payback(10, 2, 4) == 2
    assert bench.payback(2, 10, 4) == 0
    assert bench.payback(10, 1, 0) is bench.payback(10, 1, -1) is bench.payback(None, 1, 1) is None


def test_summary_and_write_fence():
    rows = []
    for n in [1, 2, 3, 4]:
        m = dict(manifold=method([n], [1]))
        rows.append(dict(id=str(n), rq="RQ1", lib="A", ads="PPO", scene=str(n), methods=m,
                         windows={w: bench.common_window(m) for w in bench.timing_bench.WINDOWS}))
    r = bench.summarize(rows)["RQ1/A"]["manifold"]["wall_s"]
    assert (r["mean"], r["median"], r["iqr"], r["maximum"]) == (2.5, 2.5, 1.5, 4)
    assert r["p90"] == pytest.approx(3.7) and r["p95"] == pytest.approx(3.85)
    assert r["cv"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1)/2.5)
    with pytest.raises(PermissionError):
        bench.protected(bench.ROOT / "../../controlled_timing.json")
    with pytest.raises(AssertionError):
        bench.same_runs([rows[0], rows[1]])


def test_cuda_keys_and_shared_runs():
    keys = [("RQ1", lib, "cut_in_onset" if (lib == "A" and i == 0) else f"scene_{lib}_{i}",
             "target_linear_mpc" if (lib == "A" and i == 0 and ads == "ADS2") else ads, "")
            for lib in ("A", "B") for i in range(4) for ads in ("ADS1", "ADS2")]
    chosen = bench.cuda_keys(keys)
    assert len(chosen) == 8
    assert chosen[0] == ("RQ1", "A", "cut_in_onset", "target_linear_mpc", "")
    assert len({(k[1], k[2]) for k in chosen}) == 8
    assert sum(k[1] == "A" for k in chosen) == 4 and sum(k[1] == "B" for k in chosen) == 4
    m_cpu = dict(manifold=method([1], [1]))
    m_both = dict(manifold=method([1], [1]), pooled=method([2], [1]))
    a = dict(id="t", methods=m_both)
    b = dict(id="t", methods=m_cpu)
    bench.same_runs([a, b], shared_only=True)
    with pytest.raises(AssertionError):
        bench.same_runs([a, b])
    assert bench.LIMIT == 10 * 3600


def test_variability_skips_pooled_and_resume_code():
    def row(arms):
        return dict(rq="RQ1", lib="A", methods={a: dict(wall_s=w) for a, w in arms.items()})

    serial = {"RQ1/all": dict(manifold={}, pooled={}), "RQ1/A": dict(manifold={}, pooled={})}
    rows = [row(dict(manifold=2., pooled=5.)), row(dict(manifold=4., pooled=6.))]
    multi = [row(dict(manifold=3.)), row(dict(manifold=4.))]
    out = bench.paired_variability(serial, rows, multi)
    assert "pooled" not in out["RQ1/all"] and out["RQ1/A"]["manifold"]["median"] == pytest.approx(1.25)
    serial["RQ1/all"]["hyperbo"] = {}
    rows[0]["methods"]["hyperbo"] = dict(wall_s=1.)
    with pytest.raises(AssertionError):
        bench.paired_variability(serial, rows, multi)
    here = bench.sha256_file(bench.Path(bench.__file__))
    assert bench.allowed_codes() == {here}
    assert bench.allowed_codes("a"*64) == {here, "a"*64}
    for bad in ("bad", "A"*64, "a"*63):
        with pytest.raises(ValueError):
            bench.allowed_codes(bad)
