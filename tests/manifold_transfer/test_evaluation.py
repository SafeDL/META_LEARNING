from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.low_rate.paired import effect
from experiments.manifold_transfer.antihijack import ARMS, batch, history_only
from experiments.manifold_transfer.antihijack_report import compare
from experiments.manifold_transfer.calibrate import Ledgers, cluster_recall, clusters
from experiments.manifold_transfer.ledger import audit
from experiments.manifold_transfer.statistics import endpoints, paired, prediction
from experiments.query import run_isolated
from experiments.scenarios import features, sample
from testing_methods.history_transfer.joint_likelihood import StandardizedJointKernel


def test_history_only():
    root = "results/manifold_transfer/"
    history_only("open", (root+"history/protocol.json", "r"))
    history_only("open", (root+"history/s/a/0/11/antihijack.json.tmp", "wb"))
    for path, mode in (("history/s/a/0/target_kernel.pt", "wb"),
                       ("history/s/a/0/11/contest.json.gz", "wb"),
                       ("history/../initial_diagnosis/evaluation.json.gz", "rb"),
                       ("calibration_frozen.json", "w"), ("target/trials.json.gz", "rb")):
        with pytest.raises(PermissionError):
            history_only("open", (root+path, mode))


def test_disjoint_ledgers():
    torch.set_num_threads(1)
    cases = sample("cut_in", 40, "history")
    x = features(cases)
    held = SimpleNamespace(scenarios=cases, collision=np.arange(40) % 3 == 0, continuous_margin=np.ones(40))
    model = StandardizedJointKernel(x.shape[1]).double().requires_grad_(False)
    sources = dict(weights=[1.], means=np.zeros((1, 40, 2)), blocks=np.zeros((1, 40, 2, 2)))
    sources["blocks"][:, :, 0, 0] = np.linspace(.1, 5, 40)
    arms = ["greedy_sym", "reducible_lq", "flat_uniform"]
    ledger = Ledgers(held, arms, 25)
    task = dict(x=x, initial=list(range(20)), budget=25, base=model, sources=sources)
    result = run_isolated(batch, dict(task, arms=arms), ledger)
    for name, row, arm in zip(arms, result["rows"], ledger.ledgers, strict=True):
        assert audit(row, arm.records, cases, ledger.reveal, dict(task, cfg=ARMS[name])) < 1e-12
        assert row["snapshot"]["indices"] == list(range(20, 40))
        assert len({r["index"] for r in arm.records}) == 25
        assert [r["index"] for r in arm.records[:20]] == list(range(20))
        assert all("rss_margin" not in r["feedback"]["safety"] for r in arm.records)
        q = row["queries"][20]
        for key in ("score", "within", "dis", "center", "probability"):
            original = q[key]
            q[key] += .01
            with pytest.raises(AssertionError):
                audit(row, arm.records, cases, ledger.reveal, dict(task, cfg=ARMS[name]))
            q[key] = original
        q["weights"][0] += .01
        with pytest.raises(AssertionError):
            audit(row, arm.records, cases, ledger.reveal, dict(task, cfg=ARMS[name]))
    assert all(row["snapshot"] == result["rows"][0]["snapshot"] for row in result["rows"][1:2])


def test_missing_and_censored():
    y = np.zeros(300, bool)
    order = list(range(180))
    r, _ = endpoints(order, y, y)
    assert r["hits"] == 0 and r["aurc"] is r["reach50"] is None
    y[-1] = True
    r, _ = endpoints(order, y, y)
    assert r["reach50"] == 0 and r["q50"] is None and r["uu100"] == 0
    y[10] = True
    assert endpoints(order, y, y)[0]["aurc"] == .5
    assert prediction(y.astype(float), order, y)["top20"] == 1


def test_policy_weighting():
    rows = [dict(ads=a, scene=s, version=v, methods=dict(manifold=dict(paid=n), gp50=dict(paid=10)))
            for a, s, v, n in [("p", "x", "a", 10), ("p", "x", "b", 14),
                               ("p", "y", "a", 8), ("r", "x", "b", 6)]]
    stat = paired(rows, "gp50", "paid")
    assert stat["estimate"] == -2 and stat["wtl"] == [2, 1, 1] and stat["worst"] == "p/x/b"


def test_cluster_recall():
    # Boundary links connect 0 to 6 transitively. A negative case cannot bridge the gap.
    x = np.array([0, 3, 6, 8, 10, 12, 16])[:, None]/16
    labels = np.array([1, 1, 1, 0, 1, 1, 1], bool)
    groups = clusters(x, labels, 2/16)
    assert groups == [{0, 1, 2}, {4, 5}]
    assert cluster_recall(groups, [6, 1, 0, *range(7, 104), 4]) == .5
    assert cluster_recall(groups, [6, 2, 5]) == 1
    assert cluster_recall(clusters(x, labels, 1/16), [0]) is None


def test_whole_policy_contrasts():
    folds = [dict(id=str(i), held=a) for i, a in enumerate(["a", "b", "a", "a", "c"])]
    delta = np.array([1, -4, 2, 0, 5])
    pair = compare(folds, delta, lower=False)
    expected = effect([(3, 3), (-4, 1), (5, 1)])
    assert pair["interval"] == expected["interval"] and pair["estimate"] == expected["estimate"]
    assert pair["wtl"] == [3, 1, 1] and pair["worst"] == "1" and pair["harmed"] == ["1"]
    assert compare(folds, -delta, lower=False)["wtl"] == [1, 1, 3]
    assert compare(folds, delta, lower=True)["worst"] == "4"
    assert compare(folds[:1], delta[:1], lower=False)["interval"] is None
