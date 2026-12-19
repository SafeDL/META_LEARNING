from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.special import expit

from experiments.low_rate.matrix import paid
from experiments.manifold_transfer.evaluate import frozen, oracle_aurc
from experiments.manifold_transfer.ledger import fixed_metrics
from experiments.manifold_transfer.priors import historical_io
from experiments.query import QueryLedger, run_isolated
from experiments.scenarios import features, sample
from testing_methods.baselines import recent


def histories(x):
    return [SimpleNamespace(x=x, role="history", collision=np.arange(len(x)) % k == 0,
                            continuous_margin=x[:, 0]) for k in (2, 3)]


def test_no_target():
    with pytest.raises(PermissionError):
        historical_io("open", ("results/low_rate/pilot/ramp_arrival_strata/target/trials.json.gz", "rb"))
    for arm in ("hyperbo", "atslg"):
        with pytest.raises(ValueError):
            recent.train([SimpleNamespace(role="target")], arm)


def test_objective_and_ceiling():
    np.testing.assert_equal(recent.objective([True, False], [1, 1]), [1.125, .125])
    np.testing.assert_allclose(recent.objective([0, 1], [1, 3]), [0, 1]+.25*expit([1, -1]))
    assert oracle_aurc(0, 100, 20) is None
    assert oracle_aurc(19, 100, 20) == 1
    assert oracle_aurc(200, 100, 20) == 60.5/200
    assert isinstance(frozen()[1].share_target, tuple)


def test_likelihood():
    x = torch.rand(10, 3, dtype=torch.double)
    y = torch.rand(4, 10, dtype=torch.double)
    model = recent.Prior(3).double()
    mu, k, noise = model(x)
    dist = torch.distributions.MultivariateNormal(mu, k+noise*torch.eye(10, dtype=x.dtype))
    torch.testing.assert_close(recent.negative_log_likelihood(model, x, y), -dist.log_prob(y).sum())


@pytest.mark.parametrize("method", ["huang_bo_rf", "hyperbo", "atslg"])
def test_paid_only(method):
    torch.set_num_threads(1)
    cases = sample("cut_in", 57, "history")
    x = features(cases)
    ids = {c.scenario_id:i for i,c in enumerate(cases)}
    history = histories(x[40:])
    prior = {} if method == "huang_bo_rf" else dict(prior=recent.train(history, method))
    if method == "hyperbo":
        losses = prior["prior"]["losses"]
        assert losses[-1] < losses[0]
    public = dict(method=method, x=x[:40], initial=list(range(20)), seed=11, budget=23, **prior)
    runs = []
    for invert in (False, True):
        def reveal(c):
            i = ids[c.scenario_id]
            return paid(c, dict(collision=bool(i >= 20 and invert), wall_s=.1, rss=float(i)),
                        "binary" if method == "atslg" else "strict")
        ledger = QueryLedger(cases[:40], 23, reveal, allow_registration=False)
        result = run_isolated(recent.select, public, ledger)
        assert len(set(result["selected_indices"])) == 23
        assert result["selected_indices"][:20] == public["initial"]
        assert all(("rss_margin" in r["feedback"]["safety"]) == (method != "atslg") for r in ledger.records)
        assert result["snapshot"]["indices"] == list(range(20, 40))
        assert fixed_metrics(result, public["initial"], np.zeros(40, bool))["top20"] == 0
        runs.append(result)
    assert runs[0]["snapshot"] == runs[1]["snapshot"]
    assert runs[0]["selected_indices"][20] == runs[1]["selected_indices"][20]
