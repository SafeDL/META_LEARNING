"""Small numerical fixtures and runner contracts. Never launch a historical shard here."""
import itertools
import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.manifold_transfer import phase2a_contest as contest
from testing_methods.history_transfer.joint_likelihood import StandardizedJointKernel
from testing_methods.manifold_transfer import u1_v2 as u1, u2_acquisition as u2
from testing_methods.manifold_transfer import posterior, selection, matched_controls

torch.set_num_threads(1)


@pytest.fixture
def fixture():
    torch.manual_seed(13)
    rng = np.random.default_rng(13)
    base = StandardizedJointKernel(3).double().requires_grad_(False).eval()
    x = rng.random((32, 3))
    sources = dict(names=["h", "j", "k"], means=rng.normal(size=(3, 32, 2)),
                   blocks=rng.random((3, 32, 2, 2)), weights=np.ones(3)/3,
                   support=[.1, .2, .5], digests=["c", "a", "b"])
    return base, x, sources, rng.random(32) < .25


def test_isolated_import_execution_and_paths():
    program = """
import sys
class Block:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('gym','gymnasium','metadrive','highway_env','torch_geometric'):
            raise ImportError(fullname)
sys.meta_path.insert(0, Block())
import torch
torch.set_num_threads(1)
from testing_methods.manifold_transfer import u1_v2, u2_acquisition
from experiments.manifold_transfer import phase2a_contest as c
c.isolate()
for p in ('results/manifold_transfer/paid/a', 'results/k_shot_adaptation/data/target/x',
          'results/low_rate/pilot/ramp_arrival_strata/target/x', 'natural_dataset/private',
          'results/manifold_transfer/history/../measurements/x'):
    try:
        open(p, 'rb')
    except PermissionError:
        pass
    else:
        raise AssertionError(p)
base = c.StandardizedJointKernel(2).double().eval().requires_grad_(False)
x = c.np.random.default_rng(11).random((10, 2))
ledger = c.QueryLedger([True, False]*5, 6)
run = c.select(ledger.query, base, x, u1_v2.empty_sources(len(x)), [1, 2], 6, 'A11_B')
assert run['terminal'] and run['max_error'] < 1e-12
"""
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", program], check=True)


def test_ledger():
    ledger = contest.QueryLedger([1, 0], 1)
    assert ledger.query(0) is True
    for i in (0, 1, -1):
        with pytest.raises(ValueError):
            ledger.query(i)


def test_equivalence_classes_and_training():
    a = dict(source_id="a", family="A", lineage="L", provenance={"file": "x"},
             scenarios=[dict(v=1, x=2.), dict(v=3, x=4)], collision=[True, False],
             rss_margin=[.1, .4], feature_order=["v", "x"], units=["m/s", "m"])
    b = dict(a, source_id="alias", family="B", lineage="M", provenance={},
             scenarios=[dict(x=2, v=1.), dict(x=4, v=3)])
    assert u1.canonical_archive_digest(a) == u1.canonical_archive_digest(b)
    for diff in ({"units": ["mph", "m"]}, {"collision": [False, False]},
                 {"rss_margin": [.1, np.nextafter(.4, 1)]}, {"feature_order": ["x", "v"]}):
        assert u1.canonical_archive_digest(a) != u1.canonical_archive_digest(dict(b, **diff))
    c, d = dict(a, source_id="c", collision=[False, True]), dict(a, source_id="d", rss_margin=[.3, .4])
    train = lambda data: list(map(u1.canonical_archive_digest, data))
    fitted, q = u1.train_quotient(train, [b, d, c, d, c, d, d])
    assert fitted == sorted(train([a, c, d])) and sorted(q.counts) == [1, 2, 4]
    assert q.weights == (1/3,)*3 and len(q.provenance) == 3


def test_support(fixture):
    base, x, sources, _ = fixture
    a = SimpleNamespace(x=x, collision=np.zeros(len(x), bool))
    b = SimpleNamespace(x=x[[1, 1]], collision=np.ones(2, bool))
    support = u1.support_scores(base, [a, b], contest.subset(sources, [0, 1]))
    assert support[0] == 0
    assert abs(support[1]-(1-sources["blocks"][1, :, 0, 0]).mean()/5) < 1e-12
    assert u1.U1Gate([0], 200).F_H == .25 and u1.U1Gate([1], 200).F_H == .5


class Oracle:
    stopped = False
    def __init__(self, y):
        self.y = y

    def query(self, i, purpose):
        bit = bool(self.y[i])
        return SimpleNamespace(collision=bit, to_dict=lambda: dict(collision=bit, safety={}))


def run(data, arm, *, check=False):
    base, x, sources, y = data
    return contest.select(contest.QueryLedger(y, 26).query, base, x, sources, list(range(20)),
                          26, arm, record_trace=True, check_target=check)


@pytest.mark.parametrize("arm", ["A00", "embed_only", "A10"])
def test_a00_d3_d5(fixture, arm):
    base, x, sources, y = fixture
    if arm == "A00":
        cfg = selection.Settings((.5, .25, .25), (.5, .25, .25), 4, "reducible_lq", .5)
        expected = selection.select(Oracle(y), x, base, sources, list(range(20)), 26, cfg)
        assert contest.Model is posterior.Model
    else:
        sources = u1.empty_sources(len(x))
        expected = matched_controls.select(Oracle(y), arm="B1", x=x, base=base,
                                           initial=list(range(20)), budget=26)
    actual = run((base, x, sources, y), arm)
    assert actual["indices"] == expected["selected_indices"]
    assert actual["max_error"] < 1e-12
    for a, b in zip(actual["queries"], expected["queries"], strict=True):
        for ka, kb in (("mu", "component_mean"), ("var", "component_var"), ("weights", "weights"),
                       ("p", "component_p"), ("lq", "score"), ("probability", "probability")):
            assert u1.discrepancy(a[ka], b[kb]) < 1e-12
    if arm == "A10":
        assert run(fixture, arm, check=True)["target_error"] < 1e-12


def test_d10_replication_and_permutation(fixture):
    base, x, sources, y = fixture
    first = run(fixture, "A10")
    for ids in ([2, 0, 1], [2, 1, 2, 0, 2, 1, 2]):
        copied = contest.subset(sources, ids)
        copied["names"] = [str(i) for i in range(len(ids))]
        second = run((base, x, copied, y), "A10")
        for key in ("trace", "queries", "indices", "snapshot"):
            assert first[key] == second[key]
    copied["means"][0, 0, 0] += .1
    with pytest.raises(ValueError):
        u1.canonical_sources(copied)


def test_theorem_two_and_window():
    assert u1.constrained_mass(1., -5.30, .02) <= .005
    assert u1.constrained_mass(0., 4.60, .02) >= .9801
    gate = u1.U1Gate([.5], 200)
    p = torch.tensor([.9, .2, .2], dtype=torch.double)
    gate.update(p, True)
    for _ in range(40):
        gate.update(p, False)
    assert abs(gate.evidence-gate.log_odds-40*math.log(.1/.8)) < 1e-12


def test_theorem_three_all_short_paths():
    gate = u1.U1Gate([.4], 200)
    initial = np.array([gate.F_H, 1-gate.F_H])
    likelihood, matrices, loss = [], [], 0.
    for h, t in ((.01, .97), (.3, .9), (.99, .001), (.9, .01), (.9, .1), (.01, .99)):
        mix = gate.F_H*h+(1-gate.F_H)*t
        post = gate.F_H*h/mix
        loss -= math.log(mix)
        likelihood.append([h, t])
        gate.update(torch.tensor([h, t, t], dtype=torch.double), True)
        q = u1.transition_matrix(post, gate.evidence, gate.eta)
        assert np.allclose(q.sum(1), 1) and np.min(q[:, 1]) >= gate.eta/2
        assert abs((np.array([post, 1-post]) @ q)[0]-gate.F_H) < 1e-12
        matrices.append(q)
    for path in itertools.product(range(2), repeat=len(likelihood)):
        cost = -math.log(initial[path[0]])-sum(math.log(v[g]) for v, g in zip(likelihood, path))
        cost -= sum(math.log(q[a, b]) for q, a, b in zip(matrices, path, path[1:]))
        assert loss <= cost+1e-12


@pytest.mark.parametrize("rule", ["A", "B"])
def test_d6_terminal_and_singleton(rule, fixture):
    w = torch.tensor([.7, .3], dtype=torch.double)
    m = torch.tensor([[3., .8, .1], [-10., .7, .4]], dtype=torch.double)
    v = torch.ones_like(m)
    for size, t in [(3, 180), (1, 21), (3, 500)]:
        r = u2.decide(rule, w, m[:, :size], v[:, :size], v[:, :size]*0, t, max(180, t),
                      20, lambda _: pytest.fail("Unneeded covariance"))
        assert r["index"] == int(r["p"].argmax())
    for name in ("A01_", "A11_"):
        assert run(fixture, name+rule)["terminal"]


def test_d7_independence_voi():
    mu = torch.tensor([[.5, -.4, .12, -.08]], dtype=torch.double)
    v = torch.tensor([[.3, .2, .15, .05]], dtype=torch.double)
    r = u2.decide("B", torch.ones(1, dtype=torch.double), mu, v, v*0, 21, 30, 20,
                  lambda ix: torch.diag_embed(v[:, ix]))
    prod = torch.outer(r["p"], r["p"]).fill_diagonal_(0)
    assert u1.discrepancy(prod, r["joint"]) < 1e-12
    assert r["voi"].min() >= 0 and r["voi"].max() < 1e-12


@pytest.mark.parametrize("v,w,c", [(0., 0., 0.), (0., .5, 0.), (.2, .4, .1), (.4, .4, -.4),
                                   (.7, .7, .7), (.2, .2, .2-1e-14)])
def test_quadrature(v, w, c):
    assert u2.reference_error(.4, v, -.6, w, c) < 1e-10
    with pytest.raises(ValueError):
        u2.bivariate_logistic_product(0, v, 0, w, math.sqrt(v*w)+1e-5)
    with pytest.raises(ValueError):
        u2.bivariate_logistic_product(0, -1., 0, 0., 0.)


def test_reducible_variance_and_schur(fixture):
    base, x, s, y = fixture
    paid = list(range(15))
    model = u1.U1Model(base, x, s)
    fit = model.fit(paid, y[paid], warmup=20)
    ix = torch.tensor([18, 23])
    mu, v = model.predict(ix, paid, fit)
    gram = u2.residual_covariance(model, fit, paid, ix)
    ref = []
    for m, (_, root, factor) in zip(model.parts, fit):
        cross = m.covariance(m.distance[:, torch.tensor(paid)[:, None], ix])[m.group]
        r = torch.cholesky_inverse(factor)*root[:, :, None]*root[:, None, :]
        ref.append(m.covariance(m.distance[:, ix[:, None], ix])[m.group]-cross.transpose(1, 2) @ r @ cross)
    assert u1.discrepancy(gram, torch.cat(ref).detach()) < 1e-12
    weights = torch.ones(len(mu), dtype=torch.double)/len(mu)
    p = weights @ u2.torch_moments(mu, v)[0]
    for frac in (0., .3, .9, 1.):
        u = frac*v
        for rho in (-1., -.4, 0., .6, 1.):
            r = rho*u.prod(1).sqrt()
            assert u2.risk_difference_squared(weights, mu, v, u, r, p) >= -1e-12


def test_runner_plan_and_metrics():
    from scripts import colab_runner
    spec = contest.manifest()
    ids, half = colab_runner.plan(spec, "0/2")
    assert ids == [f"{i:03d}" for i in range(24)] and len(half) == 12
    jobs = [job for s in spec["shards"] for job in s["tasks"]]
    assert len({j["fold"] for j in jobs}) == 96
    assert sum(j["low_support"] for j in jobs) == 24
    assert all(len(s["tasks"]) == 4 for s in spec["shards"])
    data = contest.payload("000", [(dict(max_error=0.), dict(records=[[1, True]]))])
    outputs = {"shard_000.json.gz": data, "audit.json": contest.audit_info(data)}
    assert colab_runner.feedback(outputs) == data["paid_feedback_hash"]
    colab_runner.check_metrics(outputs, False)
    data["query_ledger"][0]["records"][0][1] = False
    with pytest.raises(ValueError):
        colab_runner.feedback(outputs)


def test_independent_gates_and_interaction():
    # Synthetic summary rows only, no replay or simulation.
    rows = []
    for job in contest.design():
        f = contest.registry()[job["fold"]]
        for seed in contest.SEEDS:
            v = dict(aurc=.5, nll=.2, brier=.1, uu100=.5, cluster100=.4, exit=55,
                     decision_s=1., terminal=True, target_error=0.)
            m = {a: dict(v) for a in contest.ARMS}
            m.update(mismatch_A00=v, mismatch_A10=dict(v, aurc=.51),
                     proxy_A00=v, proxy_A10=v, exit_A10=dict(v, exit=54))
            m["A01_A"].update(aurc=.504, decision_s=1.1)
            m["A01_B"].update(aurc=.5035)
            m["A11_B"].update(aurc=.6)
            rows.append(dict(**{k: f[k] for k in ("platform", "total", "scene", "held")},
                             fold=f["id"], low_support=job["low_support"], proxy=bool(job["proxy"]),
                             methods=m, seed=seed, copies_match=True, max_error=0.,
                             nonfinite=0, new_physical_calls=0, ledger_verified=True,
                             archived_order=True, archived_snapshot_error=0.))
    result = contest.decision(rows)
    assert result["selected"] == "A11_B" and result["combined"]
    rows[0]["copies_match"] = False
    assert contest.decision(rows)["selected"] == "A01_B"
    rows[0]["copies_match"] = True
    for row in rows:
        row["methods"]["A11_B"]["aurc"] = .501
    assert contest.decision(rows)["selected"] == "A01_B"
    rows[0]["methods"]["A01_B"]["terminal"] = False
    assert contest.decision(rows)["U2_winner"] == "A"

