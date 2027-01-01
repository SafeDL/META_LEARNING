"""Numerical regressions for the isolated M1.2 suite."""
import numpy as np
import pytest
import torch

from experiments.manifold_transfer import p0_gate_and_coupling as exp
from testing_methods.history_transfer.joint_likelihood import StandardizedJointKernel
from testing_methods.manifold_transfer import posterior, selection
from testing_methods.manifold_transfer.coupled_posterior import CoupledModel, loss_weights
from testing_methods.common.classification import torch_moments

torch.set_num_threads(1)


@pytest.fixture
def inputs():
    torch.manual_seed(30)
    rng = np.random.default_rng(15)
    x = rng.random((43, 4))
    base = StandardizedJointKernel(4).double().eval().requires_grad_(False)
    src = dict(means=rng.normal(size=(3, len(x), 2))*3, blocks=rng.random((3, len(x), 2, 2)),
               weights=np.full(3, 1/3))
    return base, x, src


def subset(src, ids):
    return {k: src[k][ids] for k in ("means", "blocks")}


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12-1e-20)


def test_nested_gates_and_numpy():
    rng = np.random.default_rng(45)
    for m in (1, 4):
        p = rng.uniform(.01, .99, (180, m+2))
        y = rng.random(180) < .45
        for level in ("G0", "G1", "G2", "G3"):
            gate = exp.Gate(level, np.ones(m), 180)
            path = []
            for row, hit in zip(p, y):
                path.append(gate.weights.numpy())
                gate.update(torch.from_numpy(row), hit)
            close(path, exp.numpy_gate(level, p, y, np.ones(m))[0])
            if level == "G2":
                g2 = path
            if level == "G3" and m == 1:
                close(path, g2)
    gates = [exp.Gate(k, [1., 1.], 200) for k in ("G0", "G1", "G2", "G3")]
    for k, row in enumerate(([.4]*4, [.8, .8, .1, .1], [.8, .8, .1, .7], [.9, .2, .1, .7])):
        for g in gates:
            g.update(torch.tensor(row, dtype=torch.double), True)
        for j in range(3):
            same = torch.allclose(gates[j].weights, gates[j+1].weights, atol=1e-12, rtol=0)
            assert same == (j >= k)


def test_single_source_real_selectors(inputs):
    base, x, src = inputs
    from types import SimpleNamespace
    oracle = SimpleNamespace(query=lambda i, purpose: SimpleNamespace(
        collision=i%3 == 0, to_dict=lambda: dict(collision=i%3 == 0, safety={})))
    args = dict(x=x, base=base, sources=dict(subset(src, [0]), weights=np.ones(1)),
                budget=36, initial=list(range(20)), cfg=exp.CONFIG)
    left = exp.select(oracle, **args, level="G2")
    right = exp.select(oracle, **args, level="G3")
    assert left["selected_indices"] == right["selected_indices"]
    for key in exp.fg.TRACE:
        close(*[[q[key] for q in r["queries"]] for r in (left, right)])
    g1 = exp.select(oracle, **args, level="G1")
    assert max(exp.audit(g1, dict(args, level="G1")).values()) < 1e-12


def test_j0_frozen_gradient_path(inputs, monkeypatch):
    base, x, src = inputs
    a, b = posterior.Model(*inputs), CoupledModel(*inputs, "J0")
    ga, gb = (selection.Gate(src["weights"], exp.CONFIG, 200) for _ in range(2))
    original = torch.nn.utils.clip_grad_norm_
    grads = []

    def spy(params, *args, **kwargs):
        grads.append(torch.stack([p.grad for p in params]).clone())
        return original(params, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    for n in range(31):
        ix, paid, y = torch.arange(n, len(x)), list(range(n)), [i%4 == 0 for i in range(n)]
        results = []
        for model, gate in ((a, ga), (b, gb)):
            state = model.fit(paid, y, warmup=20)
            mu, v = model.predict(ix, paid, state)
            w = gate.weights[:, None]
            score = selection.acquire(exp.CONFIG, n+1, 200, w, v, selection.decompose(w, mu, v),
                                      model.extra[:, ix], t0=20)
            results.append((mu, v, w, score, model.params().detach()))
            p = torch_moments(mu[:, 0], v[:, 0])[0]
            gate.update((p if n%4 == 0 else 1-p).log())
        for a1, b1 in zip(*results):
            close(a1, b1)
        h = len(grads)//2
        for i in range(h):
            close(grads[i], grads[h+i])
            close(grads[i], b.trace[-h+i]["grad"])
        grads.clear()


@pytest.mark.parametrize("ids", [[], [0], [1, 2, 0, 0, 1]])
def test_j2_embed_only(inputs, ids):
    base, x, src = inputs
    history = subset(src, ids)
    history["means"] *= -4
    empty = posterior.Model(base, x, subset(src, []))
    coupled = CoupledModel(base, x, history, "J2")
    for n in range(27):
        paid, y = list(range(n)), [i%3 == 1 for i in range(n)]
        out = [a.predict(torch.arange(n, len(x)), paid, a.fit(paid, y, warmup=20)) for a in (empty, coupled)]
        for left, right in zip(*out):
            close(left, right[-2:])
        close(empty.initial, coupled.initial_T)


def test_j1_weights_clips(inputs):
    close(loss_weights(0, "J1"), [.5, 1])
    close(loss_weights(1, "J1"), [.5, .5, 1])
    close(loss_weights(2, "J1", [.2, .8]), [.1, .4, .5, 1])
    a = CoupledModel(*inputs, "J1")
    a.fit(list(range(20)), [True]*20, warmup=20)
    assert len(a.trace) == 10 and max(v["pre"] for v in a.trace) > 5
    for v in a.trace:
        close(np.linalg.norm(v["grad"]), v["pre"])
        close(np.linalg.norm(v["clipped"]), v["post"])
        close(v["post"], v["pre"]*min(1, 5/(v["pre"]+1e-6)))
        close(v["step"], np.linalg.norm(v["delta"], axis=1))


def test_nonuniform(inputs):
    base, x, src = inputs
    ids = [0, 1, 1, 2, 2, 2, 2]
    w = 1/np.bincount(ids)[ids]/3
    for arm in ("J0", "J2"):
        a = CoupledModel(*inputs, arm)
        b = CoupledModel(base, x, subset(src, ids), arm, w)
        for n in (1, 5, 20, 21):
            paid, y = list(range(n)), [i%2 for i in range(n)]
            outputs = [m.predict(torch.arange(n, len(x)), paid, m.fit(paid, y, warmup=20)) for m in (a, b)]
            if arm == "J2":
                for left, right in zip(*outputs):
                    close(left[ids+[-2, -1]], right)
                for l, r in zip(a.trace, b.trace, strict=True):
                    for k in ("grad", "params", "delta"):
                        close(l[k], r[k])
        if arm == "J0":
            for k in ("grad", "delta"):
                assert np.max(np.abs(np.array([v[k] for v in a.trace])-np.array([v[k] for v in b.trace]))) > 1e-7


def test_historical_audit_and_contamination():
    scene = exp.SCENES[0]
    history = exp.histories(scene)[0]
    x, y = (exp.ds.contaminated(scene, history, "learning", 32) for _ in range(2))
    assert len(x) == len(y) == 30 and exp.ds.SEED == 202
    for a, b in zip(x, y):
        assert a.collision.tobytes() == b.collision.tobytes()
        assert a.continuous_margin.tobytes() == b.continuous_margin.tobytes()
    for hook in (exp.historical_io, exp.selector_io):
        for path in ("results/k_shot_adaptation/physical/target/data", "natural_dataset/test"):
            with pytest.raises(PermissionError):
                hook("open", (path, "rb"))
    exp.historical_io("open", (str(exp.MODELS/"new.pt"), "wb"))

