"""P3-2 sealed-design checks and a tiny, synthetic ledger-to-report run."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from experiments.initialization import initial_indices
from experiments.low_rate.matrix import paid
from experiments.benchmark_validation import resampling_design as d, resampling as runner
from experiments.storage import freeze, read_json
from scripts import colab_runner
from scripts.colab_runner import check_metrics


@pytest.mark.parametrize("scene", d.SCENES)
def test_subsample(scene):
    spec = d.registration(scene)
    h, t = (spec["design"][k] for k in ("history", "target"))
    labels = [r["collision"] for r in runner.sealed_targets(scene)["coptidice"]]
    seen = set()
    for r in range(5):
        seed = d.seeds(scene, "joint", r)
        assert d.seeds(scene, "init", r) == dict(init=seed["init"], hist=None, target=None)
        assert d.seeds(scene, "hist", r) == dict(init=1301, hist=seed["hist"], target=None)
        assert d.seeds(scene, "target", r) == dict(init=1301, hist=None, target=seed["target"])
        seen.update(seed.values())
        samples = []
        for part, key, y, n in ((h, "hist", None, 640), (t, "target", labels, 960)):
            args = (part["coordinates"], part["strata"], seed[key], y)
            idx = d.stratified_indices(*args)
            assert idx == d.stratified_indices(*args) == sorted(set(idx))
            assert len(idx) == n
            samples.append([part["coordinates"][i] for i in idx])
            for stratum in range(3):
                group = np.array(part["strata"]) == stratum
                for mask in ([group] if y is None else [group & y, group & ~np.array(y)]):
                    assert abs(mask[idx].sum()-.8*mask.sum()) < 1
        d.check_disjoint(*samples)
        assert sum(labels[i] for i in idx) == round(.8*sum(labels))
    assert len(seen) == 15
    fresh = d.fresh_design(scene, 0)
    d.check_disjoint(h["coordinates"] + fresh["history"]["coordinates"],
                     t["coordinates"] + fresh["target"]["coordinates"])


def test_reject_overlap():
    with pytest.raises(ValueError, match="overlap"):
        d.check_disjoint([[0]], [[0]])
    with pytest.raises(ValueError, match="Duplicate"):
        d.stratified_indices([[0]]*5, [1]*5, 7)


def test_admission():
    rows = d.admission_matrix()
    assert len(rows) == len({(r["scene"], r["ads"]) for r in rows}) == 32
    assert sum(r["admitted"] for r in rows) == 26
    assert all(r["cohort"] == ("primary" if r["admitted"] else "external_validity") for r in rows)
    missing = [r for r in rows if r["status"] == "unarchived"]
    assert {(r["scene"], r["ads"]) for r in missing} == {
        (s, a) for s in ("MD-S1", "MD-S3") for a in ("CL-PPO", "Frenet-Lattice")}
    assert all(not r["admitted"] and not any(type(x) in (int, float) for x in r.values())
               for r in missing)
    assert {(r["scene"], r["ads"], r["screen_collisions"]) for r in rows
            if not r["admitted"] and r["status"] == "archived"} == {
                ("MD-S1", "IDM-MD", 51), ("MD-S3", "IDM-MD", 58)}


def test_variance():
    values = {k: np.array([-.12, -.02, 0., .04, .10])*i for i, k in enumerate(d.LAYERS, 1)}
    actual = d.decompose(values)
    assert actual["nonfinite"] == 0 and 0 <= actual["max_error"] < 1e-12
    for layer, a in values.items():
        s = actual["layers"][layer]
        np.testing.assert_allclose([s["variance"], s["sd"], s["iqr"], s["min"], s["max"]],
                                   [np.var(a, ddof=1), np.std(a, ddof=1),
                                    np.ptp(np.percentile(a, [25, 75])), a.min(), a.max()],
                                   atol=1e-12, rtol=0)
    np.testing.assert_allclose(list(actual["shares"].values()), np.array([1, 4, 9, 2])/16,
                               atol=1e-12, rtol=0)
    assert d.decompose(dict.fromkeys(d.LAYERS, [0., 0.]))["shares"]["init"] is None
    assert d.decompose(dict.fromkeys(d.LAYERS, [0., 1.]))["shares"]["residual"] == -2
    with pytest.raises(ValueError):
        d.decompose(dict(values, joint=[np.nan]*5))


def fake_runs(cases, truth, seed):
    order = initial_indices(len(cases), runner.BUDGET, seed)
    test = sorted(set(range(len(cases)))-set(order[:20]))
    runs = {}
    for arm in runner.ARMS:
        binary = arm != "HyperBO"
        records = []
        for j, i in enumerate(order):
            f = paid(cases[i], truth[i], "binary" if binary else "strict").feedback.to_dict()
            records.append(dict(index=i, feedback=f, call=j+1, status="complete",
                                purpose="initial" if j < 20 else "target", scenario_id=truth[i]["key"]))
        snap = dict(indices=test, probabilities=[.25]*len(test))
        result = dict(selected_indices=order, queries=records, snapshot=snap)
        runs[arm] = runner.payload(binary=binary, rss_leak=0, wall_s=0., result=result,
                                   query_ledger=records, paid_feedback_hash=runner.digest(records))
    return runs


def test_cli_audit_and_synthetic_aggregate(monkeypatch):
    scene, ads, seed = "MD-S2", "ccppo_round", 11
    with TemporaryDirectory(dir=".") as tmp:
        root = Path(tmp)
        args = ["--out-dir", tmp, "--scenes", scene, "--repeats", "2"]
        runner.main(["--stage", "audit", *args])
        audit = read_json(root/"admission_matrix.json")
        check_metrics(audit, False)
        assert len(audit["rows"]) == 32 and audit["unarchived"] == 4
        row = next(r for r in audit["rows"] if r["scene"] == scene and r["ads_id"] == ads)
        monkeypatch.setattr(runner, "admission_matrix", lambda: [row])
        monkeypatch.setattr(runner, "SEEDS", (seed,))
        cases = d.public(scene, "target")[1][:200]
        truth = [dict(key=c.scenario_id, collision=i%8 == 0, wall_s=1., rss=.3)
                 for i, c in enumerate(cases)]
        monkeypatch.setattr(runner, "target_pool", lambda *args: (cases, truth))
        runs = fake_runs(cases, truth, seed)
        weights = {"test": "synthetic"}
        model = runner.digest(weights)
        outputs = {}
        for layer in d.LAYERS:
            for repeat in range(2):
                perturb = d.seeds(scene, layer, repeat)
                name = runner.model_name(scene, layer, repeat)
                outputs.setdefault(name, runner.payload(scene=scene, layer=layer, repeat=repeat,
                    hist_mode="subsample", init=perturb["init"], weights=weights, model=model))
                runs["Ours"]["result"]["snapshot"]["probabilities"] = [.1+.1*repeat]*180
                metrics, error = runner.measures(runs, truth, seed)
                data = runner.payload(error=error, scene=scene, layer=layer, repeat=repeat, ads=ads,
                    seed=seed, perturb=perturb, model=model, target_mode="subsample", bank=runner.digest(truth),
                    runs=runs, metrics=metrics, rss_leak=0,
                    paid_feedback_hash=runner.digest([runs[a]["paid_feedback_hash"] for a in runner.ARMS]))
                check_metrics(data, False)
                freeze(root/runner.replay_name(scene, layer, repeat, ads, seed), data)
        # Exercise the actual pull verifier with a local synthetic envelope.
        outputs.update({"admission_matrix.json": audit, "one-prefix.json.gz": data})
        origin = dict(experiment="rmt-win-p32-unit", manifest_sha256="1"*64,
                      code_bundle_sha256="2"*64,
                      base_manifests={colab_runner.bundle.HISTORY: "3"*64,
                                      colab_runner.bundle.TARGETS: "4"*64})
        metadata = dict(origin, id="1", status="ok", shard_sha256=runner.digest(outputs),
                        hardware=dict(python="unit", cpu="unit"), elapsed_s=0.,
                        paid_feedback_hash=colab_runner.feedback(outputs))
        path = root/"shards/shard_1.json.gz"
        freeze(path, dict(metadata=metadata, outputs=outputs))
        freeze(root/"shards/shard_1.done.json", dict(metadata, sha256=runner.sha256_file(path)))
        freeze(root/"progress.json", dict(origin, ids=["1"]))
        assert colab_runner.verify_pull(root)["ok"]
        runner.main(["--stage", "aggregate", *args])
        summary = read_json(root/"summary.json.gz")
        check_metrics(summary, False)
        assert summary["paired_prefixes"] == 8 and summary["new_physical_calls"] == 0
        assert "Embed-Only" in (root/"summary.md").read_text(encoding="utf-8")
        table = summary["contrasts"]["overall"]
        assert table == summary["contrasts"][scene] and len(table) == 5
        assert table["HyperBO"]["Brier@20"]["layers"]["target"]["sd"] > 0
        assert table["ATSLG"]["R(100)"]["layers"]["hist"]["sd"] == 0
        runs["Ours"]["query_ledger"][0]["feedback"]["safety"]["rss_margin"] = 0.
        with pytest.raises(ValueError):
            runner.measures(runs, truth, seed)


def test_initialization_keeps_training_windows(monkeypatch):
    import torch
    from experiments.parallel import initialize_worker
    from testing_methods.history_transfer import joint_learning as jl
    from testing_methods.history_transfer.training import Config
    initialize_worker()
    history = [jl.source_subset(a, range(48)) for a in runner.sealed_history("MD-S2")]
    config = Config(steps=4, budget=30, seed=d.FIXED_SEED)
    with TemporaryDirectory(dir=".") as tmp:
        model, _ = jl.train_target(history, Path(tmp)/"reference.pt", lambda_r=.1, config=config)
    original = jl.selected_indices
    windows = []

    def track(*args):
        idx = original(*args)
        windows.append(idx.tolist())
        return idx

    monkeypatch.setattr(jl, "selected_indices", track)
    state = runner.fit_joint(history, config)["state_dict"]
    other = runner.fit_joint(history, Config(steps=4, budget=30, seed=321))["state_dict"]
    assert windows[:4] == windows[4:]
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in state.items())
    assert any(not torch.equal(v, other[k]) for k, v in state.items())


def test_shard_coverage(monkeypatch):
    trained, prefixes = [], []

    def train(args, scene, layer, repeat):
        trained.append(runner.model_name(scene, layer, repeat))

    def replay(args, scene, layer, repeat, jobs):
        assert runner.model_name(scene, layer, repeat) in trained
        for ads, seeds in jobs.items():
            assert tuple(seeds) == runner.SEEDS
            prefixes.extend(runner.replay_name(scene, layer, repeat, ads, seed) for seed in seeds)

    monkeypatch.setattr(runner, "train", train)
    monkeypatch.setattr(runner, "replay", replay)
    matrix = d.admission_matrix()
    monkeypatch.setattr(runner, "admission_matrix", lambda: matrix)
    for stage, count in (("train", 48), ("replay", 60)):
        for i in range(count):
            runner.main(["--stage", stage, "--shard-index", str(i), "--shard-total", str(count)])
    assert len(set(trained)) == len(trained) == 48
    assert len(set(prefixes)) == len(prefixes) == 2100
