"""Collision-only replay, independent gate reconstruction and whole-ADS inference."""
import json
import os
from collections import defaultdict
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.parallel import initialize_worker
from experiments.plotting.manuscript.theme import _find_forbidden_hits
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import read_json

from experiments.manifold_transfer import family_only_gate as gate
from experiments.manifold_transfer import mechanism_calibration as mc
from experiments.manifold_transfer import mechanism_calibration_report as report
from experiments.manifold_transfer.paired_reports import receipt
from experiments.manifold_transfer.reports import report_path

initialize_worker()


@pytest.mark.parametrize("event", ["open", "os.listdir", "os.scandir"])
def test_private_data(event):
    for root in ("results", "natural_dataset"):
        path = os.path.abspath(root.upper() + "/private")
        for name in (path, os.fsencode(path), "./" + root + "/x"):
            with pytest.raises(PermissionError):
                gate.selector_io(event, (name, "r", 0))


def _probe(oracle):
    os.listdir("results")
    raise AssertionError("The selector saw a private directory")


def test_isolated_batch_rejects_reads():
    with pytest.raises(RuntimeError, match="Selector cannot open private data"):
        run_isolated(gate.isolated, dict(calls=[(_probe, {})]), SimpleNamespace(records=[], budget=0))


def test_unequal_sources_rejected():
    assert gate.source_count(dict(weights=[2, 2, 2])) == 3
    for invalid in ([], [1, 2], [0, 0]):
        with pytest.raises(AssertionError):
            gate.source_count(dict(weights=invalid))


def test_audit_rejects_tampering():
    # At one source the archived three-branch trace also supplies a pre-run test fixture.
    task = next(t for t in mc.expansion_ablations.expansion()
                if "removed" in t and len(t["sources"]["weights"]) == 1)
    public = gate.public_inputs(task, 11)
    assert set(public) == {"x", "base", "sources", "initial", "budget", "cfg"}
    ref = mc.references("mismatch")[task["scene"], task["ads"]][11]
    e = mc.LOCK | read_json(receipt(ref, "manifold_mismatch"))
    e["specification"]["arm"] = gate.ARM
    for q in e["result"]["queries"]:
        q["family_weights"] = q["weights"].copy()
    account, = mc.study_replay.Transport(task, task["budget"], [(None, None, False)]).ledgers
    assert max(gate.audit_family_gate(e, account, public).values()) < 1e-12
    for key in ("family_weights", "component_mean", "component_var", *gate.TRACE):
        bad = deepcopy(e)
        q = bad["result"]["queries"][25]
        if isinstance(q[key], list):
            q[key][0] += 1e-5
        else:
            q[key] += 1e-5
        with pytest.raises(AssertionError):
            gate.audit_family_gate(bad, account, public)
    for key, value in (("nonfinite", 1), ("new_physical_calls", 1), ("paid_feedback_hash", "changed")):
        with pytest.raises(AssertionError):
            gate.audit_family_gate(dict(e, **{key: value}), account, public)


def test_incomplete_report_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    with pytest.raises(AssertionError, match="825"):
        gate.collect()


@pytest.fixture(scope="module")
def published():
    data = mc.check(read_json(gate.RELEASE))
    return mc.check(data["family_only_gate"])


def test_sealed_m1_step_identity(published):
    counts = defaultdict(int)
    peak, metric = 0., 0.
    for (scene, ads), refs in mc.references("mismatch").items():
        for seed, ref in refs.items():
            if len(ref["sources"]) != 1:
                continue
            assert ref["library"] == "B" and ref["removed"] == "learning"
            data = read_json(gate.ROOT / "mismatch" / scene / ads / f"{seed}.json.gz")
            entry = data["arms"][gate.ARM]
            path = receipt(ref, "manifold_mismatch")
            if "ours_replay" in data:
                ours = mc.check(data["ours_replay"])
                assert ours["specification"]["origin"] == "replay"
                counts["replay"] += 1
            else:
                ours = read_json(path)
                assert ours["paid_feedback_hash"] == ref["paid_feedback_hash"]["manifold_mismatch"]
                counts["original"] += 1
            assert ours["paid_feedback_hash"] == paid_feedback_hash(ours["query_ledger"])
            a, b = entry["result"], ours["result"]
            assert a["selected_indices"] == b["selected_indices"] == [q["index"] for q in ours["query_ledger"]]
            weights = ref["weights"]["manifold_mismatch"]
            for x, y, w in zip(a["queries"], b["queries"], weights, strict=True):
                assert x["index"] == y["index"] and x["feedback"] == y["feedback"]
                assert np.max(np.abs(np.subtract(y["weights"], w))) < 1e-12
                for k in ("weights", "component_p", "probability", "center", "within", "dis", "score"):
                    peak = max(peak, float(np.max(np.abs(np.subtract(x[k], y[k])))))
            for k in ("aurc", "r100", "uu100", "cluster100", "nll20"):
                metric = max(metric, abs(entry["metrics"][k] - data["reference"][k]))
    summary = published["m1_identity"]
    assert sum(counts.values()) == summary["trajectories"] == summary["exact_indices"] == 90
    assert all(counts[k] == summary[k] for k in ("original", "replay"))
    assert peak == summary["max_trajectory_diff"] < 1e-12
    assert metric == summary["max_metric_diff"] < 1e-12


def check_effect(s, cells, left, right, metric):
    tasks = defaultdict(dict)
    for (ads, scene, seed), methods in cells.items():
        a, b = (methods[k][metric] for k in (left, right))
        assert (a is None) == (b is None)
        if a is not None:
            tasks[ads, scene][seed] = a - b
    if not tasks:
        assert s is None
        return
    blocks = defaultdict(list)
    deltas = []
    for (ads, _), values in sorted(tasks.items()):
        assert sorted(values) == [11, 23, 37, 53, 71]
        diff = np.mean([values[seed] for seed in sorted(values)])
        blocks[ads].append(diff)
        deltas.append(diff)
    means = np.array([np.mean(v) for v in blocks.values()])
    assert (len(tasks), len(means), len(tasks) * 5) == (s["tasks"], s["n_ads"], s["pairs"])
    assert abs(means.mean() - s["estimate"]) < 1e-12
    draws = np.random.default_rng(202).choice(means, size=(10000, len(means)))
    np.testing.assert_allclose(np.percentile(draws.mean(1), [2.5, 97.5]), s["interval"], atol=1e-12, rtol=0)
    d = np.array(deltas) * (-1 if metric == "nll20" else 1)
    wins, losses = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    assert s["wtl"] == [wins, len(tasks) - wins - losses, losses]
    if right == "strict":
        assert s["loss_rate"] == losses / len(tasks)


def test_sealed_ledgers_and_paired_bootstrap(published):
    assert len(list(gate.ROOT.rglob("*.json.gz"))) == published["trajectories"] == 825
    assert published["bootstrap"] == dict(draws=10000, seed=202, unit="ADS")
    layers = defaultdict(dict)
    peak = 0.
    for cohort, count in (("low", 215), ("mismatch", 370), ("gmm", 240)):
        assert len(list((gate.ROOT / cohort).glob("*/*/*.json.gz"))) == count
        for (scene, ads), refs in mc.references(cohort).items():
            for seed, ref in refs.items():
                key = ads, scene, seed
                task = dict(scene=scene, ads=ads)
                data = mc.check(read_json(mc.seed_path(task, seed, gate.ARM, cohort)))
                assert not _find_forbidden_hits(json.dumps(data, ensure_ascii=False, allow_nan=False))
                old = mc.check(read_json(mc.seed_path(task, seed, "mechanism_isolation", cohort)))
                assert data["identity"] == old["identity"] and data["reference"] == old["reference"]
                entry = mc.check(data["arms"][gate.ARM])
                assert entry["paid_feedback_hash"] == paid_feedback_hash(entry["query_ledger"])
                order = entry["result"]["selected_indices"]
                assert order[:20] == ref["initial"] and order == [r["index"] for r in entry["query_ledger"]]
                assert len(set(order)) == len(order) == data["reference"]["paid"] == entry["metrics"]["paid"]
                assert all("rss_margin" not in r["feedback"]["safety"] for r in entry["query_ledger"])
                assert set(entry["errors"]) == {*gate.TRACE, "family_weights"}
                assert 0 <= data["max_error"] == max(entry["errors"].values()) < 1e-12
                peak = max(peak, data["max_error"])
                methods = {"manifold": old["reference"], gate.ARM: entry["metrics"],
                           "frozen_init_gate": old["arms"]["frozen_init_gate"]["metrics"]}
                layers["all" if cohort == "gmm" else cohort][key] = methods
                if cohort == "mismatch":
                    methods["strict"] = ref["methods"]["strict"]
                    layer = "mismatch_a" if ref["library"] == "A" else "mismatch_b_" + ref["removed"]
                    layers[layer][key] = methods
                    if not (ref["library"] == "B" and ref["removed"] == "learning"):
                        layers["mismatch_multi"][key] = methods
                if cohort == "gmm" and ref["total_collisions"]:
                    layers["positive"][key] = methods
                    if ref["total_collisions"] < 180:
                        layers["sparse"][key] = methods
    assert peak == published["max_error"]
    assert layers.keys() == published["ours_minus_family"].keys() == published["family_minus_frozen"].keys()
    assert layers.keys() == published["ours_minus_frozen"].keys()
    assert len(layers) == 9 and len(published["vs_strict"]) == 5
    for layer, cells in layers.items():
        for name, left, right in (("ours_minus_family", "manifold", gate.ARM),
                                  ("family_minus_frozen", gate.ARM, "frozen_init_gate"),
                                  ("ours_minus_frozen", "manifold", "frozen_init_gate")):
            for k in ("aurc", "r100", "uu100", "cluster100", "nll20"):
                check_effect(published[name][layer][k], cells, left, right, k)
        if layer.startswith("mismatch"):
            for arm in ("manifold", gate.ARM, "frozen_init_gate"):
                check_effect(published["vs_strict"][layer][arm], cells, arm, "strict", "aurc")


def test_sealed_report():
    data = read_json(gate.RELEASE)
    text = report_path("mechanism_calibration").read_text(encoding="utf-8")
    assert text == report.markdown(data)
    for item in (text, json.dumps(data, ensure_ascii=False, allow_nan=False)):
        assert not _find_forbidden_hits(item) and "坐标" not in item
    section = text.split("## 族间动态门控对照")[1]
    assert "Ours 减族间动态门控" in section and "族间动态门控减固定初始门控" in section
    assert section.count("最差任务及差值") == 2 and "范式错配下的负迁移" in section
    assert section.count("|多源错配|") == 3
    assert section.count("|平台 B 学习|") == section.count("|平台 B 非学习|") == 3
