"""Publication results, repeat measurements and raw audits have different inputs."""

from pathlib import Path

import numpy as np
import pytest

from experiments.manifold_transfer import (
    banks,
    evaluate,
    expansion_report,
    folds,
    highway_baselines,
    paired_reports,
    paper_statistics,
    receipt_audit,
    robustness_audit,
    summarize_all,
    timing_bench,
)
from experiments.source_registration import source_contract_matches
from experiments.storage import read_json


@pytest.mark.parametrize("mode", ["discovery", "prediction"])
def test_paper_controls_do_not_open_internal_comparisons(mode):
    common = dict(scene="cut_in_onset", ads="target_linear_mpc")
    a = list(banks.controls(dict(common, library="A"), 11, mode))
    b = list(banks.controls(dict(common, library="B", root=Path("bank")), 11, mode))
    assert all("unified_ablation" not in p.parts for _, p, _ in a)
    assert all(k != "joint" for k, _, _ in a + b)
    assert "target_only_fair_joint" in {k for k, _, _ in a}
    assert {k for k, _, _ in a}.isdisjoint(highway_baselines.METHODS)
    assert set(highway_baselines.METHODS) <= {k for k, _, _ in b}
    row = dict(common, seed=11)
    for arm, path, _ in receipt_audit.original_paths(row, mode):
        assert path != highway_baselines.path_for(row, 11, arm, mode)


def test_repeat_checks_unchanged_outcomes_but_not_old_clocks():
    row = dict(library="A", scene="scene", ads="ads", version="", seed=11,
               digest="bank", calibration="settings", initial=[0], budget=3)
    original = dict(row, methods={"gp50": {"hits": 1, "wall_s": 2.0}, "joint": {}})
    repeat = dict(row, methods={"gp50": {"hits": 1, "wall_s": 5.0}})
    evaluate.check_replay([repeat], [original])
    for bad in (dict(repeat, seed=12), dict(repeat, initial=[1]), dict(repeat, methods={}),
                dict(repeat, saturated=True), dict(repeat, methods={"gp50": {"hits": None}}),
                dict(repeat, methods={"gp50": {"hits": 0}})):
        with pytest.raises(AssertionError):
            evaluate.check_replay([bad], [original])


def test_snapshot_preserves_original_fixed_costs(monkeypatch, tmp_path):
    data = summarize_all.fixed_costs()
    assert data["原固定预测 A"]["gp50"]["paid"] == 48000
    assert data["原固定预测 A"]["rgpe_mean"]["paid"] == 4800
    assert data["原固定预测 B"]["pooled"]["runs"] == 100
    monkeypatch.setattr(summarize_all, "OUT", tmp_path)
    (tmp_path / "fixed_prediction_costs.json").write_text("{}", encoding="utf8")
    with pytest.raises(AssertionError):
        summarize_all.fixed_costs()


def test_incomplete_ledger_never_passes_audit(monkeypatch, tmp_path):
    monkeypatch.setattr(robustness_audit, "OUT", tmp_path)
    monkeypatch.setattr(robustness_audit, "statistics", lambda name: 0.0)
    with pytest.raises(AssertionError, match="4515"):
        robustness_audit.audit("noise_robustness")


def test_trajectory_coverage_requires_original_file_hashes():
    rows = [
        {"receipts": {"manifold": "original", "gp50": "missing", "exposure": "feedback-only"}},
        {"receipts": {"manifold": "unavailable", "gp50": "original-baseline"}},
    ]
    found, missing = receipt_audit.coverage(rows, {"original", "original-baseline", "repeat", "feedback-only"})
    assert found == {"manifold": 1, "gp50": 1}
    assert missing == {"manifold": 1, "gp50": 1}


def test_timing_recomputes_windows_and_preserves_the_original(monkeypatch, tmp_path):
    study = expansion_report.source("controlled_timing.json")
    assert summarize_all.timing(study)["mean"] == study["mean"]
    path = tmp_path / "controlled_timing.json"
    path.write_bytes((expansion_report.OUT / path.name).read_bytes())
    original = read_json(path)
    monkeypatch.setattr(folds, "OUT", tmp_path)
    monkeypatch.setattr(timing_bench, "report_path", lambda name: tmp_path / (name + ".md"))
    monkeypatch.setattr(expansion_report, "source", lambda name: original)
    rows = study["rows"]
    record = rows[0]["methods"]["manifold"]
    record["wall_s"] += 1
    timing_bench.write_report(rows, 123, 0)
    assert read_json(path) == original
    record["indices"].reverse()
    with pytest.raises(AssertionError):
        timing_bench.write_report(rows, 123, 0)


def test_paper_statistics_rejects_mismatched_groups_and_endpoints():
    rows = [dict(ads="ADS", scene="scene", version="", seed=11,
                 methods={"manifold": {"hits": 2}, "gp50": {"hits": 1}})]
    expected = paired_reports.contrast(rows, "manifold", "gp50", ("hits",))
    data = dict(rows=rows, calibration=paired_reports.ANCHOR, new_physical_calls=0, nonfinite=0,
                groups={"all": {"manifold vs gp50": expected}})
    paper_statistics.compare_groups("test", data, {"all": rows})
    with pytest.raises(AssertionError):
        paper_statistics.compare_groups("test", data, {})
    rows[0]["methods"]["gp50"]["hits"] = 2
    with pytest.raises(AssertionError):
        paper_statistics.compare_groups("test", data, {"all": rows})


def test_replay_prefix_and_held_out_order(monkeypatch):
    prefix = list(range(20))
    order = list(range(200))
    monkeypatch.setattr(highway_baselines, "orders", lambda task, seed: (prefix, order))
    task = dict(library="A", budget=200, cases=[], domain=None, fitted_history=[],
                x=np.zeros((200, 3)), refs={11: {"initial": prefix}})
    _, active = highway_baselines.selector(task, 11, "rgpe_mean", "discovery")
    _, fixed = highway_baselines.selector(task, 11, "rgpe_mean", "prediction")
    assert active["budget"] == 200 and active["query_order"] is None
    assert fixed["budget"] == 20 and fixed["query_order"] == prefix
    assert fixed["snapshot_counts"] == (0, 5, 10, 20)
    assert not ({"labels", "rows", "refs", "order"} & active.keys())
    task["refs"][11]["initial"] = prefix[::-1]
    with pytest.raises(AssertionError):
        highway_baselines.selector(task, 11, "rgpe_mean", "prediction")


def test_only_internal_arm_is_removed():
    row = dict(calibration=expansion_report.physical.FROZEN, error=0.0,
               methods={"joint": {}, "target_only_fair_joint": {}, "gp50": {}})
    published, = expansion_report.paper([row])
    assert set(published["methods"]) == {"target_only_fair", "gp50"}
    assert "joint" in row["methods"]


def test_regression_relocation_keeps_source_checks_strict():
    moved = read_json(Path("experiments/source_reorganization.json"))["relocated_source_files"]
    entries = {old: v for old, v in moved.items() if old.startswith("experiments/regression/")}
    recorded = {k: v["before_sha256"] for k, v in entries.items()}
    current = {v["path"]: v["after_sha256"] for v in entries.values()}
    assert len(entries) == 5 and source_contract_matches(recorded, current)
    for key in current:
        assert not source_contract_matches(recorded, {**current, key: "changed"})
