"""Gate U2 needs an independent clock and a complete five-seed comparison."""

import numpy as np
import pytest

from experiments.comparisons.evaluation import confirmation as gate


def test_missing_benchmark_stops_before_scoring_or_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "OUT", tmp_path)
    monkeypatch.setattr(gate, "audit_inventory", lambda: pytest.fail("Scored before checking timing"))
    with pytest.raises(FileNotFoundError, match="timing.json"):
        gate.main()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(("ratio", "decision"), ((1.05, "Go"), (1.050001, "No-Go")))
def test_one_global_benchmark_controls_the_final_decision(tmp_path, monkeypatch, ratio, decision):
    timing = {"ratio": ratio, "threshold": 1.05, "pass": ratio <= 1.05, "protocol": {}, "totals_s": {}}
    gate.write_json(tmp_path / "timing.json", timing)
    gate.write_json(tmp_path / "rss_gate_replication.json", {"decision": "retain_joint"})
    monkeypatch.setattr(gate, "OUT", tmp_path)
    monkeypatch.setattr(gate.ev, "OUTPUT", tmp_path)
    monkeypatch.setattr(gate, "validate_timing", lambda receipt: receipt)
    monkeypatch.setattr(gate, "audit_inventory", lambda: {})
    monkeypatch.setattr(gate, "base_models", lambda platform: ({}, {}))
    monkeypatch.setattr(gate, "score_platform", lambda *args, **kwargs: {})
    monkeypatch.setattr(gate, "platform_checks", lambda *args: {"rss": {"pass": True}})
    monkeypatch.setattr(gate, "report_markdown", lambda reports, result: result["decision"])
    gate.main()
    result = gate.read_json(tmp_path / "gate.json")
    assert result["decision"] == decision
    assert result["efficiency"]["ratio"] == ratio
    assert all("efficiency" not in criteria for criteria in result["platforms"].values())


@pytest.fixture
def task_report(monkeypatch):
    targets, scenes = ("target",), ("scene",)
    monkeypatch.setattr(gate, "cohort", lambda platform: targets)
    monkeypatch.setitem(gate.ev.SCENES, "metadrive", scenes)
    methods = gate.CONFIRMATION_METHODS
    shape = (1, 1, len(gate.ev.SEEDS), len(methods))
    return {
        "targets": targets, "scenes": scenes, "seeds": gate.ev.SEEDS, "methods": methods,
        "metrics": gate.METRICS, "checkpoints": gate.ev.CHECKPOINTS, "checkpoint_metrics": gate.SNAPSHOTS,
        "task_metrics": np.ones((*shape, len(gate.METRICS))),
        "task_checkpoints": np.ones((*shape, len(gate.ev.CHECKPOINTS), len(gate.SNAPSHOTS))),
        "sparse_mask": [[True]],
        "strata": {group: dict.fromkeys(methods[1:]) for group in
                   ("all", "sparse", "all_checkpoints", "sparse_checkpoints")},
        "discovery_resources": [{"target": "target", "scene": "scene", "seed": seed, "method": method,
                                 "decision_s": 1, "equivalent_execution_s": 1, "sampled_peak_cpu_bytes": 1,
                                 "peak_cuda_allocated_bytes": 0} for seed in gate.ev.SEEDS for method in methods],
    }


def test_one_missing_seed_cannot_silently_pass_target_transfer(task_report):
    task_report["task_metrics"][0, 0, 2, 0, gate.METRICS.index("few_shot_nll")] = np.nan
    with pytest.raises(ValueError, match="Missing discovery, prediction"):
        gate.validate_task_report("metadrive", task_report)


def test_zero_positive_holdout_can_omit_recall_for_all_paired_methods(task_report):
    task_report["task_checkpoints"][0, 0, 1, :, :, gate.SNAPSHOTS.index("recall")] = np.nan
    task_report["task_metrics"][0, 0, 1, :, gate.METRICS.index("sparse_recall")] = np.nan
    gate.validate_task_report("metadrive", task_report)
    task_report["task_checkpoints"][0, 0, 1, 0, 0, gate.SNAPSHOTS.index("recall")] = 0
    with pytest.raises(ValueError, match="defined holdout recall"):
        gate.validate_task_report("metadrive", task_report)
