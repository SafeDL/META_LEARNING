"""The fair GP arms must receive each platform's registered paid prefix and RSS contract."""

import pytest

from experiments.comparisons.evaluation import fair_controls as fair
from experiments.schema import Scenario
from experiments.storage import write_json


@pytest.mark.parametrize("scene", ["car_following_braking_onset", "ramp_merge"])
@pytest.mark.parametrize("experiment", ["discovery", "prediction"])
def test_platform_paid_task(tmp_path, monkeypatch, scene, experiment):
    highway = scene in fair.ev.SCENES["highway"]
    platform = "highway" if highway else "metadrive"
    budget = fair.ev.BUDGET[platform]
    seed = 11
    # Deliberately different from canonical ID order, as in legacy candidate libraries.
    candidates = [Scenario(f"case-{i}", scene, {}, {}) for i in reversed(range(2 * budget))]
    ordered = fair.ev.split_candidates(candidates, seed, budget=budget)["query_order"]
    prediction = experiment == "prediction"
    initial = fair.ev.initial_indices(len(candidates), 20, seed) if highway and not prediction else ordered[:20]
    checkpoints = ([0, 5, 10, 20, 50, 100, 200] if highway else [0, 5, 10, 20, 50, 100]) if prediction else [0]
    reference = {"platform": platform, "target": "example", "scene": scene, "mode": "joint", "seed": seed,
                 "experiment": experiment, "bank": "sealed", "budget": budget, "initial": initial,
                 "query_order": ordered if prediction else None, "checkpoints": checkpoints}
    monkeypatch.setattr(fair, "HIGHWAY_OUT", tmp_path / "highway")
    monkeypatch.setattr(fair.md, "paid_directory", lambda *args: tmp_path / "metadrive")
    monkeypatch.setattr(fair, "unified_directory", lambda *args: tmp_path / "reference")
    write_json(tmp_path / "reference/joint_ledger.json.gz",
               {"specification": {"task": reference, "joint_feedback": True}})

    class TaskInspected(Exception):
        pass

    def inspect_task(selector, task, ledger, **limits):
        assert task["initial_indices"] == initial
        assert task["query_order"] == reference["query_order"]
        assert task["snapshot_counts"] == checkpoints
        assert ledger.joint_feedback is highway
        assert ledger.allow_registration is False
        assert ledger.budget == budget
        assert ledger.checkpoint_path.is_relative_to(tmp_path / platform)
        assert "truth" not in task and "native" not in task
        raise TaskInspected

    monkeypatch.setattr(fair, "run_isolated", inspect_task)
    with pytest.raises(TaskInspected):
        fair.run_case(scene, "example", seed, experiment, fair.gp.TARGET,
                      (candidates, None, "sealed", None, None), {}, {})
