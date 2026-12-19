from dataclasses import asdict

import pytest

from experiments.executions import ExecutionBank
from experiments.scenarios import sample
from experiments.schema import QueryFeedback, SafetyMeasurements
from experiments.storage import freeze, write_json


def test_composite_bank_routes_each_coordinate_to_its_original_physical_record(tmp_path):
    scenes = sample("car_following", 2, "history", replicate=81)
    paths = [tmp_path / "old/record.json.gz", tmp_path / "supplement/record.json.gz"]
    for index, (scene, path) in enumerate(zip(scenes, paths)):
        feedback = QueryFeedback(scene.scenario_id, bool(index), SafetyMeasurements(1, 2), 0.1)
        write_json(
            path,
            {
                "scenario": asdict(scene),
                "feedback": feedback.to_dict(),
                "trajectory": [{"time_s": 0, "collision": bool(index)}],
            },
        )
    write_json(
        tmp_path / "merged/manifest.json",
        {
            "format": "collision-execution-bank",
            "status": "complete",
            "scenarios": [asdict(s) for s in scenes],
            "execution_refs": [str(p) for p in paths],
        },
    )
    bank = ExecutionBank(tmp_path / "merged")
    assert not (bank.root / "executions").exists()
    assert bank.execution_path(0) == paths[0] and bank.execution_path(1) == paths[1]
    assert bank(scenes[0]).feedback.collision is False
    assert bank(scenes[1]).feedback.collision is True
    write_json(paths[0], {"scenario": asdict(scenes[1])})
    with pytest.raises(ValueError, match="different coordinate"):
        bank(scenes[0])


def test_registration_rejects_candidate_or_model_changes_instead_of_overwriting(tmp_path):
    path = tmp_path / "registration.json"
    freeze(path, {"model": "a", "candidates": [1, 2]})
    freeze(path, {"model": "a", "candidates": [1, 2]})
    with pytest.raises(ValueError, match="protocol changed"):
        freeze(path, {"model": "b", "candidates": [1, 2]})
