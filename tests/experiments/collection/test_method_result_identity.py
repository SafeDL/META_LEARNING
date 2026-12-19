"""Changed implementations, coordinates or truth must invalidate method caches."""

import gzip
import json
from dataclasses import asdict

from experiments.executions import ExecutionBank
from experiments.scenarios import sample
from experiments.storage import write_json


def test_bank_snapshot_changes_after_a_record_or_coordinate_changes(tmp_path):
    scene = sample("car_following", 1, "new")[0]
    manifest = {
        "format": "collision-execution-bank",
        "status": "complete",
        "scenarios": [asdict(scene)],
    }
    write_json(tmp_path / "manifest.json", manifest)
    path = tmp_path / "executions/000000.json.gz"
    path.parent.mkdir()
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump({"test_response": False}, stream)
    first = ExecutionBank(tmp_path).snapshot_fingerprint
    assert ExecutionBank(tmp_path).snapshot_fingerprint == first
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump({"test_response": True}, stream)
    changed = ExecutionBank(tmp_path).snapshot_fingerprint
    assert changed != first
    manifest["scenarios"][0]["parameters"]["gap_m"] += 0.01
    write_json(tmp_path / "manifest.json", manifest)
    assert ExecutionBank(tmp_path).snapshot_fingerprint != changed
