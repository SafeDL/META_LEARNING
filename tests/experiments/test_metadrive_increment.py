import json
from collections import Counter
from concurrent.futures import Future
from itertools import product

import pytest

from experiments.adaptive_transfer import metadrive_increment as study


def test_pilots_exclude_all_sealed_splits_and_each_other():
    domains = [list(range(3)), list(range(20)), list(range(15)), list(range(4)), list(range(4))]
    designs = {scene: {"domain": domains, "coordinates": {
        "development": [[0, 0, 0, 0, 0]], "history": [[1, 0, 0, 0, 0]], "target": [[2, 0, 0, 0, 0]],
    }} for scene in study.SCENES}
    used = {(0, 0, 0, 0, 0), (1, 0, 0, 0, 0), (2, 0, 0, 0, 0)}
    pilot = study.pilot_coordinates(designs)
    assert pilot == study.pilot_coordinates(designs)
    for points in pilot.values():
        assert Counter(row[0] for row in points["capability"]) == {0: 2, 1: 2, 2: 2}
        assert len(points["difficulty"]) == study.DIFFICULTY_COUNT
        coords = {tuple(point) for split in points.values() for point in split}
        assert len(coords) == study.CAPABILITY_COUNT + study.DIFFICULTY_COUNT
        assert not (used & coords)
        used.update(coords)


@pytest.mark.parametrize(("collisions", "departures", "route_errors", "passed"), [
    (5, 19, 0, True), (85, 0, 0, True), (4, 0, 0, False), (86, 0, 0, False),
    (35, 20, 0, False), (35, 0, 1, False),
])
def test_difficulty_bounds_use_native_collisions_and_noncollision_departures(collisions, departures, route_errors, passed):
    rows = [{"crash_vehicle": i < collisions, "out_of_road": i < collisions + departures,
             "traffic_left_road": i < route_errors} for i in range(100)]
    score = study.outcome_tally(rows, 100)
    assert score["noncollision_departures"] == departures and score["passed"] is passed


def test_pilot_prioritizes_common_topologies_and_uses_only_physical_eligibility():
    cdt, sac = study.PROFILES
    ramp, intersection, curve, roundabout = study.SCENES
    passed = {cdt: {ramp, intersection, curve}, sac: {intersection, curve, roundabout}}
    eligible = {(profile, scene): scene in passed[profile] for profile, scene in product(study.PROFILES, study.SCENES)}
    assert study.select_topologies(eligible) == {cdt: [intersection, curve], sac: [intersection, curve]}
    eligible[sac, intersection] = eligible[sac, curve] = False
    assert study.select_topologies(eligible) == {cdt: [ramp, intersection]}


def test_capability_fails_on_early_road_departure(monkeypatch):
    monkeypatch.setattr(study, "describe_pair", lambda *_: {"visible_before_termination": True,
                                                           "maximum_longitudinal_action_delta": 0.25})
    rows = []
    for i in range(study.CAPABILITY_COUNT):
        point = [0, 20, 10 + i, 7, 5]
        empty = {"with_traffic": False, "coordinate": point, "out_of_road": False, "progress_m": 30}
        occupied = {"with_traffic": True, "coordinate": point, "traffic_left_road": False, "crash_vehicle": False,
                    "passed_conflict": True}
        rows.append((empty, occupied))
    assert study.summarize_capability(rows)["passed"]
    rows[0][0].update(out_of_road=True, progress_m=15)
    assert not study.summarize_capability(rows)["passed"]
    rows[0][1]["coordinate"] = [0, 19, 10, 7, 5]
    with pytest.raises(ValueError, match="unpaired"):
        study.summarize_capability(rows)


def test_formal_cannot_run_without_pilot(tmp_path, monkeypatch):
    dest = tmp_path / "results"
    monkeypatch.setattr(study, "DESTINATION", dest)
    with pytest.raises(ValueError, match="independent P1 pilot"):
        study.collect("formal")
    assert not dest.exists()


def test_physical_block_requires_the_registered_native_clock(tmp_path, monkeypatch):
    path = tmp_path / "block.json.gz"
    job = ("ramp_merge", "md_cdt", [[0]], path, "fixture", False)
    saved = {"native_timing": dict(study.NATIVE_TIMING), "records": [{"with_traffic": True}]}
    monkeypatch.setattr(study, "check_block", lambda *_: saved)
    assert study.checked_job(job) is saved
    saved["native_timing"]["decision_repeat"] += 1
    with pytest.raises(ValueError, match="Native timing differs"):
        study.checked_job(job)


def test_failed_block_drains_submitted_work_without_enqueuing_the_rest(tmp_path, monkeypatch):
    class Pool:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def submit(self, execute, *job):
            future = Future()
            try:
                execute(*job)
            except ValueError as error:
                future.set_exception(error)
            else:
                future.set_result(None)
            return future

    def collect_job(_scene, _profile, _coordinates, path, _registration, _capability):
        if path.stem == "failed" and not retry:
            raise ValueError("synthetic block failure")
        path.write_text("collected", encoding="utf-8")

    def next_completed(futures, **_):
        first, *remaining = futures
        return {first}, set(remaining)

    monkeypatch.setattr(study, "DESTINATION", tmp_path)
    monkeypatch.setattr(study, "COLLECTION_WORKERS", 2)
    monkeypatch.setattr(study, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(study, "wait", next_completed)
    monkeypatch.setattr(study, "collect_job", collect_job)
    monkeypatch.setattr(study, "checked_job", lambda job: job[3].read_text(encoding="utf-8"))
    jobs = [("ramp_merge", "md_cdt", [[0]], tmp_path / f"{label}.json", "fixture", False)
            for label in ("failed", "in_flight", "unscheduled")]
    retry = False
    with pytest.raises(RuntimeError, match="completed blocks can be resumed"):
        study.run_jobs(jobs)
    log = tmp_path / "calls.jsonl"
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [(row["call"], row["status"]) for row in entries] == [
        (1, "scheduled"), (2, "scheduled"), (1, "failed"), (2, "complete")
    ]
    assert jobs[1][3].is_file() and not jobs[2][3].exists()

    retry = True
    study.run_jobs(jobs)
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [(row["call"], row["path"]) for row in entries if row["status"] == "scheduled"] == [
        (1, "failed.json"), (2, "in_flight.json"), (3, "failed.json"), (4, "unscheduled.json")
    ]
