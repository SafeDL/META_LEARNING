from itertools import product

import pytest

from experiments.adaptive_transfer import metadrive_increment_replay as p1
from experiments.domain import Domain
from experiments.schema import Scenario
from experiments.storage import read_json, write_json


def test_summarize_counts_shared_actor_once_and_reports_common_topologies(monkeypatch):
    scenes = ("ramp_merge", "unsignalized_intersection", "curve_following")
    monkeypatch.setattr(p1, "SCENES", scenes)
    monkeypatch.setattr(p1, "SEEDS", (23, 37))
    actors = {"aim": "shared", "shielded": "shared", "old_independent": "old_independent"}
    selected = {"cdt": scenes[:2], "sac": scenes[1:]}
    gains = {"aim": 2, "shielded": 6, "old_independent": 8, "cdt": 10, "sac": 14}

    def fixture(coverage):
        return {(scene, profile, seed, method): dict.fromkeys(p1.METRICS, gains[profile] if method == p1.MAIN else 0)
                for profile, eligible in coverage.items() for scene, seed, method in product(eligible, p1.SEEDS, p1.METHODS)}

    original, new = fixture(dict.fromkeys(actors, scenes)), fixture(selected)
    score = p1.summarize(original, new, actors, selected)
    old = score["sealed_four_topologies"]["summary"]
    expanded = score["expanded_available_topologies"]["summary"]
    assert old["design"]["registered_ads"] == 2 and expanded["design"]["registered_ads"] == 4
    assert old["paired"]["gain"][1, 0] == 6 and expanded["paired"]["gain"][1, 0] == 9
    assert score["matched_topologies"]["expanded"]["topologies"] == [scenes[1]]
    assert score["by_topology"][scenes[0]]["sealed"]["summary"]["design"]["registered_ads"] == 2
    assert score["by_topology"][scenes[0]]["expanded"]["summary"]["design"]["registered_ads"] == 3
    new.pop(next(iter(new)))
    with pytest.raises(ValueError, match="exactly the newly admitted"):
        p1.summarize(original, new, actors, selected)


def test_new_control_keeps_native_paid_scalars_and_does_not_replay_completed_receipts(tmp_path, monkeypatch):
    target, scene = "fixture", "ramp_merge"
    candidates = [Scenario(str(i), scene, {"coordinate": i}) for i in range(4)]
    rows = [{"crash_vehicle": i >= 2, "rss_margin": i / 4, "minimum_envelope_clearance_m": 3,
             "wall_s": 0.4, "events": [], "steps": (20, 40, 60, 900)[i]} for i in range(4)]
    monkeypatch.setattr(p1, "ROOT", tmp_path)
    monkeypatch.setattr(p1.ev, "INIT", 2)
    monkeypatch.setattr(p1.ev, "BUDGET", {"metadrive": 3})
    monkeypatch.setattr(p1.ev, "split_candidates", lambda *_args, **_kw: {"query_order": [0, 1, 2]})

    def selector(*, oracle, candidates, domain, initial_indices, budget):
        assert initial_indices == [0, 1]
        queries = []
        for i in range(budget):
            feedback = oracle.query(i, purpose="initial" if i < len(initial_indices) else "target")
            assert feedback.trajectory is None and feedback.safety.rss_margin == rows[i]["rss_margin"]
            queries.append({"index": i, "feedback": feedback.to_dict(), "selection_s": 0.1, "adaptation_s": 0.2})
        return {"selected_indices": [0, 1, 2], "queries": queries,
                "resources": {"device": "cpu", "wall_s": 1.2, "sampled_peak_cpu_bytes": 2048,
                              "peak_cuda_allocated_bytes": 0}}

    monkeypatch.setattr(p1, "run_isolated", lambda fn, inputs, ledger, **_: fn(oracle=ledger, **inputs))
    domain = Domain({"coordinate": (0, 3)}, {"coordinate": 1}, {})
    args = (tmp_path, (scene, target, 23, p1.gp.TARGET), (candidates, domain, {"design": "synthetic"}, rows),
            {p1.gp.TARGET: (selector, {})}, "registration", {}, {"steps": 50})
    _, first = p1.replay_task(*args)
    assert first["metrics"]["curve"] == [0, 0, 1]
    assert first["costs"]["native_simulated_s"] == pytest.approx(12)
    assert first["costs"]["native_execution_wall_s"] == pytest.approx(1.2)
    assert first["costs"]["decision_s"] == pytest.approx(0.9)
    assert first["costs"]["resources"]["sampled_peak_cpu_bytes"] == 2048
    timing = p1.summarize_replay_costs([first["costs"], first["costs"]])
    assert timing["sum_native_simulated_s"] == pytest.approx(24)
    assert timing["median_selector_wall_s"] == pytest.approx(1.2)
    assert timing["max_sampled_cpu_bytes"] == 2048
    monkeypatch.setattr(p1, "run_isolated", lambda *_args, **_kw: pytest.fail("completed receipt was rerun"))
    assert p1.replay_task(*args)[1] == first
    path = tmp_path / first["path"]
    saved = read_json(path)
    costs = saved["costs"]
    write_json(path, {**saved, "costs": {**costs, "native_simulated_s": 102}})
    with pytest.raises(ValueError, match="costs differ from paid native rows"):
        p1.replay_task(*args)
    saved["metrics"]["c_budget"] = 2
    write_json(path, saved)
    with pytest.raises(ValueError, match="paid collision curve"):
        p1.replay_task(*args)


def test_replay_stops_before_model_preparation_if_formal_banks_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(p1, "DESTINATION", tmp_path)
    with pytest.raises(ValueError, match="admitted MetaDrive P1 physical banks"):
        p1.run(1)
    assert not (tmp_path / "replay").exists()
