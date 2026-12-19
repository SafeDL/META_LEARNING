"""Phase S sampling, physical admission and gate boundary tests."""

from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from .metadrive_scenes import load_scene_routes
from .pilot import load_blacklist
from .sparse_pilot import PILOT_SEEDS, ROSTER, assess_scene, legacy_keys, verify_actors
from .sparse_scenes import (
    ACTIVE_SCENES,
    SCENES,
    W2B,
    highway_scenario,
    normalized,
    passes_prefilter,
    physical_key,
    rollout_coordinate,
    sample_coordinates,
    support_geometry,
)


@pytest.mark.parametrize("scene", SCENES)
def test_pilot_is_stratified_and_disjoint(scene):
    spec = SCENES[scene]
    routes = load_scene_routes(spec.base) if spec.platform == "metadrive" else None
    excluded = legacy_keys(scene, load_blacklist())
    coordinates = sample_coordinates(scene, 200, PILOT_SEEDS[scene], excluded, routes)
    keys = {physical_key(scene, c) for c in coordinates}
    assert len(keys) == 200
    assert not keys & excluded
    assert all(passes_prefilter(scene, c, routes) for c in coordinates)
    x = normalized(scene, coordinates)
    assert np.all((0 <= x) & (x <= 1))
    if spec.strata != (None,):
        assert max(Counter(c[0] for c in coordinates).values()) - min(Counter(c[0] for c in coordinates).values()) <= 1
    if routes:
        for c in coordinates:
            variant, _, d_traffic, _, _ = rollout_coordinate(c)
            assert 14 <= d_traffic <= routes[variant].traffic_conflict_m - 4


def test_history_hit_is_inside_its_own_support():
    x = np.array([[0., 0.], [0.1, 0.], [1., 1.]])
    _, _, outside = support_geometry(x, x[:2])
    assert outside.tolist() == [False, False, True]


def test_s1_strict_limits_and_four_ads():
    scene = W2B
    coords = sample_coordinates(scene, 200, PILOT_SEEDS[scene])
    history, targets = ROSTER["highway"]

    def rows(hit, early=(), offroad=()):
        return [{"coordinate": c, "collision": i in hit,
                 "first_collision_s": (1.0 if i in early else 1.05) if i in hit else None,
                 "noncollision_offroad": i in offroad} for i, c in enumerate(coords)]

    records = {a: rows({0, 1, 2}) if rank < 2 else rows(set()) for rank, a in enumerate(history)}
    records.update({a: rows(set(range(100, 122))) for a in targets[:4]})
    records.update({a: rows(set()) for a in targets[4:]})
    assert assess_scene(scene, coords, records)["passed"]
    records[targets[0]] = rows(set(range(100, 140)))
    assert assess_scene(scene, coords, records)["ads"][targets[0]]["checks"]["sparse_collision_window"]
    records[targets[0]] = rows(set(range(100, 141)))
    assert not assess_scene(scene, coords, records)["ads"][targets[0]]["checks"]["sparse_collision_window"]
    records[targets[0]] = rows(set(range(100, 122)), early=set(range(100, 104)), offroad=set(range(10)))
    failed = assess_scene(scene, coords, records)
    assert not failed["passed"]
    assert not failed["ads"][targets[0]]["checks"]["early_collision_limit"]
    assert not failed["ads"][targets[0]]["checks"]["noncollision_offroad_limit"]


@pytest.mark.parametrize("side", ("left", "right"))
def test_open_gap_uses_two_rear_vehicles_and_no_obstacle(side):
    from .highway_scenes import InteractiveCollisionWorld, build_initial_states

    scenario = highway_scenario(W2B, (side, 32.0, 26.0, 16.0, 24.0, 25.0, 34.0), "open_gap")
    initial = build_initial_states(scenario)
    expected = {actor.actor_id: (actor.x, actor.y, actor.speed) for actor in initial[1:]}
    assert set(expected) == {"lead", "adj_front", "adj_rear", "other_rear"}
    assert expected["other_rear"] == (70.0, 8.0 if side == "left" else 0.0, 34.0)
    assert passes_prefilter(W2B, (side, 32.0, 26.0, 16.0, 24.0, 25.0, 34.0))
    world = InteractiveCollisionWorld(scenario)
    try:
        world.reset()
        native = {name: (*vehicle.position, vehicle.speed) for name, vehicle in world.actors.items()}
        assert native == {**expected, "ego": (100.0, 4.0, 32.0)}
    finally:
        world.close()


def test_registered_actors_have_distinct_identities():
    for identities in verify_actors().values():
        assert len(set(identities.values())) == len(identities)


def test_w1_gate_reproduces_after_retired_pilot_cleanup(tmp_path, monkeypatch):
    from . import sparse_pilot as pilot

    expected = pilot.read_json(pilot.GATE)
    design = pilot.read_json(pilot.DESIGN)
    rows = pilot.read_w1_pilot(design["coordinates"][pilot.W1])
    monkeypatch.setattr(pilot, "OUTPUT", tmp_path)
    monkeypatch.setattr(pilot, "GATE", tmp_path / "gate_s1.json")
    pilot.write_json(pilot.GATE, expected)
    assert pilot.publish_gate(design, rows) == expected


@pytest.mark.parametrize("scene", SCENES)
def test_public_features_match_pilot_coordinates(scene):
    from .sparse_benchmark import public_candidates

    spec = SCENES[scene]
    routes = load_scene_routes(spec.base) if spec.platform == "metadrive" else None
    coords = sample_coordinates(scene, 12, 1127, routes=routes)
    domain, cases = public_candidates(scene, coords, "target")
    assert np.array_equal(domain.features(cases), normalized(scene, coords))


def test_s2_endpoints_and_registered_gate():
    from .sparse_benchmark import METHODS, gate_checks, score

    truth = np.zeros(220, dtype=bool)
    truth[[5, 100, 150, 190]] = True
    outside = np.arange(220) >= 100
    result = score(list(range(180)), truth, outside, np.arange(220)[:, None] / 220, 0.01)
    assert result["r100"] == 0.25
    assert result["r_uu100"] == 0.0
    assert result["r180"] == 0.75
    assert result["r_uu180"] == pytest.approx(2 / 3)
    assert result["q50"] == 101
    assert result["q80"] is None
    assert result["component_coverage"] == 0.75
    assert result["recall_curve"][180] == result["r180"]
    assert result["uu_recall_curve"][100] == result["r_uu100"]
    effects = {a: {m: {"mean": 0.02, "low": 0.01, "high": 0.03}
                   for m in ("r100", "r180", "r_uu180")} for a in METHODS}
    ku_effects, uu_effects = deepcopy(effects), deepcopy(effects)
    assert all(gate_checks(effects, ku_effects, uu_effects, 1e-13, True).values())
    ku_effects["target_only_50"]["r180"]["low"] = 0.0
    uu_effects["pooled_gp"]["r_uu180"]["mean"] = 0.0
    uu_effects["rgpe_mean"]["r180"]["mean"] = None
    effects["without_rss_joint"]["r100"]["mean"] = 0.0
    checks = gate_checks(effects, ku_effects, uu_effects, 1e-12, True)
    assert {k for k, v in checks.items() if not v} == {
        "ledger_audit", "known_unknown_target_only_50_r180", "unknown_unknown_pooled_gp_r_uu180",
        "unknown_unknown_rgpe_mean_r180",
    }
    effects["without_rss_joint"]["r180"]["mean"] = -0.01
    assert not gate_checks(effects, ku_effects, uu_effects, 0, False)["all_rss_r100_or_r180"]


def test_confirmation_registers_disjoint_w1_banks(tmp_path, monkeypatch):
    from experiments.storage import write_json

    from . import sparse_benchmark as benchmark

    roster = {scene: {"history": list(ROSTER["highway"][0]), "target": list(ROSTER["highway"][1][:6])}
              for scene in ACTIVE_SCENES}
    excluded = {scene: sample_coordinates(scene, 200, PILOT_SEEDS[scene]) for scene in ACTIVE_SCENES}
    gate = tmp_path / "gate_s1.json"
    blacklist = tmp_path / "pilot_blacklist.json"
    write_json(gate, {"passed": True, "frozen": roster})
    write_json(blacklist, {"phase_s_physical_keys": excluded})
    monkeypatch.setattr(benchmark, "OUTPUT", tmp_path)
    monkeypatch.setattr(benchmark, "BANKS", tmp_path / "banks")
    monkeypatch.setattr(benchmark, "GATE", gate)
    monkeypatch.setattr(benchmark, "BLACKLIST", blacklist)
    collected = []

    def record(root, designs, agents, workers):
        collected.append((root.name, set(agents), workers))
        return {"executions": sum(len(points) * len(agents[scene]) for scene, points in designs.items())}

    monkeypatch.setattr(benchmark, "collect", record)
    gate_data = {"passed": True, "frozen": roster}
    result = benchmark.prepare_banks(gate_data, 3)
    assert collected == [(split, set(ACTIVE_SCENES), 3) for split in ("history", "target")]
    assert len(roster) == 1
    assert result["physical_executions"] == 10400
    for scene, rows in result["design"].items():
        history, target = (set(map(tuple, rows[k])) for k in ("history", "target"))
        assert len(history) == 800 and len(target) == 1200
        assert not history & target
        assert not (history | target) & set(excluded[scene])
    assert benchmark.prepare_banks(gate_data, 3) == result


def test_s2_render_uses_manuscript_export(tmp_path):
    from .sparse_benchmark import BUDGET, CONFIRM_SEEDS, METHODS, render_curves, render_uu_diagnostics

    values = (np.arange(BUDGET + 1) // 15).tolist()
    curves = {arm: {region: {stat: values for stat in ("low", "mean", "high")}
                    for region in ("inside", "outside")} for arm in METHODS}
    render_curves(curves, figures=tmp_path / "figures", audits=tmp_path / "audits")
    assert (tmp_path / "figures" / "discovery.png").is_file()
    assert (tmp_path / "audits" / "discovery.json").is_file()
    recall = np.linspace(0, 1, BUDGET + 1).tolist()
    row = {"recall_curve": recall, "uu_recall_curve": recall, "w_raw_prequery": recall[:-1]}
    tasks = [{"target": name, "seeds": {str(seed): {arm: row for arm in METHODS} for seed in CONFIRM_SEEDS}}
             for name in ("target_ppo", "online_mc_ppo", "decision_transformer")]
    render_uu_diagnostics(tasks, figures=tmp_path / "figures", audits=tmp_path / "audits")
    assert (tmp_path / "figures" / "unknown_unknown_by_ads.png").is_file()
    assert (tmp_path / "audits" / "unknown_unknown_by_ads.json").is_file()


@pytest.mark.parametrize("method", ("static_prior", "escape_ucb", "without_rss_joint", "target_only_50", "pooled_gp", "rgpe_mean"))
def test_trial_process_transport_and_cache_audit(tmp_path, monkeypatch, method):
    from dataclasses import replace

    import torch

    from experiments.storage import read_json, write_json

    from . import sparse_benchmark as benchmark

    monkeypatch.setattr(benchmark, "OUTPUT", tmp_path)
    monkeypatch.setattr(benchmark, "BANKS", tmp_path / "banks")
    monkeypatch.setattr(benchmark, "BUDGET", 12)
    monkeypatch.setattr(benchmark, "WARMUP", 4)
    monkeypatch.setattr(benchmark, "TRAINING", replace(benchmark.TRAINING, steps=4, historical_context=6))
    if method == "pooled_gp" and not torch.cuda.is_available():
        pytest.skip("Pooled GP uses the registered CUDA device")
    scene = "wide_occluded_cutout_corridor"
    coords = sample_coordinates(scene, 20, 1139)
    rows = [{"coordinate": c, "collision": i % 3 == 0,
             "first_collision_s": 3.0 if i % 3 == 0 else None,
             "min_clearance": 0.0, "min_ttc": None, "rss_margin": float(i) / 20 - 0.5, "wall_s": 0.2}
            for i, c in enumerate(coords)]
    write_json(benchmark.bank_file(scene, "target", "synthetic"), rows)
    history = ["source_a", "source_b"]
    history_coords = sample_coordinates(scene, 20, 2413, excluded=set(coords))
    for ads in history:
        write_json(benchmark.bank_file(scene, "history", ads),
                   [{**r, "coordinate": c} for r, c in zip(rows, history_coords, strict=True)])
    _, target_cases = benchmark.public_candidates(scene, coords, "target")
    torch.set_num_threads(1)
    trained = benchmark.history_inputs(scene, history, history_coords, target_cases)
    args = (scene, "synthetic", method, 11, coords, history, trained)
    path = benchmark.evaluate_one(*args)
    assert benchmark.evaluate_one(*args) == path
    receipt = read_json(path)
    assert receipt["audit_error"] < 1e-12
    assert receipt["result"]["selected_indices"][:4] == receipt["specification"]["initial"]
    receipt["result"]["queries"][0]["feedback"]["collision"] ^= True
    write_json(path, receipt)
    with pytest.raises(ValueError, match="differs from its native response"):
        benchmark.evaluate_one(*args)
