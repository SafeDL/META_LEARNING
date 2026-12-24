"""Synthetic checks for K=0 ranking, leakage, and ADS-balanced sensitivity statistics."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.comparisons.evaluation import metadrive_sensitivity as ms
from experiments.storage import read_json, write_json


def static_pair():
    candidates = [SimpleNamespace(scenario_id=name) for name in ("z", "x", "a", "b")]
    common = {"platform": "metadrive", "scene": "s", "target": "t", "seed": 11,
              "bank": {"blocks": ["b"]}, "budget": 3, "initial": [1]}
    expected = {"model_sha256": "M", "prior_identity": "Unified-Base K=0", "history": {"h": "H"}}
    probabilities = [0.8, 0.1, 0.8 - 4e-13, 0.2]
    order = [1, 2, 0]
    saved = {"specification": {**expected, **common},
             "result": {"target_feedback_updates": False, "fixed_order": order, "selected_indices": order,
                        "queries": [{"index": i, "conditioning_queries": 0, "prequery_probability": probabilities[i]}
                                    for i in order]}}
    reference = {"specification": {**common, "mode": "joint", "experiment": "prediction",
                                   "source_model": "V", "target_model": "V"},
                 "result": {"selected_indices": [1, 0, 3], "prediction_snapshots": [
                     {"paid_queries": 0, "observed_indices": [], "probabilities": probabilities}]}}
    return saved, reference, candidates, expected


def test_static_uses_shared_unpaid_scores_with_id_tiebreak():
    saved, reference, candidates, expected = static_pair()
    ms.verify_static(saved, reference, candidates, expected, "V")
    for key, wrong in (("fixed_order", [1, 0, 2]), ("target_feedback_updates", True)):
        with pytest.raises(ValueError, match="fixed K=0"):
            ms.verify_static({**saved, "result": {**saved["result"], key: wrong}}, reference, candidates, expected, "V")
    saved["result"]["queries"][1]["prequery_probability"] = 0.79
    with pytest.raises(ValueError, match="probabilities"):
        ms.verify_static(saved, reference, candidates, expected, "V")
    reference["result"]["selected_indices"] = [0, 1, 3]
    with pytest.raises(ValueError, match="prefix"):
        ms.verify_static(saved, reference, candidates, expected, "V")


def test_subsets_preserve_ads_weight_and_pairing():
    targets = ("ccppo_round", "di_drive_macro_dqn", "shielded_policy", "target_linear_mpc", "md_idm_policy", ms.md.AIM)
    scenes = ("ramp_merge", "roundabout_yield", "unsignalized_intersection", ms.md.CURVE)
    values = np.zeros((6, 4, 5, len(ms.METHODS), 6))
    values[..., 0, :] = 1 + np.arange(24).reshape(6, 4, 1, 1) + np.arange(5)[None, None, :, None]
    values[..., 3:, 2:] = np.nan  # discovery-only comparators
    counts = {f"{s}/{t}": 0 if (t, s) in ms.ZERO else 1000 if (t, s) in ms.ALL_COLLISION else 7
              for t in targets for s in scenes}
    for a, t in enumerate(targets):
        for s, scene in enumerate(scenes):
            if (t, scene) in ms.ZERO:
                values[a, s, :, :, -1] = np.nan
    cohorts, excluded = ms.sensitivity(values, targets, scenes, counts, 576, replicates=256)
    assert [cohorts[k]["tasks"] for k in ("full", "without_zero_collisions", "without_all_collisions",
                                          "without_high_out_of_road", "clean")] == [24, 21, 23, 23, 19]
    assert len(excluded) == 5
    clean = cohorts["clean"]
    assert clean["seed_runs"] == 95 and sum(clean["topologies_per_ads"].values()) == 19
    keep = np.array([[f"{s}/{t}" not in excluded for s in scenes] for t in targets])
    own = values[..., 0, 0].mean(axis=2)
    ads = np.array([row[valid].mean() for row, valid in zip(own, keep, strict=True)])
    draws = np.random.default_rng(1301).integers(0, 6, size=(256, 6))
    interval = np.quantile(ads[draws].mean(axis=1), (0.025, 0.975))
    comparison = clean["comparisons"][ms.stage2.TARGET]
    assert comparison["ours_minus_comparator"][0] == pytest.approx(ads.mean())
    assert comparison["ours_minus_comparator"][0] != pytest.approx(own[keep].mean())
    np.testing.assert_allclose([comparison[k][0] for k in ("ci_low", "ci_high")], interval)
    assert comparison["valid_ads"][0] == 6
    assert cohorts["full"]["comparisons"][ms.stage2.TARGET]["valid_seed_runs"][-1] == 105
    assert clean["comparisons"]["random"]["valid_seed_runs"][-1] == 0
    assert np.isnan(clean["comparisons"]["random"]["ours_minus_comparator"][-1])
    with pytest.raises(ValueError, match="physical audit"):
        ms.sensitivity(values, targets, scenes, counts, 575, replicates=1)


def test_registered_report_replaces_only_original_static_rows(tmp_path, monkeypatch):
    targets = ("ccppo_round", "di_drive_macro_dqn", "shielded_policy", "target_linear_mpc", "md_idm_policy", ms.md.AIM)
    scenes = (*ms.ev.SCENES["metadrive"], ms.md.CURVE)
    values = np.zeros((6, 4, 5, len(ms.stage2.METHODS), 6))
    static = ms.stage2.METHODS.index("static_prior")
    values[..., 0, :2] = 3
    values[..., static, :2] = 1
    counts = {f"{s}/{t}": 0 if (t, s) in ms.ZERO else 1000 if (t, s) in ms.ALL_COLLISION else 7
              for t in targets for s in scenes}
    report = {"complete": True, "missing": [], "targets": targets, "scenes": scenes, "seeds": ms.ev.SEEDS,
              "receipts": [{"file": str(i)} for i in range(1680)], "methods": ms.stage2.METHODS,
              "metrics": ms.stage2.METRICS, "native_collisions_per_1000": counts, "task_metrics": values.tolist()}
    monkeypatch.setattr(ms.md, "OUT", tmp_path / "metadrive_extension")
    monkeypatch.setattr(ms, "OUT", tmp_path / "comparative_evaluation/metadrive")
    monkeypatch.setattr(ms.ev.md, "ROOT", tmp_path / "native")
    monkeypatch.setattr(ms.ev, "metadrive_design", lambda: ({}, "H"))
    monkeypatch.setattr(ms.ev, "admitted_profiles", lambda *args: targets[:-1])
    write_json(ms.md.OUT / "paired_results.json", report)
    t, s = ms.OUT_OF_ROAD
    write_json(ms.ev.md.ROOT / "physical/audit.json", {"design_sha256": "H", "rows": [
        {"scene": s, "profile": t, "records": 1000, "collisions": 7, "out_of_road": 576}]})

    def replace(matrix, *_):
        matrix[:, :3, :, ms.METHODS.index("static_prior"), :2] = 2
        return [{"from_stage2": s == 3} for s in range(4) for _ in range(30)]

    monkeypatch.setattr(ms, "replace_static", replace)
    ms.main()
    saved = read_json(ms.OUT / "sensitivity.json")
    assert len(saved["static_receipts"]) == 120
    assert len(saved["cohorts"]["clean"]["comparisons"]) == 8
    assert saved["cohorts"]["full"]["comparisons"]["static_prior"]["ours_minus_comparator"][0] == 1.25
    original = saved["static_prior_original_topologies"]
    assert original["legacy"]["comparisons"]["static_prior"]["ours_minus_comparator"][0] == 2
    assert original["unified"]["comparisons"]["static_prior"]["ours_minus_comparator"][0] == 1
    assert (ms.OUT / "sensitivity.md").is_file()
    with pytest.raises(ValueError, match="completed"):
        ms.stage2_matrix({**report, "complete": False}, targets, scenes)
