"""Contract checks for the active IEEE top-journal manuscript figures, GIF suite, and code READMEs."""

from __future__ import annotations

import json

from PIL import Image

from experiments.plotting.manuscript import AUDITS_DIR, FIGURES_DIR
from experiments.plotting.manuscript.theme import _find_forbidden_hits
from experiments.protocol import ROOT

AUDITED_FIGURES = (
    "framework_overview",
    "rq1_discovery_and_efficiency",
    "rq2_cross_platform_regression",
    "rq3_ablations_and_contest",
    "rq4_dilution_and_mismatch",
    "rq5_naturalistic_exposure",
    "rq5_robustness_and_highdim",
    "parameter_space_transfer_grid",
    "naturalistic_datasets_and_results",
    "naturalistic_simulator_executions",
    "distribution_and_radar_profiles",
    "metadrive_collision_scenes",
    "highway_collision_scenes",
)
EXPECTED_MANUSCRIPT_PNGS = {f"{n}.png" for n in AUDITED_FIGURES}
EXPECTED_SHOWCASE_GIFS = {
    "ramp_merge.gif",
    "unsignalized_intersection.gif",
    "highway_weaving.gif",
    "unprotected_left_turn.gif",
    "multi_lane_roundabout.gif",
}
EXPECTED_TASK_GIF_COUNTS = {
    "ramp_merge": 5,
    "unsignalized_intersection": 8,
    "highway_weaving": 5,
    "unprotected_left_turn": 8,
}


def test_manuscript_ieee_figures_contract() -> None:
    """Verify all 13 active PNGs, 300 dpi, >=6 pt readable fonts, PASS audits, zero PDFs, and 26+5 GIFs."""
    assert not (ROOT / "figures/low_rate").exists(), "Legacy figures/low_rate/ should be removed"
    assert not (FIGURES_DIR / "benchmark_gain_matrix.png").exists(), "Forbidden matrix figure must not exist"
    assert list(FIGURES_DIR.glob("*.pdf")) == []
    assert list(AUDITS_DIR.glob("*.pdf")) == []
    assert list(FIGURES_DIR.glob("*.svg")) == []
    assert list(AUDITS_DIR.glob("*.svg")) == []

    actual_pngs = {p.name for p in FIGURES_DIR.glob("*.png")}
    assert actual_pngs == EXPECTED_MANUSCRIPT_PNGS, f"Unexpected PNG roster: {sorted(actual_pngs)}"

    gif_dir = ROOT / "figures/scene_replays/metadrive"
    actual_top_gifs = {p.name for p in gif_dir.glob("*.gif")}
    assert actual_top_gifs == EXPECTED_SHOWCASE_GIFS, f"Unexpected top MetaDrive GIFs: {sorted(actual_top_gifs)}"

    total_task_gifs = 0
    for folder, expected_count in EXPECTED_TASK_GIF_COUNTS.items():
        sub_gifs = sorted((gif_dir / folder).glob("*.gif"))
        assert len(sub_gifs) == expected_count, f"{folder}: expected {expected_count} GIFs, got {len(sub_gifs)}"
        for gp in sub_gifs:
            assert gp.stat().st_size > 10_000, f"Suspiciously small GIF: {gp}"
            assert _find_forbidden_hits(f"{folder}/{gp.name}") == []
        total_task_gifs += len(sub_gifs)
    assert total_task_gifs == 26

    catalog_path = AUDITS_DIR / "metadrive_replay_catalog.json"
    assert catalog_path.exists(), f"Missing catalog: {catalog_path}"
    raw_catalog = catalog_path.read_text(encoding="utf-8")
    assert _find_forbidden_hits(raw_catalog) == []
    catalog = json.loads(raw_catalog)
    assert catalog["total_task_gifs"] == 26
    assert len(catalog["tasks"]) == 26
    for entry in catalog["tasks"]:
        assert (gif_dir / entry["gif"]).exists(), f"Missing task GIF listed in catalog: {entry['gif']}"

    for name in AUDITED_FIGURES:
        png_path = FIGURES_DIR / f"{name}.png"
        audit_path = AUDITS_DIR / f"{name}.json"
        data_path = AUDITS_DIR / f"{name}_data.json"
        assert png_path.exists(), f"Missing PNG: {png_path}"
        assert audit_path.exists(), f"Missing audit JSON: {audit_path}"
        assert data_path.exists(), f"Missing source data JSON: {data_path}"

        with Image.open(png_path) as image:
            assert image.format == "PNG"
            assert image.size[0] == 2160, f"Unexpected width for {name}: {image.size}"
            assert all(abs(dpi - 300) <= 0.1 for dpi in image.info["dpi"])

        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        assert audit["export_contract"] == "300 dpi PNG"
        assert audit["alignment"]["verdict"] == "PASS"
        assert audit["collision_audit"]["verdict"] == "PASS"
        assert audit["collision_audit"]["minimum_font_pt"] >= 6.0, f"{name} min font < 6.0 pt"

        raw_data = data_path.read_text(encoding="utf-8")
        json.loads(raw_data)
        hits = _find_forbidden_hits(raw_data)
        assert hits == [], f"Forbidden tokens in {data_path.name}: {hits}"


def test_code_readmes_terminology_clean() -> None:
    """Verify code-directory READMEs contain zero forbidden legacy terms or non-standard case names."""
    for sub in ("controllers", "experiments", "figures", "simulator", "testing_methods", "tests"):
        for rm in sorted((ROOT / sub).rglob("README.md")):
            hits = _find_forbidden_hits(rm.read_text(encoding="utf-8"))
            assert hits == [], f"Forbidden tokens in {rm.relative_to(ROOT)}: {hits}"


def test_naturalistic_gmm_replays_contract() -> None:
    """Match the six native clips to the public catalog and verify the original 10 Hz clock."""
    expected = {
        "highD_LVD.gif": ("highD LVD", "SSSS"),
        "highD_CutIn.gif": ("highD Cut-In", "SSSS"),
        "exiD_Merging.gif": ("exiD Merging", "SrS"),
        "inD_SCP.gif": ("inD SCP", "SX"),
        "inD_LTAP_OD.gif": ("inD LTAP-OD", "SX"),
        "rounD_Roundabout.gif": ("rounD Roundabout", "O"),
    }
    root = ROOT / "figures/scene_replays/metadrive"
    clips = root / "naturalistic_gmm"
    assert {p.name for p in clips.glob("*.gif")} == set(expected)
    raw = (AUDITS_DIR / "naturalistic_gmm_replay_catalog.json").read_text(encoding="utf-8")
    assert _find_forbidden_hits(raw) == []
    catalog = json.loads(raw)
    tasks = catalog["tasks"]
    assert catalog["total_task_gifs"] == len(tasks) == 6
    assert catalog["method"] == "Ours" and catalog["seed"] == 11 and catalog["prefix"] == 20
    assert {task["gif"] for task in tasks} == {f"naturalistic_gmm/{name}" for name in expected}
    for task in tasks:
        path = root / task["gif"]
        assert path.is_file() and path.stat().st_size > 10 * 1024
        assert _find_forbidden_hits(task["gif"]) == []
        assert (task["scene"], task["map"]) == expected[path.name]
        assert task["ads"] in {"CBF-QP", "Frenet-Lattice", "IDM-MD", "COptiDICE",
                               "Macro-DQN", "CCPPO", "CL-PPO", "PPO-MD"}
        assert task["seed"] == 11 and 20 < task["paid_query"] <= 180
        assert 0 <= task["case_index"] < 1200 and task["steering_flip_rate"] == 0
        with Image.open(path) as gif:
            assert gif.format == "GIF" and gif.is_animated
            assert gif.n_frames == task["frames"] == round(task["collision_time_s"] * 10) + 1
            for i in range(gif.n_frames):
                gif.seek(i)
                assert gif.info["duration"] == (500 if i == gif.n_frames - 1 else 100)


def test_naturalistic_execution_curves_match_catalog() -> None:
    """Each star must coincide with one new hit in the corresponding seed-11 ledger."""
    plate = json.loads((AUDITS_DIR / "naturalistic_simulator_executions_data.json").read_text(encoding="utf-8"))
    catalog = json.loads((AUDITS_DIR / "naturalistic_gmm_replay_catalog.json").read_text(encoding="utf-8"))
    assert plate["K"] == list(range(1, 181))
    assert [c["map"] for c in plate["cases"]] == ["SSSS", "SrS", "SX", "O"]
    for case in plate["cases"]:
        record, = [task for task in catalog["tasks"] if task["gif"] == case["gif"]]
        assert record.items() <= case.items()
        curves = case["R(K)"]
        assert set(curves) == {"Ours", "HyperBO", "Huang-BO-RF", "Random"}
        for values in curves.values():
            assert len(values) == 180 and values[:20] == curves["Ours"][:20]
            assert values == sorted(values) and 0 <= values[0] <= values[-1] <= 1
        k = record["paid_query"]
        gain = curves["Ours"][k - 1] - curves["Ours"][k - 2]
        assert abs(gain * case["pool_collisions"] - 1) < 1e-12
