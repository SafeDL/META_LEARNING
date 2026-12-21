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
