"""CLI entry point to render all 11 non-Panda3D IEEE top-journal manuscript figures."""

from __future__ import annotations

from experiments.plotting.manuscript import AUDITS_DIR, FIGURES_DIR
from experiments.plotting.manuscript.framework import draw_framework_overview
from experiments.plotting.manuscript.highway_replays import draw_highway_collision_scenes
from experiments.plotting.manuscript.naturalistic_overview import (
    draw_naturalistic_datasets_and_results,
)
from experiments.plotting.manuscript.rich_profiles import (
    draw_distribution_and_radar_profiles,
)
from experiments.plotting.manuscript.rq_main import (
    draw_rq1_discovery_and_efficiency,
    draw_rq2_cross_platform_regression,
)
from experiments.plotting.manuscript.rq_mechanism import (
    draw_rq3_ablations_and_contest,
    draw_rq4_dilution_and_mismatch,
)
from experiments.plotting.manuscript.rq_realism import (
    draw_rq5_naturalistic_exposure,
    draw_rq5_robustness_and_highdim,
)
from experiments.plotting.manuscript.rq_visuals import (
    draw_parameter_space_transfer_grid,
)

BUILDERS = (
    ("framework_overview", draw_framework_overview),
    ("rq1_discovery_and_efficiency", draw_rq1_discovery_and_efficiency),
    ("rq2_cross_platform_regression", draw_rq2_cross_platform_regression),
    ("rq3_ablations_and_contest", draw_rq3_ablations_and_contest),
    ("rq4_dilution_and_mismatch", draw_rq4_dilution_and_mismatch),
    ("rq5_naturalistic_exposure", draw_rq5_naturalistic_exposure),
    ("rq5_robustness_and_highdim", draw_rq5_robustness_and_highdim),
    ("parameter_space_transfer_grid", draw_parameter_space_transfer_grid),
    ("naturalistic_datasets_and_results", draw_naturalistic_datasets_and_results),
    ("distribution_and_radar_profiles", draw_distribution_and_radar_profiles),
    ("highway_collision_scenes", draw_highway_collision_scenes),
)


def main() -> None:
    """Render all 11 manuscript figures as 300 dpi PNGs and verify zero PDF/SVG output."""
    for name, builder in BUILDERS:
        png_path, audit = builder()
        raster = audit["raster"]
        col = audit["collision_audit"]
        ali = audit["alignment"]
        print(
            f"[OK] {name}: {png_path.name} | {raster['size_px'][0]}x{raster['size_px'][1]}px "
            f"@ {raster['dpi']} dpi | align={ali['verdict']} ({ali['compared_edges']} edges) "
            f"| text={col['verdict']} (n={col['text_labels']}, min={col['minimum_font_pt']:.2f}pt)"
        )

    for folder in (FIGURES_DIR, AUDITS_DIR):
        pdfs = list(folder.glob("*.pdf"))
        svgs = list(folder.glob("*.svg"))
        if pdfs or svgs:
            raise RuntimeError(f"Unexpected non-PNG exports in {folder}: {pdfs + svgs}")


if __name__ == "__main__":
    main()
