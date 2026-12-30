"""CLI entry point to render the manuscript figures that do not require Panda3D."""

from __future__ import annotations

from experiments.plotting.manuscript import AUDITS_DIR, FIGURES_DIR, SUPPLEMENT_DIR
from experiments.plotting.manuscript.ablations_mismatch import (
    draw_ablations_and_contest,
    draw_dilution_and_mismatch,
)
from experiments.plotting.manuscript.acquisition import draw_acquisition_tradeoff
from experiments.plotting.manuscript.case_discovery import draw_case_discovery
from experiments.plotting.manuscript.closed_loop_evaluation_tasks import (
    draw_closed_loop_evaluation_tasks,
)
from experiments.plotting.manuscript.discovery_performance import draw_discovery_and_efficiency
from experiments.plotting.manuscript.discovery_regression import draw_cross_platform_regression
from experiments.plotting.manuscript.feedback_transfer import draw_feedback_transfer
from experiments.plotting.manuscript.framework import draw_framework_overview
from experiments.plotting.manuscript.naturalistic_overview import (
    draw_naturalistic_datasets_and_results,
)
from experiments.plotting.manuscript.naturalistic_robustness import (
    draw_naturalistic_exposure,
    draw_robustness_and_highdim,
)
from experiments.plotting.manuscript.rich_profiles import (
    draw_distribution_and_radar_profiles,
)
from experiments.plotting.manuscript.transfer_surfaces import (
    draw_parameter_space_transfer_grid,
)

BUILDERS = (
    ("framework_overview", draw_framework_overview),
    ("closed_loop_evaluation_tasks", draw_closed_loop_evaluation_tasks),
    ("discovery_and_efficiency", draw_discovery_and_efficiency),
    ("parameter_space_transfer_grid", draw_parameter_space_transfer_grid),
    ("ablations_and_contest", draw_ablations_and_contest),
    ("dilution_and_mismatch", draw_dilution_and_mismatch),
    ("acquisition_tradeoff", draw_acquisition_tradeoff),
    ("cross_platform_regression", draw_cross_platform_regression),
    ("naturalistic_datasets_and_results", draw_naturalistic_datasets_and_results),
    ("naturalistic_exposure", draw_naturalistic_exposure),
    ("robustness_and_highdim", draw_robustness_and_highdim),
    ("distribution_and_radar_profiles", draw_distribution_and_radar_profiles),
    ("case_discovery", draw_case_discovery),
    ("feedback_transfer", draw_feedback_transfer),
)


def main() -> None:
    """Render the manuscript figures as 300 dpi PNGs and verify zero PDF/SVG output."""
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

    for folder in (FIGURES_DIR, SUPPLEMENT_DIR, AUDITS_DIR):
        pdfs = list(folder.glob("*.pdf"))
        svgs = list(folder.glob("*.svg"))
        if pdfs or svgs:
            raise RuntimeError(f"Unexpected non-PNG exports in {folder}: {pdfs + svgs}")


if __name__ == "__main__":
    main()
