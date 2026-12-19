"""Render all 16 quantitative manuscript figures."""

from experiments.plotting.style import STYLE, plt
from experiments.storage import read_json

from .common import REGIONAL_SOURCE, RESULTS, report
from .diagnostics import (
    draw_ablation,
    draw_case,
    draw_coverage_attribution,
    draw_reactive_traffic_and_scaling,
    draw_weight_and_nll_evolution,
)
from .discovery import draw_discovery, draw_external, draw_regions, load_discovery_curves
from .prediction import draw_prediction_highway, draw_prediction_metadrive
from .regression import draw_regression


def run():
    hw, hw_curves = load_discovery_curves("highway")
    md, md_curves = load_discovery_curves("metadrive")
    regions = read_json(REGIONAL_SOURCE)
    paths = []
    with plt.rc_context(STYLE):
        paths.append(draw_discovery(hw, hw_curves, hw["scenes"], "highway_discovery"))
        paths.append(draw_discovery(md, md_curves, md["scenes"], "metadrive_discovery", per_panel_ylim=True))
        for scene in md["scenes"]:
            paths.append(draw_discovery(md, md_curves, [scene], f"metadrive_{scene}", per_panel_ylim=True))
        paths.extend((
            draw_external(
                hw,
                read_json(RESULTS / "comparative_evaluation/metadrive/sensitivity.json"),
                read_json(RESULTS / "rgpe/highway.json"),
                read_json(RESULTS / "rgpe/metadrive.json"),
            ),
            draw_regions(),
            draw_prediction_highway(),
            draw_prediction_metadrive(),
            draw_ablation(hw, report("metadrive")),
            draw_weight_and_nll_evolution(),
            draw_regression(read_json(RESULTS / "fixed_suite_regression/paired_results.json")),
            draw_case(read_json(RESULTS / "manuscript_evidence/online_mc_case_trajectory.json"), regions),
            draw_reactive_traffic_and_scaling(
                read_json(RESULTS / "supplement/reactive_traffic/paired_results.json"),
                read_json(RESULTS / "supplement/diagnostics/source_count.json"),
                read_json(RESULTS / "supplement/diagnostics/implicit_evidence.json"),
            ),
            draw_coverage_attribution(read_json(RESULTS / "supplement/diagnostics/coverage_attribution.json")),
        ))
    return paths


if __name__ == "__main__":
    run()
