"""Paths for paper reports. Raw results stay beside their frozen inputs."""

from pathlib import Path

TOPICS = {
    "discovery": (
        "benchmark_summary",
        "paired",
        "platform_b_expansion",
        "cold_start",
        "controlled_timing",
    ),
    "regression": (
        "metadrive_regression",
        "regression_recent",
        "regression_scaling",
        "regression_novelty",
        "lazy_nystrom_scaling",
    ),
    "mechanisms": (
        "ablations",
        "platform_b_ablations",
        "mechanism_calibration",
        "antihijack",
        "contest",
        "route_screen",
        "upgrade_contest",
    ),
    "robustness": (
        "mismatch",
        "mismatch_gating",
        "dilution_stress",
        "noise_robustness",
        "high_dim_stress",
    ),
    "naturalistic": (
        "naturalistic_exposure",
        "exposure_tilt",
        "naturalistic_gmm_benchmark",
        "standard_benchmark",
    ),
}
_FOLDERS = {name: Path("results/reports") / topic for topic, names in TOPICS.items() for name in names}


def report_path(name: str) -> Path:
    return _FOLDERS[name] / f"{name}.md"
