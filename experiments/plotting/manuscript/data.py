"""Read-only data loading and direction-checked paired-contrast helpers."""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from experiments.protocol import ROOT

RESULTS_DIR = ROOT / "results" / "manifold_transfer"


@lru_cache(maxsize=32)
def load_result(filename: str) -> dict[str, Any]:
    """Load a verified JSON or JSON.GZ report from results/manifold_transfer."""
    path: Path = RESULTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing result artifact: {path}")
    if path.suffix == ".gz":
        raw = gzip.decompress(path.read_bytes()).decode("utf-8")
        return json.loads(raw)
    return json.loads(path.read_text(encoding="utf-8"))


def extract_paired(
    group: dict[str, Any],
    comparison: str,
    metric: str,
    *,
    invert: bool = False,
) -> dict[str, Any]:
    """Extract a paired ADS-block contrast and verify ours - reference == estimate."""
    if comparison not in group:
        raise KeyError(f"Missing comparison {comparison!r}; available: {sorted(group.keys())}")
    entry = group[comparison][metric]
    est = float(entry["estimate"])
    lo, hi = float(entry["interval"][0]), float(entry["interval"][1])
    ours = float(entry["ours"])
    ref = float(entry["reference"])
    if not np.isclose(ours - ref, est, rtol=1e-6, atol=1e-8):
        raise ValueError(
            f"Sign/value mismatch for {comparison}/{metric}: "
            f"ours({ours}) - ref({ref}) = {ours - ref} != estimate({est})"
        )
    if invert:
        est, lo, hi = -est, -hi, -lo
    return {
        "estimate": est,
        "ci_lo": lo,
        "ci_hi": hi,
        "ours": ours,
        "reference": ref,
        "wtl": list(entry.get("wtl", [])),
        "tasks": int(entry.get("tasks", 0)),
        "n_ads": int(entry.get("n_ads", 0)),
        "inverted": invert,
    }


def aggregate_exposure_risk_curves(
    et_data: dict[str, Any],
    methods: tuple[str, ...],
    budgets: tuple[int, ...] = (20, 50, 100, 150, 180),
) -> dict[str, list[float]]:
    """Compute ADS-block equal-weighted mean Risk@k / risk_total across tasks.

    Follows INVARIANTS Rule 12: average seeds within each (ads, scene) task,
    average tasks within each ADS block, then average equally across ADS blocks.
    Note: stops at budget 180 because Platform B tasks have budget=180 while
    Platform A tasks have budget=200.
    """
    rows = et_data["rows"]
    curves: dict[str, list[float]] = {}
    for method in methods:
        series: list[float] = []
        for k in budgets:
            by_ads_task: dict[str, dict[str, list[float]]] = {}
            for row in rows:
                m = row["methods"][method]
                total = float(m["risk_total"])
                if total <= 0.0:
                    continue
                val = float(m[f"risk{k}"]) / total
                ads = row["ads"]
                scene = row["scene"]
                by_ads_task.setdefault(ads, {}).setdefault(scene, []).append(val)
            ads_means = [
                float(np.mean([float(np.mean(vals)) for vals in scenes.values()]))
                for scenes in by_ads_task.values()
            ]
            series.append(float(np.mean(ads_means)))
        curves[method] = series
    return curves
