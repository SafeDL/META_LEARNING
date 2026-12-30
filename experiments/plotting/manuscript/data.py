"""Read-only data loading and direction-checked paired-contrast helpers."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from experiments.plotting.manuscript import RESULTS_DIR
from experiments.storage import read_json


@lru_cache(maxsize=32)
def load_result(filename: str) -> dict[str, Any]:
    """Cache reports shared by multiple manuscript figures."""
    return read_json(RESULTS_DIR / filename)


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
