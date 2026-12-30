"""Input and output directories for manuscript figures and replays."""

from experiments.protocol import ROOT

__all__ = ("RESULTS_DIR", "AUDITS_DIR", "FIGURES_DIR", "SUPPLEMENT_DIR")

RESULTS_DIR = ROOT / "results" / "manifold_transfer"
AUDITS_DIR = RESULTS_DIR / "figure_data"
FIGURES_DIR = ROOT / "figures" / "manuscript"
SUPPLEMENT_DIR = ROOT / "figures" / "supplementary"
