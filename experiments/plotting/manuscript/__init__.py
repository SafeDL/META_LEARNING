"""IEEE top-journal publication figure suite for manifold_transfer results."""

__all__ = (
    "FIGURES_DIR",
    "AUDITS_DIR",
)

from experiments.protocol import ROOT

FIGURES_DIR = ROOT / "figures" / "manuscript"
AUDITS_DIR = ROOT / "results" / "manifold_transfer" / "figures"
