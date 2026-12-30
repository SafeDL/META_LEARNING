"""Typography and physical dimensions for manuscript figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

__all__ = ("REPLAY_FRAME_SIZE", "STYLE", "WIDTH", "plt")
WIDTH = 7.2  # 183 mm, double-column artwork
REPLAY_FRAME_SIZE = (1920, 1080)
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.top": False, "ytick.right": False,
    "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "xtick.major.width": 0.55, "ytick.major.width": 0.55,
}
