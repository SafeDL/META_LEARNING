"""Shared manuscript palette, typography, labels, and export checks."""

from __future__ import annotations

import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from string import ascii_lowercase
from typing import Any, Sequence

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from experiments.plotting.export import finish, visible_text
from experiments.plotting.manuscript import AUDITS_DIR, FIGURES_DIR, SUPPLEMENT_DIR
from experiments.plotting.style import STYLE, WIDTH, plt
from experiments.storage import write_json

INK = "#1F2937"
GRID_COLOR = "#E2E8F0"
ZERO_COLOR = "#526071"
MUTED_BG = "#F5F7FA"
CARD_EDGE = "#CBD5E1"

HERO_CRIMSON = "#9B3B48"
HERO_NAVY = "#2C4D6E"
HERO_STEEL = "#4D7398"
TEAL_ADS = "#3F7A74"
OCHRE_ADS = "#B3844C"
TERRA_ADS = "#9B6F58"
INDIGO_BO = "#6486A8"
PLUM_BO = "#77668A"
SLATE_CTRL = "#667587"
GRAY_CTRL = "#8B98A8"
ACCENT_GOLD = "#C49A3A"

METHOD_STYLE = {
    "manifold": dict(label="Ours", color=HERO_CRIMSON, ls="-", marker="o", zorder=6),
    "huang_bo_rf": dict(label="Huang-BO-RF", color=TEAL_ADS, ls="--", marker="^", zorder=4),
    "atslg": dict(label="ATSLG", color=OCHRE_ADS, ls="-.", marker="v", zorder=4),
    "hyperbo": dict(label="HyperBO", color=INDIGO_BO, ls=":", marker="D", zorder=4),
    "strict": dict(label="Strict", color=GRAY_CTRL, ls=(0, (1.5, 1.5)), marker="+", zorder=2),
    "random": dict(label="Random", color=SLATE_CTRL, ls="-.", zorder=1),
    "lazy_nystrom": dict(color=HERO_NAVY),
    "rgpe_mean": dict(color=PLUM_BO),
    "sdc_scissor": dict(color=TEAL_ADS),
    "spectre": dict(color=OCHRE_ADS),
    "detour": dict(color=TERRA_ADS),
    "birchler": dict(color=SLATE_CTRL),
    "gp50": dict(color=SLATE_CTRL),
}

FORBIDDEN_TOKENS = (
    "HRT-JF",
    "target_",
    "md_",
    "_hist",
    "_round",
    "_inter",
    "坐标",
    "Risk-UCB",
    "joint_feedback",
    "Waymo",
    "MMRHP",
    "HIL",
)


def _find_forbidden_hits(text: str) -> list[str]:
    hits: list[str] = []
    for tok in FORBIDDEN_TOKENS:
        if tok in ("_hist", "_round", "_inter"):
            if re.search(rf"{re.escape(tok)}(?![a-z])", text):
                hits.append(tok)
        elif tok in text:
            hits.append(tok)
    return hits


def apply_ieee_style(*, printed_width_mm: float | None = None) -> None:
    """Apply crisp, comfortably readable IEEE Transactions double-column serif styling."""
    plt.rcParams.update(STYLE)
    # Keep the tick labels at about 7 pt at the final Word insert width.
    scale = (WIDTH * 25.4 / printed_width_mm) if printed_width_mm else 1.0
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelsize": 8.2 * scale,
            "xtick.labelsize": 7.0 * scale,
            "ytick.labelsize": 7.1 * scale,
            "legend.fontsize": 7.3 * scale,
            "axes.linewidth": 0.68,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.50,
            "axes.axisbelow": True,
        }
    )


def panel_header(ax: Axes, index: int, title: str, *, dy: float = 5.5) -> None:
    """Draw bold lowercase panel tag and concise title at a fixed point offset."""
    scale = plt.rcParams["axes.labelsize"] / 8.2
    ax.annotate(
        ascii_lowercase[index],
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0.0, dy),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontweight="bold",
        fontsize=9.6 * scale,
        color=INK,
        annotation_clip=False,
    )
    ax.annotate(
        title,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(11.0 * scale, dy),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.3 * scale,
        color=INK,
        annotation_clip=False,
    )


def style_value_axis(ax: Axes, *, zero_line: bool = True) -> None:
    """Apply subtle horizontal dashed grid and optional zero reference line."""
    ax.yaxis.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.45, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    if zero_line:
        ax.axhline(0.0, color=ZERO_COLOR, linewidth=0.72, zorder=1)


def format_count(value: float, *, signed: bool = False) -> str:
    """Round mean counts and differences half up, including ties such as 80.625."""
    rounded = Decimal(str(round(value, 10))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    prefix = "+" if signed and rounded > 0 else ""
    return prefix + f"{rounded:,}".replace("-", "−")


def format_signed(val: float, fmt: str) -> str:
    """Format a numeric annotation with explicit Unicode minus sign and no -0.000."""
    text = f"{val:+{fmt}}"
    if text in ("+0", "-0", "+0.0", "-0.0", "+0.00", "-0.00", "+0.000", "-0.000"):
        return text[1:]
    return text.replace("-", "−")


def check_forbidden_text(payload: Any, label: str) -> None:
    """Reject any internal/forbidden terminology inside plotted source data."""
    serialized = json.dumps(payload, ensure_ascii=False)
    hits = _find_forbidden_hits(serialized)
    if hits:
        raise ValueError(f"Forbidden terminology in {label}: {hits}")


def check_figure_text_tokens(fig: Figure, label: str) -> None:
    """Reject any internal/forbidden terminology on rendered matplotlib text."""
    labels = (art.get_text() for art in visible_text(fig) if art.get_visible())
    hits = _find_forbidden_hits("\n".join(labels))
    if hits:
        raise ValueError(f"Forbidden terminology rendered on {label}: {hits}")


def save_manuscript_figure(
    fig: Figure,
    axes: Sequence[Axes],
    name: str,
    source_data: dict[str, Any],
    handles: Sequence[Any] = (),
    *,
    ncol: int | None = None,
    legend_y: float = 0.012,
    legend_fontsize: float = 7.1,
    columnspacing: float = 1.15,
    handlelength: float = 1.8,
    supplement: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Persist source JSON, validate terminology, and export 300 dpi PNG + audit JSON."""
    check_forbidden_text(source_data, name)
    if handles:
        fig.legend(
            handles=list(handles),
            loc="lower center",
            bbox_to_anchor=(0.5, legend_y),
            ncol=ncol or len(handles),
            frameon=False,
            fontsize=legend_fontsize,
            handlelength=handlelength,
            columnspacing=columnspacing,
            handletextpad=0.45,
            borderaxespad=0.0,
        )
    check_figure_text_tokens(fig, name)

    write_json(AUDITS_DIR / f"{name}_data.json", source_data)
    folder = SUPPLEMENT_DIR if supplement else FIGURES_DIR
    return finish(fig, axes, name, figures=folder, audits=AUDITS_DIR)
