"""Unified IEEE Transactions palette, typography, bar helpers, and export guard."""

from __future__ import annotations

import json
from string import ascii_lowercase
from typing import Any, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from experiments.plotting.export import finish
from experiments.plotting.manuscript import AUDITS_DIR, FIGURES_DIR
from experiments.plotting.style import STYLE, WIDTH, plt

# Low-saturation, high-clarity, unified-family IEEE Transactions palette.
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
LIGHT_CTRL = "#AEB9C6"
WARN_CORAL = "#C67D78"
ACCENT_GOLD = "#C49A3A"

METHOD_STYLE: dict[str, dict[str, Any]] = {
    "manifold": {"label": "Ours", "color": HERO_CRIMSON, "ls": "-", "marker": "o", "lw": 1.8, "ms": 4.2, "zorder": 6},
    "log_nat_tilt": {"label": "Ours (log-nat-tilt)", "color": HERO_NAVY, "ls": "-", "marker": "s", "lw": 1.8, "ms": 4.0, "zorder": 7},
    "lazy_nystrom": {"label": "Ours (Lazy-Nyström)", "color": HERO_NAVY, "ls": "--", "marker": "s", "lw": 1.4, "ms": 3.8, "zorder": 5},
    "lazy_stride": {"label": "Ours (Lazy-Stride)", "color": HERO_STEEL, "ls": "-.", "marker": "D", "lw": 1.3, "ms": 3.5, "zorder": 4},
    "nystrom_laplace": {"label": "Ours (Nyström)", "color": "#7696B5", "ls": ":", "marker": "^", "lw": 1.3, "ms": 3.5, "zorder": 4},
    "huang_bo_rf": {"label": "Huang-BO-RF", "color": TEAL_ADS, "ls": "--", "marker": "^", "lw": 1.35, "ms": 3.8, "zorder": 4},
    "atslg": {"label": "ATSLG", "color": OCHRE_ADS, "ls": "-.", "marker": "v", "lw": 1.35, "ms": 3.8, "zorder": 4},
    "hyperbo": {"label": "HyperBO", "color": INDIGO_BO, "ls": ":", "marker": "D", "lw": 1.4, "ms": 3.5, "zorder": 4},
    "rgpe_mean": {"label": "RGPE-Mean", "color": PLUM_BO, "ls": (0, (4, 1.5, 1, 1.5)), "marker": "X", "lw": 1.25, "ms": 3.8, "zorder": 3},
    "scenario_fuzz": {"label": "ScenarioFuzz", "color": TERRA_ADS, "ls": (0, (2, 1.5)), "marker": "P", "lw": 1.2, "ms": 3.6, "zorder": 3},
    "sdc_scissor": {"label": "SDC-Scissor", "color": TEAL_ADS, "ls": "--", "marker": "^", "lw": 1.3, "ms": 3.6, "zorder": 3},
    "spectre": {"label": "SPECTRE", "color": OCHRE_ADS, "ls": "-.", "marker": "v", "lw": 1.3, "ms": 3.6, "zorder": 3},
    "detour": {"label": "DETOUR", "color": TERRA_ADS, "ls": ":", "marker": "P", "lw": 1.25, "ms": 3.6, "zorder": 3},
    "birchler": {"label": "Birchler", "color": SLATE_CTRL, "ls": (0, (3, 1.5)), "marker": "d", "lw": 1.2, "ms": 3.4, "zorder": 2},
    "gp50": {"label": "GP50", "color": SLATE_CTRL, "ls": (0, (5, 2)), "marker": "d", "lw": 1.2, "ms": 3.4, "zorder": 2},
    "strict": {"label": "Strict", "color": GRAY_CTRL, "ls": (0, (1.5, 1.5)), "marker": "+", "lw": 1.15, "ms": 4.2, "zorder": 2},
    "flat_uniform": {"label": "Flat-Uniform", "color": WARN_CORAL, "ls": (0, (3, 1.5)), "marker": "s", "lw": 1.35, "ms": 3.5, "zorder": 4},
    "exposure": {"label": r"Naive $w\cdot\hat{p}$", "color": WARN_CORAL, "ls": (0, (2, 1.2)), "marker": "x", "lw": 1.25, "ms": 3.8, "zorder": 3},
    "pooled": {"label": "Pooled GP", "color": LIGHT_CTRL, "ls": ":", "marker": ".", "lw": 1.1, "ms": 3.5, "zorder": 2},
    "static": {"label": "Static", "color": LIGHT_CTRL, "ls": "--", "marker": ".", "lw": 1.0, "ms": 3.0, "zorder": 1},
    "random": {"label": "Random", "color": "#CBD5E1", "ls": "-.", "marker": ".", "lw": 1.0, "ms": 3.0, "zorder": 1},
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
    import re

    hits: list[str] = []
    for tok in FORBIDDEN_TOKENS:
        if tok in ("_hist", "_round", "_inter"):
            if re.search(rf"{re.escape(tok)}(?![a-z])", text):
                hits.append(tok)
        elif tok in text:
            hits.append(tok)
    return hits


def apply_ieee_style() -> None:
    """Apply crisp, comfortably readable IEEE Transactions double-column serif styling."""
    plt.rcParams.update(STYLE)
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.1,
            "legend.fontsize": 7.3,
            "axes.linewidth": 0.68,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.50,
            "axes.axisbelow": True,
        }
    )


def panel_header(ax: Axes, index: int, title: str, *, dy: float = 5.5) -> None:
    """Draw bold lowercase panel tag and concise title at a fixed point offset."""
    ax.annotate(
        ascii_lowercase[index],
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0.0, dy),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontweight="bold",
        fontsize=9.6,
        color=INK,
        annotation_clip=False,
    )
    ax.annotate(
        title,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(11.0, dy),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.3,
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


def format_signed(val: float, fmt: str = ".3f") -> str:
    """Format a numeric annotation with explicit Unicode minus sign and no -0.000."""
    text = f"{val:+{fmt}}"
    if text in ("+0", "-0", "+0.0", "-0.0", "+0.00", "-0.00", "+0.000", "-0.000"):
        return text[1:]
    return text.replace("-", "−")


def _auto_ylim(
    ax: Axes,
    lows: Sequence[float],
    highs: Sequence[float],
    *,
    top_pad: float = 0.24,
    bottom_pad: float = 0.20,
    include_zero: bool = True,
) -> tuple[float, float]:
    lo = min(lows)
    hi = max(highs)
    if include_zero:
        lo = min(lo, 0.0)
        hi = max(hi, 0.0)
    span = max(hi - lo, 1e-6)
    ylo = lo - (bottom_pad * span if lo < 0.0 else 0.04 * span)
    yhi = hi + (top_pad * span if hi > 0.0 else 0.04 * span)
    ax.set_ylim(ylo, yhi)
    return ylo, yhi


def draw_grouped_interval_bars(
    ax: Axes,
    categories: Sequence[str],
    series: Sequence[dict[str, Any]],
    *,
    ylabel: str,
    fmt: str = ".3f",
    show_values: bool = True,
    value_fontsize: float = 6.2,
    group_width: float = 0.78,
    capsize: float = 1.9,
    hatch_negative: bool = False,
    top_pad: float = 0.28,
    bottom_pad: float = 0.24,
    xlabel_fontsize: float = 6.8,
    ylim: tuple[float, float] | None = None,
    stagger_close_pairs: bool = False,
) -> None:
    """Draw vertical grouped bars with 95% CI error bars and non-overlapping labels."""
    n_cat = len(categories)
    n_ser = len(series)
    x = np.arange(n_cat, dtype=float)
    bar_w = group_width / n_ser
    all_lows: list[float] = []
    all_highs: list[float] = []

    for s_idx, spec in enumerate(series):
        vals = np.asarray(spec["values"], dtype=float)
        ci_lo = np.asarray(spec["ci_lo"], dtype=float)
        ci_hi = np.asarray(spec["ci_hi"], dtype=float)
        offsets = x - group_width / 2.0 + (s_idx + 0.5) * bar_w
        yerr = np.vstack([np.maximum(0.0, vals - ci_lo), np.maximum(0.0, ci_hi - vals)])
        color = spec["color"]

        if hatch_negative:
            for j in range(n_cat):
                hatch = "///" if vals[j] < 0 else None
                ax.bar(
                    offsets[j],
                    vals[j],
                    width=bar_w * 0.90,
                    color=color,
                    edgecolor="white",
                    linewidth=0.45,
                    hatch=hatch,
                    zorder=3,
                )
        else:
            ax.bar(
                offsets,
                vals,
                width=bar_w * 0.90,
                color=color,
                edgecolor="white",
                linewidth=0.45,
                zorder=3,
            )

        ax.errorbar(
            offsets,
            vals,
            yerr=yerr,
            fmt="none",
            ecolor=INK,
            elinewidth=0.75,
            capsize=capsize,
            capthick=0.70,
            zorder=4,
        )
        all_lows.extend(np.minimum(vals, ci_lo).tolist())
        all_highs.extend(np.maximum(vals, ci_hi).tolist())

    if ylim is not None:
        ylo, yhi = ylim
        ax.set_ylim(ylo, yhi)
    else:
        ylo, yhi = _auto_ylim(ax, all_lows, all_highs, top_pad=top_pad, bottom_pad=bottom_pad)

    pad = 0.028 * (yhi - ylo)
    if show_values:
        if stagger_close_pairs and n_ser == 2:
            s0, s1 = series[0], series[1]
            off0 = x - group_width / 2.0 + 0.5 * bar_w
            off1 = x - group_width / 2.0 + 1.5 * bar_w
            for j in range(n_cat):
                v0, hi0, lo0 = float(s0["values"][j]), float(s0["ci_hi"][j]), float(s0["ci_lo"][j])
                v1, hi1, lo1 = float(s1["values"][j]), float(s1["ci_hi"][j]), float(s1["ci_lo"][j])
                y0 = max(v0, hi0) + pad if v0 >= 0.0 else min(v0, lo0) - pad
                y1 = max(v1, hi1) + pad if v1 >= 0.0 else min(v1, lo1) - pad
                if abs(y0 - y1) < 0.085 * (yhi - ylo):
                    # Lift whichever label is already higher so paired 3-decimal numbers never kiss.
                    if y1 >= y0:
                        y1 = y0 + 0.085 * (yhi - ylo)
                    else:
                        y0 = y1 + 0.085 * (yhi - ylo)
                ax.text(off0[j] - 0.04, y0, format_signed(v0, fmt), ha="center", va="bottom" if v0 >= 0 else "top", fontsize=value_fontsize, color=INK, zorder=5)
                ax.text(off1[j] + 0.04, y1, format_signed(v1, fmt), ha="center", va="bottom" if v1 >= 0 else "top", fontsize=value_fontsize, color=INK, zorder=5)
        else:
            for s_idx, spec in enumerate(series):
                vals = np.asarray(spec["values"], dtype=float)
                ci_lo = np.asarray(spec["ci_lo"], dtype=float)
                ci_hi = np.asarray(spec["ci_hi"], dtype=float)
                offsets = x - group_width / 2.0 + (s_idx + 0.5) * bar_w
                for j in range(n_cat):
                    v = float(vals[j])
                    label = format_signed(v, fmt)
                    if v >= 0.0:
                        y_txt = max(v, float(ci_hi[j])) + pad
                        va = "bottom"
                    else:
                        y_txt = min(v, float(ci_lo[j])) - pad
                        va = "top"
                    ax.text(
                        offsets[j],
                        y_txt,
                        label,
                        ha="center",
                        va=va,
                        fontsize=value_fontsize,
                        color=INK,
                        zorder=5,
                    )

    style_value_axis(ax, zero_line=True)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=xlabel_fontsize)
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.55, n_cat - 0.45)


def draw_single_interval_bars(
    ax: Axes,
    categories: Sequence[str],
    values: Sequence[float],
    ci_lo: Sequence[float],
    ci_hi: Sequence[float],
    colors: Sequence[str],
    *,
    ylabel: str,
    fmt: str = ".3f",
    width: float = 0.62,
    value_fontsize: float = 6.2,
    hatch_negative: bool = False,
    top_pad: float = 0.28,
    bottom_pad: float = 0.26,
    xlabel_fontsize: float = 6.7,
    ylim: tuple[float, float] | None = None,
    capsize: float = 2.0,
) -> None:
    """Draw single-series vertical bars with 95% CI error bars."""
    n = len(categories)
    x = np.arange(n, dtype=float)
    vals = np.asarray(values, dtype=float)
    lo = np.asarray(ci_lo, dtype=float)
    hi = np.asarray(ci_hi, dtype=float)
    yerr = np.vstack([np.maximum(0.0, vals - lo), np.maximum(0.0, hi - vals)])

    for i in range(n):
        hatch = "///" if (hatch_negative and vals[i] < 0) else None
        ax.bar(x[i], vals[i], width=width, color=colors[i], edgecolor="white", linewidth=0.45, hatch=hatch, zorder=3)

    ax.errorbar(
        x,
        vals,
        yerr=yerr,
        fmt="none",
        ecolor=INK,
        elinewidth=0.80,
        capsize=capsize,
        capthick=0.72,
        zorder=4,
    )

    if ylim is not None:
        ylo, yhi = ylim
        ax.set_ylim(ylo, yhi)
    else:
        ylo, yhi = _auto_ylim(
            ax,
            np.minimum(vals, lo).tolist(),
            np.maximum(vals, hi).tolist(),
            top_pad=top_pad,
            bottom_pad=bottom_pad,
        )

    pad = 0.032 * (yhi - ylo)
    for i in range(n):
        v = float(vals[i])
        if v >= 0.0:
            y_txt = max(v, float(hi[i])) + pad
            va = "bottom"
        else:
            y_txt = min(v, float(lo[i])) - pad
            va = "top"
        ax.text(x[i], y_txt, format_signed(v, fmt), ha="center", va=va, fontsize=value_fontsize, color=INK, zorder=5)

    style_value_axis(ax, zero_line=True)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=xlabel_fontsize)
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.55, n - 0.45)


def check_forbidden_text(payload: Any, label: str) -> None:
    """Reject any internal/forbidden terminology inside plotted source data."""
    serialized = json.dumps(payload, ensure_ascii=False)
    hits = _find_forbidden_hits(serialized)
    if hits:
        raise ValueError(f"Forbidden terminology in {label}: {hits}")


def check_figure_text_tokens(fig: Figure, label: str) -> None:
    """Reject any internal/forbidden terminology on rendered matplotlib text."""
    from experiments.plotting.export import visible_text

    chunks = [art.get_text() for art in visible_text(fig) if art.get_visible() and art.get_text().strip()]
    joined = "\n".join(chunks)
    hits = _find_forbidden_hits(joined)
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
) -> tuple[Any, dict[str, Any]]:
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

    AUDITS_DIR.mkdir(parents=True, exist_ok=True)
    data_path = AUDITS_DIR / f"{name}_data.json"
    data_path.write_text(json.dumps(source_data, ensure_ascii=False, indent=2), encoding="utf-8")

    # Pass handles=() so export.finish keeps our tuned fig.legend while still auditing it.
    png_path = finish(fig, axes, name, handles=(), figures=FIGURES_DIR, audits=AUDITS_DIR)
    audit = json.loads((AUDITS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return png_path, audit
