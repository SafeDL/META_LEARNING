"""Framework overview schematic: 3-stage transfer, shift recovery, and plug-in extensions."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from experiments.plotting.manuscript.data import load_result
from experiments.plotting.manuscript.theme import (
    CARD_EDGE,
    HERO_CRIMSON,
    HERO_NAVY,
    HERO_STEEL,
    INK,
    MUTED_BG,
    OCHRE_ADS,
    TEAL_ADS,
    apply_ieee_style,
    panel_header,
    save_manuscript_figure,
)
from experiments.plotting.style import WIDTH, plt

SHIFT_CMAP = LinearSegmentedColormap.from_list(
    "ieee_shift", [HERO_STEEL, "#9AB5CE", "#F5F7FA", "#DEC0C4", HERO_CRIMSON]
)


def _card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str,
    ec: str,
    lw: float = 0.85,
    radius: float = 0.018,
    zorder: int = 2,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)


def _flow_arrow(ax, x0: float, y0: float, x1: float, y1: float, color: str = INK, *, lw: float = 1.05, rad: float = 0.0) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>,head_length=4.0,head_width=2.4",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            linewidth=lw,
            mutation_scale=1.0,
            zorder=4,
        )
    )


def _gauss_2d(xx, yy, cx, cy, sx, sy):
    return np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))


def draw_framework_overview():
    """Draw 3-panel IEEE framework schematic grounded in live result metrics."""
    apply_ieee_style()
    ln = load_result("lazy_nystrom_scaling.json.gz")
    mr = load_result("metadrive_regression.json.gz")
    et = load_result("exposure_tilt.json.gz")
    beta_star = float(et["beta"])

    a_batch_speedup = (
        sum(r["methods"]["manifold"]["wall_s"] for r in ln["rows"])
        / sum(r["methods"]["lazy_nystrom"]["wall_s"] for r in ln["rows"])
    )
    a_ctrl_speedup = (
        sum(r["methods"]["manifold"]["wall_s"] for r in ln["controlled"])
        / sum(r["methods"]["lazy_nystrom"]["wall_s"] for r in ln["controlled"])
    )
    b_ctrl_speedup = (
        sum(r["methods"]["manifold"]["wall_s"] for r in mr["controlled"])
        / sum(r["methods"]["lazy_nystrom"]["wall_s"] for r in mr["controlled"])
    )

    fig = plt.figure(figsize=(WIDTH, 4.65))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.03,
        right=0.985,
        top=0.925,
        bottom=0.095,
        height_ratios=[1.22, 1.0],
        width_ratios=[1.05, 1.0],
        hspace=0.30,
        wspace=0.08,
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    # Panel a: Three-stage transfer architecture
    panel_header(ax_a, 0, "Three-stage historical risk-manifold transfer architecture", dy=5.0)
    ax_a.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=[], yticks=[])
    ax_a.axis("off")

    # Stage 1 box
    _card(ax_a, 0.008, 0.24, 0.295, 0.70, fc="#F8FAFC", ec=HERO_NAVY, lw=0.95)
    _card(ax_a, 0.008, 0.80, 0.295, 0.14, fc=HERO_NAVY, ec=HERO_NAVY, lw=0.0, radius=0.014)
    ax_a.text(0.155, 0.87, "Stage 1 · Offline Risk Manifold", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    ax_a.text(0.155, 0.69, "M historical ADS archives", ha="center", va="center", fontsize=6.9, fontweight="bold", color=INK)
    ax_a.text(0.155, 0.585, "Disjoint concrete test cases\n(x, binary yₘ, margin sₘ)", ha="center", va="center", fontsize=6.55, color="#334155", linespacing=1.28)
    _card(ax_a, 0.024, 0.30, 0.263, 0.19, fc="white", ec=CARD_EDGE, lw=0.7, radius=0.012)
    ax_a.text(0.155, 0.395, "Shared map φ(x) + dual heads\n→ (μₘ(x), σₘ²(x))  [0 target calls]", ha="center", va="center", fontsize=6.4, color=INK, linespacing=1.28)

    # Stage 2 box
    _card(ax_a, 0.352, 0.24, 0.298, 0.70, fc="#FAF5F6", ec=HERO_CRIMSON, lw=1.0)
    _card(ax_a, 0.352, 0.80, 0.298, 0.14, fc=HERO_CRIMSON, ec=HERO_CRIMSON, lw=0.0, radius=0.014)
    ax_a.text(0.501, 0.87, "Stage 2 · Online Binary Gate", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    ax_a.text(0.501, 0.69, "Symmetric prior (1/2, 1/4, 1/4)", ha="center", va="center", fontsize=6.8, fontweight="bold", color=INK)
    _card(ax_a, 0.366, 0.48, 0.086, 0.145, fc="white", ec=HERO_NAVY, lw=0.65, radius=0.01)
    ax_a.text(0.409, 0.552, "Hist.\n1/2", ha="center", va="center", fontsize=6.35, color=HERO_NAVY, linespacing=1.16)
    _card(ax_a, 0.458, 0.48, 0.086, 0.145, fc="white", ec=TEAL_ADS, lw=0.65, radius=0.01)
    ax_a.text(0.501, 0.552, "Zero\n1/4", ha="center", va="center", fontsize=6.35, color=TEAL_ADS, linespacing=1.16)
    _card(ax_a, 0.550, 0.48, 0.086, 0.145, fc="white", ec=OCHRE_ADS, lw=0.65, radius=0.01)
    ax_a.text(0.593, 0.552, "Local GP\n1/4", ha="center", va="center", fontsize=6.35, color=OCHRE_ADS, linespacing=1.16)
    _card(ax_a, 0.368, 0.295, 0.266, 0.145, fc="white", ec=CARD_EDGE, lw=0.7, radius=0.012)
    ax_a.text(0.501, 0.367, "Pure-binary marginal likelihood\nAnti-dilution: O(ln(M + 2))", ha="center", va="center", fontsize=6.35, color=INK, linespacing=1.24)

    # Stage 3 box
    _card(ax_a, 0.699, 0.24, 0.293, 0.70, fc="#F8FAFC", ec=HERO_STEEL, lw=0.95)
    _card(ax_a, 0.699, 0.80, 0.293, 0.14, fc=HERO_STEEL, ec=HERO_STEEL, lw=0.0, radius=0.014)
    ax_a.text(0.845, 0.87, "Stage 3 · Latent Acquisition", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    ax_a.text(0.845, 0.69, "Prior-nugget decoupling", ha="center", va="center", fontsize=6.9, fontweight="bold", color=INK)
    ax_a.text(0.845, 0.565, "Separate irreducible prior variance\nfrom reducible observation " + r"$\sigma_{\mathrm{red}}^2(x)$", ha="center", va="center", fontsize=6.5, color="#334155", linespacing=1.26)
    _card(ax_a, 0.715, 0.30, 0.261, 0.19, fc="white", ec=CARD_EDGE, lw=0.7, radius=0.012)
    ax_a.text(0.845, 0.395, r"Select $x^* = \arg\max(\mu_{\mathrm{mix}} + \kappa\sigma_{\mathrm{red}})$" + "\nStrictly disjoint candidate pool", ha="center", va="center", fontsize=6.4, color=INK, linespacing=1.28)

    # Forward arrows between stages
    _flow_arrow(ax_a, 0.306, 0.58, 0.349, 0.58, HERO_NAVY, lw=1.2)
    _flow_arrow(ax_a, 0.653, 0.58, 0.696, 0.58, HERO_CRIMSON, lw=1.2)

    # Bottom isolated ledger feedback strip
    _card(ax_a, 0.352, 0.03, 0.640, 0.135, fc=MUTED_BG, ec="#94A3B8", lw=0.75, radius=0.014)
    ax_a.text(
        0.672,
        0.097,
        "Isolated one-way query ledger: reveal native binary outcome yₜ only after selection xₜ",
        ha="center",
        va="center",
        fontsize=6.6,
        color=INK,
        fontweight="bold",
    )
    _flow_arrow(ax_a, 0.845, 0.238, 0.845, 0.168, HERO_STEEL, lw=1.05)
    _flow_arrow(ax_a, 0.501, 0.168, 0.501, 0.238, HERO_CRIMSON, lw=1.05)

    # Disjointness badge under Stage 1
    _card(ax_a, 0.008, 0.03, 0.295, 0.135, fc="#F1F5F9", ec=CARD_EDGE, lw=0.7, radius=0.014)
    ax_a.text(
        0.155,
        0.097,
        "Same functional & logical scenario\nZero concrete-case overlap",
        ha="center",
        va="center",
        fontsize=6.35,
        color="#334155",
        linespacing=1.2,
    )

    # Panel b: Conceptual shift & adaptive recovery field
    panel_header(ax_b, 1, "Failure-manifold shift & adaptive recovery", dy=5.0)
    xg = np.linspace(0.0, 1.0, 180)
    yg = np.linspace(0.0, 1.0, 130)
    xx, yy = np.meshgrid(xg, yg)
    field = 0.52 * _gauss_2d(xx, yy, 0.27, 0.56, 0.12, 0.11) + 0.88 * _gauss_2d(xx, yy, 0.75, 0.36, 0.14, 0.15)
    levels = np.linspace(-0.35, 0.95, 11)
    ax_b.contourf(xx, yy, field, levels=levels, cmap=SHIFT_CMAP, alpha=0.88, extend="both")

    theta = np.linspace(0, 2 * np.pi, 160)
    # Historical prior center (dashed navy)
    ax_b.plot(0.31 + 0.20 * np.cos(theta), 0.62 + 0.18 * np.sin(theta), color=HERO_NAVY, ls=":", lw=1.2)
    # Target true failure islands (dashed slate)
    ax_b.plot(0.27 + 0.14 * np.cos(theta), 0.56 + 0.13 * np.sin(theta), color=INK, ls="--", lw=1.1)
    ax_b.plot(0.75 + 0.16 * np.cos(theta), 0.36 + 0.18 * np.sin(theta), color=INK, ls="--", lw=1.1)

    ax_b.text(0.31, 0.82, "Historical\nsupport", ha="center", va="bottom", fontsize=6.5, color=HERO_NAVY, fontweight="bold", linespacing=1.14)
    ax_b.text(0.75, 0.58, "Shifted target\nfailure region", ha="center", va="bottom", fontsize=6.5, color=INK, fontweight="bold", linespacing=1.14)

    hits = np.array([(0.26, 0.56), (0.33, 0.55), (0.71, 0.38), (0.83, 0.33), (0.75, 0.22)])
    miss = np.array([(0.50, 0.54), (0.58, 0.62)])
    ax_b.scatter(hits[:, 0], hits[:, 1], s=24, color=HERO_CRIMSON, edgecolor="white", linewidth=0.65, zorder=5)
    ax_b.scatter(miss[:, 0], miss[:, 1], s=21, color=HERO_NAVY, edgecolor="white", linewidth=0.65, zorder=5)
    _flow_arrow(ax_b, 0.36, 0.55, 0.67, 0.39, INK, lw=0.95, rad=-0.16)
    ax_b.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=[], yticks=[])
    ax_b.set_xlabel("Parameter axis 1 (conceptual)", fontsize=7.5, labelpad=2.5)
    ax_b.set_ylabel("Parameter axis 2 (conceptual)", fontsize=7.5, labelpad=2.5)
    for sp in ax_b.spines.values():
        sp.set_visible(True)
        sp.set_color("#94A3B8")
        sp.set_linewidth(0.65)

    # Panel c: Zero-refit plug-in operational extensions
    panel_header(ax_c, 2, "Zero-refit plug-in operational extensions", dy=5.0)
    ax_c.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=[], yticks=[])
    ax_c.axis("off")

    # Extension 1: Naturalistic exposure tilt
    _card(ax_c, 0.015, 0.535, 0.97, 0.42, fc="#F8FAFC", ec=HERO_NAVY, lw=0.9)
    _card(ax_c, 0.015, 0.810, 0.97, 0.145, fc=HERO_NAVY, ec=HERO_NAVY, lw=0.0, radius=0.014)
    ax_c.text(0.50, 0.882, "Extension 1 · Log-Exposure Tilt (RQ5)", ha="center", va="center", color="white", fontsize=7.25, fontweight="bold")
    ax_c.text(
        0.50,
        0.672,
        r"Score $= \mu_{\mathrm{mix}} + \kappa\sigma_{\mathrm{red}} + \beta^*\log p_{\mathrm{nat}}(x)$," + f"  β* = {beta_star:.2f}\n"
        "Calibrated strictly on 96-fold historical LOO\n"
        "Uses highD / exiD / inD / rounD KDE density",
        ha="center",
        va="center",
        fontsize=6.65,
        color=INK,
        linespacing=1.34,
    )

    # Extension 2: Lazy-Nyström large-budget acceleration
    _card(ax_c, 0.015, 0.045, 0.97, 0.42, fc="#F8FAFC", ec=TEAL_ADS, lw=0.9)
    _card(ax_c, 0.015, 0.320, 0.97, 0.145, fc=TEAL_ADS, ec=TEAL_ADS, lw=0.0, radius=0.014)
    ax_c.text(0.50, 0.392, "Extension 2 · Lazy-Nyström Scaling (RQ2, N > 200)", ha="center", va="center", color="white", fontsize=7.25, fontweight="bold")
    ax_c.text(
        0.50,
        0.182,
        f"Frozen Stage 1–2 posteriors; low-rank Laplace update\n"
        f"Serial speedup: {a_ctrl_speedup:.2f}× (Platform A), {b_ctrl_speedup:.2f}× (Platform B)\n"
        f"Batch speedup: {a_batch_speedup:.2f}× on 18 real-weight tasks",
        ha="center",
        va="center",
        fontsize=6.55,
        color=INK,
        linespacing=1.32,
    )

    handles = [
        Line2D([], [], color=HERO_NAVY, ls=":", lw=1.25, label="Historical prior"),
        Line2D([], [], color=INK, ls="--", lw=1.15, label="Target failure boundary"),
        Line2D([], [], marker="o", ls="none", ms=4.8, color=HERO_CRIMSON, mec="white", mew=0.5, label="Collision query"),
        Line2D([], [], marker="o", ls="none", ms=4.8, color=HERO_NAVY, mec="white", mew=0.5, label="Non-collision query"),
        Patch(facecolor="#F8FAFC", edgecolor=CARD_EDGE, lw=0.8, label="Zero core-model retraining"),
    ]
    source_data = {
        "figure": "framework_overview",
        "beta_star": beta_star,
        "platform_a_batch_speedup": round(a_batch_speedup, 4),
        "platform_a_serial_speedup": round(a_ctrl_speedup, 4),
        "platform_b_serial_speedup": round(b_ctrl_speedup, 4),
    }
    return save_manuscript_figure(
        fig,
        (ax_a, ax_b, ax_c),
        "framework_overview",
        source_data,
        handles,
        ncol=5,
        legend_y=0.012,
        legend_fontsize=6.85,
        columnspacing=0.85,
    )
