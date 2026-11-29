"""Render publication-grade IEEE mechanism, algorithm, and scenario schematics."""

from matplotlib.patches import (
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

from experiments.plotting.style import STYLE, plt
from experiments.protocol import ROOT

SCHEMATICS_DIR = ROOT / "figures/schematics"

IEEE_SCHEMATIC = {
    **STYLE,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.8,
    "axes.linewidth": 0.65,
}

NAVY = "#1E567C"
CRIMSON = "#B02A2A"
TEAL = "#1F6F70"
SLATE = "#3B5166"
AMBER = "#C67B2E"
PURPLE = "#6A4C93"
INK = "#1E293B"
MUTED = "#475569"
BORDER = "#CBD5E1"


def _card(ax, x, y, w, h, letter, title, accent, bg):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=bg, edgecolor=BORDER, linewidth=0.7, zorder=1))
    ax.add_patch(Rectangle((x, y + h - 0.015), w, 0.015, facecolor=accent, edgecolor="none", zorder=2))
    ax.text(x + 0.014, y + h - 0.044, letter, color=accent, fontweight="bold", fontsize=8.8, va="center", zorder=3)
    ax.text(x + 0.036, y + h - 0.044, title, color=INK, fontweight="bold", fontsize=8.1, va="center", zorder=3)


def _box(ax, x, y, w, h, text, *, fc="#FFFFFF", ec="#94A3B8", tc=INK, fs=7.4, lw=0.7, linespacing=1.36):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
    )
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va="center", color=tc,
        fontsize=fs, linespacing=linespacing, zorder=4,
    )


def _arrow(ax, p0, p1, label="", label_pos=None, *, color=SLATE, ha="center", va="center", fs=7.2, rad=0.0, ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            p0, p1, arrowstyle="-|>", mutation_scale=8.5, linewidth=0.9,
            linestyle=ls, color=color, connectionstyle=f"arc3,rad={rad}",
            shrinkA=0, shrinkB=0, zorder=5,
        )
    )
    if label and label_pos is not None:
        ax.text(label_pos[0], label_pos[1], label, ha=ha, va=va, color=color, fontsize=fs, linespacing=1.18, zorder=6)


def _save_schematic(fig, name, axes=None):
    SCHEMATICS_DIR.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    out = SCHEMATICS_DIR / f"{name}.png"
    fig.savefig(out, dpi=600)
    plt.close(fig)
    return out


def draw_shared_private_prior():
    """Fig. 3: Shared-Private Dual-Output Deep-Kernel GP & Sequential LOSO Meta-Training."""
    fig = plt.figure(figsize=(7.16, 4.45))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()

    # Left panel a: Shared-private GP architecture
    _card(ax, 0.015, 0.030, 0.560, 0.945, "a", "Shared–private dual-output deep-kernel GP", NAVY, "#F5F9FC")

    _box(ax, 0.030, 0.720, 0.135, 0.155, "Scenario $x$\nNorm. cont.\n+ one-hot", fc="#FFFFFF", ec="#64748B", fs=7.3)
    _box(ax, 0.192, 0.720, 0.168, 0.155, "Encoder $e_\\psi(x)$\n4-layer MLP (32)\nReLU, linear out", fc="#EBF3F9", ec=NAVY, tc="#103754", fs=7.3)
    _box(ax, 0.388, 0.720, 0.172, 0.155, "Shared core $u_s$\nMatérn-5/2 $k_\\psi \\otimes C$\nCross-cov $\\rho\\eta k_\\psi$", fc="#EBF3F9", ec=NAVY, tc="#103754", fs=7.3)

    _box(ax, 0.192, 0.515, 0.368, 0.145, "Channel-private processes $v_s^{\\mathrm{col}}(x),\\; v_s^{\\mathrm{rss}}(x)$\nSeparate Matérn-5/2 lengthscales $l_f, l_g$ on $e_\\psi(x)$\nDecouples collision vs. RSS spatial scales", fc="#FFF8F0", ec=AMBER, tc="#6B3E11", fs=7.3)

    _box(ax, 0.030, 0.280, 0.252, 0.165, "Heterogeneous likelihood\n$p(y|f_s)=\\mathrm{Bern}(\\sigma(f_s))$\n$p(z|g_s)=\\mathcal{N}(g_s,\\sigma_z^2)$", fc="#FFFFFF", ec=SLATE, fs=7.3)
    _box(ax, 0.308, 0.280, 0.252, 0.165, "Two-step inference\n1. Exact RSS Gaussian\n2. Collision Laplace", fc="#EAF6F6", ec=TEAL, tc="#0F4C4D", fs=7.3)

    _box(
        ax, 0.030, 0.055, 0.530, 0.155,
        "Source-separated posterior summaries ($s = 1,\\dots,S$)\n"
        "Per-candidate 2-D mean $\\mu_s(x)$ and $2\\times 2$ covariance block $\\Sigma_s(x)$\n"
        "Preserves per-source boundaries without cross-source pooling",
        fc="#FFFFFF", ec=NAVY, tc="#103754", lw=0.95, fs=7.3,
    )

    _arrow(ax, (0.165, 0.798), (0.192, 0.798), color=NAVY)
    _arrow(ax, (0.360, 0.798), (0.388, 0.798), color=NAVY)
    _arrow(ax, (0.276, 0.720), (0.276, 0.660), "$e_\\psi(x)$", (0.290, 0.690), ha="left", color=AMBER, fs=7.2)
    _arrow(ax, (0.474, 0.720), (0.474, 0.660), color=NAVY)
    _arrow(ax, (0.285, 0.515), (0.185, 0.445), "Combine $u_s^{\\mathrm{sh}}$ + private", (0.310, 0.480), ha="left", color=SLATE, fs=7.2)
    _arrow(ax, (0.282, 0.362), (0.308, 0.362), color=TEAL)
    _arrow(ax, (0.434, 0.280), (0.434, 0.210), "Export $\\mu_s, \\Sigma_s$", (0.446, 0.245), ha="left", color=NAVY, fs=7.2)

    # Right panel b: Two-stage offline meta-training
    _card(ax, 0.600, 0.030, 0.385, 0.945, "b", "Two-stage coordinate-disjoint training", CRIMSON, "#FDF6F5")

    _box(ax, 0.618, 0.715, 0.350, 0.160, "Stage 1: Base residual kernel $\\theta_0$\nMaximize joint evidence on $\\mathcal{H}$\nFits shared init, $(C,\\sigma_z)$, base kernel", fc="#FFFFFF", ec=SLATE, fs=7.3)

    _box(ax, 0.618, 0.475, 0.350, 0.175, "Stage 2: Leave-one-source replay\nPseudo-target $a$, context $\\mathcal{C}_{-a}$\nDisjoint coords; prefix $t \\in [b_0, T_a)$\nReplay 6-scalar fit & pre-query w", fc="#FFF0EE", ec=CRIMSON, tc="#6E1414", fs=7.3)

    _box(ax, 0.618, 0.260, 0.350, 0.150, "Next-collision proxy loss $\\mathcal{L}_{\\mathrm{tr}}(\\psi)$\nCross-entropy $\\ell(y_{a,t+1},\\; \\bar{p}_{\\psi,t})$\nUpdates encoder $\\psi$ only ($\\theta_0$ frozen)", fc="#FFFFFF", ec=CRIMSON, tc="#6E1414", fs=7.3)

    _box(ax, 0.618, 0.055, 0.350, 0.140, "Frozen deployment artifacts\nBase kernel $\\theta_0$ + meta-encoder $\\psi$\nZero target truth seen before testing", fc="#EEF4F8", ec=NAVY, tc="#103754", fs=7.3)

    _arrow(ax, (0.760, 0.715), (0.760, 0.650), "Copy $\\theta_0 \\rightarrow \\psi_0$", (0.774, 0.682), ha="left", color=SLATE, fs=7.2)
    _arrow(ax, (0.760, 0.475), (0.760, 0.410), "Pre-query $\\bar{p}_{\\psi,t}$", (0.774, 0.442), ha="left", color=CRIMSON, fs=7.2)
    _arrow(ax, (0.760, 0.260), (0.760, 0.195), "1,500 steps", (0.774, 0.228), ha="left", color=NAVY, fs=7.2)
    _arrow(ax, (0.618, 0.335), (0.618, 0.562), "$\\nabla_\\psi$", (0.585, 0.448), ha="center", color=CRIMSON, rad=-0.26, ls="--", fs=7.5)

    return _save_schematic(fig, "shared_private_prior")


def draw_dual_path_local_credibility():
    """Fig. 4: Dual-Path Residual Adaptation, Tempered Spatial Credibility & Active Loop."""
    fig = plt.figure(figsize=(7.16, 4.85))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()

    # Path 2 (Top): Spatial local credibility weighting
    _card(ax, 0.015, 0.535, 0.672, 0.415, "a", "Path 2: Pre-query scoring & tempered spatial local credibility", CRIMSON, "#FDF6F5")

    _box(ax, 0.030, 0.710, 0.160, 0.158, "Pre-query log\nSaved $q_{jt}$\nObserved $y_t$\n(before refit)", fc="#FFFFFF", ec=CRIMSON, tc="#6E1414", fs=7.3)
    _box(ax, 0.214, 0.710, 0.210, 0.158, "Discounted score\n$S_{jt} = \\gamma S_{j,t-1} + \\log L_{jt}$\nForgetting $\\gamma = 0.985$\nPrior $\\alpha_0 = 0.675$", fc="#FFF0EE", ec=CRIMSON, tc="#6E1414", fs=7.3)
    _box(ax, 0.448, 0.710, 0.224, 0.158, "Spatial RBF residual\n$a_j(x) = \\sum_i K_{\\mathrm{loc}}(x, x_i)\\Delta\\ell_{ji}$\nZero-mean contrast $\\Delta\\ell_{ji}$\nSuppresses local mismatch", fc="#FFF0EE", ec=CRIMSON, tc="#6E1414", fs=7.3)

    _box(
        ax, 0.030, 0.555, 0.642, 0.115,
        "Tempered spatial weights $w_{jt}(x)$ across $S$ sources + 2 target branches\n"
        "$w_{jt}(x) \\propto \\exp(\\eta_g S_{jt} + \\tau_{\\mathrm{loc}} a_j(x))$, with target floor $w_{\\mathrm{tgt}}(x) \\geq 0.05$",
        fc="#FFFFFF", ec=CRIMSON, tc="#5C1616", lw=0.95, fs=7.3,
    )

    _arrow(ax, (0.190, 0.789), (0.214, 0.789), color=CRIMSON)
    _arrow(ax, (0.424, 0.789), (0.448, 0.789), color=CRIMSON)
    _arrow(ax, (0.319, 0.710), (0.319, 0.670), color=CRIMSON)
    _arrow(ax, (0.560, 0.710), (0.560, 0.670), color=CRIMSON)

    # Path 1 (Bottom): Lightweight target residual adaptation
    _card(ax, 0.015, 0.030, 0.672, 0.475, "b", "Path 1: Frozen-feature 6-scalar residual adaptation & joint inference", NAVY, "#F4F8FB")

    _box(ax, 0.030, 0.280, 0.165, 0.152, "Paid data $\\mathcal{D}_t$\nAll $(x_i, y_i, z_i)$\nCollision + RSS\nSame execution", fc="#FFFFFF", ec="#64748B", fs=7.3)
    _box(ax, 0.218, 0.280, 0.212, 0.152, "6-scalar residual fit\nFreeze $e_\\psi$, init $\\theta_0$\n10-step Adam $\\rightarrow \\theta_t$\nShared + raw GP", fc="#EBF3F9", ec=NAVY, tc="#103754", fs=7.3)
    _box(ax, 0.452, 0.305, 0.220, 0.128, "$S$ source branches\n$m_{st} = \\mu_s + \\Delta m_t$\n$K_{st} = K_\\theta + \\delta \\Sigma_s$", fc="#FFFFFF", ec=NAVY, fs=7.3)
    _box(ax, 0.452, 0.175, 0.220, 0.105, "2 pure target branches\nShared-feat & raw GP\nNo historical anchor", fc="#EAF6F6", ec=TEAL, tc="#0F4C4D", fs=7.3)
    _box(
        ax, 0.030, 0.052, 0.642, 0.095,
        "Two-step joint conditioning & 32-pt Gauss–Hermite across $S+2$ branches\n"
        "Exact RSS Gaussian $\\rightarrow$ Bernoulli–Laplace $\\rightarrow$ branch $(p_{jt}(x),\\; v_{jt}(x))$",
        fc="#FFFFFF", ec=NAVY, tc="#103754", lw=0.95, fs=7.3,
    )

    _arrow(ax, (0.195, 0.356), (0.218, 0.356), color=NAVY)
    _arrow(ax, (0.430, 0.370), (0.452, 0.370), color=NAVY)
    _arrow(ax, (0.430, 0.315), (0.452, 0.232), color=TEAL)
    _arrow(ax, (0.112, 0.280), (0.112, 0.147), "Joint $(y,z)$", (0.124, 0.214), ha="left", color=NAVY, fs=7.2)
    _arrow(ax, (0.562, 0.175), (0.562, 0.147), color=TEAL)

    # Right column c: Fusion, selection, and closed-loop oracle
    _card(ax, 0.728, 0.030, 0.257, 0.920, "c", "Fusion & active query", TEAL, "#F2F9F9")

    _box(ax, 0.744, 0.675, 0.224, 0.190, "Spatial mixture\n$\\bar{p}_t(x) = \\sum w_{jt} p_{jt}$\nEpistemic SD $\\sigma_t(x)$\n(within + between)", fc="#FFFFFF", ec=TEAL, tc="#0F4C4D", lw=0.95, fs=7.3)

    _box(ax, 0.744, 0.440, 0.224, 0.175, "Active query rule\n$t < b_0$: random init\n$t \\geq b_0$: maximize\n$\\bar{p}_t(x) + \\beta_t \\sigma_t(x)$", fc="#EAF6F6", ec=TEAL, tc="#0F4C4D", fs=7.3)

    _box(ax, 0.744, 0.225, 0.224, 0.155, "Closed-loop oracle\nHighwayEnv 20/5 Hz\nReturns $(y_{t+1}, z_{t+1})$\n$B=200$ or $Q_{90}$", fc="#FFF8F0", ec=AMBER, tc="#6B3E11", fs=7.3)

    _box(ax, 0.744, 0.052, 0.224, 0.115, "Task output\nCollisions $\\mathcal{F}_B$\nArchive $\\mathcal{D}_B$", fc="#FFFFFF", ec=SLATE, fs=7.3)

    # Clean orthogonal connectors inside the 0.687..0.728 gutter
    _arrow(ax, (0.672, 0.612), (0.744, 0.760), "", None, color=CRIMSON)
    ax.text(0.706, 0.740, "$w_{jt}$", color=CRIMSON, fontsize=7.2, ha="center", va="bottom", zorder=6)
    ax.plot([0.672, 0.715, 0.715], [0.100, 0.100, 0.700], color=NAVY, linewidth=0.9, zorder=5)
    _arrow(ax, (0.715, 0.700), (0.744, 0.700), color=NAVY)
    ax.text(0.702, 0.360, "$p_{jt}, v_{jt}$", color=NAVY, fontsize=7.2, ha="center", va="center", rotation=90, zorder=6)
    _arrow(ax, (0.856, 0.675), (0.856, 0.615), color=TEAL)
    _arrow(ax, (0.856, 0.440), (0.856, 0.380), "$x_{t+1}$", (0.869, 0.410), ha="left", color=TEAL, fs=7.2)
    _arrow(ax, (0.856, 0.225), (0.856, 0.167), "Stop", (0.869, 0.196), ha="left", color=SLATE, fs=7.2)

    # Top return rail routing cleanly along outer border (never crosses Path 2 title!)
    ax.plot([0.968, 0.992, 0.992, 0.006, 0.006], [0.302, 0.302, 0.964, 0.964, 0.789], color=AMBER, linewidth=0.95, linestyle="--", zorder=5)
    _arrow(ax, (0.006, 0.789), (0.030, 0.789), color=AMBER, ls="--")
    ax.text(0.500, 0.983, "Closed-loop feedback $(x_{t+1}, y_{t+1}, z_{t+1})$: first score pre-query $q_{j,t+1}$, then append to $\\mathcal{D}_{t+1}$",
            color="#8A4F14", fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=6)

    return _save_schematic(fig, "dual_path_local_credibility")


def draw_reweighted_archive_loso_gate():
    """Fig. 5: Risk-Reweighted Archiving & Zero-Leakage LOSO-Gated Continual Evolution."""
    fig = plt.figure(figsize=(7.16, 3.05))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()

    # Step a: Active archive bias diagnosis
    _card(ax, 0.015, 0.045, 0.295, 0.910, "a", "Completed active archive", SLATE, "#F6F8FA")
    _box(ax, 0.030, 0.560, 0.265, 0.245, "Unbiased prefix ($b_0 = 20$)\nUniform random draws\nBase rate estimate $\\hat{\\pi}_j$", fc="#EEF4F8", ec=NAVY, tc="#103754", fs=7.3)
    _box(ax, 0.030, 0.250, 0.265, 0.245, "Active queries ($180$ pts)\nRisk-enriched ($\\hat{p}_i \\gg \\hat{\\pi}_j$)\nNaive append inflates NLL", fc="#FFF0EE", ec=CRIMSON, tc="#6E1414", fs=7.3)
    _box(ax, 0.030, 0.075, 0.265, 0.135, "Zero leakage: archive uses\npaid $(x_i,y_i,z_i)$ & pre-query $\\hat{p}_i$", fc="#FFFFFF", ec="#94A3B8", fs=7.2)

    # Step b: Risk-enrichment reweighting
    _card(ax, 0.335, 0.045, 0.310, 0.910, "b", "Risk-reweighted source build", TEAL, "#F2F9F9")
    _box(ax, 0.352, 0.585, 0.276, 0.220, "Prefix base-rate anchor\nSet prior mean to $\\mathrm{logit}(\\hat{\\pi}_j)$\nPrevents collision inflation", fc="#FFFFFF", ec=TEAL, tc="#0F4C4D", fs=7.3)
    _box(ax, 0.352, 0.320, 0.276, 0.220, "Bounded risk reweighting\n$w_i = \\mathrm{clip}(\\hat{\\pi}_j / \\max(\\hat{p}_i, 0.05),\\; [0.15, 1.0])$\nDownweights high-risk enrichment", fc="#EAF6F6", ec=TEAL, tc="#0F4C4D", fs=7.2)
    _box(ax, 0.352, 0.075, 0.276, 0.200, "ESS source admission\n$\\mathrm{ESS} = (\\sum r)^2 / \\sum r^2$\nSource prior share $\\propto \\mathrm{ESS}$", fc="#FFFFFF", ec=TEAL, tc="#0F4C4D", fs=7.3)

    # Step c: Anchored L2-SP & LOSO Gate
    _card(ax, 0.670, 0.045, 0.315, 0.910, "c", "L2-SP & LOSO validation gate", NAVY, "#F4F8FB")
    _box(ax, 0.688, 0.585, 0.280, 0.220, "Anchored lightweight update\nL2-SP penalty ($\\lambda = 0.01$)\nStep budget $\\propto \\sqrt{\\mathrm{ESS}}$", fc="#EBF3F9", ec=NAVY, tc="#103754", fs=7.3)
    _box(ax, 0.688, 0.320, 0.280, 0.220, "Zero-leakage 20% LOSO gate\nLeave-one-source val NLL\nArchived sources only", fc="#FFF8F0", ec=AMBER, tc="#6B3E11", fs=7.3)
    _box(ax, 0.688, 0.075, 0.130, 0.195, "Accept\n$\\Delta\\mathrm{NLL} < 0$\nCommit\n(63/116)", fc="#E8F5E9", ec="#2E7D32", tc="#1B5E20", fs=7.2, linespacing=1.22)
    _box(ax, 0.838, 0.075, 0.130, 0.195, "Reject\n$\\Delta\\mathrm{NLL} \\geq 0$\nKeep parent\n(53/116)", fc="#FDECEA", ec=CRIMSON, tc="#7F1D1D", fs=7.2, linespacing=1.22)

    _arrow(ax, (0.310, 0.680), (0.335, 0.680), color=NAVY)
    _arrow(ax, (0.310, 0.390), (0.335, 0.390), color=CRIMSON)
    _arrow(ax, (0.490, 0.585), (0.490, 0.540), color=TEAL)
    _arrow(ax, (0.490, 0.320), (0.490, 0.275), color=TEAL)
    _arrow(ax, (0.645, 0.500), (0.670, 0.680), color=NAVY)
    _arrow(ax, (0.828, 0.585), (0.828, 0.540), color=NAVY)
    _arrow(ax, (0.785, 0.320), (0.753, 0.270), color="#2E7D32")
    _arrow(ax, (0.870, 0.320), (0.903, 0.270), color=CRIMSON)

    return _save_schematic(fig, "reweighted_archive_loso_gate")


def _draw_car(ax, x, y, w=0.105, h=0.175, color=NAVY, label="", label_dy=0.175):
    rect = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.024",
        facecolor=color, edgecolor="#1A1A1A", linewidth=0.75, zorder=4,
    )
    ax.add_patch(rect)
    ws = Rectangle((x + w * 0.10, y - h * 0.32), w * 0.22, h * 0.64, facecolor="white", alpha=0.65, edgecolor="none", zorder=5)
    ax.add_patch(ws)
    if label:
        ax.text(x, y + label_dy, label, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1A1A1A", zorder=7)


def _draw_road(ax, lanes=2):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    y0, y1 = 0.22, 0.78
    ax.add_patch(Rectangle((0.02, y0), 0.96, y1 - y0, facecolor="#EEF1F4", edgecolor="#94A3B8", linewidth=0.7, zorder=1))
    ax.plot([0.02, 0.98], [y0, y0], color="#475569", linewidth=1.0, zorder=2)
    ax.plot([0.02, 0.98], [y1, y1], color="#475569", linewidth=1.0, zorder=2)
    for k in range(1, lanes):
        yk = y0 + (y1 - y0) * k / lanes
        ax.plot([0.03, 0.97], [yk, yk], color="#64748B", linewidth=0.85, linestyle=(0, (6, 4)), zorder=2)


def draw_four_scenarios_rss():
    """Fig. 6: Four Native HighwayEnv Functional Scenarios & RSS Safety Envelope."""
    fig = plt.figure(figsize=(7.16, 5.20))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.12], left=0.02, right=0.98, top=0.95, bottom=0.02, hspace=0.30, wspace=0.08)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, :])

    # (a) Lead emergency braking
    _draw_road(ax_a, lanes=2)
    ax_a.text(0.02, 0.92, "a", fontweight="bold", fontsize=8.8, color=NAVY, va="center")
    ax_a.text(0.07, 0.92, "Lead emergency braking (4 int. params; 12.1% base rate)", fontweight="bold", fontsize=7.6, color=INK, va="center")
    _draw_car(ax_a, 0.20, 0.36, color=NAVY, label="Ego ($v_e$)", label_dy=0.25)
    _draw_car(ax_a, 0.68, 0.36, color=AMBER, label="Lead ($v_l$)", label_dy=0.25)
    _arrow(ax_a, (0.27, 0.36), (0.38, 0.36), color=NAVY)
    _arrow(ax_a, (0.75, 0.36), (0.84, 0.36), color=AMBER)
    _arrow(ax_a, (0.61, 0.36), (0.50, 0.36), "Brake $a_b$", (0.50, 0.64), color=CRIMSON, fs=7.2)
    ax_a.annotate("", xy=(0.26, 0.14), xytext=(0.62, 0.14), arrowprops=dict(arrowstyle="<->", color=SLATE, lw=0.8))
    ax_a.text(0.49, 0.04, "Clearance $g_0$, ego speed $v_e$, closing $\\Delta v$, decel. $a_b$", ha="center", va="center", fontsize=7.3, color=SLATE)

    # (b) Constrained cut-in
    _draw_road(ax_b, lanes=2)
    ax_b.text(0.02, 0.92, "b", fontweight="bold", fontsize=8.8, color=NAVY, va="center")
    ax_b.text(0.07, 0.92, "Constrained cut-in (4 int. params; 24.9% base rate)", fontweight="bold", fontsize=7.6, color=INK, va="center")
    _draw_car(ax_b, 0.20, 0.36, color=NAVY, label="Ego ($v_e$)", label_dy=0.25)
    _draw_car(ax_b, 0.48, 0.64, color=AMBER, label="Cut-in", label_dy=-0.28)
    _draw_car(ax_b, 0.84, 0.36, w=0.095, h=0.165, color="#64748B", label="Front", label_dy=0.25)
    _arrow(ax_b, (0.27, 0.36), (0.37, 0.36), color=NAVY)
    _arrow(ax_b, (0.55, 0.61), (0.69, 0.37), "Cut-in ($\\Delta t_c$)", (0.71, 0.66), color=CRIMSON, rad=-0.20, fs=7.2)
    ax_b.annotate("", xy=(0.26, 0.14), xytext=(0.48, 0.14), arrowprops=dict(arrowstyle="<->", color=SLATE, lw=0.8))
    ax_b.text(0.50, 0.04, "Clearance $g_0$, ego speed $v_e$, closing $\\Delta v$, duration $\\Delta t_c$", ha="center", va="center", fontsize=7.3, color=SLATE)

    # (c) Occluded cut-out
    _draw_road(ax_c, lanes=2)
    ax_c.text(0.02, 0.92, "c", fontweight="bold", fontsize=8.8, color=NAVY, va="center")
    ax_c.text(0.07, 0.92, "Occluded cut-out (4 int. params; 34.8% base rate)", fontweight="bold", fontsize=7.6, color=INK, va="center")
    cone = Polygon([(0.50, 0.29), (0.86, 0.24), (0.86, 0.48), (0.50, 0.43)], facecolor="#CBD5E1", alpha=0.55, edgecolor="none", zorder=2)
    ax_c.add_patch(cone)
    _draw_car(ax_c, 0.22, 0.36, color=NAVY, label="Ego", label_dy=-0.21)
    _draw_car(ax_c, 0.46, 0.36, color=AMBER, label="Lead", label_dy=-0.21)
    _draw_car(ax_c, 0.83, 0.36, w=0.09, h=0.165, color=CRIMSON, label="Obs.", label_dy=-0.21)
    _draw_car(ax_c, 0.16, 0.64, w=0.095, h=0.165, color=PURPLE)
    ax_c.text(0.24, 0.64, "Rear", ha="left", va="center", fontsize=7.2, fontweight="bold", color="#1A1A1A", zorder=7)
    _arrow(ax_c, (0.29, 0.36), (0.37, 0.36), color=NAVY)
    _arrow(ax_c, (0.53, 0.39), (0.67, 0.65), "Cut-out", (0.76, 0.65), color=AMBER, rad=0.18, fs=7.2)
    ax_c.text(0.50, 0.04, "Common speed $v$, rear gap $g_r$, obstacle dist. $d_{\\mathrm{obs}}$, duration", ha="center", va="center", fontsize=7.3, color=SLATE)

    # (d) Side encroachment
    _draw_road(ax_d, lanes=2)
    ax_d.text(0.02, 0.92, "d", fontweight="bold", fontsize=8.8, color=NAVY, va="center")
    ax_d.text(0.07, 0.92, "Side encroachment (4 int. params; 50.6% base rate)", fontweight="bold", fontsize=7.6, color=INK, va="center")
    _draw_car(ax_d, 0.22, 0.36, color=NAVY, label="Ego ($v_e$)", label_dy=0.25)
    _draw_car(ax_d, 0.56, 0.64, color=TEAL)
    ax_d.text(0.49, 0.64, "Intruder", ha="right", va="center", fontsize=7.2, fontweight="bold", color="#1A1A1A", zorder=7)
    _draw_car(ax_d, 0.85, 0.36, w=0.095, h=0.165, color="#64748B", label="Lead", label_dy=0.25)
    _arrow(ax_d, (0.29, 0.36), (0.40, 0.36), color=NAVY)
    _arrow(ax_d, (0.56, 0.54), (0.56, 0.38), "Encroach", (0.71, 0.64), color=CRIMSON, fs=7.2)
    ax_d.annotate("", xy=(0.22, 0.14), xytext=(0.56, 0.14), arrowprops=dict(arrowstyle="<->", color=SLATE, lw=0.8))
    ax_d.text(0.50, 0.04, "Ego speed $v_e$, long. offset $\\Delta x$, rel. speed $\\Delta v$, duration", ha="center", va="center", fontsize=7.3, color=SLATE)

    # (e) RSS safety envelope geometry
    ax_e.set_xlim(0, 1)
    ax_e.set_ylim(0, 1)
    ax_e.set_axis_off()
    ax_e.add_patch(Rectangle((0.01, 0.03), 0.98, 0.84, facecolor="#F8FAFC", edgecolor=BORDER, linewidth=0.7, zorder=1))
    ax_e.text(0.01, 0.94, "e", fontweight="bold", fontsize=8.8, color=NAVY, va="center")
    ax_e.text(0.036, 0.94, "Trajectory-derived normalized RSS safety envelope (zero extra simulation calls)", fontweight="bold", fontsize=7.8, color=INK, va="center")

    # Envelope box around ego
    ax_e.add_patch(Rectangle((0.07, 0.22), 0.34, 0.56, facecolor="#EBF3F9", edgecolor=NAVY, linewidth=0.9, linestyle="--", zorder=2))
    _draw_car(ax_e, 0.17, 0.50, w=0.085, h=0.20, color=NAVY, label="Ego $e$", label_dy=0.18)
    _draw_car(ax_e, 0.46, 0.56, w=0.085, h=0.20, color=AMBER, label="Obj. $k$", label_dy=0.18)

    # Longitudinal & lateral clearance callouts (cleanly separated from borders)
    ax_e.annotate("", xy=(0.220, 0.50), xytext=(0.410, 0.50), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=0.9))
    ax_e.text(0.315, 0.39, "$d_\\parallel(e,k)$", ha="center", va="center", fontsize=7.4, color=NAVY, fontweight="bold")
    ax_e.annotate("", xy=(0.17, 0.23), xytext=(0.17, 0.39), arrowprops=dict(arrowstyle="<->", color=TEAL, lw=0.9))
    ax_e.text(0.118, 0.31, "$d_\\perp$", ha="center", va="center", fontsize=7.4, color=TEAL, fontweight="bold")
    ax_e.annotate("", xy=(0.17, 0.14), xytext=(0.46, 0.14), arrowprops=dict(arrowstyle="<->", color=SLATE, lw=0.8))
    ax_e.text(0.315, 0.08, "Offset $(\\Delta x, \\Delta y)$ vs. $D_q = h_e + h_k + d_q$", ha="center", va="center", fontsize=7.2, color=SLATE)

    _box(
        ax_e, 0.555, 0.10, 0.420, 0.70,
        "Disjunctive normalized margin $z_a(x)$\n"
        "$s_q(\\tau) = \\delta_q(\\tau)/D_q(\\tau) - 1,\\; q \\in \\{1,2,3,4\\}$\n"
        "$z_a(x) = \\min_{\\tau \\in \\mathcal{T}}\\min_{k \\in \\mathcal{V}} \\max_q s_q(\\tau)$\n"
        "$z_a > 0$: safe  |  $z_a = 0$: edge  |  $z_a < 0$: violation",
        fc="#FFFFFF", ec=NAVY, tc=INK, fs=7.3, linespacing=1.35,
    )

    return _save_schematic(fig, "four_scenarios_rss")


def render_all():
    with plt.rc_context(IEEE_SCHEMATIC):
        paths = [
            draw_shared_private_prior(),
            draw_dual_path_local_credibility(),
            draw_reweighted_archive_loso_gate(),
            draw_four_scenarios_rss(),
        ]
    return paths


if __name__ == "__main__":
    for p in render_all():
        print("Rendered:", p)
