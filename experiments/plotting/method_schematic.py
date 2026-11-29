"""Render the architectural data-flow schematic of the transfer testing framework."""

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from experiments.plotting.style import STYLE, plt
from experiments.protocol import ROOT

DESTINATION = ROOT / "figures/schematics/four_stage_method.png"

IEEE_SCHEMATIC = {
    **STYLE,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.8,
}


def _card(ax, x, y, w, h, letter, title, accent, bg):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=bg, edgecolor="#CBD5E1", linewidth=0.7, zorder=1))
    ax.add_patch(Rectangle((x, y + h - 0.014), w, 0.014, facecolor=accent, edgecolor="none", zorder=2))
    ax.text(x + 0.014, y + h - 0.045, letter, color=accent, fontweight="bold", fontsize=8.8, va="center", zorder=3)
    ax.text(x + 0.038, y + h - 0.045, title, color="#1E293B", fontweight="bold", fontsize=8.2, va="center", zorder=3)


def _pill(ax, x, y, w, h, text, *, fc="white", ec="#94A3B8", tc="#1E293B", fs=7.6):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.010",
            facecolor=fc, edgecolor=ec, linewidth=0.65, zorder=3,
        )
    )
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va="center", color=tc,
        fontsize=fs, linespacing=1.22, zorder=4,
    )


def _arrow(ax, p0, p1, label="", label_pos=None, *, color="#475569", ha="center", fs=7.5):
    ax.add_patch(
        FancyArrowPatch(
            p0, p1, arrowstyle="-|>", mutation_scale=8.5, linewidth=0.85,
            color=color, connectionstyle="arc3,rad=0.0", shrinkA=0, shrinkB=0, zorder=5,
        )
    )
    if label and label_pos is not None:
        ax.text(label_pos[0], label_pos[1], label, ha=ha, va="center", color=color, fontsize=fs, linespacing=1.12, zorder=6)


def draw():
    fig = plt.figure(figsize=(7.16, 4.65))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()

    navy, crimson, teal, slate = "#1E567C", "#B02A2A", "#1F6F70", "#3B5166"

    # Stage a: Offline source-separated joint priors (top-left)
    _card(ax, 0.018, 0.545, 0.442, 0.435, "a", "Source-separated joint priors", navy, "#F4F8FB")
    _pill(ax, 0.032, 0.790, 0.128, 0.112, "Historical ADSs\n$s = 1,\\dots,S$\n$(x, y_s, z_s)$", ec="#64748B")
    _pill(
        ax, 0.178, 0.782, 0.138, 0.126,
        "Shared–private GP\nShared $u_s(e(x))$\nPrivate $v_s, r_s$",
        fc="#EBF3F9", ec=navy, tc="#103754",
    )
    _pill(
        ax, 0.334, 0.790, 0.112, 0.112,
        "Source priors\n$\\mu_s(x),\\; \\Sigma_s(x)$\n$(2\\times 2\\text{ blocks})$",
        fc="#FFFFFF", ec=navy,
    )
    _pill(
        ax, 0.032, 0.570, 0.414, 0.165,
        "Two-stage offline training:\n"
        "1. Joint evidence fits base kernel $\\theta_0$;\n"
        "2. Coordinate-disjoint leave-one-source replay fits encoder $\\psi$",
        fc="#FFFFFF", ec="#94A3B8",
    )
    _arrow(ax, (0.160, 0.846), (0.178, 0.846), color=navy)
    _arrow(ax, (0.316, 0.846), (0.334, 0.846), color=navy)
    _arrow(ax, (0.247, 0.735), (0.247, 0.782), "Frozen $\\theta_0, \\psi$", (0.316, 0.758), color=navy)

    # Stage b: Dual-path online adaptation & spatial local credibility (top-right)
    _card(ax, 0.525, 0.545, 0.457, 0.435, "b", "Dual-path adaptation & spatial weights", crimson, "#FDF6F5")
    _pill(
        ax, 0.539, 0.822, 0.212, 0.086,
        "$S$ source-anchored branches\n$\\mu_s(x) + \\Delta m_t,\\; \\tilde{\\Sigma}_s(x)$",
        fc="#FFFFFF", ec="#94A3B8",
    )
    _pill(
        ax, 0.539, 0.715, 0.212, 0.088,
        "2 pure target branches\nShared-feat. & raw physical\n(6 scalars, 10-step fit)",
        fc="#FFF0EE", ec=crimson, tc="#6E1414",
    )
    _pill(
        ax, 0.539, 0.570, 0.212, 0.125,
        "Two-step joint inference\nRSS Gaussian + Laplace\n$\\rightarrow p_j(x),\\; v_j(x)$",
        fc="#FFFFFF", ec="#64748B",
    )
    _pill(
        ax, 0.771, 0.715, 0.197, 0.193,
        "Spatial weights $w_j(x)$\n• Discount $0.985$\n• RBF residual $a_j(x)$\n• Target floor $0.05$",
        fc="#FFF5F5", ec=crimson, tc="#5C1616",
    )
    _pill(
        ax, 0.771, 0.570, 0.197, 0.120,
        "Mixture forecast\n$\\bar{p}_t(x) = \\sum w_j(x)p_j(x)$\nEpistemic SD $\\sigma_t(x)$",
        fc="#FFFFFF", ec=crimson,
    )
    _arrow(ax, (0.645, 0.822), (0.645, 0.803), color=slate)
    _arrow(ax, (0.645, 0.715), (0.645, 0.695), color=crimson)
    _arrow(ax, (0.751, 0.632), (0.771, 0.632), color=crimson)
    _arrow(ax, (0.869, 0.715), (0.869, 0.690), color=crimson)

    # Stage c: Closed-loop query & regression execution (bottom-right)
    _card(ax, 0.525, 0.030, 0.457, 0.430, "c", "Closed-loop query & suite regression", slate, "#F6F8FA")
    _pill(
        ax, 0.539, 0.265, 0.205, 0.128,
        "Sequential selection\nCommon prefix $b_0=20$\n$\\arg\\max [\\bar{p}_t(x)+\\beta_t\\sigma_t(x)]$",
        fc="#FFFFFF", ec=slate,
    )
    _pill(
        ax, 0.768, 0.265, 0.200, 0.128,
        "Closed-loop ADS oracle\n20 Hz physics / 5 Hz ctrl\nCollision $y_t$ & RSS $z_t$",
        fc="#EEF4F8", ec=navy, tc="#103754",
    )
    _pill(
        ax, 0.539, 0.058, 0.429, 0.172,
        "Strict pre-query scoring & dual evaluation modes:\n"
        "• Score pre-query $q_j = p_j(x)$ before refitting target branches\n"
        "• Budget $B=200$ ($C(B)$, AUC) or suite recall $Q_{90}$ ($B=2000$)",
        fc="#FFFFFF", ec="#94A3B8",
    )
    _arrow(ax, (0.744, 0.329), (0.768, 0.329), color=slate)

    # Stage d: Risk-reweighted archive & LOSO-gated evolution (bottom-left)
    _card(ax, 0.018, 0.030, 0.442, 0.430, "d", "Risk-reweighted archive & LOSO gate", teal, "#F2F9F9")
    _pill(
        ax, 0.032, 0.258, 0.200, 0.135,
        "Reweighted archive\nPrefix anchor $\\mathrm{logit}(\\hat{\\pi}_j)$\nWeight $\\mathrm{clip}(\\hat{\\pi}_j/\\hat{p}_i)$\nESS source weight",
        fc="#FFFFFF", ec=teal,
    )
    _pill(
        ax, 0.250, 0.258, 0.196, 0.135,
        "Anchored model gate\n$\\sqrt{\\mathrm{ESS}}$ scheduling\nL2-SP ($\\lambda = 0.01$)\n20% LOSO NLL gate",
        fc="#EAF6F6", ec=teal, tc="#0F4C4D",
    )
    _pill(
        ax, 0.032, 0.058, 0.414, 0.165,
        "Cross-task safeguard:\n"
        "Mitigates active high-risk enrichment in 200-query archives;\n"
        "retains parent model if internal validation NLL fails to drop",
        fc="#FFFFFF", ec="#94A3B8",
    )
    _arrow(ax, (0.232, 0.325), (0.250, 0.325), color=teal)

    # Cross-stage data-flow connectors
    _arrow(ax, (0.460, 0.846), (0.525, 0.846), "Priors", (0.492, 0.876), color=navy)
    _arrow(ax, (0.642, 0.545), (0.642, 0.460), "Forecast $\\bar{p}_t, \\sigma_t$", (0.630, 0.502), ha="right", color=crimson)
    _arrow(ax, (0.868, 0.460), (0.868, 0.545), "Paid $(y_t, z_t)$", (0.880, 0.502), ha="left", color=crimson)
    _arrow(ax, (0.525, 0.245), (0.460, 0.245), "Archive", (0.492, 0.275), color=teal)
    _arrow(ax, (0.239, 0.460), (0.239, 0.545), "Admitted source & gated $\\theta_0, \\psi$", (0.250, 0.502), ha="left", color=teal)
    return fig


def render():
    with plt.rc_context(IEEE_SCHEMATIC):
        fig = draw()
        DESTINATION.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(DESTINATION, dpi=600)
        plt.close(fig)
    return DESTINATION


if __name__ == "__main__":
    print(render())
