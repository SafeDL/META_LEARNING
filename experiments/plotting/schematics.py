"""Draw the manuscript motivation and RSS geometry in IEEE style."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from experiments.plotting.export import finish, panel_label
from experiments.plotting.style import STYLE, WIDTH, plt

RDBU_SOFT = LinearSegmentedColormap.from_list(
    "motiv_rdbu", ["#2E5B88", "#7FA3C2", "#F1F4F7", "#DFB3B6", "#B23A48"]
)


def _gauss_2d(xx, yy, cx, cy, sx, sy):
    return np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))


def draw_motivation():
    """2x2 conceptual contour schematic matching Word Fig. 1 in unified IEEE style."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.95))
    fig.subplots_adjust(left=0.055, right=0.98, top=0.93, bottom=0.11, wspace=0.14, hspace=0.22)

    xg = np.linspace(0.0, 1.0, 200)
    yg = np.linspace(0.0, 1.0, 160)
    xx, yy = np.meshgrid(xg, yg)

    # Smooth synthetic risk fields: left peak (historical) and right peak (target-specific shift)
    hist_field = 0.85 * _gauss_2d(xx, yy, 0.31, 0.62, 0.16, 0.15) - 0.55 * _gauss_2d(xx, yy, 0.76, 0.34, 0.13, 0.14)
    adapt_field = 0.52 * _gauss_2d(xx, yy, 0.27, 0.56, 0.12, 0.11) + 0.88 * _gauss_2d(xx, yy, 0.76, 0.34, 0.14, 0.14)

    titles = (
        "Historical risk priors",
        "Direct reuse",
        "Testing from scratch",
        "Ours (adaptive joint transfer)",
    )
    levels = np.linspace(-0.75, 0.95, 13)
    theta = np.linspace(0, 2 * np.pi, 180)

    for idx, (ax, title) in enumerate(zip(axes.flat, titles, strict=True)):
        panel_label(ax, idx, title, y=1.03)
        if idx in (0, 1):
            ax.contourf(xx, yy, hist_field, levels=levels, cmap=RDBU_SOFT, alpha=0.88, extend="both")
        elif idx == 2:
            ax.set_facecolor("#E8EEF4")
        else:
            ax.contourf(xx, yy, adapt_field, levels=levels, cmap=RDBU_SOFT, alpha=0.90, extend="both")

        # Historical contours in panel a
        if idx == 0:
            ax.plot(0.31 + 0.21 * np.cos(theta), 0.62 + 0.19 * np.sin(theta),
                    color="#2E5B88", lw=1.25)
            ax.plot(0.24 + 0.16 * np.cos(theta), 0.55 + 0.14 * np.sin(theta),
                    color="#4F818C", ls=":", lw=1.15)
            ax.plot(0.76 + 0.08 * np.cos(theta), 0.34 + 0.07 * np.sin(theta),
                    color="#4F818C", ls=":", lw=1.0)
        else:
            # Target true failure boundaries (dashed slate ink)
            ax.plot(0.27 + 0.15 * np.cos(theta), 0.56 + 0.14 * np.sin(theta),
                    color="#24323D", ls="--", lw=1.15)
            ax.plot(0.76 + 0.16 * np.cos(theta), 0.34 + 0.18 * np.sin(theta),
                    color="#24323D", ls="--", lw=1.15)

        if idx == 1:
            # Direct reuse queries miss shifted right island
            pts_c = [(0.25, 0.56)]
            pts_s = [(0.32, 0.72), (0.32, 0.61), (0.47, 0.58), (0.44, 0.51), (0.61, 0.64)]
        elif idx == 2:
            # From scratch scattered exploration
            pts_c = [(0.74, 0.36)]
            pts_s = [(0.29, 0.76), (0.55, 0.70), (0.27, 0.35), (0.54, 0.37), (0.16, 0.16)]
        elif idx == 3:
            # Ours quickly suppresses mismatch and hits right shifted target boundary
            pts_c = [(0.26, 0.56), (0.34, 0.55), (0.72, 0.37), (0.87, 0.30), (0.75, 0.20)]
            pts_s = [(0.48, 0.56)]
        else:
            pts_c, pts_s = [], []

        if pts_c:
            arr = np.asarray(pts_c)
            ax.scatter(arr[:, 0], arr[:, 1], s=22, color="#B23A48", edgecolor="white", linewidth=0.65, zorder=5)
        if pts_s:
            arr = np.asarray(pts_s)
            ax.scatter(arr[:, 0], arr[:, 1], s=20, color="#2E5B88", edgecolor="white", linewidth=0.65, zorder=5)

        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#C6D0D8")
            spine.set_linewidth(0.65)

    handles = [
        Line2D([], [], color="#24323D", ls="--", lw=1.2, label="Target boundary"),
        Line2D([], [], marker="o", ls="none", ms=5.5, color="#B23A48", label="Collision"),
        Line2D([], [], marker="o", ls="none", ms=5.5, color="#2E5B88", label="No collision"),
    ]
    return finish(fig, axes.flat, "motivation_schematic", handles, ncol=3)


def _draw_car(ax, cx, cy, color, *, length=0.135, height=0.145, lw=0.75):
    box = FancyBboxPatch(
        (cx - length / 2, cy - height / 2), length, height,
        boxstyle="round,pad=0.008,rounding_size=0.025",
        facecolor=color, edgecolor="#24323D", linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    windshield = Rectangle((cx + length * 0.16, cy - height * 0.34),
                           length * 0.20, height * 0.68,
                           facecolor="#EDF2F6", edgecolor="none", alpha=0.90, zorder=4)
    ax.add_patch(windshield)


def _arrow(ax, x0, y0, x1, y1, color="#2C6589", *, lw=1.2, rad=0.0):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=4.2,head_width=2.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=4,
    )
    ax.add_patch(arr)


def draw_scenario_rss():
    """Word Fig. 6-inspired 4-scenario geometry + normalized RSS envelope schematic."""
    fig = plt.figure(figsize=(WIDTH, 5.25))
    gs = fig.add_gridspec(3, 2, left=0.035, right=0.985, top=0.935, bottom=0.03,
                          height_ratios=[1.0, 1.0, 1.18], wspace=0.10, hspace=0.52)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)]
    ax_e = fig.add_subplot(gs[2, :])

    specs = (
        ("Lead emergency braking (4 int. params; 12.1% base rate)",
         r"Clearance $g_0$, ego speed $v_e$, closing $\Delta v$, decel. $a_b$"),
        ("Constrained cut-in (4 int. params; 24.9% base rate)",
         r"Clearance $g_0$, ego speed $v_e$, closing $\Delta v$, duration $\Delta t_c$"),
        ("Occluded cut-out (4 int. params; 34.8% base rate)",
         r"Common speed $v$, rear gap $g_r$, obstacle dist. $d_{\mathrm{obs}}$, duration"),
        ("Side encroachment (4 int. params; 50.6% base rate)",
         r"Ego speed $v_e$, long. offset $\Delta x$, rel. speed $\Delta v$, duration"),
    )
    for idx, (ax, (title, sub)) in enumerate(zip(axes, specs, strict=True)):
        panel_label(ax, idx, title, y=1.06)
        ax.set_facecolor("#F2F5F7")
        ax.plot([0.02, 0.98], [0.50, 0.50], color="#8D9AA3", ls=(0, (5, 4)), lw=0.85, zorder=1)
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color("#BCC6CE")
            s.set_linewidth(0.65)

        if idx == 0:
            _draw_car(ax, 0.21, 0.28, "#BA4B53")
            _draw_car(ax, 0.69, 0.28, "#2C6589")
            ax.text(0.21, 0.64, r"Ego ($v_e$)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#24323D")
            ax.text(0.69, 0.64, r"Lead ($v_l$)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#24323D")
            ax.text(0.49, 0.64, r"Brake $a_b$", ha="center", va="bottom", fontsize=7.5, color="#A83747")
            _arrow(ax, 0.30, 0.28, 0.42, 0.28, "#BA4B53")
            _arrow(ax, 0.60, 0.28, 0.46, 0.28, "#A83747")
            _arrow(ax, 0.78, 0.28, 0.89, 0.28, "#2C6589")
        elif idx == 1:
            _draw_car(ax, 0.21, 0.28, "#BA4B53")
            _draw_car(ax, 0.48, 0.73, "#2C6589")
            _draw_car(ax, 0.85, 0.28, "#7B888E")
            ax.text(0.21, 0.64, r"Ego ($v_e$)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#24323D")
            ax.text(0.48, 0.26, "Cut-in", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#24323D")
            ax.text(0.85, 0.64, "Front", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#24323D")
            ax.text(0.70, 0.64, r"Cut-in ($\Delta t_c$)", ha="center", va="bottom", fontsize=7.5, color="#A83747")
            _arrow(ax, 0.30, 0.28, 0.41, 0.28, "#BA4B53")
            _arrow(ax, 0.56, 0.70, 0.70, 0.34, "#A83747", rad=-0.22)
        elif idx == 2:
            _draw_car(ax, 0.16, 0.72, "#7B888E")
            _draw_car(ax, 0.22, 0.28, "#BA4B53")
            _draw_car(ax, 0.47, 0.28, "#2C6589")
            _draw_car(ax, 0.84, 0.28, "#536068", length=0.105)
            ax.add_patch(Polygon([[0.55, 0.36], [0.78, 0.43], [0.78, 0.13], [0.55, 0.20]],
                                 facecolor="#DCE4EB", edgecolor="none", alpha=0.70, zorder=2))
            ax.text(0.16, 0.87, "Rear", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#24323D")
            ax.text(0.22, -0.04, "Ego", ha="center", va="top", fontsize=7.3, fontweight="bold", color="#24323D")
            ax.text(0.47, -0.04, "Lead", ha="center", va="top", fontsize=7.3, fontweight="bold", color="#24323D")
            ax.text(0.84, -0.04, "Obs.", ha="center", va="top", fontsize=7.3, fontweight="bold", color="#24323D")
            ax.text(0.67, 0.64, "Cut-out", ha="center", va="bottom", fontsize=7.3, color="#2C6589")
            _arrow(ax, 0.30, 0.28, 0.38, 0.28, "#BA4B53")
            _arrow(ax, 0.55, 0.34, 0.66, 0.63, "#2C6589", rad=0.18)
        else:
            _draw_car(ax, 0.21, 0.28, "#BA4B53")
            _draw_car(ax, 0.57, 0.73, "#2C6589", length=0.105)
            _draw_car(ax, 0.85, 0.28, "#7B888E")
            ax.text(0.21, 0.64, r"Ego ($v_e$)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#24323D")
            ax.text(0.45, 0.68, "Intruder", ha="right", va="bottom", fontsize=7.3, fontweight="bold", color="#24323D")
            ax.text(0.71, 0.64, "Encroach", ha="center", va="bottom", fontsize=7.3, color="#A83747")
            ax.text(0.85, 0.64, "Lead", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#24323D")
            _arrow(ax, 0.30, 0.28, 0.42, 0.28, "#BA4B53")
            _arrow(ax, 0.57, 0.63, 0.57, 0.35, "#A83747")
        ax.text(0.50, -0.17 if idx == 2 else -0.13, sub, transform=ax.transAxes,
                ha="center", va="top", fontsize=7.3, color="#465460")

    # Panel e: Normalized RSS safety envelope
    panel_label(ax_e, 4, "Trajectory-derived normalized RSS safety envelope (zero extra simulation calls)", y=1.05)
    ax_e.set_facecolor("#FAFBFD")
    ax_e.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    for s in ax_e.spines.values():
        s.set_visible(True)
        s.set_color("#C6D0D8")
        s.set_linewidth(0.65)

    # Dashed RSS envelope box around Ego
    env = Rectangle((0.06, 0.16), 0.35, 0.68, facecolor="none", edgecolor="#2E5B88",
                    linestyle="--", linewidth=1.0, zorder=2)
    ax_e.add_patch(env)
    _draw_car(ax_e, 0.16, 0.52, "#BA4B53", length=0.095, height=0.27)
    _draw_car(ax_e, 0.47, 0.56, "#2C6589", length=0.095, height=0.27)
    ax_e.text(0.16, 0.72, "Ego e", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#24323D")
    ax_e.text(0.47, 0.75, "Obj. k", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#24323D")
    _arrow(ax_e, 0.215, 0.52, 0.405, 0.52, "#2E5B88", lw=0.95)
    _arrow(ax_e, 0.405, 0.52, 0.215, 0.52, "#2E5B88", lw=0.95)
    ax_e.text(0.31, 0.56, r"$d_\parallel(e,k)$", ha="center", va="bottom", fontsize=7.5, color="#2E5B88")
    _arrow(ax_e, 0.16, 0.17, 0.16, 0.37, "#2E5B88", lw=0.9)
    _arrow(ax_e, 0.16, 0.37, 0.16, 0.17, "#2E5B88", lw=0.9)
    ax_e.text(0.135, 0.27, r"$d_\perp$", ha="right", va="center", fontsize=7.5, color="#2E5B88")
    ax_e.text(0.31, 0.05, r"Offset $(\Delta x, \Delta y)$ vs. $D_q = h_e + h_k + d_q$",
              ha="center", va="bottom", fontsize=7.4, color="#465460")

    # Right formula card
    card = FancyBboxPatch((0.555, 0.12), 0.425, 0.76,
                          boxstyle="round,pad=0.015,rounding_size=0.025",
                          facecolor="white", edgecolor="#9BB0C1", linewidth=0.85, zorder=3)
    ax_e.add_patch(card)
    formula_txt = (
        "Disjunctive normalized margin $z_a(x)$\n"
        r"$s_q(\tau) = \delta_q(\tau)/D_q(\tau) - 1,\ \ q\in\{1,2,3,4\}$" + "\n"
        r"$z_a(x) = \mathrm{min}_{\tau, k}\ \mathrm{max}_{q}\ s_q(\tau)$" + "\n"
        r"$z_a > 0$: safe   |   $z_a = 0$: edge   |   $z_a < 0$: violation"
    )
    ax_e.text(0.768, 0.50, formula_txt, ha="center", va="center", fontsize=7.6,
              linespacing=1.42, color="#24323D", zorder=4)

    return finish(fig, [*axes, ax_e], "scenario_rss_geometry")


def run():
    with plt.rc_context(STYLE):
        return [draw_motivation(), draw_scenario_rss()]


if __name__ == "__main__":
    run()
