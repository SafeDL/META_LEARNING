"""Publish IEEE Transactions-grade figures for HRT-JF across all four empirical layers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import roc_auc_score

from experiments.atbd.interactive.benchmark import _ads_block_bootstrap
from experiments.atbd.interactive.sparse_scenes import W1
from experiments.plotting.export import finish, panel_label
from experiments.plotting.style import STYLE, WIDTH, plt
from experiments.protocol import ROOT
from experiments.storage import read_json, write_json_text

PAPER_FIGURES = ROOT / "figures" / "paper"
PAPER_AUDITS = ROOT / "results" / "atbd" / "paper_figure_audits"

# Low-saturation, print-safe IEEE Transactions palette
PALETTE = {
    "ours": "#1E3A5F",        # Deep slate navy (primary focal color)
    "terracotta": "#B85D43",  # Muted terracotta (Unknown-Unknown / escape)
    "teal": "#3B7A75",        # Muted teal (Known-Unknown / continuous RSS)
    "ochre": "#C28B4E",       # Muted ochre (RGPE-Mean / Clean-Global)
    "steel": "#5F7D95",       # Slate steel (w/o dynamic switching)
    "mauve": "#856A84",       # Muted mauve (w/o joint RSS)
    "sage": "#6B8269",        # Muted sage (Target-only GP reference)
    "warm_gray": "#8E959B",   # Warm gray (Pooled GP / Detour)
    "light_gray": "#B8BEC4",  # Light gray (Static Prior / Birchler)
    "sand": "#C2B5A4",        # Muted sand (ScenarioFuzz / Spectre)
    "grid": "#E6EAEE",        # Subtle gridline
    "ink": "#24323D",         # Primary dark slate ink
    "soft_fill": "#F3F6F9",   # Soft panel box fill
}


def _style_axis(ax, *, grid_axis: str = "y") -> None:
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=PALETTE["grid"], linestyle="--", linewidth=0.55)


def _moving_avg(arr: np.ndarray, window: int = 5) -> np.ndarray:
    if window <= 1 or len(arr) < window:
        return arr
    pad = window // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(padded, kernel, mode="valid")[: len(arr)]


def _bootstrap_ci(values: np.ndarray, seed: int = 202) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(arr), size=(4000, len(arr)))
    lo, hi = np.quantile(arr[draw].mean(axis=1), (0.025, 0.975))
    return mean, float(lo), float(hi)


# ---------------------------------------------------------------------------
# Fig 1: Problem Motivation & Unified HRT-JF Architecture
# ---------------------------------------------------------------------------
def draw_fig1(*, figures: Path = PAPER_FIGURES, audits: Path = PAPER_AUDITS) -> None:
    with plt.rc_context(STYLE):
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(WIDTH, 3.05), gridspec_kw={"width_ratios": [1.0, 1.32]}
        )
        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.08, top=0.90, wspace=0.14)

        # Panel (a): Known-Unknown -> Unknown-Unknown landscape
        gx, gy = np.meshgrid(np.linspace(0, 1, 140), np.linspace(0, 1, 140))
        ku_field = np.exp(-((gx - 0.25) ** 2 / 0.018 + (gy - 0.30) ** 2 / 0.024))
        uu_field = np.exp(-((gx - 0.77) ** 2 / 0.014 + (gy - 0.72) ** 2 / 0.018))
        ax_a.contourf(gx, gy, ku_field, levels=[0.25, 0.55, 0.85, 1.1],
                      colors=["#DCEAE8", "#A7CEC9", "#5C9993"], alpha=0.85)
        ax_a.contourf(gx, gy, uu_field, levels=[0.28, 0.58, 0.85, 1.1],
                      colors=["#F1DCD5", "#DDA695", "#C47158"], alpha=0.88)

        # Static/pooled path trapped in KU
        ax_a.plot([0.10, 0.23, 0.28, 0.24], [0.16, 0.28, 0.36, 0.31],
                  linestyle="--", color=PALETTE["warm_gray"], linewidth=1.35, label="Static / Pooled")
        ax_a.scatter([0.24], [0.31], color=PALETTE["warm_gray"], s=22, zorder=5)

        # HRT-JF escape trajectory
        tx = [0.10, 0.22, 0.31, 0.45, 0.61, 0.76]
        ty = [0.16, 0.25, 0.34, 0.44, 0.57, 0.72]
        ax_a.plot(tx, ty, color=PALETTE["ours"], linewidth=1.95, zorder=6, label="HRT-JF (Ours)")
        ax_a.scatter([0.76], [0.72], color=PALETTE["terracotta"], edgecolor=PALETTE["ours"],
                     linewidth=0.9, s=36, zorder=7)
        ax_a.annotate("", xy=(0.74, 0.70), xytext=(0.64, 0.60),
                      arrowprops=dict(arrowstyle="->", color=PALETTE["ours"], lw=1.6), zorder=7)

        ax_a.text(0.25, 0.11, "Known-Unknown\n(History support)", ha="center", va="top",
                  fontsize=6.8, color=PALETTE["teal"], fontweight="bold")
        ax_a.text(0.76, 0.90, "Unknown-Unknown\n(180° sparse island)", ha="center", va="bottom",
                  fontsize=6.8, color=PALETTE["terracotta"], fontweight="bold")
        ax_a.text(0.50, 0.43, r"$\phi_{\mathrm{raw}}(x)=x$" + "\nescape", ha="left", va="top",
                  fontsize=6.6, color=PALETTE["ours"])
        ax_a.text(0.14, 0.46, "Trapped\nin prior", ha="center", va="bottom",
                  fontsize=6.4, color=PALETTE["warm_gray"])

        ax_a.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[],
                 xlabel="Normalized parameter axis 1", ylabel="Normalized parameter axis 2")
        ax_a.legend(loc="upper left", frameon=False, fontsize=6.5, handlelength=1.8)
        panel_label(ax_a, 0, "Failure-shift problem")

        # Panel (b): Three-innovation closed-loop architecture
        ax_b.set(xlim=(0, 10), ylim=(0, 6.2), xticks=[], yticks=[])
        ax_b.axis("off")

        def box(x, y, w, h, title, body, fc, ec, title_color=None):
            patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
                                   facecolor=fc, edgecolor=ec, linewidth=0.95)
            ax_b.add_patch(patch)
            ax_b.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                      fontsize=7.1, fontweight="bold", color=title_color or PALETTE["ink"])
            ax_b.text(x + w / 2, y + h / 2 - 0.16, body, ha="center", va="center",
                      fontsize=6.35, color=PALETTE["ink"], linespacing=1.25)

        def arrow(x0, y0, x1, y1, color=PALETTE["ink"]):
            ax_b.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                           mutation_scale=9, linewidth=1.0, color=color))

        # Innovation 1
        box(0.25, 4.35, 9.5, 1.50,
            "Innovation 1: Offline Per-Source Joint Prior",
            "Shared-private two-output deep GP (Binary collision + Continuous RSS)\n"
            "Source-held-out representation + per-source posterior (Δμ_s, R_s)",
            "#EAF2F1", PALETTE["teal"], PALETTE["teal"])

        # Innovation 2
        box(0.25, 2.25, 9.5, 1.60,
            "Innovation 2: Dual-Space Branches & Collision-Only Fixed-Share",
            "S history branches + shared residual + neural-free physical raw branch (φ_raw(x)=x)\n"
            "Joint intra-branch fit; collision-only group-balanced switching (0.50 / 0.25 / 0.25)",
            "#EBF0F5", PALETTE["ours"], PALETTE["ours"])

        # Innovation 3
        box(0.25, 0.20, 5.45, 1.55,
            "Innovation 3: Escape-Gated Exploration",
            r"Prior-normalized raw std $\tilde{s}_{\mathrm{raw}} \in [0,1]$" + "\n"
            "w_raw-gated logit boost + cosine annealing",
            "#F7ECE8", PALETTE["terracotta"], PALETTE["terracotta"])

        # Dual Downstream Applications
        box(6.25, 0.20, 3.50, 1.55,
            "Unified Deployment",
            "Active discovery (H = B)\n"
            "Multi-round regression (H = 500)",
            PALETTE["soft_fill"], PALETTE["steel"], PALETTE["ink"])

        arrow(5.0, 4.32, 5.0, 3.88, PALETTE["teal"])
        arrow(3.0, 2.22, 3.0, 1.78, PALETTE["ours"])
        arrow(5.74, 0.98, 6.22, 0.98, PALETTE["terracotta"])
        panel_label(ax_b, 1, "HRT-JF unified architecture")

        finish(fig, (ax_a, ax_b), "fig1_problem_and_architecture", figures=figures, audits=audits)


# ---------------------------------------------------------------------------
# Fig 2: W1 Dual-Regime Normalized Recall & Efficiency
# ---------------------------------------------------------------------------
def draw_fig2(*, figures: Path = PAPER_FIGURES, audits: Path = PAPER_AUDITS) -> None:
    rep = read_json(ROOT / "results/atbd/sparse_island/gate_s2.json")
    seeds = ("11", "23", "37", "53", "71")
    budget = 180
    q = np.arange(budget + 1)

    ku_tasks = [t for t in rep["tasks"] if not t["unknown_unknown"]]
    uu_tasks = [t for t in rep["tasks"] if t["unknown_unknown"]]

    def cohort_recall_curve(tasks: list, arm: str) -> np.ndarray:
        per_task = [np.mean([t["seeds"][s][arm]["recall_curve"] for s in seeds], axis=0) for t in tasks]
        return np.mean(per_task, axis=0) * 100.0

    #Wall times per method across all 30 trials
    wall_by_m: dict[str, float] = {}
    for m in rep["methods"]:
        rs = [r["decision_s"] for r in rep["resources"] if r["method"] == m]
        wall_by_m[m] = float(np.mean(rs))

    curve_specs = [
        ("escape_ucb", "Ours", PALETTE["ours"], "-", 1.95, 6),
        ("without_dynamic_switching", "w/o dynamic switching", PALETTE["steel"], "-.", 1.15, 4),
        ("rgpe_mean", "RGPE-Mean", PALETTE["ochre"], ":", 1.25, 4),
        ("target_only_50", "Target-only GP (50-step)", PALETTE["sage"], "--", 1.15, 3),
        ("pooled_gp", "Pooled GP", PALETTE["warm_gray"], "-.", 1.05, 2),
        ("static_prior", "Static Prior", PALETTE["light_gray"], "--", 1.05, 2),
    ]

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.85), gridspec_kw={"width_ratios": [1.0, 1.0, 1.08]})
        fig.subplots_adjust(left=0.068, right=0.985, bottom=0.25, top=0.90, wspace=0.27)

        # Panel (a): Known-Unknown
        ax = axes[0]
        _style_axis(ax)
        for arm, label, color, ls, lw, zo in curve_specs:
            if arm == "without_dynamic_switching":
                continue
            y = cohort_recall_curve(ku_tasks, arm)
            ax.plot(q, y, label=label, color=color, linestyle=ls, linewidth=lw, zorder=zo)
        ax.axhline(50, color=PALETTE["light_gray"], linestyle=":", linewidth=0.75, zorder=1)
        ax.annotate("Q50: 44.3 vs 80.9\n(1.8× faster)", xy=(44.3, 50), xytext=(62, 24),
                    fontsize=6.4, color=PALETTE["ours"], fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=PALETTE["ours"], lw=0.8))
        ax.set(xlabel="Paid queries", ylabel="Recall (%) ↑", xlim=(0, budget), ylim=(0, 104),
               xticks=(0, 20, 60, 100, 140, 180), yticks=(0, 25, 50, 75, 100))
        panel_label(ax, 0, "Known-Unknown (3 ADS)")

        # Panel (b): Unknown-Unknown 180-deg
        ax = axes[1]
        _style_axis(ax)
        for arm, label, color, ls, lw, zo in curve_specs:
            y = cohort_recall_curve(uu_tasks, arm)
            ax.plot(q, y, label=label, color=color, linestyle=ls, linewidth=lw, zorder=zo)
        ax.annotate("+59.9 pp vs Static/Pooled\n+13.5 pp vs w/o switching",
                    xy=(176, 61.5), xytext=(36, 77),
                    fontsize=6.2, color=PALETTE["ours"], fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=PALETTE["ours"], lw=0.8))
        ax.text(105, 5.5, "Static / Pooled: 2.3%–2.5%", fontsize=6.1, color=PALETTE["warm_gray"])
        ax.set(xlabel="Paid queries", ylabel="Recall (%) ↑", xlim=(0, budget), ylim=(0, 104),
               xticks=(0, 20, 60, 100, 140, 180), yticks=(0, 25, 50, 75, 100))
        panel_label(ax, 1, "Unknown-Unknown (3 ADS)")

        # Panel (c): Mid-budget R(100) balance + runtime
        ax = axes[2]
        _style_axis(ax)
        bar_arms = ["escape_ucb", "without_dynamic_switching", "rgpe_mean", "target_only_50", "pooled_gp", "static_prior"]
        bar_labels = ["Ours\n(28s)", "w/o sw.\n(28s)", "RGPE\n(2s)", "TGP-50\n(137s)", "Pooled\n(367s)", "Static\n(0s)"]
        ku_r100 = [rep["cohorts"]["known_unknown"]["metrics"][a]["r100"]["mean"] * 100 for a in bar_arms]
        uu_r100 = [rep["cohorts"]["unknown_unknown"]["metrics"][a]["r100"]["mean"] * 100 for a in bar_arms]
        x = np.arange(len(bar_arms))
        w = 0.36
        bars_ku = ax.bar(x - w / 2, ku_r100, width=w, color=PALETTE["teal"], alpha=0.88, label="KU R(100) ↑")
        bars_uu = ax.bar(x + w / 2, uu_r100, width=w, color=PALETTE["terracotta"], alpha=0.90, label="UU R(100) ↑")
        # Highlight Ours bars with dark navy edge
        bars_ku[0].set_edgecolor(PALETTE["ours"])
        bars_ku[0].set_linewidth(1.1)
        bars_uu[0].set_edgecolor(PALETTE["ours"])
        bars_uu[0].set_linewidth(1.1)
        ax.text(x[0] - w / 2, ku_r100[0] + 2.0, f"{ku_r100[0]:.0f}", ha="center", va="bottom",
                fontsize=6.0, fontweight="bold", color=PALETTE["teal"])
        ax.text(x[0] + w / 2, uu_r100[0] + 2.0, f"{uu_r100[0]:.0f}", ha="center", va="bottom",
                fontsize=6.0, fontweight="bold", color=PALETTE["terracotta"])
        ax.set(ylabel="R(100) (%) ↑", ylim=(0, 108), xticks=x, yticks=(0, 25, 50, 75, 100))
        ax.set_xticklabels(bar_labels, fontsize=6.1)
        ax.legend(loc="upper right", frameon=False, fontsize=6.2, handlelength=1.2)
        panel_label(ax, 2, "Balance at B = 100 & runtime")

        handles, _ = axes[1].get_legend_handles_labels()
        finish(fig, axes, "fig2_w1_dual_regime", handles, ncol=3, figures=figures, audits=audits)


# ---------------------------------------------------------------------------
# Fig 3: W1 180-deg Physical Islands, w_raw Evolution & Ablations
# ---------------------------------------------------------------------------
def draw_fig3(*, figures: Path = PAPER_FIGURES, audits: Path = PAPER_AUDITS) -> None:
    rep = read_json(ROOT / "results/atbd/sparse_island/gate_s2.json")
    hist_dir = ROOT / "results/atbd/sparse_island/banks/history/highway" / W1
    targ_dir = ROOT / "results/atbd/sparse_island/banks/target/highway" / W1

    # Load native banks for (cutin_gap_m, cutin_rel_speed_mps) = features[1], features[2]
    h_rows = []
    for p in sorted(hist_dir.glob("*.json.gz")):
        h_rows.extend(read_json(p))
    uu_names = ("target_ppo", "decision_transformer", "online_mc_ppo")
    uu_rows = []
    for name in uu_names:
        uu_rows.extend(read_json(targ_dir / f"{name}.json.gz"))

    # Grid over cutin_gap_m [10, 36] x cutin_rel_speed_mps [-7, 1.5]
    gx_edges = np.linspace(10.0, 36.0, 9)
    gy_edges = np.linspace(-7.0, 1.5, 9)
    diff_grid = np.full((8, 8), np.nan)
    h_pts = np.array([[r["coordinate"][2], r["coordinate"][3], int(r["collision"])] for r in h_rows], dtype=float)
    u_pts = np.array([[r["coordinate"][2], r["coordinate"][3], int(r["collision"])] for r in uu_rows], dtype=float)

    for iy in range(8):
        for ix in range(8):
            hm = (h_pts[:, 0] >= gx_edges[ix]) & (h_pts[:, 0] < gx_edges[ix + 1] + 1e-6) & \
                 (h_pts[:, 1] >= gy_edges[iy]) & (h_pts[:, 1] < gy_edges[iy + 1] + 1e-6)
            um = (u_pts[:, 0] >= gx_edges[ix]) & (u_pts[:, 0] < gx_edges[ix + 1] + 1e-6) & \
                 (u_pts[:, 1] >= gy_edges[iy]) & (u_pts[:, 1] < gy_edges[iy + 1] + 1e-6)
            if hm.sum() >= 3 and um.sum() >= 3:
                diff_grid[iy, ix] = (u_pts[um, 2].mean() - h_pts[hm, 2].mean()) * 100.0

    seeds = ("11", "23", "37", "53", "71")
    ku_tasks = [t for t in rep["tasks"] if not t["unknown_unknown"]]
    task_by_name = {t["target"]: t for t in rep["tasks"]}

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.95), gridspec_kw={"width_ratios": [1.05, 1.0, 1.05]})
        fig.subplots_adjust(left=0.068, right=0.985, bottom=0.22, top=0.90, wspace=0.50)

        # Panel (a): 2D physical grid heatmap
        ax = axes[0]
        cmap = LinearSegmentedColormap.from_list("ku_uu", [PALETTE["teal"], "#F7F7F5", PALETTE["terracotta"]])
        cmap.set_bad("#EEF1F4")
        vmax = float(np.nanmax(np.abs(diff_grid)))
        im = ax.imshow(diff_grid, origin="lower", aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax,
                       extent=(10.0, 36.0, -7.0, 1.5))
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=6.0)
        cbar.set_label("ΔRate (%)", fontsize=6.0, labelpad=2)
        ax.text(14.5, -5.6, "History\n(cut_in)", fontsize=6.3, color=PALETTE["ink"],
                fontweight="bold", ha="center")
        ax.text(29.5, 0.3, "UU island\n(escape_rear)", fontsize=6.3, color=PALETTE["ink"],
                fontweight="bold", ha="center")
        ax.set(xlabel="Cut-in gap (m)", ylabel="Cut-in rel. speed (m/s)")
        panel_label(ax, 0, "Antipodal 180° islands")

        # Panel (b): Smoothed w_raw evolution
        ax = axes[1]
        _style_axis(ax)
        q_w = np.arange(1, 181)
        ku_w = np.mean([[t["seeds"][s]["escape_ucb"]["w_raw_prequery"] for s in seeds] for t in ku_tasks], axis=(0, 1))
        ax.plot(q_w, _moving_avg(ku_w, 7), color=PALETTE["teal"], lw=1.65, label="KU mean (3 ADS)")
        for name, label, color in (
            ("decision_transformer", "Decision Transformer", PALETTE["ours"]),
            ("online_mc_ppo", "OnlineMC-PPO", PALETTE["terracotta"]),
            ("target_ppo", "PPO (1.9% sparse)", PALETTE["ochre"]),
        ):
            w_arr = np.mean([task_by_name[name]["seeds"][s]["escape_ucb"]["w_raw_prequery"] for s in seeds], axis=0)
            ax.plot(q_w, _moving_avg(w_arr, 7), color=color, lw=1.65, label=label)
        ax.axhline(0.10, color=PALETTE["light_gray"], linestyle="--", lw=0.8)
        ax.set(xlabel="Paid queries", ylabel=r"Raw weight $w_{\mathrm{raw}}$",
               xlim=(1, 180), ylim=(0, 1.0), xticks=(1, 40, 80, 120, 180), yticks=(0, 0.25, 0.5, 0.75, 1.0))
        panel_label(ax, 1, "Adaptive escape weight")

        # Panel (c): Ablations + extreme-sparse target_ppo rescue
        ax = axes[2]
        _style_axis(ax)
        # Left two: paired gains (percentage points)
        uu_sw = rep["cohorts"]["unknown_unknown"]["paired_effects"]["without_dynamic_switching"]["r180"]
        all_rss = rep["cohorts"]["all"]["paired_effects"]["without_rss_joint"]["r_uu100"]
        # Right four: target_ppo R(180)
        ppo_row = task_by_name["target_ppo"]["seeds"]
        ppo_ours = np.mean([ppo_row[s]["escape_ucb"]["r180"] * 100 for s in seeds])
        ppo_nosw = np.mean([ppo_row[s]["without_dynamic_switching"]["r180"] * 100 for s in seeds])
        ppo_norss = np.mean([ppo_row[s]["without_rss_joint"]["r180"] * 100 for s in seeds])
        ppo_stat = np.mean([ppo_row[s]["static_prior"]["r180"] * 100 for s in seeds])

        xs = np.array([0.0, 1.0, 2.35, 3.25, 4.15, 5.05])
        heights = [
            uu_sw["mean"] * 100,
            all_rss["mean"] * 100,
            ppo_ours,
            ppo_nosw,
            ppo_norss,
            ppo_stat,
        ]
        colors = [
            PALETTE["ours"], PALETTE["teal"],
            PALETTE["ours"], PALETTE["steel"], PALETTE["mauve"], PALETTE["light_gray"],
        ]
        ax.bar(xs, heights, width=0.68, color=colors, edgecolor=PALETTE["ink"], linewidth=0.45)
        for idx, row in ((0, uu_sw), (1, all_rss)):
            m = row["mean"] * 100
            lo = max(0.0, m - row["low"] * 100)
            hi = max(0.0, row["high"] * 100 - m)
            ax.errorbar(xs[idx], m, yerr=[[lo], [hi]], fmt="none", ecolor=PALETTE["ink"], elinewidth=0.9, capsize=2.5)
        for i, h in enumerate(heights):
            y_txt = (uu_sw["high"] * 100 if i == 0 else all_rss["high"] * 100 if i == 1 else h) + 1.0
            prefix = "+" if i < 2 else ""
            ax.text(xs[i], y_txt, f"{prefix}{h:.1f}", ha="center", va="bottom",
                    fontsize=6.0, fontweight="bold" if i in (0, 1, 2) else "normal")
        ax.axvline(1.68, color=PALETTE["warm_gray"], linestyle=":", linewidth=0.9)
        ax.text(0.5, 33.2, "Paired gain\n(pp ↑)", ha="center", va="top", fontsize=6.1, color=PALETTE["ink"])
        ax.text(3.7, 33.2, "PPO R(180)\n(100% outside ↑)", ha="center", va="top", fontsize=6.1, color=PALETTE["ink"])
        ax.set(ylabel="Gain (pp) / Recall (%)", ylim=(0, 35), xticks=xs, yticks=(0, 10, 20, 30))
        ax.set_xticklabels(["ΔUU\nSw.", "ΔUU₁₀₀\nRSS", "Ours", "w/o\nSw.", "w/o\nRSS", "Static\n/Pool"], fontsize=5.9)
        panel_label(ax, 2, "Ablation & PPO rescue")

        handles, _ = axes[1].get_legend_handles_labels()
        finish(fig, axes, "fig3_w1_mechanism_and_ablation", handles, ncol=4, figures=figures, audits=audits)


# ---------------------------------------------------------------------------
# Fig 4: Stage 3 Multi-Agent Interactive Benchmark (18 tasks x 5 seeds)
# ---------------------------------------------------------------------------
def draw_fig4(*, figures: Path = PAPER_FIGURES, audits: Path = PAPER_AUDITS) -> None:
    p3 = read_json(ROOT / "results/atbd/interactive/stage3/gate_p3_summary.json")
    tasks = p3["tasks"]
    seeds = p3["seeds"]
    blocks = [{**t, "target": f"{t['platform']}:{t['target']}"} for t in tasks]

    baselines = [
        ("target_only_50", "Target-only\nGP-50", PALETTE["sage"]),
        ("rgpe_mean", "RGPE-\nMean", PALETTE["ochre"]),
        ("pooled_gp", "Pooled\nGP", PALETTE["warm_gray"]),
        ("scenario_fuzz", "Scenario-\nFuzz", PALETTE["sand"]),
        ("static_prior", "Static\nPrior", PALETTE["light_gray"]),
    ]
    b_stats = [_ads_block_bootstrap(blocks, "escape_ucb", k, "c_budget", seeds) for k, _, _ in baselines]

    low_blocks = [b for b in blocks if b["total_collisions"] / 1000.0 < 0.25]
    high_blocks = [b for b in blocks if b["total_collisions"] / 1000.0 >= 0.40]
    strat = {
        "low_cb": _ads_block_bootstrap(low_blocks, "escape_ucb", "target_only_50", "c_budget", seeds),
        "low_c1": _ads_block_bootstrap(low_blocks, "escape_ucb", "target_only_50", "c_100", seeds),
        "high_cb": _ads_block_bootstrap(high_blocks, "escape_ucb", "target_only_50", "c_budget", seeds),
        "high_c1": _ads_block_bootstrap(high_blocks, "escape_ucb", "target_only_50", "c_100", seeds),
    }

    abls = [
        ("without_dynamic_switching", "c_budget", "Δc_budget\n(w/o Sw.)", PALETTE["ours"]),
        ("without_dynamic_switching", "outside_collisions", "Δoutside\n(w/o Sw.)", PALETTE["steel"]),
        ("without_rss_joint", "c_100", "Δc_100\n(w/o RSS)", PALETTE["teal"]),
        ("without_rss_joint", "collision_components_hit", "Δcomp\n(w/o RSS)", PALETTE["mauve"]),
    ]
    a_stats = [_ads_block_bootstrap(blocks, "escape_ucb", arm, met, seeds) for arm, met, _, _ in abls]

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.80), gridspec_kw={"width_ratios": [1.15, 0.95, 1.0]})
        fig.subplots_adjust(left=0.068, right=0.985, bottom=0.19, top=0.90, wspace=0.29)

        # Panel (a): External baselines paired gains
        ax = axes[0]
        _style_axis(ax)
        xs = np.arange(len(baselines))
        means = [s["mean"] for s in b_stats]
        lo = [max(0.0, s["mean"] - s["low"]) for s in b_stats]
        hi = [max(0.0, s["high"] - s["mean"]) for s in b_stats]
        ax.bar(xs, means, width=0.58, color=[c for _, _, c in baselines], edgecolor=PALETTE["ink"], lw=0.45)
        ax.errorbar(xs, means, yerr=[lo, hi], fmt="none", ecolor=PALETTE["ink"], elinewidth=0.9, capsize=2.5)
        for i, s in enumerate(b_stats):
            ax.text(xs[i], s["high"] + 1.1, f"+{s['mean']:.1f}", ha="center", va="bottom",
                    fontsize=6.1, fontweight="bold")
        ax.set(ylabel="Ours − Baseline Δc_budget ↑", ylim=(0, 62), xticks=xs)
        ax.set_xticklabels([lbl for _, lbl, _ in baselines], fontsize=5.9)
        panel_label(ax, 0, "18-task paired gain")

        # Panel (b): Crash-rate stratification vs Target-only GP (50-step)
        ax = axes[1]
        _style_axis(ax)
        xg = np.array([0.0, 1.0])
        w = 0.34
        for offset, key, color, label in (
            (-w / 2, "cb", PALETTE["ours"], "Δc_budget ↑"),
            (w / 2, "c1", PALETTE["teal"], "Δc_100 ↑"),
        ):
            st_pair = [strat[f"low_{key}"], strat[f"high_{key}"]]
            ms = [s["mean"] for s in st_pair]
            ylo = [max(0.0, s["mean"] - s["low"]) for s in st_pair]
            yhi = [max(0.0, s["high"] - s["mean"]) for s in st_pair]
            ax.bar(xg + offset, ms, width=w, color=color, edgecolor=PALETTE["ink"], lw=0.45, label=label)
            ax.errorbar(xg + offset, ms, yerr=[ylo, yhi], fmt="none", ecolor=PALETTE["ink"], elinewidth=0.9, capsize=2.5)
            for j, s in enumerate(st_pair):
                ax.text(xg[j] + offset, s["high"] + 0.9, f"+{s['mean']:.1f}", ha="center", va="bottom",
                        fontsize=6.0, fontweight="bold")
        ax.axhline(0, color=PALETTE["ink"], linewidth=0.6)
        ax.set(ylabel="Ours − TGP-50 gain ↑", ylim=(-3, 35), xticks=xg)
        ax.set_xticklabels(["Sparse/Mod.\n(<25%, n=5)", "Saturated\n(≥40%, n=13)"], fontsize=6.1)
        ax.legend(loc="upper right", frameon=False, fontsize=6.2, handlelength=1.2)
        panel_label(ax, 1, "Crash-rate stratification")

        # Panel (c): Single-component ablations
        ax = axes[2]
        _style_axis(ax)
        xa = np.arange(len(abls))
        am = [s["mean"] for s in a_stats]
        alo = [max(0.0, s["mean"] - s["low"]) for s in a_stats]
        ahi = [max(0.0, s["high"] - s["mean"]) for s in a_stats]
        ax.bar(xa, am, width=0.56, color=[c for _, _, _, c in abls], edgecolor=PALETTE["ink"], lw=0.45)
        ax.errorbar(xa, am, yerr=[alo, ahi], fmt="none", ecolor=PALETTE["ink"], elinewidth=0.9, capsize=2.5)
        for i, s in enumerate(a_stats):
            ax.text(xa[i], s["high"] + 0.25, f"+{s['mean']:.2f}", ha="center", va="bottom",
                    fontsize=6.0, fontweight="bold")
        ax.set(ylabel="Ablation gain (count ↑)", ylim=(0, 10.6), xticks=xa)
        ax.set_xticklabels([lbl for _, _, lbl, _ in abls], fontsize=5.8)
        panel_label(ax, 2, "Component ablations")

        finish(fig, axes, "fig4_stage3_interactive", figures=figures, audits=audits)


# ---------------------------------------------------------------------------
# Fig 5: G4 48-Task Multi-Round Fixed-Suite Regression
# ---------------------------------------------------------------------------
def draw_fig5(*, figures: Path = PAPER_FIGURES, audits: Path = PAPER_AUDITS) -> None:
    g4 = read_json(ROOT / "results/atbd/interactive/stage3/fixed_regression_g4.json")
    rows = g4["rows"]

    archs = [
        ("ppo", "PPO"),
        ("continuous_sac", "SAC"),
        ("dqn_continual", "DQN-Cont."),
        ("social_attention_ddqn", "DDQN-Attn"),
    ]
    methods = [
        ("unified", "Ours", PALETTE["ours"]),
        ("sdc_scissor", "SDC-Scissor", PALETTE["ochre"]),
        ("detour", "Detour", PALETTE["steel"]),
        ("spectre", "Spectre", PALETTE["warm_gray"]),
        ("birchler", "Birchler", PALETTE["light_gray"]),
    ]

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.85), gridspec_kw={"width_ratios": [1.22, 0.92, 0.95]})
        fig.subplots_adjust(left=0.072, right=0.985, bottom=0.25, top=0.90, wspace=0.30)

        # Panel (a): Q90 by architecture
        ax = axes[0]
        _style_axis(ax)
        xa = np.arange(len(archs))
        w = 0.155
        for idx, (mkey, mlabel, color) in enumerate(methods):
            vals = [np.mean([r["metrics"][mkey]["q90"] for r in rows if r["case"][0] == ak]) for ak, _ in archs]
            offset = (idx - 2) * w
            ax.bar(xa + offset, vals, width=w, color=color, edgecolor=PALETTE["ink"], lw=0.35, label=mlabel)
            if idx == 0:
                for j, v in enumerate(vals):
                    ax.text(xa[j] + offset, v + 35, f"{v:.0f}", ha="center", va="bottom",
                            fontsize=5.8, fontweight="bold", color=PALETTE["ours"])
        ax.text(0.03, 0.94, "47/48 wins overall", transform=ax.transAxes, fontsize=6.4,
                fontweight="bold", color=PALETTE["ours"], va="top")
        ax.set(ylabel=r"Mean $Q_{90}$ queries ↓", ylim=(0, 2050), xticks=xa)
        ax.set_xticklabels([al for _, al in archs], fontsize=6.2)
        panel_label(ax, 0, "48-task regression cost")

        # Panel (b): Paired Q90 reduction vs legacy & sealed
        ax = axes[1]
        _style_axis(ax)
        refs = [
            ("legacy_localrel", "vs Legacy\nLocalRel"),
            ("sealed_hrt_jf", "vs Sealed\nHRT-JF"),
            ("sdc_scissor", "vs SDC-\nScissor"),
        ]
        stats = []
        for rk, _ in refs:
            diffs = np.array([r["metrics"]["unified"]["q90"] - r["metrics"][rk]["q90"]
                              for r in rows if rk in r["metrics"]], dtype=float)
            stats.append(_bootstrap_ci(diffs))
        xr = np.arange(len(refs))
        ms = [s[0] for s in stats]
        # plot positive reduction (-Delta Q90) so taller = better, clearly labeled
        red = [-m for m in ms]
        ylo = [max(0.0, (-s[0]) - (-s[2])) for s in stats]
        yhi = [max(0.0, (-s[1]) - (-s[0])) for s in stats]
        ax.bar(xr, red, width=0.52, color=[PALETTE["teal"], PALETTE["ours"], PALETTE["terracotta"]],
               edgecolor=PALETTE["ink"], lw=0.45)
        ax.errorbar(xr, red, yerr=[ylo, yhi], fmt="none", ecolor=PALETTE["ink"], elinewidth=0.9, capsize=2.5)
        for i, s in enumerate(stats):
            ax.text(xr[i], -s[1] + 8.0, f"{s[0]:.1f}", ha="center", va="bottom",
                    fontsize=6.1, fontweight="bold")
        ax.set(ylabel=r"$Q_{90}$ reduction (−Δ$Q_{90}$) ↑", ylim=(0, 390), xticks=xr)
        ax.set_xticklabels([rl for _, rl in refs], fontsize=6.0)
        panel_label(ax, 1, "Paired $Q_{90}$ reduction")

        # Panel (c): SAC multi-round R0->R1->R2 stability & PPO new@100
        ax = axes[2]
        _style_axis(ax)
        rounds = ("R0", "R1", "R2")
        xr_s = np.arange(len(rounds))
        for mkey, mlabel, color, ls, lw in (
            ("unified", "Ours", PALETTE["ours"], "-", 1.9),
            ("sealed_hrt_jf", "Sealed HRT-JF", PALETTE["teal"], "--", 1.25),
            ("sdc_scissor", "SDC-Scissor", PALETTE["ochre"], "-.", 1.25),
            ("detour", "Detour", PALETTE["steel"], ":", 1.25),
        ):
            ys = [np.mean([r["metrics"][mkey]["q90"] for r in rows if r["case"][0] == "continuous_sac" and r["case"][2] == rnd])
                  for rnd in rounds]
            ax.plot(xr_s, ys, color=color, linestyle=ls, linewidth=lw, marker="o", markersize=3.5, label=mlabel)
            if mkey == "unified":
                for j, yv in enumerate(ys):
                    ax.text(xr_s[j], yv - 55, f"{yv:.0f}", ha="center", va="top",
                            fontsize=6.0, fontweight="bold", color=PALETTE["ours"])
        ax.set(ylabel=r"SAC 4-scene mean $Q_{90}$ ↓", ylim=(300, 1520), xticks=xr_s)
        ax.set_xticklabels(["Round 0", "Round 1", "Round 2"], fontsize=6.1)
        ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=5.7, handlelength=1.5, columnspacing=0.9)
        panel_label(ax, 2, "SAC zero-stall across repairs")

        handles, _ = axes[0].get_legend_handles_labels()
        finish(fig, axes, "fig5_g4_regression", handles, ncol=5, figures=figures, audits=audits)


# ---------------------------------------------------------------------------
# Fig 6: Layer 1 Cross-Paradigm E2, W1 RSS Signal & Runtime Efficiency
# ---------------------------------------------------------------------------
def draw_fig6(*, figures: Path = PAPER_FIGURES, audits: Path = PAPER_AUDITS) -> None:
    e2 = read_json(ROOT / "results/atbd/cross_paradigm/summary.json")
    rep = read_json(ROOT / "results/atbd/sparse_island/gate_s2.json")
    p3 = read_json(ROOT / "results/atbd/interactive/stage3/gate_p3_summary.json")
    targ_dir = ROOT / "results/atbd/sparse_island/banks/target/highway" / W1

    # Compute W1 RSS AUROC on 1,200-pt banks
    w1_targets = [
        ("target_idm_mobil", "IDM-\nMOBIL", False),
        ("target_uct", "UCT", False),
        ("target_linear_mpc", "Linear\nMPC", False),
        ("decision_transformer", "Dec.\nTrans.", True),
        ("online_mc_ppo", "OnMC-\nPPO", True),
        ("target_ppo", "PPO", True),
    ]
    aurocs = []
    for tname, lbl, is_uu in w1_targets:
        recs = read_json(targ_dir / f"{tname}.json.gz")
        y = np.array([int(r["collision"]) for r in recs])
        rss = np.array([float(r["rss_risk"]) for r in recs])
        aurocs.append((lbl, float(roc_auc_score(y, rss)), is_uu))

    # Wall times across 3 benchmarks
    w1_wall = {m: float(np.mean([r["decision_s"] for r in rep["resources"] if r["method"] == m]))
               for m in ("escape_ucb", "target_only_50", "pooled_gp")}
    hw_tasks = [t for t in p3["tasks"] if t["platform"] == "highway"]
    md_tasks = [t for t in p3["tasks"] if t["platform"] == "metadrive"]
    hw_wall = {m: float(np.mean([t["seeds"][str(s)][m]["wall_s"] for t in hw_tasks for s in p3["seeds"]]))
               for m in ("escape_ucb", "target_only_50", "pooled_gp")}
    md_wall = {m: float(np.mean([t["seeds"][str(s)][m]["wall_s"] for t in md_tasks for s in p3["seeds"]]))
               for m in ("escape_ucb", "target_only_50", "pooled_gp")}

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.75), gridspec_kw={"width_ratios": [1.0, 1.05, 1.05]})
        fig.subplots_adjust(left=0.068, right=0.985, bottom=0.26, top=0.90, wspace=0.30)

        # Panel (a): E2 multi-budget
        ax = axes[0]
        _style_axis(ax)
        budgets = [50, 100, 200]
        for key, label, color, ls, lw in (
            ("escape_ucb", "Ours", PALETTE["ours"], "-", 1.9),
            ("target_only_unfrozen_50", "Target-only GP (50-step)", PALETTE["sage"], "--", 1.2),
            ("scenario_fuzz", "ScenarioFuzz", PALETTE["sand"], "-.", 1.2),
        ):
            ys = [e2["multi_budget"][key][str(b)]["c_budget"] for b in budgets]
            ax.plot(budgets, ys, color=color, linestyle=ls, linewidth=lw, marker="o", markersize=3.5, label=label)
        ax.annotate("+4.5 vs TGP-50\n+31.4 vs Fuzz", xy=(200, 175.5), xytext=(55, 140),
                    fontsize=6.2, color=PALETTE["ours"], fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=PALETTE["ours"], lw=0.8))
        ax.set(xlabel="Budget B", ylabel="Mean collisions found ↑", xlim=(40, 210), ylim=(25, 195),
               xticks=budgets)
        panel_label(ax, 0, "E2 cross-paradigm (24 tasks)")

        # Panel (b): W1 RSS AUROC
        ax = axes[1]
        _style_axis(ax)
        xb = np.arange(len(aurocs))
        ax.bar(xb, [v for _, v, _ in aurocs], width=0.58,
               color=[PALETTE["terracotta"] if uu else PALETTE["teal"] for _, _, uu in aurocs],
               edgecolor=PALETTE["ink"], lw=0.45)
        ax.axhline(0.5, color=PALETTE["light_gray"], linestyle="--", lw=0.8)
        for i, (_, v, _) in enumerate(aurocs):
            ax.text(xb[i], v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=5.7)
        ax.set(ylabel="Continuous RSS AUROC ↑", ylim=(0.45, 1.12), xticks=xb, yticks=(0.5, 0.7, 0.9, 1.0))
        ax.set_xticklabels([lbl for lbl, _, _ in aurocs], fontsize=5.8)
        panel_label(ax, 1, "W1 RSS gradient (1,200 pts)")

        # Panel (c): Runtime across 3 benchmarks (log scale)
        ax = axes[2]
        _style_axis(ax)
        xc = np.arange(3)
        w = 0.25
        for idx, (mkey, mlabel, color) in enumerate((
            ("escape_ucb", "Ours (CPU)", PALETTE["ours"]),
            ("target_only_50", "Target-only GP-50 (CPU)", PALETTE["sage"]),
            ("pooled_gp", "Pooled GP (CUDA)", PALETTE["warm_gray"]),
        )):
            ys = [w1_wall[mkey], hw_wall[mkey], md_wall[mkey]]
            ax.bar(xc + (idx - 1) * w, ys, width=w, color=color, edgecolor=PALETTE["ink"], lw=0.4, label=mlabel)
        ax.set_yscale("log")
        ax.text(xc[0] + w, w1_wall["pooled_gp"] * 1.18, "13.0×", ha="center", va="bottom",
                fontsize=5.9, fontweight="bold", color=PALETTE["ours"])
        ax.text(xc[1] + w, hw_wall["pooled_gp"] * 1.18, "10.0×", ha="center", va="bottom",
                fontsize=5.9, fontweight="bold", color=PALETTE["ours"])
        ax.text(xc[2] + w, md_wall["pooled_gp"] * 1.18, "12.7×", ha="center", va="bottom",
                fontsize=5.9, fontweight="bold", color=PALETTE["ours"])
        ax.set(ylabel="Algorithm time (s, log) ↓", ylim=(5, 2200), xticks=xc)
        ax.set_xticklabels(["W1\n(1,200)", "Stage 3\nHighway", "Stage 3\nMetaDrive"], fontsize=6.0)
        panel_label(ax, 2, "CPU vs CUDA runtime")

        # Shared legend across (a) and (c)
        h_a, l_a = axes[0].get_legend_handles_labels()
        h_c, l_c = axes[2].get_legend_handles_labels()
        seen = {}
        for handle, label in zip(h_a + h_c, l_a + l_c, strict=True):
            seen.setdefault(label, handle)
        finish(fig, axes, "fig6_layer1_rss_and_efficiency", list(seen.values()), ncol=3, figures=figures, audits=audits)


def main() -> None:
    draw_fig1()
    draw_fig2()
    draw_fig3()
    draw_fig4()
    draw_fig5()
    draw_fig6()
    readme = "\n".join([
        "# HRT-JF 论文主图索引（IEEE Transactions 统一低饱和配色版）",
        "",
        "全部主图由 [paper_figures.py](../../experiments/plotting/paper_figures.py) 从四层已封存/已落盘正式结果只读生成（300 dpi PNG，零新增仿真）。",
        "",
        "| 图号 | 文件 | 论文职责 | 数据源 |",
        "|---|---|---|---|",
        "| Fig. 1 | [fig1_problem_and_architecture.png](fig1_problem_and_architecture.png) | Known-Unknown → Unknown-Unknown 动机与 HRT-JF 三创新闭环结构 | 方法架构 |",
        "| Fig. 2 | [fig2_w1_dual_regime.png](fig2_w1_dual_regime.png) | W1 顺风提速 (1.8×) + 180° 逆风逃生 (+59.9 pp / +13.5 pp) + 算力平衡 | `results/atbd/sparse_island/gate_s2.json` |",
        "| Fig. 3 | [fig3_w1_mechanism_and_ablation.png](fig3_w1_mechanism_and_ablation.png) | W1 物理双孤岛网格、w_raw 自适应跃迁、消融净增益与 PPO 拯救 | `results/atbd/sparse_island/{banks,gate_s2.json}` |",
        "| Fig. 4 | [fig4_stage3_interactive.png](fig4_stage3_interactive.png) | Stage 3 18 任务交互基准对比、碰撞率分层 (<25% vs ≥40%) 与消融 | `results/atbd/interactive/stage3/gate_p3_summary.json` |",
        "| Fig. 5 | [fig5_g4_regression.png](fig5_g4_regression.png) | G4 四架构 48 项多轮修复回归 (47/48 胜出)、配对降幅与 SAC 零退化 | `results/atbd/interactive/stage3/fixed_regression_g4.json` |",
        "| Fig. 6 | [fig6_layer1_rss_and_efficiency.png](fig6_layer1_rss_and_efficiency.png) | E2 跨范式多预算发现、W1 连续 RSS AUROC 与跨基准 10×–13× 加速 | `cross_paradigm/summary.json`, `sparse_island/`, `stage3/` |",
        "",
        "重绘命令：`python -B -m experiments.plotting.paper_figures`",
        "",
    ])
    write_json_text(PAPER_FIGURES / "README.md", readme)
    print(f"Generated 6 IEEE paper figures in {PAPER_FIGURES}")


if __name__ == "__main__":
    main()
