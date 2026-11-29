"""Export the unified 12-ADS evidence figures as IEEE-style audited 600 dpi PNGs."""

import json
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.k_shot import finite_mean
from experiments.lifelong.report import REPORT, read_task, verify_report_links
from experiments.plotting.style import STYLE, audit_figure, plt
from experiments.protocol import ROOT
from experiments.storage import read_json

FIGURES = ROOT / "figures/lifelong_transfer"
WIDTH = 7.16  # IEEE Transactions double-column text width (181.9 mm)

LABELS = {
    "target_idm_mobil": "IDM–MOBIL",
    "target_fvdm_lane": "FVDM",
    "target_linear_mpc": "Linear MPC",
    "target_nonlinear_trajectory": "Nonlinear traj.",
    "target_uct": "UCT",
    "target_beam": "Beam search",
    "target_ppo": "PPO",
    "target_dqn": "Continual DQN",
    "online_mc_ppo": "OnlineMC PPO*",
    "social_attention_ddqn": "Attention DDQN*",
    "decision_transformer": "Decision Trans.*",
    "continuous_sac": "Continuous SAC*",
    "full": "Global weighting",
    "lifelong_full": "Ours method",
    "target_only": "Target-only GP",
    "pooled_history": "Pooled GP",
    "static_prior": "Static prior",
    "random": "Random",
    "scenario_fuzz": "ScenarioFuzz",
    "paired_system_active_evaluation": "Paired system",
    "local_reliability": "+LocalRel",
    "risk_ucb": "+Risk-UCB",
    "frozen": "Frozen weights",
    "fixed": "Fixed sources",
    "naive_append": "Naive append",
    "debiased_append": "Reweighted archive",
    "full_lifelong": "Ours method",
    "sdc_scissor": "SDC-Scissor",
    "detour": "DETOUR",
    "spectre": "SPECTRE",
    "birchler": "Birchler greedy",
}

# Unified IEEE T-ITS high-contrast semantic palette (print & colorblind safe)
COLORS = {
    "lifelong_full": "#C82423",
    "full_lifelong": "#C82423",
    "full": "#4C728A",
    "target_only": "#2878B5",
    "pooled_history": "#7E5A9B",
    "scenario_fuzz": "#3D9970",
    "paired_system_active_evaluation": "#D4822A",
    "static_prior": "#647D94",
    "random": "#7F7F7F",
    "frozen": "#7F7F7F",
    "local_reliability": "#1D8A8A",
    "risk_ucb": "#D9822B",
    "fixed": "#7F7F7F",
    "naive_append": "#C67B2E",
    "debiased_append": "#2E8B8B",
    "sdc_scissor": "#2878B5",
    "detour": "#7E5A9B",
    "spectre": "#D4822A",
    "birchler": "#3D9970",
}

STYLES = {
    "lifelong_full": "-",
    "full_lifelong": "-",
    "full": "--",
    "target_only": "-.",
    "pooled_history": ":",
    "scenario_fuzz": (0, (4, 1.6)),
    "paired_system_active_evaluation": (0, (4, 1.4, 1, 1.4)),
    "static_prior": (0, (1.4, 1.4)),
    "random": (0, (6, 2)),
    "frozen": "--",
    "local_reliability": "--",
    "risk_ucb": "-.",
    "fixed": ":",
    "naive_append": "--",
    "debiased_append": "-.",
}

MARKERS = {
    "lifelong_full": "o",
    "full_lifelong": "o",
    "full": "v",
    "target_only": "s",
    "pooled_history": "D",
    "scenario_fuzz": "^",
    "paired_system_active_evaluation": "P",
    "static_prior": "+",
    "random": "x",
    "frozen": "s",
    "local_reliability": "D",
    "risk_ucb": "^",
}

IEEE_STYLE = {
    **STYLE,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#222222",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#1A1A1A",
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.45,
}

DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "ieee_rdbu",
    ["#A51C24", "#D6604D", "#F4A582", "#F8F9FA", "#92C5DE", "#4393C3", "#1B4F7A"],
)


def _panel_header(ax, index, title="", *, letter_size=8.5, title_size=8.0, offset_y=5):
    ax.annotate(
        chr(97 + index), (0, 1), xycoords="axes fraction",
        xytext=(0, offset_y), textcoords="offset points",
        fontsize=letter_size, fontweight="bold", ha="left", va="bottom",
    )
    if title:
        ax.annotate(
            title, (0, 1), xycoords="axes fraction",
            xytext=(12.5, offset_y), textcoords="offset points",
            fontsize=title_size, ha="left", va="bottom",
        )


def _style_axis(ax, *, grid="y", boxed=False):
    if boxed:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.65)
            spine.set_color("#222222")
    else:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, color="#E5E7EB", linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)


def _line(ax, x, y, method, *, markevery=None, markersize=None, **kwargs):
    main = method in ("lifelong_full", "full_lifelong")
    marker = kwargs.pop("marker", MARKERS.get(method))
    ms = markersize if markersize is not None else (3.3 if main else 2.8)
    mfc = "white" if marker not in ("+", "x", None) else COLORS[method]
    mew = 0.9 if main else 0.75
    return ax.plot(
        x, y, color=COLORS[method], linestyle=STYLES[method], label=LABELS[method],
        linewidth=1.7 if main else 1.0, zorder=6 if main else 3,
        marker=marker, markersize=ms, markevery=markevery,
        markerfacecolor=mfc, markeredgecolor=COLORS[method], markeredgewidth=mew,
        **kwargs,
    )[0]


def _legend(fig, handles, columns, *, y=0.012, columnspacing=1.25, handlelength=2.2):
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, y),
        ncol=columns, frameon=False, handlelength=handlelength,
        columnspacing=columnspacing, handletextpad=0.5,
    )


def _save(fig, axes, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    audit_figure(fig, list(axes), name, report_root=REPORT / "figures")
    fig.savefig(FIGURES / f"{name}.png", dpi=600)
    plt.close(fig)


def discovery(report):
    budget = report["budget"]
    curves = np.asarray(budget["curves"]).mean(1)
    # Hero method first in legend; draw baselines underneath, hero on top
    methods = (
        "lifelong_full", "full", "target_only", "pooled_history",
        "scenario_fuzz", "static_prior", "paired_system_active_evaluation", "random",
    )
    draw_order = tuple(reversed(methods))
    fig, axes = plt.subplots(3, 4, figsize=(WIDTH, 5.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.145, top=0.935, wspace=0.22, hspace=0.34)
    x = np.arange(1, 201)
    mark_idx = [49, 99, 149, 199]
    for t, (target, ax) in enumerate(zip(report["targets"], axes.flat, strict=True)):
        _style_axis(ax, grid="both")
        _panel_header(ax, t, LABELS[target], title_size=7.8)
        ax.axvspan(0, 20, color="#EEF2F6", alpha=0.85, zorder=0)
        ax.axvline(20, color="#B8C2CC", linestyle=":", linewidth=0.65, zorder=1)
        for method in draw_order:
            _line(ax, x, curves[t, budget["methods"].index(method)], method,
                  markevery=mark_idx, markersize=3.1 if method == "lifelong_full" else 2.6)
        ours_end = float(curves[t, budget["methods"].index("lifelong_full"), -1])
        ax.text(
            206, ours_end, f"{ours_end:.0f}",
            ha="left", va="center", fontsize=6.4, fontweight="bold",
            color=COLORS["lifelong_full"], zorder=7,
        )
        if t == 0:
            ax.text(28, 184, "Init (20)", ha="left", va="top", fontsize=6.2, color="#64748B", zorder=2)
        ax.set_xlim(0, 240)
        ax.set_xticks((0, 100, 200))
        ax.set_ylim(0, 208)
        ax.set_yticks((0, 100, 200))
    for ax in axes[-1]:
        ax.set_xlabel("Paid queries")
    for ax in axes[:, 0]:
        ax.set_ylabel("Collisions found ↑")
    handles = [
        Line2D([], [], color=COLORS[m], linestyle=STYLES[m],
               linewidth=1.7 if m == "lifelong_full" else 1.05,
               marker=MARKERS[m], markersize=3.4 if m == "lifelong_full" else 2.9,
               markerfacecolor="white" if MARKERS[m] not in ("+", "x") else COLORS[m],
               markeredgecolor=COLORS[m], markeredgewidth=0.85, label=LABELS[m])
        for m in methods
    ]
    _legend(fig, handles, 4, y=0.012, columnspacing=1.35)
    _save(fig, axes.flat, "discovery_by_ads")


def composition(report):
    budget = report["budget"]
    values = np.asarray(budget["region_counts"]).mean(1)
    methods = ("target_only", "full", "lifelong_full")
    region_colors = ("#2B5B84", "#7FB3D5", "#D95F43")
    labels = ("All 8 in-family ADSs", "Mixed (1–7 in-family)", "Cross-arch. specific (0)")
    fig, axes = plt.subplots(3, 4, figsize=(WIDTH, 5.45), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.145, top=0.935, wspace=0.22, hspace=0.34)
    positions = np.arange(len(methods))
    for t, (target, ax) in enumerate(zip(report["targets"], axes.flat, strict=True)):
        _style_axis(ax, grid="y")
        _panel_header(ax, t, LABELS[target], title_size=7.8)
        levels = values[t, [budget["methods"].index(method) for method in methods]]
        bottom = np.zeros(len(methods))
        for r, (label, color) in enumerate(zip(labels, region_colors, strict=True)):
            heights = levels[:, r]
            ax.bar(
                positions, heights, bottom=bottom, width=0.58, color=color,
                edgecolor="white", linewidth=0.55, zorder=3,
            )
            bottom += heights
        ax.bar(
            [2], [bottom[2]], width=0.58, facecolor="none",
            edgecolor="#1A1A1A", linewidth=0.75, zorder=4,
        )
        y_lbl = bottom[2] + 5.0
        if 176 <= bottom[2] <= 202:
            y_lbl = 204.5
        ax.text(
            2, y_lbl, f"{bottom[2]:.0f}",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#1A1A1A", zorder=5,
        )
        ax.set_xlim(-0.55, 2.55)
        ax.set_ylim(0, 228)
        ax.set_yticks((0, 100, 200))
        ax.set_xticks(positions, ("Target-only\nGP", "Global\nweights", "Ours\nmethod"), fontsize=7.0)
    for ax in axes[:, 0]:
        ax.set_ylabel("Collisions found ↑")
    handles = [
        Patch(facecolor=c, edgecolor="#333333", linewidth=0.4, label=lab)
        for lab, c in zip(labels, region_colors, strict=True)
    ]
    _legend(fig, handles, 3, y=0.015, handlelength=1.8, columnspacing=1.6)
    _save(fig, axes.flat, "discovery_region_composition")


def regions(report):
    budget = report["budget"]
    n = len(report["targets"]) - 4
    values = np.asarray(budget["region_counts"])[n:].mean(1)
    methods = ("lifelong_full", "local_reliability", "risk_ucb", "full", "target_only")
    bar_colors = {
        "lifelong_full": "#C82423",
        "local_reliability": "#1D8A8A",
        "risk_ucb": "#E09132",
        "full": "#7A9AB2",
        "target_only": "#2878B5",
    }
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.15), sharey=False)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.255, top=0.875, wspace=0.23)
    x_labels = ("OnlineMC\nPPO", "Attention\nDDQN", "Decision\nTrans.", "Continuous\nSAC")
    centers = np.arange(4)
    width = 0.155
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * width
    panel_specs = (
        (1, "Mixed response (1–7 in-family)", (0, 136), (0, 30, 60, 90, 120)),
        (2, "Cross-architecture specific (0 in-family)", (0, 44), (0, 10, 20, 30, 40)),
    )
    for idx, (ax, (area, title, ylim, yticks)) in enumerate(zip(axes.flat, panel_specs, strict=True)):
        _style_axis(ax, grid="y")
        _panel_header(ax, idx, title, title_size=8.2, offset_y=6)
        for m_i, method in enumerate(methods):
            heights = values[:, budget["methods"].index(method), area]
            is_hero = method == "lifelong_full"
            ax.bar(
                centers + offsets[m_i], heights, width=width * 0.90,
                color=bar_colors[method],
                edgecolor="#1A1A1A" if is_hero else "white",
                linewidth=0.75 if is_hero else 0.45,
                zorder=4 if is_hero else 3,
            )
        ax.set_xticks(centers, x_labels, fontsize=7.5)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xlim(-0.55, 3.55)
    axes[0].set_ylabel("Collisions found ↑")
    axes[1].set_ylabel("Collisions found ↑")
    handles = [
        Patch(
            facecolor=bar_colors[m],
            edgecolor="#1A1A1A" if m == "lifelong_full" else "#555555",
            linewidth=0.7 if m == "lifelong_full" else 0.4,
            label=LABELS[m],
        )
        for m in methods
    ]
    _legend(fig, handles, 5, y=0.02, handlelength=1.6, columnspacing=1.1)
    _save(fig, axes.flat, "cross_architecture_regions")


def prediction(report):
    data = report["prediction"]
    checkpoints = data["checkpoints"]
    metrics = data["metrics"]
    methods = data["methods"]
    values = np.asarray(data["values"], dtype=float)
    full, target = (methods.index(m) for m in ("lifelong_full", "target_only"))
    display = {
        "nll": "NLL ↓",
        "brier": "Brier score ↓",
        "recall_100": "Recall@100 ↑",
        "auroc": "AUROC ↑",
        "auprc_ap": "Average precision ↑",
        "ece": "ECE ↓",
    }
    comparisons = [(metrics.index(name), 1 if name in ("nll", "brier", "ece") else -1) for name in display]
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 6.65))
    fig.subplots_adjust(left=0.165, right=0.905, bottom=0.085, top=0.945, wspace=0.66, hspace=0.32)
    y_labels = [LABELS[t] for t in report["targets"]]
    for idx, (ax, (metric, sign)) in enumerate(zip(axes.flat, comparisons, strict=True)):
        delta = sign * finite_mean(values[:, :, target, :, metric] - values[:, :, full, :, metric], axis=1)
        finite = np.abs(delta[np.isfinite(delta)])
        raw_limit = max(1e-6, float(finite.max())) if len(finite) else 1.0
        step = 0.05 if raw_limit <= 0.2 else (0.1 if raw_limit <= 0.4 else 0.2)
        limit = np.ceil(raw_limit / step) * step
        cmap = DIVERGING_CMAP.copy()
        cmap.set_bad("#F1F3F5")
        mesh = ax.pcolormesh(
            np.ma.masked_invalid(delta), cmap=cmap, vmin=-limit, vmax=limit,
            edgecolors="white", linewidth=0.45,
        )
        ax.invert_yaxis()
        # Clean horizontal separator between 8 in-family ADSs and 4 cross-architecture ADSs
        ax.axhline(8.0, color="#1A1A1A", linewidth=1.0, linestyle="--", zorder=5)
        _style_axis(ax, grid=None, boxed=True)
        _panel_header(ax, idx, display[metrics[metric]], title_size=8.2, offset_y=5)
        ax.set_xticks(np.arange(len(checkpoints)) + 0.5, checkpoints, fontsize=7.2)
        ax.set_yticks(np.arange(12) + 0.5, y_labels, fontsize=6.6)
        ax.tick_params(length=0, pad=3)
        if idx >= 4:
            ax.set_xlabel("Paid feedback $K$", fontsize=8.0)
        box = ax.get_position()
        cax = fig.add_axes((box.x1 + 0.012, box.y0, 0.013, box.height))
        cb = fig.colorbar(mesh, cax=cax)
        cb.outline.set_linewidth(0.55)
        cb.outline.set_edgecolor("#222222")
        cb.ax.tick_params(labelsize=6.8, length=2.2, width=0.55)
        cb.set_ticks([-limit, 0, limit])
        cb.set_ticklabels([f"−{limit:.2g}", "0", f"+{limit:.2g}"])
        if idx in (1, 3, 5):
            cb.set_label("Gain (+: Ours)", fontsize=7.0, labelpad=3)
    _save(fig, axes.flat, "prediction_gain_heatmaps")


def reliability(report):
    data = report["prediction"]
    values = np.asarray(data["values"], dtype=float)
    historical = np.asarray(data["historical_weight"], dtype=float)
    methods = data["methods"]
    checkpoints = data["checkpoints"]
    x = np.arange(len(checkpoints))
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.75), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.175, top=0.92, wspace=0.16, hspace=0.26)
    plot_methods = ("lifelong_full", "full", "frozen", "target_only")
    for col, (block, name) in enumerate(((slice(0, 8), "In-family (8 ADSs)"),
                                         (slice(8, 12), "Cross-architecture (4 ADSs)"))):
        ax_nll, ax_w = axes[:, col]
        _style_axis(ax_nll, grid="both")
        _style_axis(ax_w, grid="both")
        _panel_header(ax_nll, col, name, title_size=8.4, offset_y=6)
        _panel_header(ax_w, col + 2, "", offset_y=5)
        for ax in (ax_nll, ax_w):
            # Highlight primary few-shot window K in {5, 10, 20, 50}
            ax.axvspan(0.75, 4.25, color="#EEF2F6", alpha=0.85, zorder=0)
        for method in reversed(plot_methods):
            per_ads = values[block, :, methods.index(method), :, 0].mean(axis=1)
            mean = per_ads.mean(axis=0)
            se = per_ads.std(axis=0, ddof=1) / np.sqrt(per_ads.shape[0])
            _line(ax_nll, x, mean, method, markersize=3.5 if method == "lifelong_full" else 2.9)
            if method in ("lifelong_full", "target_only"):
                ax_nll.fill_between(
                    x, mean - se, mean + se,
                    color=COLORS[method], alpha=0.12, linewidth=0, zorder=2,
                )
        ax_nll.set_ylim(0.08, 0.78)
        ax_nll.set_yticks((0.1, 0.3, 0.5, 0.7))

        w_ads = historical[block].mean(axis=1)
        w_mean = w_ads.mean(axis=0)
        w_se = w_ads.std(axis=0, ddof=1) / np.sqrt(w_ads.shape[0])
        ax_w.axhline(0.675, color="#666666", linestyle="--", linewidth=0.75, zorder=1)
        ax_w.fill_between(
            x, w_mean - w_se, w_mean + w_se,
            color=COLORS["lifelong_full"], alpha=0.14, linewidth=0, zorder=2,
        )
        ax_w.plot(
            x, w_mean, color=COLORS["lifelong_full"], linewidth=1.7, marker="o",
            markersize=3.5, markerfacecolor="white", markeredgewidth=0.9, zorder=5,
        )
        if col == 0:
            ax_w.text(5.95, 0.652, "Prior 0.675", ha="right", va="top", fontsize=6.8, color="#555555")
        ax_w.set_ylim(0.45, 0.95)
        ax_w.set_yticks((0.5, 0.6, 0.7, 0.8, 0.9))
        ax_w.set_xticks(x, checkpoints)
        ax_w.set_xlabel("Paid feedback $K$")
    axes[0, 0].set_ylabel("Held-out NLL ↓")
    axes[1, 0].set_ylabel("Historical weight")
    handles = [
        Line2D([], [], color=COLORS[m], linestyle=STYLES[m],
               linewidth=1.7 if m == "lifelong_full" else 1.05,
               marker=MARKERS[m], markersize=3.5 if m == "lifelong_full" else 2.9,
               markerfacecolor="white", markeredgecolor=COLORS[m], markeredgewidth=0.85,
               label=LABELS[m])
        for m in plot_methods
    ]
    _legend(fig, handles, 4, y=0.02, columnspacing=1.5)
    _save(fig, axes.flat, "calibration_and_weights")


def continual(report):
    effects = report["continual"]["studies"]["cold_start"]["comparisons"]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.65))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.195, top=0.925, wspace=0.38, hspace=0.42)
    metrics = (
        ("k0_nll", "Δ Zero-shot NLL ↓", 1.0),
        ("k0_recall_50", "Δ Recall@50 (pp) ↑", 100.0),
        ("nll_init", "Δ Initial NLL ↓", 1.0),
        ("c50", "Δ C(50) ↑", 1.0),
        ("auc100", "Δ AUC@100 ↑", 1.0),
        ("auc", "Δ AUC@200 ↑", 1.0),
    )
    steps = (
        ("full_lifelong_minus_fixed", "Ours method − fixed", "#C82423", "-", "o", True),
        ("full_lifelong_minus_debiased_append", "Ours method − reweighted", "#7E5A9B", ":", "D", False),
        ("debiased_append_minus_naive_append", "Reweighted − naive", "#2E8B8B", "-.", "s", False),
        ("naive_append_minus_fixed", "Naive − fixed", "#C67B2E", "--", "v", False),
    )
    orders = np.arange(2, 5)
    offsets = (0.0, 0.10, -0.10, -0.20)
    for idx, (ax, (metric, label, scale)) in enumerate(zip(axes.flat, metrics, strict=True)):
        _style_axis(ax, grid="y")
        _panel_header(ax, idx, "", offset_y=5)
        ax.axhline(0, color="#555555", linewidth=0.75, linestyle="--", zorder=1)
        # Draw subordinate contrasts first, hero ribbon & curve on top
        for step_idx in (3, 2, 1, 0):
            contrast, legend_text, color, linestyle, marker, is_hero = steps[step_idx]
            rows = [effects[contrast]["by_order"][str(order)][metric] for order in orders]
            mean = np.asarray([row["mean"] for row in rows], dtype=float) * scale
            low = np.asarray([row["ci_low"] for row in rows], dtype=float) * scale
            high = np.asarray([row["ci_high"] for row in rows], dtype=float) * scale
            x_pos = orders + offsets[step_idx]
            if is_hero:
                ax.fill_between(x_pos, low, high, color=color, alpha=0.15, linewidth=0, zorder=4)
                ax.plot(
                    x_pos, mean, color=color, linestyle=linestyle, marker=marker,
                    markersize=4.0, markerfacecolor=color, markeredgecolor="white",
                    markeredgewidth=0.6, linewidth=1.8, zorder=6, label=legend_text,
                )
            else:
                error = np.maximum(0, np.vstack((mean - low, high - mean)))
                ax.errorbar(
                    x_pos, mean, yerr=error, color=color, linestyle=linestyle, marker=marker,
                    markersize=3.0, markerfacecolor="white", markeredgewidth=0.8,
                    linewidth=0.95, elinewidth=0.7, capsize=1.7, alpha=0.9, zorder=3,
                    label=legend_text,
                )
        ax.set_xlim(1.62, 4.35)
        ax.margins(y=0.10)
        ax.set_xticks(orders, ("Task 2", "Task 3", "Task 4"))
        ax.set_ylabel(label)
    for ax in axes[-1]:
        ax.set_xlabel("Task position in sequence")
    handles = [
        Line2D([], [], color=c, linestyle=ls, linewidth=1.8 if hero else 1.0,
               marker=mk, markersize=4.0 if hero else 3.1,
               markerfacecolor=c if hero else "white",
               markeredgecolor="white" if hero else c, markeredgewidth=0.75, label=lab)
        for _, lab, c, ls, mk, hero in steps
    ]
    _legend(fig, handles, 2, y=0.015, columnspacing=2.0)
    _save(fig, axes.flat, "cold_start_growth")


def local_reliability(report):
    case = report["driving_cases"]["cases"]["online_mc_ppo"]
    surface = case["common_prefix_surface"]
    fields = {
        "car_following_braking_onset": (("gap_m", "Initial clearance (m)"), ("closing_speed_mps", "Closing speed (m/s)")),
        "cut_in_onset": (("gap_m", "Initial clearance (m)"), ("closing_speed_mps", "Closing speed (m/s)")),
        "cut_out_rear_gap": (("obstacle_distance_m", "Initial obstacle distance (m)"), ("rear_gap_m", "Rear gap (m)")),
        "side_encroachment": (("longitudinal_offset_m", "Intruder offset (m)"), ("relative_speed_mps", "Relative speed (m/s)")),
    }
    (x_key, x_label), (y_key, y_label) = fields[case["scenario"]]
    coords = np.asarray([[point[x_key], point[y_key]] for point in surface["parameters"]], dtype=int)
    xs = np.arange(coords[:, 0].min(), coords[:, 0].max() + 1)
    ys = np.arange(coords[:, 1].min(), coords[:, 1].max() + 1)
    x_map = {int(v): i for i, v in enumerate(xs)}
    y_map = {int(v): i for i, v in enumerate(ys)}
    x_edges = np.arange(xs[0] - 0.5, xs[-1] + 1.5, 1.0)
    y_edges = np.arange(ys[0] - 0.5, ys[-1] + 1.5, 1.0)

    change = np.asarray(surface["local_probabilities"], dtype=float) - np.asarray(surface["v1_probabilities"], dtype=float)
    weights = np.asarray(surface["local_historical_weight"], dtype=float)

    def to_grid(vals):
        acc = np.zeros((len(ys), len(xs)), dtype=float)
        cnt = np.zeros((len(ys), len(xs)), dtype=int)
        for (gx, gy), val in zip(coords, vals, strict=True):
            ix, iy = x_map[int(gx)], y_map[int(gy)]
            acc[iy, ix] += val
            cnt[iy, ix] += 1
        out = np.full_like(acc, np.nan)
        valid = cnt > 0
        out[valid] = acc[valid] / cnt[valid]
        return np.ma.masked_invalid(out)

    grid_change = to_grid(change)
    grid_weight = to_grid(weights)
    limit = max(0.005, float(np.ceil(np.nanmax(np.abs(grid_change)) * 200) / 200))
    w_low = float(np.floor(20 * np.nanmin(grid_weight)) / 20)
    w_high = float(np.ceil(20 * np.nanmax(grid_weight)) / 20)

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.95))
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.255, top=0.870, wspace=0.64)
    cand_x, cand_y = coords[case["candidate_index"]]
    cmap_div = DIVERGING_CMAP.copy()
    cmap_div.set_bad("#ECEFF2")
    cmap_seq = plt.get_cmap("YlGnBu").copy()
    cmap_seq.set_bad("#ECEFF2")

    specs = (
        (grid_change, cmap_div, -limit, limit, "Δ Prob (+LocalRel − Global)", "Δ Prob"),
        (grid_weight, cmap_seq, w_low, w_high, "Local historical weight", "Hist. weight"),
    )
    for idx, (ax, (grid, cmap, low, high, title, cb_label)) in enumerate(zip(axes[:2], specs, strict=True)):
        mesh = ax.pcolormesh(x_edges, y_edges, grid, cmap=cmap, vmin=low, vmax=high, shading="flat")
        ax.scatter(
            [cand_x], [cand_y], marker="*", s=95, facecolor="#FFD166",
            edgecolor="#111111", linewidth=0.8, zorder=6,
        )
        _style_axis(ax, grid=None, boxed=True)
        _panel_header(ax, idx, title, title_size=7.6, offset_y=6)
        ax.set_xlabel(x_label, fontsize=7.5)
        if idx == 0:
            ax.set_ylabel(y_label, fontsize=7.5)
        else:
            ax.set_yticklabels([])
        ax.set_xlim(x_edges[0], x_edges[-1])
        ax.set_ylim(y_edges[0], y_edges[-1])
        ax.set_xticks((10, 20, 30, 40))
        ax.set_yticks((0, 3, 6, 9, 12))
        box = ax.get_position()
        cax = fig.add_axes((box.x1 + 0.008, box.y0, 0.011, box.height))
        cb = fig.colorbar(mesh, cax=cax)
        cb.outline.set_linewidth(0.55)
        cb.outline.set_edgecolor("#222222")
        cb.ax.tick_params(labelsize=6.2, length=1.8, width=0.55, pad=1.5)
        cb.set_ticks([low, (low + high) / 2, high])
        cb.set_label(cb_label, fontsize=6.6, labelpad=2.0)

    # Panel c: Online query-by-query evolution of case_idx=861 (+LocalRel vs Global)
    ax_c = axes[2]
    _style_axis(ax_c, grid="y")
    _panel_header(ax_c, 2, "Case #861 trajectory", title_size=7.6, offset_y=6)
    local_res = read_task("budget", case["scenario"], "online_mc_ppo", "local_reliability")
    global_res = read_task("budget", case["scenario"], "online_mc_ppo", "full")
    cidx = int(case["candidate_index"])
    loc_ks, loc_p, loc_w = [], [], []
    for snap in local_res["result"]["prediction_snapshots"]:
        k = int(snap["paid_queries"])
        if k <= 163:
            loc_ks.append(k)
            loc_p.append(float(snap["probabilities"][cidx]))
            cw = np.asarray(snap["component_weights"])
            loc_w.append(float(cw[:-2, cidx].sum()) if cw.ndim == 2 else float(cw[:-2].sum()))
    q163 = local_res["result"]["queries"][162]
    loc_ks.append(163)
    loc_p.append(float(q163["prequery_probability"]))
    loc_w.append(float(sum(q163["prequery_component_weights"][:-2])))

    glb_ks, glb_p, glb_w = [], [], []
    for snap in global_res["result"]["prediction_snapshots"]:
        k = int(snap["paid_queries"])
        glb_ks.append(k)
        glb_p.append(float(snap["probabilities"][cidx]))
        cw = np.asarray(snap["component_weights"])
        glb_w.append(float(cw[:-2, cidx].sum()) if cw.ndim == 2 else float(cw[:-2].sum()))

    ax_c.plot(loc_ks, loc_p, color=COLORS["lifelong_full"], linewidth=1.6, marker="o", markersize=3.2,
              markerfacecolor="white", markeredgewidth=0.85, zorder=5)
    ax_c.plot(glb_ks, glb_p, color=COLORS["full"], linestyle="--", linewidth=1.1, marker="v", markersize=2.8,
              markerfacecolor="white", markeredgewidth=0.75, zorder=4)
    ax_c.plot(loc_ks, loc_w, color=COLORS["local_reliability"], linestyle="-.", linewidth=1.3, marker="D", markersize=2.6,
              markerfacecolor="white", markeredgewidth=0.75, zorder=4)
    ax_c.plot(glb_ks, glb_w, color="#8D99AE", linestyle=":", linewidth=1.1, zorder=3)
    ax_c.scatter([163], [loc_p[-1]], marker="*", s=95, facecolor="#FFD166", edgecolor="#111111", linewidth=0.8, zorder=7)
    ax_c.annotate(
        "Hit @163", xy=(163, loc_p[-1]), xytext=(142, 0.90),
        ha="center", va="center", fontsize=6.4, color=COLORS["lifelong_full"], fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=COLORS["lifelong_full"], lw=0.7, shrinkA=1, shrinkB=4),
        zorder=7,
    )
    ax_c.set_xlim(-5, 208)
    ax_c.set_xticks((0, 50, 100, 150, 200))
    ax_c.set_ylim(-0.04, 1.05)
    ax_c.set_yticks((0.0, 0.25, 0.50, 0.75, 1.0))
    ax_c.set_xlabel("Paid queries $K$", fontsize=7.5)
    ax_c.set_ylabel("Prob. / Hist. weight", fontsize=7.5, labelpad=2.0)

    handles = [
        Line2D([], [], marker="*", linestyle="none", markersize=8.0,
               markerfacecolor="#FFD166", markeredgecolor="#111111", markeredgewidth=0.8,
               label="Case #861 (42 m, 4 m/s)"),
        Line2D([], [], color=COLORS["lifelong_full"], linewidth=1.6, marker="o", markersize=3.2,
               markerfacecolor="white", label="+LocalRel prob."),
        Line2D([], [], color=COLORS["full"], linestyle="--", linewidth=1.1, marker="v", markersize=2.8,
               markerfacecolor="white", label="Global prob."),
        Line2D([], [], color=COLORS["local_reliability"], linestyle="-.", linewidth=1.3, marker="D", markersize=2.6,
               markerfacecolor="white", label="+LocalRel hist. w"),
        Line2D([], [], color="#8D99AE", linestyle=":", linewidth=1.1, label="Global hist. w"),
    ]
    _legend(fig, handles, 5, y=0.015, columnspacing=0.95, handlelength=1.8)
    _save(fig, axes.flat, "local_reliability_surface")


def policy_regression(report):
    rows = report["regression"]["rows"]
    policies = (
        ("ppo", "PPO"),
        ("dqn_continual", "Continual\nDQN"),
        ("social_attention_ddqn", "Attention\nDDQN"),
    )
    methods = ("lifelong_full", "full", "sdc_scissor", "detour", "spectre", "birchler")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.15))
    fig.subplots_adjust(left=0.082, right=0.985, bottom=0.285, top=0.875, wspace=0.34)
    centers = np.arange(len(policies))
    width = 0.132
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * width
    panel_specs = (
        ("q90", "Queries to 90% recall (Q90) ↓", "Mean Q90 queries ↓", (0, 2180), (0, 500, 1000, 1500, 2000)),
        ("auc_500", "Early recall area (AUC@500) ↑", "Mean AUC@500 ↑", (0, 0.74), (0.0, 0.2, 0.4, 0.6)),
    )
    for idx, (ax, (metric, title, ylabel, ylim, yticks)) in enumerate(zip(axes[:2], panel_specs, strict=True)):
        _style_axis(ax, grid="y")
        _panel_header(ax, idx, title, title_size=7.7, offset_y=6)
        for m_i, method in enumerate(methods):
            means, ses = [], []
            for pol_key, _ in policies:
                vals = np.asarray(
                    [r[metric] for r in rows if r["policy"] == pol_key and r["method"] == method and r[metric] is not None],
                    dtype=float,
                )
                means.append(vals.mean())
                ses.append(vals.std(ddof=1) / np.sqrt(len(vals)))
            is_hero = method == "lifelong_full"
            ax.bar(
                centers + offsets[m_i], means, width=width * 0.88,
                yerr=ses, capsize=1.5,
                error_kw={"elinewidth": 0.6, "ecolor": "#333333", "capthick": 0.6},
                color=COLORS[method],
                edgecolor="#1A1A1A" if is_hero else "white",
                linewidth=0.75 if is_hero else 0.45,
                zorder=4 if is_hero else 3,
            )
            if is_hero:
                for cx, mv, sv in zip(centers + offsets[m_i], means, ses, strict=True):
                    lbl = f"{mv:.0f}" if metric == "q90" else f"{mv:.2f}"
                    dy = 42 if metric == "q90" else 0.018
                    ax.text(cx, mv + sv + dy, lbl, ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=COLORS[method], zorder=6)
        ax.set_xticks(centers, [label for _, label in policies], fontsize=7.2)
        ax.set_ylabel(ylabel, fontsize=7.6)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xlim(-0.55, 2.55)

    # Panel c: Stratified paired Q90 savings vs best of 4 domain baselines
    ax_c = axes[2]
    _style_axis(ax_c, grid="y")
    _panel_header(ax_c, 2, "Stratified Q90 saving vs. best base", title_size=7.7, offset_y=6)
    by_task = {}
    for r in rows:
        by_task.setdefault((r["policy"], r["scenario"], r["version"]), {})[r["method"]] = r
    reg_roots = {
        "ppo": ROOT / "results/policy_regression/fixed_suite",
        "dqn_continual": ROOT / "results/dqn_continual_learning/policy_regression",
        "social_attention_ddqn": ROOT / "results/public_ads/policy_regression",
    }
    versions = ["h0", "R0", "R1", "R2", "R3"]
    imm_keys, fixed_keys = [], []
    for pol, rroot in reg_roots.items():
        for sc in report["scenarios"]:
            reg_info = json.loads((rroot / sc / "registration.json").read_text(encoding="utf-8"))
            shas = {v: reg_info["checkpoints"][v]["sha256"] for v in versions}
            for i_v, v in enumerate(["R0", "R1", "R2"], 1):
                key = (pol, sc, v)
                if shas[v] != shas[versions[i_v - 1]]:
                    imm_keys.append(key)
                elif shas[v] == shas["h0"]:
                    fixed_keys.append(key)

    domain_bases = ("sdc_scissor", "detour", "spectre", "birchler")
    groups = [
        ("Updated\n(15/16)", imm_keys, COLORS["lifelong_full"]),
        ("Fixed h0\n(18/18)", fixed_keys, "#2B5B84"),
    ]
    ax_c.axhline(0, color="#555555", linewidth=0.75, linestyle="--", zorder=1)
    for gi, (glab, keys, col) in enumerate(groups):
        savings = np.asarray([
            min(by_task[k][b]["q90"] for b in domain_bases) - by_task[k]["lifelong_full"]["q90"]
            for k in keys
        ], dtype=float)
        med = float(np.median(savings))
        ax_c.bar(gi, med, width=0.46, color=col, alpha=0.82, edgecolor="#1A1A1A", linewidth=0.75, zorder=3)
        jit = np.linspace(-0.14, 0.14, len(savings))
        ax_c.scatter(np.full(len(savings), gi) + jit, savings, s=11, facecolor="white", edgecolor="#222222", linewidth=0.55, zorder=5)
        ax_c.text(gi, max(savings.max(), med) + 28, f"Med +{med:.0f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col, zorder=6)
    ax_c.set_xticks([0, 1], [g[0] for g in groups], fontsize=7.2)
    ax_c.set_ylabel("Q90 queries saved ↑", fontsize=7.6)
    ax_c.set_xlim(-0.55, 1.55)
    ax_c.set_ylim(-60, 740)
    ax_c.set_yticks((0, 200, 400, 600))

    handles = [
        Patch(
            facecolor=COLORS[m],
            edgecolor="#1A1A1A" if m == "lifelong_full" else "#555555",
            linewidth=0.7 if m == "lifelong_full" else 0.4,
            label=LABELS[m],
        )
        for m in methods
    ]
    _legend(fig, handles, 6, y=0.015, handlelength=1.4, columnspacing=0.95)
    _save(fig, axes.flat, "policy_regression_summary")


def continual_robustness(report):
    continual_data = report["continual"]
    pairs = continual_data["pairs"]
    in_fam = continual_data["studies"]["in_family"]["comparisons"]
    regimes = (
        ("naive_append", "Naive append", "#C67B2E"),
        ("debiased_append", "Reweighted archive", "#2E8B8B"),
        ("full_lifelong", "Ours method", "#C82423"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.05))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.255, top=0.865, wspace=0.40)
    x = np.arange(len(regimes))

    ax0 = axes[0]
    _style_axis(ax0, grid="y")
    _panel_header(ax0, 0, "E05-B terminal PPO", title_size=8.0, offset_y=6)
    ax0.axhline(0, color="#555555", linewidth=0.75, linestyle="--", zorder=1)
    jitter = np.linspace(-0.14, 0.14, 8)
    for i, (reg, _, color) in enumerate(regimes):
        pts = np.asarray([
            r["auc"] for r in pairs
            if r["study"] == "cross_architecture" and r["order"] == 5
            and r["left"] == reg and r["right"] == "fixed"
        ], dtype=float)
        is_hero = reg == "full_lifelong"
        ax0.bar(
            i, pts.mean(), width=0.52, color=color, alpha=0.88 if is_hero else 0.80,
            edgecolor="#1A1A1A" if is_hero else "white", linewidth=0.75 if is_hero else 0.45,
            zorder=3,
        )
        ax0.scatter(
            np.full(len(pts), i) + jitter, pts, s=13, facecolor="white",
            edgecolor="#222222", linewidth=0.6, zorder=5,
        )
        if is_hero:
            ax0.text(i, 1.24, "+0.42 (8/8)", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=color, zorder=6)
    ax0.set_xticks(x, ("Naive", "Reweighted", "Ours"), fontsize=7.5)
    ax0.set_ylabel("Δ AUC@200 vs. fixed ↑")
    ax0.set_ylim(-0.45, 1.42)
    ax0.set_yticks((-0.4, 0.0, 0.4, 0.8, 1.2))

    specs = (
        (1, "k0_nll", 1.0, "E05-C prior calibration", "Δ Zero-shot NLL ↓", (-0.035, 0.068), (-0.02, 0.0, 0.02, 0.04, 0.06)),
        (2, "k0_recall_50", 100.0, "E05-C prior ranking", "Δ Recall@50 (pp) ↑", (-9.0, 6.2), (-8, -4, 0, 4)),
    )
    for ax_idx, metric, scale, title, ylabel, ylim, yticks in specs:
        ax = axes[ax_idx]
        _style_axis(ax, grid="y")
        _panel_header(ax, ax_idx, title, title_size=8.0, offset_y=6)
        ax.axhline(0, color="#555555", linewidth=0.75, linestyle="--", zorder=1)
        for i, (reg, _, color) in enumerate(regimes):
            stat = in_fam[f"{reg}_minus_fixed"]["after_first"][metric]
            mean = stat["mean"] * scale
            low = stat["ci_low"] * scale
            high = stat["ci_high"] * scale
            err = [[max(0.0, mean - low)], [max(0.0, high - mean)]]
            is_hero = reg == "full_lifelong"
            ax.bar(
                i, mean, width=0.52, color=color, alpha=0.9 if is_hero else 0.82,
                edgecolor="#1A1A1A" if is_hero else "white", linewidth=0.75 if is_hero else 0.45,
                yerr=err, capsize=2.4,
                error_kw={"elinewidth": 0.85, "ecolor": "#1A1A1A", "capthick": 0.8},
                zorder=3,
            )
        ax.set_xticks(x, ("Naive", "Reweighted", "Ours"), fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
    handles = [
        Patch(
            facecolor=c, edgecolor="#1A1A1A" if reg == "full_lifelong" else "#555555",
            linewidth=0.7 if reg == "full_lifelong" else 0.45, label=lab,
        )
        for reg, lab, c in regimes
    ]
    _legend(fig, handles, 3, y=0.025, handlelength=1.7, columnspacing=1.8)
    _save(fig, axes.flat, "continual_robustness_summary")


def main():
    report = read_json(REPORT / "summary.json")
    verify_report_links()
    with plt.rc_context(IEEE_STYLE):
        for draw in (
            discovery,
            composition,
            regions,
            prediction,
            reliability,
            continual,
            local_reliability,
            policy_regression,
            continual_robustness,
        ):
            draw(report)


if __name__ == "__main__":
    main()
