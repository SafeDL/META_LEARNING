"""Plot four-policy fixed-suite regression comparison."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from experiments.plotting.export import finish, panel_label
from experiments.plotting.style import WIDTH, plt

from .common import COLORS, GRID, INK, NAMES, ZERO


def draw_regression(data):
    """2x2 regression figure covering all 4 policies with Ours emphasis."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.15))
    fig.subplots_adjust(left=0.105, right=0.982, top=0.93, bottom=0.185, wspace=0.26, hspace=0.48)
    policies = ("ppo", "dqn_continual", "social_attention_ddqn", "continuous_sac")
    external = ("sdc_scissor", "detour", "spectre", "birchler")
    modes = ("joint", "global_weighting", *external)
    labels = ("PPO", "Continual\nDQN", "Attention\nDDQN", "Continuous\nSAC")
    rows = data["rows"]
    handles = []
    for i, (ax, key, label) in enumerate(zip(axes[0], ("q90", "auc_500"),
                                             ("Queries to 90% recall (↓)", "Recall AUC@500 (↑)"), strict=True)):
        panel_label(ax, i, "High recall" if i == 0 else "Early recall")
        width = 0.132
        ax.grid(False)
        ax.set_axisbelow(True)
        for j, mode in enumerate(modes):
            name = "unified" if mode == "joint" else mode
            points = []
            for policy in policies:
                scores = [r["metrics"][name][key] for r in rows
                          if r["policy"] == policy and name in r["metrics"]
                          and r["metrics"][name][key] is not None]
                points.append(np.mean(scores) if scores else np.nan)
            xs = np.arange(len(policies)) + (j - 2.5) * width
            bars = ax.bar(xs, points, width=width * 0.88, color=COLORS[mode], label=NAMES[mode],
                          edgecolor=INK if j == 0 else "none", linewidth=0.75 if j == 0 else 0.0, zorder=3 if j == 0 else 2)
            if j == 0:
                for x_pos, val in zip(xs, points, strict=True):
                    txt = f"{val:.0f}" if i == 0 else f"{val:.2f}"
                    ax.text(x_pos, val + (65 if i == 0 else 0.024), txt,
                            ha="center", va="bottom", fontsize=6.0, fontweight="bold",
                            color=COLORS["joint"], zorder=5)
            if i == 0:
                handles.append(bars)
        ax.set(xticks=range(len(labels)), xticklabels=labels, ylabel=label, ylim=(0, 2100 if i == 0 else 0.65))
        ax.tick_params(axis="x", length=0)
        ax.yaxis.set_major_locator(MaxNLocator(4))

    q90_ax, new_ax = axes[1]
    q90_groups = [[min(r["metrics"][mode]["q90"] for mode in external) - r["metrics"]["unified"]["q90"]
                   for r in rows if r["checkpoint_changed"] == changed
                   and r["metrics"]["unified"]["q90"] is not None] for changed in (True, False)]
    panel_label(q90_ax, 2, "Stratified Q90 saving vs. best external")
    q90_ax.axhline(0, color=ZERO, linestyle="--", linewidth=0.75, zorder=1)
    q90_ax.grid(False)
    rng = np.random.default_rng(42)
    group_colors = (COLORS["joint"], "#4C6E8C")
    for gi, (vals, col) in enumerate(zip(q90_groups, group_colors, strict=True), start=1):
        med = float(np.median(vals))
        q90_ax.bar(gi, med, width=0.44, facecolor=col, alpha=0.72, edgecolor=INK, linewidth=0.75, zorder=2)
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        q90_ax.scatter(gi + jitter, vals, s=16, facecolor="white", edgecolor=INK, linewidth=0.65, zorder=4)
        top_y = max(vals) + 45
        q90_ax.text(gi, top_y, f"Med {med:+.0f}", ha="center", va="bottom",
                    fontsize=6.6, fontweight="bold", color=col,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.1}, zorder=5)
    win_u = sum(v > 0 for v in q90_groups[0])
    win_f = sum(v > 0 for v in q90_groups[1])
    q90_ax.set_xticks([1, 2], [f"Updated ({win_u}/{len(q90_groups[0])})", f"Fixed ({win_f}/{len(q90_groups[1])})"])
    q90_ax.set(ylabel="Q90 queries saved (↑)", ylim=(-60, 860))
    q90_ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    q90_ax.tick_params(axis="x", length=0, labelsize=6.8)

    new_policies = ("ppo", "dqn_continual", "continuous_sac")
    new_labels = ("PPO", "Continual DQN", "Continuous SAC")
    new_modes = ("joint", *external)
    panel_label(new_ax, 3, "New failures by query 100")
    new_ax.grid(axis="y", color=GRID, linestyle="-", linewidth=0.55)
    new_ax.set_axisbelow(True)
    w_new = 0.145
    for j, mode in enumerate(new_modes):
        name = "unified" if mode == "joint" else mode
        pts = [
            np.mean([
                r["metrics"][name]["new_in_first_100"]
                for r in rows if r["policy"] == pol and r["metrics"]["unified"]["new_collisions"] > 0
            ])
            for pol in new_policies
        ]
        new_ax.bar(np.arange(len(new_policies)) + (j - 2) * w_new, pts, width=w_new * 0.88,
                   color=COLORS[mode], edgecolor=INK if j == 0 else "none",
                   linewidth=0.75 if j == 0 else 0.0, zorder=3 if j == 0 else 2)
    new_ax.set(xticks=range(len(new_labels)), xticklabels=new_labels,
               ylabel="New collisions found (↑)", ylim=(0, 12))
    new_ax.tick_params(axis="x", length=0)
    new_ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    handles.append(Line2D([], [], color=INK, marker="o", markersize=4.0, markerfacecolor="white",
                          linestyle="none", label="Individual suite"))
    return finish(fig, axes.flat, "fixed_suite_regression", handles, ncol=4)
