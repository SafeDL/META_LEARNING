"""Plot ablations, weight/NLL evolution, case trajectory, reactive traffic, and coverage."""

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

from experiments.plotting.export import finish, panel_label
from experiments.plotting.style import WIDTH, plt
from experiments.protocol import ROOT
from experiments.storage import read_json

from .common import (
    COLORS,
    GRID,
    INK,
    NAMES,
    PREFIX,
    SEED_BAND,
    ZERO,
    comparison_interval,
    paired_bars,
    report,
)


def draw_ablation(highway, meta):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.65), sharey="row")
    fig.subplots_adjust(left=0.098, right=0.982, top=0.92, bottom=0.195, wspace=0.22, hspace=0.56)
    top_methods = ("collision_only", "joint_pretrained_collision_online", "joint_frozen", "joint_greedy")
    bot_methods = top_methods[:-1]
    ablation_labels = {
        "joint_greedy": "Joint\ngreedy",
        "joint_frozen": "Frozen\nweights",
        "joint_pretrained_collision_online": "RSS\noffline",
        "collision_only": "Collision\nonly",
    }
    ablation_colors = {
        "collision_only": "#B23A48",
        "joint_pretrained_collision_online": "#D18A8E",
        "joint_frozen": "#2E5B88",
        "joint_greedy": "#6B8E9B",
    }
    specs = (
        (axes[0, 0], highway, top_methods, "c_budget", "HighwayEnv · 200 queries", "+.2f"),
        (axes[0, 1], meta, top_methods, "c_budget", "MetaDrive · 100 queries", "+.2f"),
        (axes[1, 0], highway, bot_methods, "few_shot_nll", "HighwayEnv · Few-shot NLL", "+.3f"),
        (axes[1, 1], meta, bot_methods, "few_shot_nll", "MetaDrive · Few-shot NLL", "+.3f"),
    )
    for i, (ax, data, methods, metric, title, fmt) in enumerate(specs):
        panel_label(ax, i, title)
        paired_bars(ax, [ablation_labels[m] for m in methods],
                    [comparison_interval(data, m, metric) for m in methods],
                    [ablation_colors[m] for m in methods], fmt=fmt)
    axes[0, 0].set_ylabel("Additional collisions with Ours (↑)")
    axes[1, 0].set_ylabel("Few-shot NLL reduction (↑)")
    handles = [
        Patch(facecolor="#B23A48", label="Full vs. no-RSS / offline-RSS"),
        Patch(facecolor="#2E5B88", label="Full vs. frozen branch weights"),
        Patch(facecolor="#6B8E9B", label="Risk-UCB vs. greedy"),
        Line2D([], [], color=INK, marker="|", linestyle="none", markersize=7,
               label="95% ADS-block bootstrap CI"),
    ]
    return finish(fig, axes.flat, "joint_feedback_ablation", handles, ncol=4)


def draw_weight_and_nll_evolution():
    """2x2 Held-out NLL & Historical weight evolution from sealed ledgers."""
    hw = report("highway")
    ks = ("0", "5", "10", "20", "50", "100", "200")
    methods = ("joint", "joint_frozen", "target_only_unfrozen_50")
    receipts = {}
    for r in hw["receipts"]:
        if r["experiment"] == "prediction" and r["method"] in methods:
            d = read_json(ROOT / r["file"])
            spec = d["specification"]
            receipts[spec["target"], spec["scene"], r["method"], spec["seed"]] = d
    in_fam = hw["targets"][:8]
    cross_arch = hw["targets"][8:]

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.55), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.095, right=0.982, top=0.92, bottom=0.17, wspace=0.16, hspace=0.28)
    x = np.arange(len(ks))
    styles = {
        "joint": (COLORS["joint"], "-", "o", 1.75),
        "joint_frozen": ("#6E7F8D", "--", "s", 1.25),
        "target_only_unfrozen_50": (COLORS["target_only_unfrozen_50"], "-.", "^", 1.25),
    }

    handles = []
    for col, (group_name, group_targets) in enumerate((
            ("In-family (8 ADSs)", in_fam), ("Cross-architecture (4 ADSs)", cross_arch))):
        ax_nll = axes[0, col]
        ax_w = axes[1, col]
        panel_label(ax_nll, col, group_name)
        panel_label(ax_w, col + 2)
        for ax in (ax_nll, ax_w):
            ax.axvspan(1.0, 4.0, color=PREFIX, zorder=0)
            ax.grid(axis="y", color=GRID, linestyle="-", linewidth=0.55)
            ax.set_axisbelow(True)

        for method in methods:
            nll_rows = []
            w_rows = []
            for t in group_targets:
                t_nll, t_w = [], []
                for s in hw["scenes"]:
                    for sd in hw["seeds"]:
                        d = receipts[t, s, method, sd]
                        t_nll.append([d["metrics"]["predictions"][k]["nll"] for k in ks])
                        if method == "joint":
                            snaps = {str(sp["paid_queries"]): sum(sp["component_weights"][:8])
                                     for sp in d["result"]["prediction_snapshots"]}
                            t_w.append([snaps[k] for k in ks])
                nll_rows.append(np.mean(t_nll, axis=0))
                if method == "joint":
                    w_rows.append(np.mean(t_w, axis=0))
            nll_arr = np.asarray(nll_rows)
            mean_nll = nll_arr.mean(axis=0)
            se_nll = nll_arr.std(axis=0, ddof=1) / np.sqrt(len(group_targets))
            c, ls, mk, lw = styles[method]
            if method != "joint_frozen":
                band = SEED_BAND if method == "joint" else "#D4E1EC"
                ax_nll.fill_between(x, mean_nll - se_nll, mean_nll + se_nll, color=band, alpha=0.55, lw=0, zorder=1)
            line, = ax_nll.plot(x, mean_nll, color=c, linestyle=ls, marker=mk,
                                markerfacecolor="white", markersize=3.4, markeredgewidth=0.85,
                                linewidth=lw, label=NAMES[method], zorder=4 if method == "joint" else 3)
            if col == 0:
                handles.append(line)
            if method == "joint":
                w_arr = np.asarray(w_rows)
                mean_w = w_arr.mean(axis=0)
                se_w = w_arr.std(axis=0, ddof=1) / np.sqrt(len(group_targets))
                ax_w.fill_between(x, mean_w - se_w, mean_w + se_w, color=SEED_BAND, alpha=0.55, lw=0, zorder=1)
                ax_w.plot(x, mean_w, color=c, linestyle=ls, marker=mk,
                          markerfacecolor="white", markersize=3.4, markeredgewidth=0.85,
                          linewidth=lw, zorder=4)
        ax_nll.set_ylim(0.08, 0.78)
        ax_nll.set_yticks([0.1, 0.3, 0.5, 0.7])
        prior_line = ax_w.axhline(0.675, color=ZERO, linestyle="--", linewidth=0.8, zorder=2, label="Prior 0.675")
        ax_w.set(ylim=(0.45, 0.96), yticks=[0.5, 0.6, 0.7, 0.8, 0.9], xticks=x)
        ax_w.set_xticklabels(ks)
        ax_w.tick_params(axis="x", pad=7)
    axes[0, 0].set_ylabel("Held-out NLL (↓)")
    axes[1, 0].set_ylabel("Historical weight")
    fig.supxlabel("Paid feedback K", y=0.082)
    handles.extend([prior_line, Patch(facecolor=PREFIX, label="Few-shot window (K = 5–50)")])
    return finish(fig, axes.flat, "weight_and_nll_evolution", handles, ncol=5)


def draw_case(report_data, regional):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.85))
    fig.subplots_adjust(left=0.105, right=0.968, top=0.92, bottom=0.19, wspace=0.28, hspace=0.55)
    hit = report_data["runs"]["joint"]["case_query"]
    points = np.asarray(regional["case_slice"], dtype=int)
    x0, y0 = points[:, :2].min(axis=0)
    x1, y1 = points[:, :2].max(axis=0)
    x_edges = np.arange(x0, x1 + 2) - 0.5
    y_edges = np.arange(y0, y1 + 2) - 0.5
    case_x, case_y = points[points[:, -1] == 1][0, :2]
    styles = (
        (("#2E5B88", "#93B5CF", "#E9EEF2"), ("8 of 8 ADSs", "1–7 of 8 ADSs", "0 of 8 ADSs")),
        (("#DCE2E7", "#B23A48"), ("No target collision", "Target collision")),
    )
    case_style = {"marker": "D", "markerfacecolor": "none", "markeredgecolor": INK,
                  "markeredgewidth": 0.9, "markersize": 7, "linestyle": "none", "zorder": 4}
    handles = []
    for i, (ax, (colors, labels)) in enumerate(zip(axes[0], styles, strict=True)):
        panel_label(ax, i, ("In-family ADSs with a native collision", "Native response of OnlineMC PPO")[i])
        values = points[:, 2 + i]
        grid = np.full((y1 - y0 + 1, x1 - x0 + 1), np.nan)
        grid[points[:, 1] - y0, points[:, 0] - x0] = values
        ax.pcolormesh(x_edges, y_edges, grid, cmap=ListedColormap(colors),
                      vmin=-0.5, vmax=len(colors) - 0.5, linewidth=0.20, edgecolor="#EEF1F2")
        ax.plot(case_x, case_y, **{**case_style, "markeredgecolor": "white",
                                   "markersize": 9.4, "markeredgewidth": 2.5})
        ax.plot(case_x, case_y, **case_style)
        handles.extend(Patch(facecolor=colors[j], label=labels[j]) for j in np.unique(values))
        ax.set(xlabel="Initial gap (m)", ylabel="Closing speed (m/s)")
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    handles.append(Line2D([], [], label=f"Case {report_data['case_index']}", **case_style))
    for i, (ax, label) in enumerate(zip(axes[1], ("Total weight on historical branches", "Remaining candidate rank"),
                                         strict=True)):
        panel_label(ax, i + 2, label)
        ax.grid(axis="y", color=GRID, linewidth=0.55)
        ax.set_axisbelow(True)
        ax.axvspan(0, report_data["initial_count"], color=PREFIX, lw=0)
        ax.axvline(hit, color=COLORS["joint"], linestyle=":", linewidth=0.95)
        key = "probability_rank" if i else "historical_weight"
        for mode, values in report_data["runs"].items():
            x = [r["paid_queries"] for r in values["snapshots"]]
            y = [r[key] for r in values["snapshots"]]
            line, = ax.plot(x, y, color=COLORS[mode], label=NAMES[mode],
                            marker="o" if mode == "joint" else "s", markerfacecolor="white",
                            markeredgewidth=0.85, markersize=3.2, linewidth=1.5 if mode == "joint" else 1.2,
                            linestyle="-" if mode == "joint" else "--")
            if not i:
                handles.append(line)
        last = report_data["runs"]["joint"]["snapshots"][-1]
        ax.plot(last["paid_queries"], last[key], **case_style)
        if i:
            ax.set_yscale("log")
            ax.set_ylim(2800, 0.6)
            ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
            ax.minorticks_off()
            ax.set_ylabel("Rank ↓")
        else:
            ax.set_ylim(-0.045, 0.78)
            ax.set_yticks([0, 0.25, 0.5, 0.75])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_ylabel("Weight")
        ax.set(xlabel="Paid queries", xlim=(-4, report_data["budget"] + 5), xticks=[0, 50, 100, 150, 200])
    handles.append(Line2D([], [], color=COLORS["joint"], linestyle=":", label=f"Hit at query {hit}"))
    return finish(fig, axes.flat, "online_mc_case_trajectory", handles, ncol=3)


def draw_reactive_traffic_and_scaling(reactive, source_count, implicit):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.85))
    fig.subplots_adjust(left=0.09, right=0.92, top=0.92, bottom=0.185, wspace=0.40, hspace=0.54)

    ax_a = axes[0, 0]
    panel_label(ax_a, 0, "Cut-in traffic dynamics")
    methods_a = ("joint", "joint_greedy", "target_only_unfrozen_50", "rgpe_mean", "standardized_pooled_gp", "random")
    labels_a = ("Ours", "Joint\ngreedy", "Target GP\n(50-step)", "RGPE-\nMean", "Std.\nPooled", "Random")
    m_idx = [reactive["methods"].index(m) for m in methods_a]
    cond_means = np.asarray(reactive["mean_by_condition"], dtype=float)
    w_a = 0.34
    x_a = np.arange(len(methods_a))
    ax_a.grid(axis="y", color=GRID, linestyle="-", linewidth=0.55)
    ax_a.set_axisbelow(True)
    b_scr = ax_a.bar(x_a - w_a / 2, [cond_means[0, i, 0] for i in m_idx], width=w_a * 0.90,
                     color="#A6B3BE", edgecolor="none", label="Scripted")
    b_rea = ax_a.bar(x_a + w_a / 2, [cond_means[1, i, 0] for i in m_idx], width=w_a * 0.90,
                     color="#4B6B85", edgecolor="none", label="Reactive IDM")
    ax_a.set_xticks(x_a, labels_a, fontsize=6.1)
    ax_a.tick_params(axis="x", length=0)
    ax_a.set(ylabel="Mean C(200) (↑)", ylim=(0, 192))
    ax_a.yaxis.set_major_locator(MaxNLocator(4, integer=True))

    ax_b = axes[0, 1]
    panel_label(ax_b, 1, "Reactive cut-in per ADS")
    tm = np.asarray(reactive["task_metrics"], dtype=float)
    methods_b = ("joint", "target_only_unfrozen_50", "rgpe_mean", "standardized_pooled_gp")
    labels_b = ("OnlineMC\nPPO*", "Linear\nMPC", "PPO", "Attention\nDDQN*")
    w_b = 0.19
    x_b = np.arange(len(reactive["targets"]))
    ax_b.grid(axis="y", color=GRID, linestyle="-", linewidth=0.55)
    ax_b.set_axisbelow(True)
    handles_b = []
    for j, m in enumerate(methods_b):
        mi = reactive["methods"].index(m)
        vals = tm[1, :, 0, :, mi, 0].mean(axis=1)
        bars = ax_b.bar(x_b + (j - 1.5) * w_b, vals, width=w_b * 0.88,
                        color=COLORS[m], edgecolor=INK if j == 0 else "none",
                        linewidth=0.75 if j == 0 else 0.0, label=NAMES[m])
        handles_b.append(bars)
    ax_b.set_xticks(x_b, labels_b, fontsize=6.3)
    ax_b.tick_params(axis="x", length=0)
    ax_b.set(ylabel="Reactive C(200) (↑)", ylim=(0, 200))
    ax_b.yaxis.set_major_locator(MaxNLocator(4, integer=True))

    ax_c = axes[1, 0]
    panel_label(ax_c, 2, "Historical branch scaling")
    arms = ("sources_2", "sources_4", "sources_6", "sources_8")
    s_vals = [2, 4, 6, 8]
    c_means = [np.mean([r["arms"][a]["discovery"]["c_budget"] for r in source_count["rows"]]) for a in arms]
    nll_means = [np.mean([r["arms"][a]["prediction"]["20"]["nll"] for r in source_count["rows"]]) for a in arms]
    ax_c.grid(axis="y", color=GRID, linestyle="-", linewidth=0.55)
    ax_c.set_axisbelow(True)
    l_c, = ax_c.plot(s_vals, c_means, color=COLORS["joint"], marker="o", markerfacecolor="white",
                     markersize=3.8, linewidth=1.6, label="C(200) (↑)")
    ax_c.set(xlabel="Online source branches S", ylabel="C(200) (↑)", xticks=s_vals, ylim=(160.8, 162.4))
    ax_c_r = ax_c.twinx()
    ax_c_r.spines["top"].set_visible(False)
    l_nll, = ax_c_r.plot(s_vals, nll_means, color=COLORS["target_only_unfrozen_50"], linestyle="--", marker="s",
                         markerfacecolor="white", markersize=3.5, linewidth=1.35, label="20-shot NLL (↓)")
    ax_c_r.set_ylabel("20-shot NLL (↓)")
    ax_c_r.set_ylim(0.228, 0.248)

    ax_d = axes[1, 1]
    panel_label(ax_d, 3, "Implicit online adaptation")
    ratios = implicit["comparison"]["median_adaptation_and_total_ratio"]
    ax_d.grid(axis="y", color=GRID, linestyle="-", linewidth=0.55)
    ax_d.set_axisbelow(True)
    ax_d.axhline(1.0, color=ZERO, linestyle="--", linewidth=0.8)
    bars_d = ax_d.bar([0, 1], ratios, width=0.46, color=("#6B93B8", "#2E5B88"), edgecolor="none")
    for bar, val in zip(bars_d, ratios, strict=True):
        ax_d.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.3f}×",
                  ha="center", va="bottom", fontsize=6.8, fontweight="bold",
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6}, zorder=4)
    ax_d.set_xticks([0, 1], ("Adaptation\ntime ratio", "Total decision\ntime ratio"), fontsize=6.5)
    ax_d.tick_params(axis="x", length=0)
    ax_d.set(ylabel="Implicit / explicit time (↓)", ylim=(0, 1.24))
    ax_d.yaxis.set_major_locator(MaxNLocator(4))

    handles = [b_scr, b_rea, *handles_b, l_c, l_nll]
    return finish(fig, [*axes.flat, ax_c_r], "reactive_traffic_and_scaling", handles, ncol=4)


def draw_coverage_attribution(ca):
    """1x2 boundary attribution scatter: historical collision coverage vs. gain over Target-only GP."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.85))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.25, wspace=0.26)

    for idx, (ax, plat, title, xlim) in enumerate(zip(
            axes, ("highway", "metadrive"),
            ("HighwayEnv (48 tasks)", "MetaDrive (21 valid tasks)"),
            ((0.25, 0.98), (0.45, 0.96)), strict=True)):
        panel_label(ax, idx, title)
        ax.grid(False)
        ax.set_axisbelow(True)
        ax.axhline(0, color=ZERO, linestyle="--", linewidth=0.75, zorder=1)
        rows = [r for r in ca["platforms"][plat]["tasks"] if r["coverage"] is not None]
        xs = np.array([r["coverage"] for r in rows], dtype=float)
        ys = np.array([r["gain_over_target_only"] for r in rows], dtype=float)
        if plat == "highway":
            cross = {"online_mc_ppo", "social_attention_ddqn", "decision_transformer", "continuous_sac"}
            mask = np.array([r["target"] in cross for r in rows])
            ax.scatter(xs[~mask], ys[~mask], s=24, color=COLORS["target_only_unfrozen_50"], alpha=0.85,
                       edgecolor="white", linewidth=0.45, label="In-family ADSs", zorder=3)
            ax.scatter(xs[mask], ys[mask], s=28, marker="D", color=COLORS["joint"], alpha=0.9,
                       edgecolor="white", linewidth=0.45, label="Cross-architecture ADSs", zorder=4)
        else:
            ax.scatter(xs, ys, s=26, color=COLORS["rgpe_mean"], alpha=0.85,
                       edgecolor="white", linewidth=0.45, label="MetaDrive ADSs", zorder=3)
        slope, intercept = np.polyfit(xs, ys, 1)
        xg = np.linspace(xs.min(), xs.max(), 50)
        ax.plot(xg, slope * xg + intercept, color=INK, linestyle="-", linewidth=1.05, zorder=2)
        rho = ca["platforms"][plat]["spearman"]["coverage"]["gain_over_target_only"]["rho"]
        ax.text(0.05, 0.94, f"Spearman ρ = {rho:+.3f}", transform=ax.transAxes,
                ha="left", va="top", fontsize=6.8, fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "#CBD4DC", "linewidth": 0.5, "pad": 1.8}, zorder=5)
        ax.set(xlabel="Historical collision coverage", xlim=xlim)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_ylabel("ΔC(B) vs. Target GP (50-step) (↑)")
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=5.5, color=COLORS["target_only_unfrozen_50"], label="HW In-family"),
        Line2D([], [], marker="D", linestyle="none", markersize=5.5, color=COLORS["joint"], label="HW Cross-arch"),
        Line2D([], [], marker="o", linestyle="none", markersize=5.5, color=COLORS["rgpe_mean"], label="MetaDrive"),
        Line2D([], [], color=INK, linewidth=1.05, label="Linear trend"),
    ]
    return finish(fig, axes, "coverage_attribution", handles, ncol=4)
