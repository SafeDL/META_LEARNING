"""Plot discovery curves, regional breakdown, and external control comparisons."""

from itertools import product

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from experiments.plotting.export import finish, panel_label
from experiments.plotting.style import WIDTH, plt
from experiments.protocol import ROOT
from experiments.storage import read_json

from .common import (
    COLORS,
    CONTROL_LABELS,
    CURVE_STYLE,
    DISCOVERY_CURVE_MODES,
    DISCOVERY_SOURCE,
    GRID,
    INK,
    NAMES,
    PREFIX,
    RESULTS,
    SEED_BAND,
    TARGETS,
    comparison_interval,
    paired_bars,
    report,
    rgpe_interval,
)


def load_discovery_curves(platform):
    """Load 7 representative curves from released sources + RGPE + MetaDrive Stage 2 ledgers."""
    data = report(platform)
    curves = {}
    if platform == "highway":
        source = read_json(DISCOVERY_SOURCE)["highway"]
        order = source["order"]
        for key, vals in zip(product(*order), source["values"], strict=True):
            if key[2] in DISCOVERY_CURVE_MODES:
                curves[key] = np.asarray(vals, dtype=float)
    else:
        stage2 = read_json(RESULTS / "metadrive_extension/paired_results.json")
        for r in stage2["receipts"]:
            if "/discovery/" not in r["file"] or r["method"] not in DISCOVERY_CURVE_MODES:
                continue
            d = read_json(ROOT / r["file"])
            spec = d["specification"]
            hits = np.cumsum([int(q["feedback"]["collision"]) for q in d["result"]["queries"]])
            curves[spec["target"], spec["scene"], r["method"], spec["seed"]] = np.concatenate(([0.0], hits))

    rgpe = read_json(RESULTS / "rgpe" / f"{platform}.json")
    for row in rgpe["receipts"]:
        d = read_json(ROOT / row["rgpe_mean"]["file"])
        spec = d["specification"]
        curves[spec["target"], spec["scene"], "rgpe_mean", spec["seed"]] = np.asarray(
            [0.0, *d["metrics"]["curve"]], dtype=float
        )
    return data, curves


def draw_discovery(data, lookup, scenes, name, *, per_panel_ylim=False):
    highway = data["platform"] == "highway"
    shape = (3, 4) if highway else (2, 3)
    fig, axes = plt.subplots(*shape, figsize=(WIDTH, 5.45 if highway else 4.05),
                             sharex=True, sharey=not per_panel_ylim)
    fig.subplots_adjust(left=0.088, right=0.978, top=0.93 if highway else 0.895,
                        bottom=0.20 if highway else 0.24, wspace=0.22 if per_panel_ylim else 0.16,
                        hspace=0.44 if highway else 0.50)
    budget = 200 if highway else 100
    x = np.arange(budget + 1)
    handles = []
    for i, (ax, target) in enumerate(zip(axes.flat, data["targets"], strict=True)):
        panel_label(ax, i, TARGETS[target], y=1.045)
        ax.axvspan(0, 20, color=PREFIX, zorder=0)
        ax.grid(False)
        ax.axvline(budget / 2, color=GRID, linestyle="-", linewidth=0.55, zorder=0)
        ax.axvline(budget, color=GRID, linestyle="-", linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)
        handles = []
        panel_max = 0.0
        ours_end = 0.0
        for j, mode in enumerate(DISCOVERY_CURVE_MODES):
            linestyle, marker = CURVE_STYLE[mode]
            primary = mode == "joint"
            by_seed = np.mean([[lookup[target, scene, mode, seed] for scene in scenes]
                               for seed in data["seeds"]], axis=1)
            mean = by_seed.mean(axis=0)
            panel_max = max(panel_max, float(by_seed.max() if primary else mean.max()))
            if primary:
                ours_end = float(mean[-1])
                ax.fill_between(x, by_seed.min(axis=0), by_seed.max(axis=0),
                                facecolor=SEED_BAND, alpha=0.55, linewidth=0, zorder=1)
            line, = ax.plot(
                x, mean, color=COLORS[mode], linestyle=linestyle, marker=marker,
                markevery=range(budget // 4 - j, budget + 1, budget // 4),
                markerfacecolor="white", markeredgewidth=0.95 if primary else 0.65,
                markersize=3.1 if primary else 2.4,
                linewidth=1.75 if primary else 0.95, label=NAMES[mode],
                zorder=5 if primary else 3,
            )
            handles.append(line)
        if per_panel_ylim:
            ymax = 10.0 if panel_max == 0.0 else max(10.0, np.ceil(max(panel_max, 1.0) * 1.24 / 5.0) * 5.0)
        else:
            ymax = 212.0 if highway else 108.0
        ax.set(xlim=(0, budget * 1.18), ylim=(-ymax * 0.025, ymax),
               xticks=[0, budget // 2, budget])
        if per_panel_ylim:
            if panel_max == 0.0:
                ax.set_yticks([0, 5, 10])
                ax.text(budget * 0.72, 7.5, "0 native\ncollisions", ha="center", va="center",
                        fontsize=6.4, color="#6A737D",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.1}, zorder=6)
            else:
                ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        else:
            ax.set_yticks([0, budget // 2, budget])
        for ytick in ax.get_yticks():
            if 0 <= ytick <= ymax:
                ax.plot([0, budget], [ytick, ytick], color=GRID, linestyle="-", linewidth=0.55, zorder=0)
        if ours_end > 0 or not per_panel_ylim:
            ax.text(budget * 1.045, ours_end, f"{ours_end:.0f}",
                    color=COLORS["joint"], fontsize=6.7, fontweight="bold",
                    ha="left", va="center",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.1}, zorder=6)
    fig.supylabel("Distinct collisions found (↑)", x=0.018)
    fig.supxlabel("Paid queries", y=0.118 if highway else 0.140)
    handles += [Patch(facecolor=PREFIX, label="Shared first 20 queries"),
                Patch(facecolor=SEED_BAND, alpha=0.65, label="Ours seed range")]
    return finish(fig, axes.flat, name, handles, ncol=5 if highway else 5)


def compute_all_highway_regions():
    """Compute Consensus (8/8), Mixed (1-7/8), Uncovered (0/8) for all 12 HighwayEnv ADSs."""
    from experiments.evaluation.cohort_scoring import region_masks
    from experiments.joint_likelihood.highway import bank_for, collision_labels

    hw = report("highway")
    methods = ("target_only_unfrozen_50", "standardized_pooled_gp", "joint")
    targets, scenes, seeds = hw["targets"], hw["scenes"], hw["seeds"]
    receipts = {}
    for r in hw["receipts"]:
        if r["experiment"] == "discovery" and r["method"] in methods:
            p = ROOT / r["file"]
            d = read_json(p)
            spec = d["specification"]
            receipts[spec["target"], spec["scene"], r["method"], spec["seed"]] = d
    masks = {s: np.asarray(region_masks(s), dtype=bool) for s in scenes}
    counts = np.zeros((len(targets), len(scenes), len(methods), len(seeds), 3), dtype=float)
    for ai, target in enumerate(targets):
        for si, scene in enumerate(scenes):
            labels = np.asarray(collision_labels(bank_for(scene, target)), dtype=bool)
            for mi, method in enumerate(methods):
                for ki, seed in enumerate(seeds):
                    d = receipts[target, scene, method, seed]
                    ids = d["result"]["selected_indices"]
                    hits = labels[ids]
                    counts[ai, si, mi, ki] = (masks[scene][:, ids] & hits).sum(axis=1)
    return targets, methods, counts.mean(axis=(1, 3))


def draw_regions():
    targets, methods, means = compute_all_highway_regions()
    region_colors = ("#2E5B88", "#93B5CF", "#C96A5B")
    region_labels = ("All 8 in-family ADSs (8/8)", "Mixed (1–7 in-family)", "Uncovered (0 in-family)")
    fig, axes = plt.subplots(3, 4, figsize=(WIDTH, 5.15), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.088, right=0.982, top=0.93, bottom=0.145, wspace=0.16, hspace=0.40)
    bar_labels = ("Target\nGP", "Std.\nPooled", "Ours")
    x = np.arange(len(methods))
    for ai, (ax, target) in enumerate(zip(axes.flat, targets, strict=True)):
        panel_label(ax, ai, TARGETS[target], y=1.045)
        ax.grid(False)
        ax.axhline(100, color=GRID, linestyle="-", linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)
        bottoms = np.zeros(len(methods))
        for ri in range(3):
            vals = means[ai, :, ri]
            ax.bar(x, vals, width=0.56, bottom=bottoms, color=region_colors[ri],
                   edgecolor="white", linewidth=0.55, zorder=2)
            bottoms += vals
        ours_total = float(bottoms[2])
        ax.bar(x[2], ours_total, width=0.56, facecolor="none",
               edgecolor=INK, linewidth=0.85, zorder=4)
        ax.text(x[2], ours_total + 4.0, f"{ours_total:.0f}", ha="center", va="bottom",
                fontsize=6.7, fontweight="bold", color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.1}, zorder=5)
        ax.set(xticks=x, ylim=(0, 228), yticks=[0, 100, 200])
        ax.set_xticklabels(bar_labels, fontsize=6.4)
        ax.tick_params(axis="x", length=0)
    fig.supylabel("Collisions at 200 queries (↑)", x=0.018, y=0.54)
    handles = [Patch(facecolor=c, edgecolor="white", linewidth=0.5, label=lbl)
               for c, lbl in zip(region_colors, region_labels, strict=True)]
    handles.append(Patch(facecolor="none", edgecolor=INK, linewidth=0.85, label="Ours (highest total)"))
    return finish(fig, axes.flat, "highway_regional_discovery", handles, ncol=4)


def draw_external(highway, sensitivity, rgpe_hw, rgpe_md):
    hw_surrogate = (
        "rgpe_mean", "standardized_pooled_gp", "pooled_history",
        "target_only_unfrozen_50", "rgpe_ei", "target_only_fair_joint",
    )
    hw_heuristic = ("scenario_fuzz", "static_prior", "paired_system_active_evaluation", "random")
    md_surrogate = (
        "target_only_unfrozen_50", "rgpe_mean", "rgpe_ei", "gbdt",
        "random_forest", "source_mean_ensemble", "standardized_pooled_gp",
    )
    md_heuristic = ("static_prior", "scenario_fuzz", "random")
    m = sensitivity["metrics"].index("c_budget")
    meta = sensitivity["cohorts"]["full"]["comparisons"]

    def hw_vals(keys):
        return [rgpe_interval(rgpe_hw, k) if k in ("rgpe_mean", "rgpe_ei")
                else comparison_interval(highway, k, "c_budget") for k in keys]

    def md_vals(keys):
        return [rgpe_interval(rgpe_md, k) if k in ("rgpe_mean", "rgpe_ei")
                else [meta[k][f][m] for f in ("ours_minus_comparator", "ci_low", "ci_high")]
                for k in keys]

    def group_colors(keys):
        palette = []
        for k in keys:
            if k in ("rgpe_mean", "rgpe_ei"):
                palette.append("#4F818C")
            elif k in ("standardized_pooled_gp", "pooled_history", "source_mean_ensemble"):
                palette.append("#7B6E99")
            elif k in ("target_only_unfrozen_50", "target_only_fair_joint", "gbdt", "random_forest"):
                palette.append("#2E5B88")
            elif k == "scenario_fuzz":
                palette.append("#C28E5C")
            else:
                palette.append("#8C9AA6")
        return palette

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.9),
                             gridspec_kw={"width_ratios": [1.75, 1.0]})
    fig.subplots_adjust(left=0.09, right=0.985, top=0.92, bottom=0.185, wspace=0.22, hspace=0.58)
    configs = (
        (axes[0, 0], "HighwayEnv · Surrogate & transfer", hw_surrogate, hw_vals(hw_surrogate)),
        (axes[0, 1], "HighwayEnv · Heuristic", hw_heuristic, hw_vals(hw_heuristic)),
        (axes[1, 0], "MetaDrive · Surrogate & transfer", md_surrogate, md_vals(md_surrogate)),
        (axes[1, 1], "MetaDrive · Heuristic", md_heuristic, md_vals(md_heuristic)),
    )
    for i, (ax, title, order, intervals) in enumerate(configs):
        panel_label(ax, i, title)
        paired_bars(ax, [CONTROL_LABELS[k] for k in order], intervals, group_colors(order), fmt="+.1f")
        ax.tick_params(axis="x", labelsize=6.2)
    fig.supylabel("Additional collisions with Ours (↑)", x=0.02, y=0.55)
    handles = [
        Patch(facecolor="#4F818C", label="RGPE transfer BO"),
        Patch(facecolor="#7B6E99", label="Pooled / ensemble transfer"),
        Patch(facecolor="#2E5B88", label="From-scratch surrogate"),
        Patch(facecolor="#C28E5C", label="ScenarioFuzz"),
        Patch(facecolor="#8C9AA6", label="Static / heuristic / random"),
        Line2D([], [], color=INK, marker="|", linestyle="none", markersize=7,
               label="95% ADS-block bootstrap CI"),
    ]
    return finish(fig, axes.flat, "external_controls", handles, ncol=3)
