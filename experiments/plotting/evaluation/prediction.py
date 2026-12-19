"""Plot few-shot risk prediction heatmaps for HighwayEnv and MetaDrive."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from experiments.plotting.export import finish, panel_label
from experiments.plotting.style import WIDTH, plt
from experiments.protocol import ROOT
from experiments.storage import read_json

from .common import INK, TARGETS, report


def _load_per_k_prediction_tensor(platform, ks, metric_keys):
    data = report(platform)
    targets, scenes, seeds = data["targets"], data["scenes"], data["seeds"]
    receipts = {}
    for r in data["receipts"]:
        if r["experiment"] == "prediction" and r["method"] in ("joint", "target_only_unfrozen_50"):
            d = read_json(ROOT / r["file"])
            spec = d["specification"]
            receipts[spec["target"], spec["scene"], r["method"], spec["seed"]] = d
    arr = np.zeros((2, len(targets), len(scenes), len(seeds), len(ks), len(metric_keys)), dtype=float)
    for mi, method in enumerate(("joint", "target_only_unfrozen_50")):
        for ai, target in enumerate(targets):
            for si, scene in enumerate(scenes):
                for ki_s, seed in enumerate(seeds):
                    d = receipts[target, scene, method, seed]
                    preds = d["metrics"]["predictions"]
                    for ki, k_str in enumerate(ks):
                        m_dict = preds[k_str]
                        for m_i, mk in enumerate(metric_keys):
                            val = m_dict[mk]
                            arr[mi, ai, si, ki_s, ki, m_i] = np.nan if val is None else float(val)
    return data, arr


def draw_prediction_highway():
    """3x2 HighwayEnv few-shot prediction heatmap across K={0,5,10,20,50,100,200}."""
    ks = ("0", "5", "10", "20", "50", "100", "200")
    specs = (
        ("nll", "NLL ↓", True, 0.40),
        ("brier", "Brier score ↓", True, 0.20),
        ("recall_100", "Recall@100 ↑", False, 0.40),
        ("auroc", "AUROC ↑", False, 0.60),
        ("auprc_ap", "Average precision ↑", False, 0.60),
        ("ece", "ECE ↓", True, 0.20),
    )
    data, arr = _load_per_k_prediction_tensor("highway", ks, [s[0] for s in specs])
    cmap = LinearSegmentedColormap.from_list("paired_e01", ["#B24B4B", "#F6F7F8", "#2E5B88"])
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 6.45), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.175, right=0.895, top=0.945, bottom=0.075, wspace=0.33, hspace=0.26)
    target_labels = [TARGETS[t] for t in data["targets"]]
    for idx, (ax, (mk, title, lower_better, bound)) in enumerate(zip(axes.flat, specs, strict=True)):
        panel_label(ax, idx, title, y=1.035)
        diff = (arr[1, ..., idx] - arr[0, ..., idx]) if lower_better else (arr[0, ..., idx] - arr[1, ..., idx])
        mean_grid = np.nanmean(diff, axis=(1, 2))
        norm = TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)
        x_edges = np.arange(len(ks) + 1) - 0.5
        y_edges = np.arange(len(target_labels) + 1) - 0.5
        heat = ax.pcolormesh(x_edges, y_edges, mean_grid, cmap=cmap, norm=norm)
        ax.set(ylim=(y_edges[-1], y_edges[0]))
        for x_sep in np.arange(0.5, len(ks) - 0.5):
            ax.axvline(x_sep, color="white", lw=0.65)
        for y_sep in np.arange(0.5, len(target_labels) - 0.5):
            ax.axhline(y_sep, color="white", lw=0.55)
        ax.axhline(7.5, color=INK, linestyle="--", lw=0.8)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.6)
        ax.tick_params(axis="both", length=0, top=False, right=False)
        ax.set_yticks(range(len(target_labels)), target_labels, fontsize=6.5)
        ax.set_xticks(range(len(ks)), ks, fontsize=6.5)
        pos = ax.get_position()
        cax = fig.add_axes((pos.x1 + 0.012, pos.y0, 0.014, pos.height))
        cb = fig.colorbar(heat, cax=cax, ticks=[-bound, 0.0, bound])
        cb.ax.set_yticklabels([f"{-bound:+.1f}", "0", f"{bound:+.1f}"], fontsize=6.2)
        cb.outline.set_linewidth(0.6)
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor("face")
        if idx % 2 == 1:
            cb.set_label("Gain (+: Ours)", fontsize=6.8)
    fig.supxlabel("Paid feedback K", y=0.018)
    return finish(fig, axes.flat, "risk_prediction")


def draw_prediction_metadrive():
    """2x2 MetaDrive few-shot prediction heatmap across K={0,5,10,20,50,100}."""
    ks = ("0", "5", "10", "20", "50", "100")
    specs = (
        ("nll", "NLL ↓", True, 0.40),
        ("brier", "Brier score ↓", True, 0.20),
        ("recall_50", "Recall@50 ↑", False, 0.40),
        ("auroc", "AUROC ↑", False, 0.40),
    )
    data, arr = _load_per_k_prediction_tensor("metadrive", ks, [s[0] for s in specs])
    cmap = LinearSegmentedColormap.from_list("paired_e01_md", ["#B24B4B", "#F6F7F8", "#2E5B88"])
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.185, right=0.895, top=0.915, bottom=0.115, wspace=0.33, hspace=0.34)
    target_labels = [TARGETS[t] for t in data["targets"]]
    for idx, (ax, (mk, title, lower_better, bound)) in enumerate(zip(axes.flat, specs, strict=True)):
        panel_label(ax, idx, title, y=1.045)
        diff = (arr[1, ..., idx] - arr[0, ..., idx]) if lower_better else (arr[0, ..., idx] - arr[1, ..., idx])
        mean_grid = np.nanmean(diff, axis=(1, 2))
        norm = TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)
        x_edges = np.arange(len(ks) + 1) - 0.5
        y_edges = np.arange(len(target_labels) + 1) - 0.5
        heat = ax.pcolormesh(x_edges, y_edges, mean_grid, cmap=cmap, norm=norm)
        ax.set(ylim=(y_edges[-1], y_edges[0]))
        for x_sep in np.arange(0.5, len(ks) - 0.5):
            ax.axvline(x_sep, color="white", lw=0.65)
        for y_sep in np.arange(0.5, len(target_labels) - 0.5):
            ax.axhline(y_sep, color="white", lw=0.55)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.6)
        ax.tick_params(axis="both", length=0, top=False, right=False)
        ax.set_yticks(range(len(target_labels)), target_labels, fontsize=6.8)
        ax.set_xticks(range(len(ks)), ks, fontsize=6.6)
        pos = ax.get_position()
        cax = fig.add_axes((pos.x1 + 0.012, pos.y0, 0.014, pos.height))
        cb = fig.colorbar(heat, cax=cax, ticks=[-bound, 0.0, bound])
        cb.ax.set_yticklabels([f"{-bound:+.1f}", "0", f"{bound:+.1f}"], fontsize=6.2)
        cb.outline.set_linewidth(0.6)
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor("face")
        if idx % 2 == 1:
            cb.set_label("Gain (+: Ours)", fontsize=6.8)
    fig.supxlabel("Paid feedback K", y=0.025)
    return finish(fig, axes.flat, "metadrive_risk_prediction")
