"""RQ3 (3-stage ablations, sensitivity, 96-fold contest) and RQ4 (dilution & mismatch)."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.plotting.manuscript.data import extract_paired, load_result
from experiments.plotting.manuscript.theme import (
    HERO_CRIMSON,
    HERO_NAVY,
    HERO_STEEL,
    INK,
    METHOD_STYLE,
    OCHRE_ADS,
    SLATE_CTRL,
    TEAL_ADS,
    WARN_CORAL,
    apply_ieee_style,
    draw_grouped_interval_bars,
    draw_single_interval_bars,
    panel_header,
    save_manuscript_figure,
    style_value_axis,
)
from experiments.plotting.style import WIDTH, plt


def draw_rq3_ablations_and_contest():
    """4-panel IEEE figure for RQ3 ablations, MD-S2 sensitivity, and 96-fold LOO contest."""
    apply_ieee_style()
    b8a = load_result("b8_ablations.json.gz")
    uc = load_result("upgrade_contest.json.gz")

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.60))
    fig.subplots_adjust(left=0.088, right=0.985, top=0.930, bottom=0.148, wspace=0.24, hspace=0.44)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    abl_specs = [
        ("no_offline_rss", "No Off.\nRSS", HERO_NAVY),
        ("online_rss_gate", "On. RSS\nGate", HERO_CRIMSON),
        ("online_rank_rss", "On. Rank\nRSS*", WARN_CORAL),
        ("flat_uniform", "Flat\nUniform", HERO_CRIMSON),
        ("latent_greedy", "Latent\nGreedy", TEAL_ADS),
        ("full_var_lq", "Full-Var\nLQ", TEAL_ADS),
        ("prob_ucb", "Prob-\nUCB", TEAL_ADS),
        ("lse_straddle", "LSE-\nStraddle", TEAL_ADS),
    ]
    abl_labels = [lbl for _, lbl, _ in abl_specs]
    abl_colors = [col for _, _, col in abl_specs]

    # Panel a: Platform B (26/8) 3-stage ablations
    pb_grp = b8a["groups"]["平台 B"]
    pb_items = [extract_paired(pb_grp, f"manifold vs {k}", "aurc") for k, _, _ in abl_specs]
    panel_header(ax_a, 0, "Three-stage ablations: Platform B (26 / 8)")
    draw_single_interval_bars(
        ax_a,
        abl_labels,
        [d["estimate"] for d in pb_items],
        [d["ci_lo"] for d in pb_items],
        [d["ci_hi"] for d in pb_items],
        abl_colors,
        ylabel="ΔAURC (Ours − ablation, ↑)",
        fmt=".2f",
        value_fontsize=6.1,
        xlabel_fontsize=6.2,
        hatch_negative=True,
        top_pad=0.28,
        bottom_pad=0.26,
    )

    # Panel b: Low-rate cohort (43/17) 3-stage ablations
    lr_grp = b8a["groups"]["低碰撞率合并"]
    lr_items = [extract_paired(lr_grp, f"manifold vs {k}", "aurc") for k, _, _ in abl_specs]
    panel_header(ax_b, 1, "Three-stage ablations: Low-Rate (43 / 17)")
    draw_single_interval_bars(
        ax_b,
        abl_labels,
        [d["estimate"] for d in lr_items],
        [d["ci_lo"] for d in lr_items],
        [d["ci_hi"] for d in lr_items],
        abl_colors,
        ylabel="ΔAURC (Ours − ablation, ↑)",
        fmt=".2f",
        value_fontsize=6.1,
        xlabel_fontsize=6.2,
        hatch_negative=True,
        top_pad=0.28,
        bottom_pad=0.26,
    )

    # Panel c: Platform B sensitivity excluding MD-S2 (20/8)
    s2_specs = [
        ("huang_bo_rf", "Huang-\nBO-RF"),
        ("atslg", "ATSLG"),
        ("hyperbo", "HyperBO"),
        ("rgpe_mean", "RGPE-\nMean"),
        ("scenario_fuzz", "Scenario-\nFuzz"),
        ("gp50", "GP50"),
        ("strict", "Strict"),
    ]
    s2_grp = b8a["groups"]["平台 B 去 MD-S2"]
    s2_items = [extract_paired(s2_grp, f"manifold vs {k}", "aurc") for k, _ in s2_specs]
    panel_header(ax_c, 2, "Sensitivity: Platform B excl. MD-S2 (20 / 8)")
    draw_single_interval_bars(
        ax_c,
        [lbl for _, lbl in s2_specs],
        [d["estimate"] for d in s2_items],
        [d["ci_lo"] for d in s2_items],
        [d["ci_hi"] for d in s2_items],
        [METHOD_STYLE[k]["color"] for k, _ in s2_specs],
        ylabel="ΔAURC (Ours − baseline, ↑)",
        fmt=".3f",
        value_fontsize=6.1,
        xlabel_fontsize=6.35,
        top_pad=0.28,
        bottom_pad=0.14,
    )

    # Panel d: 96-fold historical LOO contest (Candidate - Ours)
    uc_specs = [
        ("prob_ucb", "Prob-\nUCB"),
        ("full_var_lq", "Full-Var\nLQ"),
        ("latent_greedy", "Latent\nGreedy"),
        ("sparse_shrink", "Sparse\nShrink"),
        ("bounded_zero_gate", "Bound.\nZero"),
        ("online_rank_rss", "On. Rank\nRSS*"),
        ("ens_mixture", "ENS-\nMix"),
        ("gp_ids", "GP-\nIDS"),
        ("risk_epig", "Risk-\nEPIG"),
    ]
    uc_grp = uc["groups"]["全库 96 折"]
    uc_items = [extract_paired(uc_grp, f"{k} vs reducible_lq", "aurc") for k, _ in uc_specs]
    uc_colors = [WARN_CORAL if k == "online_rank_rss" else (OCHRE_ADS if d["estimate"] < -0.02 else SLATE_CTRL) for (k, _), d in zip(uc_specs, uc_items)]
    panel_header(ax_d, 3, "96-fold historical LOO contest (Cand. − Ours)")
    draw_single_interval_bars(
        ax_d,
        [lbl for _, lbl in uc_specs],
        [d["estimate"] for d in uc_items],
        [d["ci_lo"] for d in uc_items],
        [d["ci_hi"] for d in uc_items],
        uc_colors,
        ylabel="ΔAURC (Cand. − Ours, ↑)",
        fmt=".2f",
        value_fontsize=6.05,
        xlabel_fontsize=6.1,
        hatch_negative=True,
        top_pad=0.26,
        bottom_pad=0.26,
    )

    handles = [
        Patch(facecolor=HERO_NAVY, label="Stage 1: Offline RSS ablation"),
        Patch(facecolor=HERO_CRIMSON, label="Stage 2: Online binary gate ablation"),
        Patch(facecolor=TEAL_ADS, label="Stage 3: Latent acquisition ablation"),
        Patch(facecolor=OCHRE_ADS, hatch="///", edgecolor="white", label="96-fold LOO candidate loss"),
        Patch(facecolor=WARN_CORAL, label="*Online Rank-RSS (target collapse in a/b)"),
        Line2D([], [], color=INK, lw=0.8, marker="|", ms=5.5, ls="none", label="95% ADS-block bootstrap CI"),
    ]
    source_data = {
        "figure": "rq3_ablations_and_contest",
        "panel_a_b8_ablations": {k: pb_items[i] for i, (k, _, _) in enumerate(abl_specs)},
        "panel_b_low_rate_ablations": {k: lr_items[i] for i, (k, _, _) in enumerate(abl_specs)},
        "panel_c_b8_excl_mds2": {k: s2_items[i] for i, (k, _) in enumerate(s2_specs)},
        "panel_d_96fold_contest": {k: uc_items[i] for i, (k, _) in enumerate(uc_specs)},
    }
    return save_manuscript_figure(
        fig,
        list(axes.flat),
        "rq3_ablations_and_contest",
        source_data,
        handles,
        ncol=3,
        legend_y=0.012,
        legend_fontsize=6.7,
        columnspacing=0.95,
    )


def draw_rq4_dilution_and_mismatch():
    """4-panel IEEE figure for RQ4 anti-dilution scaling, real mismatch, and gate dynamics."""
    apply_ieee_style()
    ds = load_result("dilution_stress.json.gz")
    mg = load_result("mismatch_gating.json.gz")
    cs = load_result("cold_start.json.gz")

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.55))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.930, bottom=0.148, wspace=0.24, hspace=0.43)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    ms = [4, 8, 16, 32]

    # Panel a: Online gate dilution curve under mismatch (Platform B)
    panel_header(ax_a, 0, "Online gate anti-dilution under mismatch")
    online_methods = ("manifold", "flat_uniform", "gp50", "strict")
    online_data = {}
    for m in online_methods:
        key = f"在线门控 · B/错配/{m}"
        ys = [float(ds["curves"][key][str(mv)]["aurc"]) for mv in ms]
        online_data[m] = {str(mv): round(y, 5) for mv, y in zip(ms, ys)}
        st = METHOD_STYLE[m]
        label = st["label"]
        ax_a.plot(ms, ys, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"], mec="white" if m == "manifold" else st["color"], mew=0.45, label=label, zorder=st["zorder"])
    ax_a.set_xscale("log", base=2)
    ax_a.set_xticks(ms)
    ax_a.set_xticklabels([str(mv) for mv in ms], fontsize=7.0)
    ax_a.minorticks_off()
    style_value_axis(ax_a, zero_line=False)
    ax_a.set_xlabel("Historical archive count M (log scale)", fontsize=7.6)
    ax_a.set_ylabel("Mean AURC under mismatch (↑)")
    ax_a.set_ylim(0.555, 0.632)
    ax_a.set_xlim(3.5, 36.5)
    ax_a.legend(loc="lower left", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#E2E8F0", handlelength=1.7)

    # Panel b: End-to-end dilution stress under mismatch (Platform B)
    panel_header(ax_b, 1, "End-to-end dilution stress under mismatch")
    e2e_methods = ("manifold", "flat_uniform", "hyperbo", "atslg", "rgpe_mean", "gp50")
    e2e_data = {}
    for m in e2e_methods:
        key = f"端到端 · B/错配/{m}"
        ys = [float(ds["curves"][key][str(mv)]["aurc"]) for mv in ms]
        e2e_data[m] = {str(mv): round(y, 5) for mv, y in zip(ms, ys)}
        st = METHOD_STYLE[m]
        ax_b.plot(ms, ys, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"], mec="white" if m == "manifold" else st["color"], mew=0.45, label=st["label"], zorder=st["zorder"])
    ax_b.set_xscale("log", base=2)
    ax_b.set_xticks(ms)
    ax_b.set_xticklabels([str(mv) for mv in ms], fontsize=7.0)
    ax_b.minorticks_off()
    style_value_axis(ax_b, zero_line=False)
    ax_b.set_xlabel("Historical archive count M (log scale)", fontsize=7.6)
    ax_b.set_ylabel("Mean AURC under mismatch (↑)")
    ax_b.set_ylim(0.460, 0.642)
    ax_b.set_xlim(3.5, 36.5)
    ax_b.legend(loc="lower right", fontsize=6.3, frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=2, columnspacing=0.75, handlelength=1.5)

    # Panel c: Real subset-retrained mismatch across 3 cohorts (showing M=1 boundary honestly)
    mm_specs = [
        ("flat_uniform_mismatch", "Flat\nUniform"),
        ("online_rank_rss_mismatch", "On. Rank\nRSS"),
        ("hyperbo_mismatch", "HyperBO"),
        ("atslg_mismatch", "ATSLG"),
        ("gp50", "GP50"),
        ("strict", "Strict"),
    ]
    g_a = [extract_paired(mg["groups"]["平台 A"], f"manifold_mismatch vs {k}", "aurc") for k, _ in mm_specs]
    g_bp = [extract_paired(mg["groups"]["平台 B 规划及非学习型"], f"manifold_mismatch vs {k}", "aurc") for k, _ in mm_specs]
    g_bl = [extract_paired(mg["groups"]["平台 B 学习型"], f"manifold_mismatch vs {k}", "aurc") for k, _ in mm_specs]
    panel_header(ax_c, 2, "Real paradigm mismatch & M = 1 boundary")
    draw_grouped_interval_bars(
        ax_c,
        [lbl for _, lbl in mm_specs],
        [
            {"values": [d["estimate"] for d in g_a], "ci_lo": [d["ci_lo"] for d in g_a], "ci_hi": [d["ci_hi"] for d in g_a], "color": HERO_STEEL},
            {"values": [d["estimate"] for d in g_bp], "ci_lo": [d["ci_lo"] for d in g_bp], "ci_hi": [d["ci_hi"] for d in g_bp], "color": HERO_CRIMSON},
            {"values": [d["estimate"] for d in g_bl], "ci_lo": [d["ci_lo"] for d in g_bl], "ci_hi": [d["ci_hi"] for d in g_bl], "color": OCHRE_ADS},
        ],
        ylabel="ΔAURC (Ours − baseline, ↑)",
        fmt=".3f",
        show_values=False,
        xlabel_fontsize=6.35,
        hatch_negative=True,
        top_pad=0.18,
        bottom_pad=0.22,
    )

    # Panel d: Stacked area composition of symmetric-gate posterior weights (Platform B)
    panel_header(ax_d, 3, "Symmetric-gate posterior weight composition")
    wa = np.asarray(cs["weight_curves"]["A"], dtype=float)
    wb = np.asarray(cs["weight_curves"]["B 合并"], dtype=float)
    ts = np.arange(1, len(wb) + 1, dtype=float)
    ax_d.stackplot(
        ts,
        wb[:, 0],
        wb[:, 1],
        wb[:, 2],
        colors=(HERO_NAVY, TEAL_ADS, OCHRE_ADS),
        alpha=0.82,
        labels=("Historical (B)", "Zero-mean (B)", "Local residual (B)"),
        edgecolor="white",
        linewidth=0.35,
        zorder=2,
    )
    ax_d.plot(
        ts,
        wa[:, 0],
        color=HERO_CRIMSON,
        ls="--",
        lw=1.35,
        label="Historical boundary (A)",
        zorder=4,
    )
    # Highlight initial symmetric prior (1/2, 1/4, 1/4) clear of the Platform A dashed line
    ax_d.text(3.2, 0.24, "1/2", ha="left", va="center", fontsize=6.5, color="white", fontweight="bold", zorder=5)
    ax_d.text(2.2, 0.68, "1/4", ha="left", va="center", fontsize=6.5, color="white", fontweight="bold", zorder=5)
    ax_d.text(3.2, 0.89, "1/4", ha="left", va="center", fontsize=6.5, color="white", fontweight="bold", zorder=5)
    ax_d.set_xlabel("Paid query step t", fontsize=7.6)
    ax_d.set_ylabel("Mean posterior branch weight")
    ax_d.set_ylim(0.0, 1.0)
    ax_d.set_xlim(1, 100)
    ax_d.set_xticks([1, 20, 40, 60, 80, 100])
    ax_d.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_d.legend(loc="lower right", fontsize=6.2, frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=2, columnspacing=0.65, handlelength=1.35, framealpha=0.93)

    handles = [
        Patch(facecolor=HERO_STEEL, label="Panel c: Platform A mismatch (48 / 12)"),
        Patch(facecolor=HERO_CRIMSON, label="Panel c: Platform B Planning (8 / 3)"),
        Patch(facecolor=OCHRE_ADS, label="Panel c: Platform B Learning (18 / 5, M = 1)"),
        Patch(facecolor=HERO_NAVY, alpha=0.82, label="Panel d: Historical share (B)"),
        Line2D([], [], color=HERO_CRIMSON, ls="--", lw=1.35, label="Panel d: Historical share (A)"),
        Line2D([], [], color=INK, lw=0.8, marker="|", ms=5.5, ls="none", label="95% ADS-block CI"),
    ]
    source_data = {
        "figure": "rq4_dilution_and_mismatch",
        "panel_a_online_dilution_b_mismatch": online_data,
        "panel_b_e2e_dilution_b_mismatch": e2e_data,
        "panel_c_mismatch_a": {k: g_a[i] for i, (k, _) in enumerate(mm_specs)},
        "panel_c_mismatch_b_plan": {k: g_bp[i] for i, (k, _) in enumerate(mm_specs)},
        "panel_c_mismatch_b_learn_m1": {k: g_bl[i] for i, (k, _) in enumerate(mm_specs)},
        "panel_d_weight_start_a": [round(float(x), 4) for x in wa[0]],
        "panel_d_weight_end_a": [round(float(x), 4) for x in wa[-1]],
        "panel_d_weight_start_b": [round(float(x), 4) for x in wb[0]],
        "panel_d_weight_end_b": [round(float(x), 4) for x in wb[-1]],
    }
    return save_manuscript_figure(
        fig,
        list(axes.flat),
        "rq4_dilution_and_mismatch",
        source_data,
        handles,
        ncol=3,
        legend_y=0.012,
        legend_fontsize=6.65,
        columnspacing=0.95,
    )
