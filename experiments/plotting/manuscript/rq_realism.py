"""RQ5 naturalistic exposure (4 datasets) and operational robustness / 21D stress."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.plotting.manuscript.data import (
    aggregate_exposure_risk_curves,
    extract_paired,
    load_result,
)
from experiments.plotting.manuscript.theme import (
    GRAY_CTRL,
    HERO_CRIMSON,
    HERO_NAVY,
    HERO_STEEL,
    INK,
    METHOD_STYLE,
    OCHRE_ADS,
    SLATE_CTRL,
    TEAL_ADS,
    WARN_CORAL,
    ZERO_COLOR,
    apply_ieee_style,
    draw_grouped_interval_bars,
    draw_single_interval_bars,
    panel_header,
    save_manuscript_figure,
    style_value_axis,
)
from experiments.plotting.style import WIDTH, plt


def draw_rq5_naturalistic_exposure():
    """4-panel IEEE figure for RQ5 naturalistic KDE exposure transfer and log-nat-tilt."""
    apply_ieee_style()
    ne = load_result("naturalistic_exposure.json.gz")
    et = load_result("exposure_tilt.json.gz")
    beta_star = float(et["beta"])

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.55))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.930, bottom=0.148, wspace=0.24, hspace=0.43)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # Panel a: Passive naturalistic W-AURC gain across 74 and 43 tasks
    base_a = [
        ("huang_bo_rf", "Huang-\nBO-RF"),
        ("atslg", "ATSLG"),
        ("hyperbo", "HyperBO"),
        ("rgpe_mean", "RGPE-\nMean"),
        ("scenario_fuzz", "Scenario-\nFuzz"),
        ("gp50", "GP50"),
        ("strict", "Strict"),
    ]
    g_all = ne["groups"]["被动暴露 · 全部 74 项"]
    g_low = ne["groups"]["被动暴露 · 低碰撞率 43 项 / 17 块"]
    d_all = [extract_paired(g_all, f"manifold vs {k}", "w_aurc") for k, _ in base_a]
    d_low = [extract_paired(g_low, f"manifold vs {k}", "w_aurc") for k, _ in base_a]
    panel_header(ax_a, 0, "Passive naturalistic transfer (4-dataset KDE)")
    draw_grouped_interval_bars(
        ax_a,
        [lbl for _, lbl in base_a],
        [
            {"values": [d["estimate"] for d in d_all], "ci_lo": [d["ci_lo"] for d in d_all], "ci_hi": [d["ci_hi"] for d in d_all], "color": HERO_CRIMSON},
            {"values": [d["estimate"] for d in d_low], "ci_lo": [d["ci_lo"] for d in d_low], "ci_hi": [d["ci_hi"] for d in d_low], "color": HERO_NAVY},
        ],
        ylabel="ΔW-AURC vs. baseline (↑)",
        fmt=".2f",
        value_fontsize=6.05,
        xlabel_fontsize=6.35,
        top_pad=0.35,
        bottom_pad=0.14,
        stagger_close_pairs=True,
    )
    ax_a.legend(
        handles=[
            Patch(facecolor=HERO_CRIMSON, label="Combined A+B (74 / 20)"),
            Patch(facecolor=HERO_NAVY, label="Low-Rate (43 / 17)"),
        ],
        loc="upper left",
        fontsize=6.4,
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
    )

    # Panel b: Active log-nat-tilt 96-fold LOO Pareto calibration curve vs beta
    panel_header(ax_b, 1, "96-fold LOO calibration of log-exposure tilt β")
    beta_keys = sorted(et["curve"].keys(), key=float)
    betas = [float(bk) for bk in beta_keys]
    w_aurc = [float(et["curve"][bk]["w_aurc"]) for bk in beta_keys]
    top100 = [float(et["curve"][bk]["top100"]) for bk in beta_keys]
    raw_aurc = [float(et["curve"][bk]["aurc"]) for bk in beta_keys]

    ax_b.plot(betas, top100, color=HERO_NAVY, ls="-", marker="s", lw=1.65, ms=4.0, label="Top-100 risk mass (↑)", zorder=5)
    ax_b.plot(betas, w_aurc, color=HERO_CRIMSON, ls="-", marker="o", lw=1.65, ms=4.2, mec="white", mew=0.45, label="Exposure W-AURC (↑)", zorder=6)
    ax_b.plot(betas, raw_aurc, color=TEAL_ADS, ls="--", marker="^", lw=1.45, ms=3.9, label="Unweighted AURC (↑)", zorder=4)
    ax_b.axvline(beta_star, color=ZERO_COLOR, ls=":", lw=1.0, zorder=2)
    ax_b.text(beta_star - 0.014, 0.746, f"Frozen β* = {beta_star:.2f}", ha="right", va="bottom", fontsize=6.5, fontweight="bold", color=ZERO_COLOR)
    style_value_axis(ax_b, zero_line=False)
    ax_b.set_xticks(betas)
    ax_b.set_xticklabels([f"{b:.2f}" for b in betas], fontsize=6.9)
    ax_b.set_xlabel("Log-exposure tilt strength β", fontsize=7.6)
    ax_b.set_ylabel("96-fold LOO score (↑)")
    ax_b.set_ylim(0.742, 0.885)
    ax_b.set_xlim(-0.025, 0.53)
    ax_b.legend(loc="upper left", fontsize=6.45, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel c: Active target verification on Low-Rate 43 / 17
    act_specs = [
        ("manifold", "Ours", HERO_CRIMSON),
        ("hyperbo", "HyperBO", METHOD_STYLE["hyperbo"]["color"]),
        ("huang_bo_rf", "Huang-\nBO-RF", METHOD_STYLE["huang_bo_rf"]["color"]),
        ("atslg", "ATSLG", METHOD_STYLE["atslg"]["color"]),
        ("gp50", "GP50", METHOD_STYLE["gp50"]["color"]),
        ("strict", "Strict", METHOD_STYLE["strict"]["color"]),
        ("exposure", "Naive\n" + r"$w\cdot\hat{p}$", WARN_CORAL),
    ]
    et_grp = et["groups"]["低碰撞率 43 项 / 17 块"]
    act_items = [extract_paired(et_grp, f"log_nat_tilt vs {k}", "w_aurc") for k, _, _ in act_specs]
    panel_header(ax_c, 2, "Active tilt gain on Low-Rate (43 / 17)")
    draw_single_interval_bars(
        ax_c,
        [lbl for _, lbl, _ in act_specs],
        [d["estimate"] for d in act_items],
        [d["ci_lo"] for d in act_items],
        [d["ci_hi"] for d in act_items],
        [col for _, _, col in act_specs],
        ylabel="ΔW-AURC (Tilt − ref., ↑)",
        fmt=".2f",
        value_fontsize=6.15,
        xlabel_fontsize=6.35,
        top_pad=0.28,
        bottom_pad=0.14,
    )

    # Panel d: Cumulative naturalistic risk capture Risk@k / risk_total (k = 20..180 common budget)
    panel_header(ax_d, 3, "Cumulative naturalistic risk capture (43 / 17)")
    budgets = (20, 50, 100, 150, 180)
    risk_methods = ("log_nat_tilt", "manifold", "hyperbo", "huang_bo_rf", "atslg", "gp50", "strict", "exposure")
    risk_curves = aggregate_exposure_risk_curves(et, risk_methods, budgets)
    for m in risk_methods:
        st = METHOD_STYLE[m]
        ys = risk_curves[m]
        ax_d.plot(
            budgets,
            ys,
            color=st["color"],
            ls=st["ls"],
            marker=st["marker"],
            lw=st["lw"],
            ms=st["ms"],
            mec="white" if m in ("manifold", "log_nat_tilt") else st["color"],
            mew=0.45,
            label=st["label"],
            zorder=st["zorder"],
        )
    style_value_axis(ax_d, zero_line=False)
    ax_d.set_xticks(budgets)
    ax_d.set_xticklabels([str(k) for k in budgets], fontsize=6.9)
    ax_d.set_xlabel("Paid query budget k (common cap = 180)", fontsize=7.6)
    ax_d.set_ylabel("Captured risk fraction (↑)")
    ax_d.set_ylim(0.0, 1.04)
    ax_d.set_xlim(14, 186)
    ax_d.legend(loc="lower right", fontsize=6.2, frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=2, columnspacing=0.60, handlelength=1.4)

    handles = [
        Patch(facecolor=HERO_CRIMSON, label="Panel a: Combined A+B (74 / 20) · Panel c: vs. Ours"),
        Patch(facecolor=HERO_NAVY, label="Panel a: Low-Rate (43 / 17) · Panel d: Ours (log-nat-tilt)"),
        Patch(facecolor=WARN_CORAL, label=r"Naive multiplicative weighting $w\cdot\hat{p}$ (collapse)"),
        Line2D([], [], color=INK, lw=0.8, marker="|", ms=5.5, ls="none", label="95% ADS-block bootstrap CI"),
    ]
    source_data = {
        "figure": "rq5_naturalistic_exposure",
        "beta_star": beta_star,
        "panel_a_combined_ab": {k: d_all[i] for i, (k, _) in enumerate(base_a)},
        "panel_a_low_rate": {k: d_low[i] for i, (k, _) in enumerate(base_a)},
        "panel_b_loo_curve": et["curve"],
        "panel_c_active_low_rate": {k: act_items[i] for i, (k, _, _) in enumerate(act_specs)},
        "panel_d_risk_capture_budgets": list(budgets),
        "panel_d_risk_capture": {m: [round(v, 5) for v in vs] for m, vs in risk_curves.items()},
    }
    return save_manuscript_figure(
        fig,
        list(axes.flat),
        "rq5_naturalistic_exposure",
        source_data,
        handles,
        ncol=2,
        legend_y=0.014,
        legend_fontsize=6.85,
        columnspacing=1.2,
    )


def draw_rq5_robustness_and_highdim():
    """4-panel IEEE figure for RQ5 label-noise robustness and 6D->21D high-dim stress."""
    apply_ieee_style()
    nr = load_result("noise_robustness.json.gz")
    hd = load_result("high_dim_stress.json.gz")

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.60))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.930, bottom=0.148, wspace=0.24, hspace=0.44)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # Panel a: Paired ΔAURC under 3 noise regimes (Low-Rate 43 / 17)
    noise_base = [
        ("hyperbo", "HyperBO"),
        ("huang_bo_rf", "Huang-\nBO-RF"),
        ("atslg", "ATSLG"),
        ("gp50", "GP50"),
        ("strict", "Strict"),
        ("online_rank_rss", "On. Rank\nRSS"),
    ]
    n_bnd = [extract_paired(nr["groups"]["boundary"], f"boundary.manifold vs boundary.{k}", "aurc") for k, _ in noise_base]
    n_u05 = [extract_paired(nr["groups"]["uniform05"], f"uniform05.manifold vs uniform05.{k}", "aurc") for k, _ in noise_base]
    n_u10 = [extract_paired(nr["groups"]["uniform10"], f"uniform10.manifold vs uniform10.{k}", "aurc") for k, _ in noise_base]
    panel_header(ax_a, 0, "Discovery resilience under label noise (43 / 17)")
    draw_grouped_interval_bars(
        ax_a,
        [lbl for _, lbl in noise_base],
        [
            {"values": [d["estimate"] for d in n_bnd], "ci_lo": [d["ci_lo"] for d in n_bnd], "ci_hi": [d["ci_hi"] for d in n_bnd], "color": HERO_CRIMSON},
            {"values": [d["estimate"] for d in n_u05], "ci_lo": [d["ci_lo"] for d in n_u05], "ci_hi": [d["ci_hi"] for d in n_u05], "color": HERO_NAVY},
            {"values": [d["estimate"] for d in n_u10], "ci_lo": [d["ci_lo"] for d in n_u10], "ci_hi": [d["ci_hi"] for d in n_u10], "color": TEAL_ADS},
        ],
        ylabel="ΔAURC (Ours − baseline, ↑)",
        fmt=".3f",
        show_values=False,
        xlabel_fontsize=6.35,
        top_pad=0.18,
        bottom_pad=0.16,
    )

    # Panel b: Calibration drift (ΔNLL vs clean, ↓ better) across noise regimes
    rel_grp = nr["groups"]["相对无噪回执 · 43 项 / 17 块"]
    nll_methods = [
        ("manifold", "Ours"),
        ("hyperbo", "HyperBO"),
        ("huang_bo_rf", "Huang-\nBO-RF"),
        ("atslg", "ATSLG"),
        ("gp50", "GP50"),
        ("strict", "Strict"),
    ]
    d_bnd_nll = [extract_paired(rel_grp, f"boundary.{k} vs {k}", "nll") for k, _ in nll_methods]
    d_u05_nll = [extract_paired(rel_grp, f"uniform05.{k} vs {k}", "nll") for k, _ in nll_methods]
    d_u10_nll = [extract_paired(rel_grp, f"uniform10.{k} vs {k}", "nll") for k, _ in nll_methods]
    panel_header(ax_b, 1, "Calibration drift vs. clean labels (ΔNLL ↓)")
    draw_grouped_interval_bars(
        ax_b,
        [lbl for _, lbl in nll_methods],
        [
            {"values": [d["estimate"] for d in d_bnd_nll], "ci_lo": [d["ci_lo"] for d in d_bnd_nll], "ci_hi": [d["ci_hi"] for d in d_bnd_nll], "color": HERO_CRIMSON},
            {"values": [d["estimate"] for d in d_u05_nll], "ci_lo": [d["ci_lo"] for d in d_u05_nll], "ci_hi": [d["ci_hi"] for d in d_u05_nll], "color": HERO_NAVY},
            {"values": [d["estimate"] for d in d_u10_nll], "ci_lo": [d["ci_lo"] for d in d_u10_nll], "ci_hi": [d["ci_hi"] for d in d_u10_nll], "color": TEAL_ADS},
        ],
        ylabel="ΔNLL (noisy − clean, ↓)",
        fmt=".3f",
        show_values=False,
        xlabel_fontsize=6.35,
        top_pad=0.18,
        bottom_pad=0.16,
    )

    # Panel c: Offline 6D -> 21D gradient contraction spectrum across MD-S1..MD-S4
    panel_header(ax_c, 2, "6D → 21D gradient spectrum (4 scenes)")
    scene_keys = ("MD-S1.21D", "MD-S2.21D", "MD-S3.21D", "MD-S4.21D")
    mat = np.asarray([hd["offline"][sk]["norms"]["gradient"]["per_dimension"] for sk in scene_keys], dtype=float)
    contrs = [100.0 * float(hd["offline"][sk]["norms"]["gradient"]["contraction"]) for sk in scene_keys]
    means = mat.mean(axis=0)
    mins = mat.min(axis=0)
    maxs = mat.max(axis=0)
    dims = np.arange(1, 22, dtype=float)
    colors = [HERO_CRIMSON] * 6 + [GRAY_CTRL] * 15
    ax_c.bar(dims, means, width=0.72, color=colors, edgecolor="none", zorder=3)
    ax_c.errorbar(
        dims,
        means,
        yerr=np.vstack([means - mins, maxs - means]),
        fmt="none",
        ecolor=INK,
        elinewidth=0.65,
        capsize=1.4,
        capthick=0.6,
        zorder=4,
    )
    ax_c.axvline(6.5, color=INK, ls="--", lw=0.75, zorder=2)
    ax_c.text(3.5, maxs.max() * 1.07, "6 physical\ndimensions", ha="center", va="bottom", fontsize=6.4, color=HERO_CRIMSON, fontweight="bold", linespacing=1.15)
    ax_c.text(
        14.0,
        maxs[6:].max() * 1.58,
        f"15 noise dimensions\nContraction: {min(contrs):.1f}%–{max(contrs):.1f}%",
        ha="center",
        va="bottom",
        fontsize=6.35,
        color=INK,
        linespacing=1.22,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "lw": 0.55},
    )
    style_value_axis(ax_c, zero_line=True)
    ax_c.set_xticks([1, 6, 7, 11, 16, 21])
    ax_c.set_xticklabels(["1", "6", "7", "11", "16", "21"], fontsize=6.8)
    ax_c.set_xlabel("Input feature dimension index", fontsize=7.6)
    ax_c.set_ylabel(r"Mean $|\nabla_j \phi(x)|$ (↑ signal)")
    ax_c.set_xlim(0.2, 21.8)
    ax_c.set_ylim(0.0, maxs.max() * 1.36)

    # Panel d: Active discovery in 21D augmented space (Platform B 26 / 8)
    hd_specs = [
        ("21D.manifold vs 21D.hyperbo", "HyperBO", METHOD_STYLE["hyperbo"]["color"], hd["groups"]["21D 内部配对"]),
        ("21D.manifold vs 21D.huang_bo_rf", "Huang-\nBO-RF", METHOD_STYLE["huang_bo_rf"]["color"], hd["groups"]["21D 内部配对"]),
        ("21D.manifold vs 21D.atslg", "ATSLG", METHOD_STYLE["atslg"]["color"], hd["groups"]["21D 内部配对"]),
        ("21D.manifold vs 21D.gp50", "GP50", METHOD_STYLE["gp50"]["color"], hd["groups"]["21D 内部配对"]),
        ("21D.manifold vs 21D.gp50.ARD", "GP50-\nARD", SLATE_CTRL, hd["groups"]["21D 内部配对"]),
        ("21D.manifold vs 21D.strict", "Strict", METHOD_STYLE["strict"]["color"], hd["groups"]["21D 内部配对"]),
        ("21D.manifold vs 21D.strict.ARD", "Strict-\nARD", GRAY_CTRL, hd["groups"]["21D 内部配对"]),
        ("21D.manifold vs 6D.manifold", "21D vs\n6D*", OCHRE_ADS, hd["groups"]["B8 · 26 项 / 8 块 · 相对纯六维重训"]),
    ]
    hd_items = [extract_paired(grp, key, "aurc") for key, _, _, grp in hd_specs]
    panel_header(ax_d, 3, "21D active discovery & 6D degradation (26 / 8)")
    draw_single_interval_bars(
        ax_d,
        [lbl for _, lbl, _, _ in hd_specs],
        [d["estimate"] for d in hd_items],
        [d["ci_lo"] for d in hd_items],
        [d["ci_hi"] for d in hd_items],
        [col for _, _, col, _ in hd_specs],
        ylabel="ΔAURC (↑)",
        fmt=".2f",
        value_fontsize=6.05,
        xlabel_fontsize=6.15,
        hatch_negative=True,
        top_pad=0.28,
        bottom_pad=0.28,
    )
    ax_d.axvline(6.5, color=SLATE_CTRL, ls=":", lw=0.75, zorder=2)

    handles = [
        Patch(facecolor=HERO_CRIMSON, label="Boundary noise / Physical dims (1–6)"),
        Patch(facecolor=HERO_NAVY, label="Uniform 5% label noise"),
        Patch(facecolor=TEAL_ADS, label="Uniform 10% label noise"),
        Patch(facecolor=GRAY_CTRL, label="Redundant noise dims (7–21)"),
        Patch(facecolor=OCHRE_ADS, hatch="///", edgecolor="white", label="*Ours (21D − 6D)"),
        Line2D([], [], color=INK, lw=0.8, marker="|", ms=5.5, ls="none", label="95% CI / min–max range"),
    ]
    source_data = {
        "figure": "rq5_robustness_and_highdim",
        "panel_a_noise_boundary": {k: n_bnd[i] for i, (k, _) in enumerate(noise_base)},
        "panel_a_noise_uniform05": {k: n_u05[i] for i, (k, _) in enumerate(noise_base)},
        "panel_a_noise_uniform10": {k: n_u10[i] for i, (k, _) in enumerate(noise_base)},
        "panel_b_nll_drift_boundary": {k: d_bnd_nll[i] for i, (k, _) in enumerate(nll_methods)},
        "panel_b_nll_drift_uniform05": {k: d_u05_nll[i] for i, (k, _) in enumerate(nll_methods)},
        "panel_b_nll_drift_uniform10": {k: d_u10_nll[i] for i, (k, _) in enumerate(nll_methods)},
        "panel_c_gradient_contraction_pct": {sk: round(c, 3) for sk, c in zip(scene_keys, contrs)},
        "panel_c_mean_gradient_norm": [round(float(v), 5) for v in means],
        "panel_d_21d_paired": {lbl.replace("\n", " "): hd_items[i] for i, (_, lbl, _, _) in enumerate(hd_specs)},
    }
    return save_manuscript_figure(
        fig,
        list(axes.flat),
        "rq5_robustness_and_highdim",
        source_data,
        handles,
        ncol=3,
        legend_y=0.012,
        legend_fontsize=6.65,
        columnspacing=0.90,
    )
