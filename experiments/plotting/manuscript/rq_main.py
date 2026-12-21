"""RQ1 (main discovery, cold start, equal-time cost) and RQ2 (cross-platform regression)."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.plotting.manuscript.data import extract_paired, load_result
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
    apply_ieee_style,
    draw_grouped_interval_bars,
    panel_header,
    save_manuscript_figure,
    style_value_axis,
)
from experiments.plotting.style import WIDTH, plt


def draw_rq1_discovery_and_efficiency():
    """4-panel IEEE figure summarizing RQ1 discovery, cold start, and equal-time efficiency."""
    apply_ieee_style()
    summary = load_result("summary_rq1_to_rq4.json")
    timing = load_result("controlled_timing.json")

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.55))
    fig.subplots_adjust(left=0.082, right=0.985, top=0.930, bottom=0.148, wspace=0.23, hspace=0.43)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # Panel a: Combined A+B (74/20) vs Low-Rate (43/17)
    base_a = [
        ("huang_bo_rf", "Huang-\nBO-RF"),
        ("atslg", "ATSLG"),
        ("hyperbo", "HyperBO"),
        ("rgpe_mean", "RGPE-\nMean"),
        ("scenario_fuzz", "Scenario-\nFuzz"),
        ("gp50", "GP50"),
        ("strict", "Strict"),
    ]
    grp_ab = summary["rq1"]["A+B8"]
    grp_low = summary["rq1"]["低碰撞率合并"]
    ser_ab = [extract_paired(grp_ab, k, "aurc") for k, _ in base_a]
    ser_low = [extract_paired(grp_low, k, "aurc") for k, _ in base_a]
    panel_header(ax_a, 0, "Overall & low-rate discovery gain")
    draw_grouped_interval_bars(
        ax_a,
        [lbl for _, lbl in base_a],
        [
            {"values": [d["estimate"] for d in ser_ab], "ci_lo": [d["ci_lo"] for d in ser_ab], "ci_hi": [d["ci_hi"] for d in ser_ab], "color": HERO_CRIMSON},
            {"values": [d["estimate"] for d in ser_low], "ci_lo": [d["ci_lo"] for d in ser_low], "ci_hi": [d["ci_hi"] for d in ser_low], "color": HERO_NAVY},
        ],
        ylabel="ΔAURC vs. baseline (↑)",
        fmt=".2f",
        value_fontsize=6.05,
        xlabel_fontsize=6.4,
        top_pad=0.34,
        bottom_pad=0.12,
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

    # Panel b: Platform A (48/12) vs Platform B (26/8, unified)
    base_b = [
        ("huang_bo_rf", "Huang-\nBO-RF"),
        ("atslg", "ATSLG"),
        ("hyperbo", "HyperBO"),
        ("rgpe_mean", "RGPE-\nMean"),
        ("gp50", "GP50"),
        ("strict", "Strict"),
    ]
    grp_pa = summary["rq1"]["A"]
    grp_pb = summary["rq1"]["B8"]
    ser_pa = [extract_paired(grp_pa, k, "aurc") for k, _ in base_b]
    ser_pb = [extract_paired(grp_pb, k, "aurc") for k, _ in base_b]
    panel_header(ax_b, 1, "Cross-platform consistency")
    draw_grouped_interval_bars(
        ax_b,
        [lbl for _, lbl in base_b],
        [
            {"values": [d["estimate"] for d in ser_pa], "ci_lo": [d["ci_lo"] for d in ser_pa], "ci_hi": [d["ci_hi"] for d in ser_pa], "color": HERO_STEEL},
            {"values": [d["estimate"] for d in ser_pb], "ci_lo": [d["ci_lo"] for d in ser_pb], "ci_hi": [d["ci_hi"] for d in ser_pb], "color": HERO_CRIMSON},
        ],
        ylabel="ΔAURC vs. baseline (↑)",
        fmt=".2f",
        value_fontsize=6.1,
        xlabel_fontsize=6.55,
        top_pad=0.32,
        bottom_pad=0.12,
        stagger_close_pairs=True,
    )
    ax_b.legend(
        handles=[
            Patch(facecolor=HERO_STEEL, label="Platform A (48 / 12)"),
            Patch(facecolor=HERO_CRIMSON, label="Platform B (26 / 8)"),
        ],
        loc="upper left",
        fontsize=6.4,
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
    )

    # Panel c: Extreme cold start t0 = 5
    base_c = [
        ("huang_bo_rf", "Huang-\nBO-RF"),
        ("atslg", "ATSLG"),
        ("hyperbo", "HyperBO"),
        ("rgpe_mean", "RGPE-\nMean"),
        ("strict", "Strict"),
    ]
    cs_ab = summary["cold_start"]["A+B8"]
    cs_pb = summary["cold_start"]["B8"]
    ser_cs_ab = [extract_paired(cs_ab, k, "aurc") for k, _ in base_c]
    ser_cs_pb = [extract_paired(cs_pb, k, "aurc") for k, _ in base_c]
    panel_header(ax_c, 2, "Extreme cold start (t₀ = 5 initial queries)")
    draw_grouped_interval_bars(
        ax_c,
        [lbl for _, lbl in base_c],
        [
            {"values": [d["estimate"] for d in ser_cs_ab], "ci_lo": [d["ci_lo"] for d in ser_cs_ab], "ci_hi": [d["ci_hi"] for d in ser_cs_ab], "color": HERO_NAVY},
            {"values": [d["estimate"] for d in ser_cs_pb], "ci_lo": [d["ci_lo"] for d in ser_cs_pb], "ci_hi": [d["ci_hi"] for d in ser_cs_pb], "color": HERO_CRIMSON},
        ],
        ylabel="ΔAURC vs. baseline (↑)",
        fmt=".3f",
        value_fontsize=6.15,
        xlabel_fontsize=6.65,
        ylim=(0.0, 0.174),
        stagger_close_pairs=True,
    )
    ax_c.legend(
        handles=[
            Patch(facecolor=HERO_NAVY, label="Combined A+B (74 / 20)"),
            Patch(facecolor=HERO_CRIMSON, label="Platform B (26 / 8)"),
        ],
        loc="upper left",
        fontsize=6.35,
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        ncol=2,
        columnspacing=0.8,
        handlelength=1.3,
    )

    # Panel d: Equal wall-clock discovery hits vs equivalent simulation step time
    panel_header(ax_d, 3, "Equal wall-clock discovery & single-slot cost")
    time_keys = ("hits_measured", "hits_0.5", "hits_5", "hits_15", "hits_30")
    x_labels = ("Measured", "0.5 s", "5 s", "15 s", "30 s")
    x_pos = np.arange(len(time_keys), dtype=float)
    curve_methods = ("manifold", "hyperbo", "atslg", "huang_bo_rf", "rgpe_mean", "strict", "gp50")
    curve_records = {}
    for m in curve_methods:
        st = METHOD_STYLE[m]
        vals = [float(timing["mean"][m][tk]) for tk in time_keys]
        wall = float(timing["mean"][m]["wall_s"])
        curve_records[m] = {"wall_s": round(wall, 3), "hits": [round(v, 3) for v in vals]}
        ax_d.plot(
            x_pos,
            vals,
            color=st["color"],
            ls=st["ls"],
            marker=st["marker"],
            lw=st["lw"],
            ms=st["ms"],
            mec="white" if m == "manifold" else st["color"],
            mew=0.45,
            label=f"{st['label']} ({wall:.1f} s)",
            zorder=st["zorder"],
        )
    style_value_axis(ax_d, zero_line=False)
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(x_labels, fontsize=6.9)
    ax_d.set_xlabel("Equivalent simulation time per query", fontsize=7.8)
    ax_d.set_ylabel("Mean collision hits (↑)")
    ax_d.set_ylim(54, 142)
    ax_d.set_xlim(-0.2, len(time_keys) - 0.8)
    ax_d.legend(loc="lower right", fontsize=6.25, frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=2, columnspacing=0.6, handlelength=1.4)

    handles = [
        Patch(facecolor=HERO_CRIMSON, label="Combined A+B (a) / Platform B (b, c)"),
        Patch(facecolor=HERO_NAVY, label="Low-Rate (a) / Cold-Start A+B (c)"),
        Patch(facecolor=HERO_STEEL, label="Platform A (b)"),
        Line2D([], [], color=INK, lw=0.8, marker="|", ms=5.5, ls="none", label="95% ADS-block bootstrap CI"),
    ]
    source_data = {
        "figure": "rq1_discovery_and_efficiency",
        "panel_a_combined_ab": {k: ser_ab[i] for i, (k, _) in enumerate(base_a)},
        "panel_a_low_rate": {k: ser_low[i] for i, (k, _) in enumerate(base_a)},
        "panel_b_platform_a": {k: ser_pa[i] for i, (k, _) in enumerate(base_b)},
        "panel_b_platform_b": {k: ser_pb[i] for i, (k, _) in enumerate(base_b)},
        "panel_c_cold_start_ab": {k: ser_cs_ab[i] for i, (k, _) in enumerate(base_c)},
        "panel_c_cold_start_b": {k: ser_cs_pb[i] for i, (k, _) in enumerate(base_c)},
        "panel_d_equal_time": curve_records,
    }
    return save_manuscript_figure(
        fig,
        list(axes.flat),
        "rq1_discovery_and_efficiency",
        source_data,
        handles,
        ncol=2,
        legend_y=0.014,
        legend_fontsize=7.1,
        columnspacing=1.5,
    )


def draw_rq2_cross_platform_regression():
    """4-panel IEEE figure summarizing RQ2 cross-platform regression and N>200 scaling."""
    apply_ieee_style()
    reg_a = load_result("regression_recent.json.gz")
    lns = load_result("lazy_nystrom_scaling.json.gz")
    reg_b = load_result("metadrive_regression.json.gz")

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.60))
    fig.subplots_adjust(left=0.088, right=0.985, top=0.930, bottom=0.146, wspace=0.24, hspace=0.43)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    reg_methods = [
        ("hyperbo", "HyperBO"),
        ("huang_bo_rf", "Huang-\nBO-RF"),
        ("sdc_scissor", "SDC-\nScissor"),
        ("spectre", "SPECTRE"),
        ("detour", "DETOUR"),
        ("birchler", "Birchler"),
    ]
    ga = reg_a["groups"]["真实换权"]
    ga_new = reg_a["groups"]["确有新增碰撞"]
    gb = reg_b["groups"]["全部准入任务"]
    gb_new = reg_b["groups"]["新增至少 5 例"]

    # Panel a: Q90 saved = Baseline - Ours (invert=True)
    qa = [extract_paired(ga, f"manifold vs {k}", "q90", invert=True) for k, _ in reg_methods]
    qb = [extract_paired(gb, f"manifold vs {k}", "q90", invert=True) for k, _ in reg_methods]
    panel_header(ax_a, 0, "Queries saved to 90% recall (Baseline − Ours)")
    draw_grouped_interval_bars(
        ax_a,
        [lbl for _, lbl in reg_methods],
        [
            {"values": [d["estimate"] for d in qa], "ci_lo": [d["ci_lo"] for d in qa], "ci_hi": [d["ci_hi"] for d in qa], "color": HERO_STEEL},
            {"values": [d["estimate"] for d in qb], "ci_lo": [d["ci_lo"] for d in qb], "ci_hi": [d["ci_hi"] for d in qb], "color": HERO_CRIMSON},
        ],
        ylabel="Q90 queries saved (↑)",
        fmt=".0f",
        value_fontsize=6.15,
        xlabel_fontsize=6.55,
        hatch_negative=True,
        top_pad=0.26,
        bottom_pad=0.26,
    )

    # Panel b: AUC@500 gain (Ours - Baseline)
    aa = [extract_paired(ga, f"manifold vs {k}", "auc500") for k, _ in reg_methods]
    ab = [extract_paired(gb, f"manifold vs {k}", "auc500") for k, _ in reg_methods]
    lns_a_vs_exact = extract_paired(lns["groups"]["真实换权 18 项"], "lazy_nystrom vs manifold", "auc500")
    lns_b_vs_exact = extract_paired(gb, "manifold vs lazy_nystrom", "auc500", invert=True)
    auc_labels = [lbl for _, lbl in reg_methods] + ["Lazy-\nNyström*"]
    aa_ext = aa + [lns_a_vs_exact]
    ab_ext = ab + [lns_b_vs_exact]
    panel_header(ax_b, 1, "Cumulative recall gain (AUC@500)")
    draw_grouped_interval_bars(
        ax_b,
        auc_labels,
        [
            {"values": [d["estimate"] for d in aa_ext], "ci_lo": [d["ci_lo"] for d in aa_ext], "ci_hi": [d["ci_hi"] for d in aa_ext], "color": HERO_STEEL},
            {"values": [d["estimate"] for d in ab_ext], "ci_lo": [d["ci_lo"] for d in ab_ext], "ci_hi": [d["ci_hi"] for d in ab_ext], "color": HERO_CRIMSON},
        ],
        ylabel="ΔAUC@500 vs. baseline (↑)",
        fmt=".3f",
        show_values=False,
        xlabel_fontsize=6.25,
        hatch_negative=True,
        top_pad=0.22,
        bottom_pad=0.20,
    )
    # Compact label for Lazy-Nyström parity
    ax_b.annotate(
        "Parity\n≤0.0002",
        xy=(len(auc_labels) - 1, 0.005),
        xytext=(len(auc_labels) - 1, 0.145),
        ha="center",
        va="bottom",
        fontsize=6.25,
        color=HERO_NAVY,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": HERO_NAVY, "lw": 0.75},
    )

    # Panel c: Cost–Accuracy Pareto frontier scatter (Platform B regression, log wall-clock)
    panel_header(ax_c, 2, "Cost–accuracy Pareto frontier (Platform B, log time)")
    pareto_methods = (
        "manifold",
        "lazy_nystrom",
        "lazy_stride",
        "nystrom_laplace",
        "hyperbo",
        "huang_bo_rf",
        "sdc_scissor",
        "spectre",
        "detour",
        "birchler",
    )
    # ADS-block equal-weighted mean AUC@500 across the 90 regression rows
    def _ads_mean_auc(method_key: str) -> float:
        by_ads: dict[str, dict[str, list[float]]] = {}
        for row in reg_b["rows"]:
            val = float(row["methods"][method_key]["auc500"])
            task_key = f"{row['scene']}/{row['version']}"
            by_ads.setdefault(row["ads"], {}).setdefault(task_key, []).append(val)
        return float(np.mean([float(np.mean([float(np.mean(vs)) for vs in tasks.values()])) for tasks in by_ads.values()]))

    pts: dict[str, tuple[float, float]] = {}
    for mk in pareto_methods:
        t_mean = float(np.mean([r["methods"][mk]["wall_s"] for r in reg_b["controlled"]]))
        a_mean = _ads_mean_auc(mk)
        pts[mk] = (t_mean, a_mean)

    # Non-dominated Pareto frontier: lower time & higher AUC@500
    sorted_pts = sorted(pts.items(), key=lambda kv: (kv[1][0], -kv[1][1]))
    frontier = []
    best_y = -1.0
    for mk, (tx, ay) in sorted_pts:
        if ay > best_y:
            frontier.append((mk, tx, ay))
            best_y = ay
    ax_c.plot(
        [p[1] for p in frontier],
        [p[2] for p in frontier],
        color=HERO_NAVY,
        ls="--",
        lw=1.1,
        alpha=0.75,
        zorder=2,
        label="Pareto frontier",
    )

    label_offsets = {
        "birchler": (5, 4, "left", "bottom"),
        "sdc_scissor": (-6, 3, "right", "bottom"),
        "hyperbo": (-7, 0, "right", "center"),
        "lazy_nystrom": (-6, 10, "right", "bottom"),
        "detour": (0, -8, "center", "top"),
        "lazy_stride": (0, -8, "center", "top"),
        "nystrom_laplace": (0, -20, "center", "top"),
        "spectre": (-5, 4, "right", "bottom"),
        "manifold": (0, 8, "center", "bottom"),
        "huang_bo_rf": (-6, -8, "right", "top"),
    }
    for mk, (tx, ay) in pts.items():
        st = METHOD_STYLE[mk]
        size = 44 if mk in ("manifold", "lazy_nystrom") else 30
        ax_c.scatter(
            tx,
            ay,
            s=size,
            color=st["color"],
            marker=st["marker"],
            edgecolor="white",
            linewidth=0.65,
            zorder=st["zorder"] + 1,
        )
        dx, dy, ha, va = label_offsets[mk]
        short_lbl = {
            "manifold": "Ours",
            "lazy_nystrom": "Ours\n(Lazy-Nyström)",
            "lazy_stride": "Lazy-Stride",
            "nystrom_laplace": "Nyström",
        }.get(mk, st["label"])
        ax_c.annotate(
            short_lbl,
            xy=(tx, ay),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=6.15,
            fontweight="bold" if mk in ("manifold", "lazy_nystrom") else "normal",
            color=INK,
            linespacing=1.08,
            zorder=9,
        )

    sp_b = pts["manifold"][0] / pts["lazy_nystrom"][0]
    sp_a = (
        float(np.mean([r["methods"]["manifold"]["wall_s"] for r in lns["controlled"]]))
        / float(np.mean([r["methods"]["lazy_nystrom"]["wall_s"] for r in lns["controlled"]]))
    )
    sp_a_batch = (
        sum(r["methods"]["manifold"]["wall_s"] for r in lns["rows"])
        / sum(r["methods"]["lazy_nystrom"]["wall_s"] for r in lns["rows"])
    )
    ax_c.annotate(
        "",
        xy=(pts["lazy_nystrom"][0] * 1.08, pts["lazy_nystrom"][1] + 0.006),
        xytext=(pts["manifold"][0] * 0.92, pts["manifold"][1] + 0.006),
        arrowprops={"arrowstyle": "->", "color": HERO_CRIMSON, "lw": 1.05, "connectionstyle": "arc3,rad=0.22"},
        zorder=5,
    )
    ax_c.text(
        np.sqrt(pts["lazy_nystrom"][0] * pts["manifold"][0]),
        pts["manifold"][1] + 0.038,
        f"{sp_b:.2f}× faster",
        ha="center",
        va="bottom",
        fontsize=6.4,
        fontweight="bold",
        color=HERO_CRIMSON,
    )
    ax_c.text(
        0.97,
        0.05,
        f"Platform A: {sp_a:.2f}× serial / {sp_a_batch:.2f}× batch",
        transform=ax_c.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.15,
        color=HERO_NAVY,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "lw": 0.55},
    )
    ax_c.set_xscale("log")
    style_value_axis(ax_c, zero_line=False)
    ax_c.set_xlim(0.11, 175)
    ax_c.set_ylim(0.59, 0.960)
    ax_c.set_xticks([0.2, 1, 5, 20, 100])
    ax_c.set_xticklabels(["0.2", "1", "5", "20", "100"], fontsize=6.9)
    ax_c.minorticks_off()
    ax_c.set_xlabel("Serial wall-clock time, s (↓, log scale)", fontsize=7.6)
    ax_c.set_ylabel("Mean AUC@500 (↑)")

    # Panel d: Early newly-introduced collisions new@100 (honest Pareto trade-off)
    na = [extract_paired(ga_new, f"manifold vs {k}", "new100") for k, _ in reg_methods]
    nb = [extract_paired(gb_new, f"manifold vs {k}", "new100") for k, _ in reg_methods]
    panel_header(ax_d, 3, "Early newly-introduced collisions (new@100)")
    draw_grouped_interval_bars(
        ax_d,
        [lbl for _, lbl in reg_methods],
        [
            {"values": [d["estimate"] for d in na], "ci_lo": [d["ci_lo"] for d in na], "ci_hi": [d["ci_hi"] for d in na], "color": HERO_STEEL},
            {"values": [d["estimate"] for d in nb], "ci_lo": [d["ci_lo"] for d in nb], "ci_hi": [d["ci_hi"] for d in nb], "color": HERO_CRIMSON},
        ],
        ylabel="Δnew@100 vs. baseline (↑)",
        fmt=".1f",
        value_fontsize=6.1,
        xlabel_fontsize=6.55,
        hatch_negative=True,
        top_pad=0.28,
        bottom_pad=0.28,
    )

    handles = [
        Patch(facecolor=HERO_STEEL, label="Platform A (18 tasks / 3 ADS; 15 new-failure in d)"),
        Patch(facecolor=HERO_CRIMSON, label="Platform B (18 tasks / 5 ADS; 17 ≥5 new in d)"),
        Patch(facecolor=SLATE_CTRL, hatch="///", edgecolor="white", label="Negative paired delta (trade-off)"),
        Line2D([], [], color=INK, lw=0.8, marker="|", ms=5.5, ls="none", label="95% ADS-block bootstrap CI"),
    ]
    source_data = {
        "figure": "rq2_cross_platform_regression",
        "panel_a_q90_saved_a": {k: qa[i] for i, (k, _) in enumerate(reg_methods)},
        "panel_a_q90_saved_b": {k: qb[i] for i, (k, _) in enumerate(reg_methods)},
        "panel_b_auc500_a": {k: aa[i] for i, (k, _) in enumerate(reg_methods)},
        "panel_b_auc500_b": {k: ab[i] for i, (k, _) in enumerate(reg_methods)},
        "panel_b_lazy_nystrom_vs_exact_a": lns_a_vs_exact,
        "panel_b_lazy_nystrom_vs_exact_b": lns_b_vs_exact,
        "panel_c_pareto_platform_b": {
            mk: {"wall_s": round(tx, 4), "auc500": round(ay, 5)} for mk, (tx, ay) in pts.items()
        },
        "panel_c_frontier": [mk for mk, _, _ in frontier],
        "panel_c_speedups": {"platform_b_serial": round(sp_b, 4), "platform_a_serial": round(sp_a, 4), "platform_a_batch": round(sp_a_batch, 4)},
        "panel_d_new100_a": {k: na[i] for i, (k, _) in enumerate(reg_methods)},
        "panel_d_new100_b": {k: nb[i] for i, (k, _) in enumerate(reg_methods)},
    }
    return save_manuscript_figure(
        fig,
        list(axes.flat),
        "rq2_cross_platform_regression",
        source_data,
        handles,
        ncol=2,
        legend_y=0.014,
        legend_fontsize=7.0,
        columnspacing=1.4,
    )
