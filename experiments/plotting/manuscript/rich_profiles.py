"""Rich distribution & multi-metric profile figure: violins, 6-axis radar, and 21D spectrum."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.plotting.manuscript.data import load_result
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
    panel_header,
    save_manuscript_figure,
    style_value_axis,
)
from experiments.plotting.style import WIDTH, plt


def _task_means(rows: list[dict], methods: tuple[str, ...], metric: str, *, libraries: tuple[str, ...] | None = None) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for m in methods:
        buckets: dict[tuple, list[float]] = {}
        for r in rows:
            if libraries is not None and r.get("library") not in libraries:
                continue
            if m not in r["methods"] or metric not in r["methods"][m]:
                continue
            key = (r.get("library", ""), r["ads"], r["scene"], r.get("version", ""))
            buckets.setdefault(key, []).append(float(r["methods"][m][metric]))
        out[m] = [float(np.mean(vs)) for vs in buckets.values()]
    return out


def _draw_violin_box_scatter(
    ax,
    labels: list[str],
    samples: list[np.ndarray],
    colors: list[str],
    *,
    ylabel: str,
    ylim: tuple[float, float],
    clip_upper: float | None = None,
    seed: int = 11,
) -> dict[str, int]:
    """Draw vertical semi-transparent KDE violins + IQR boxes + jittered task dots."""
    rng = np.random.default_rng(seed)
    pos = np.arange(len(labels), dtype=float)
    clipped_counts: dict[str, int] = {}

    plot_samples = []
    for lbl, arr in zip(labels, samples, strict=True):
        if clip_upper is not None:
            clipped = int(np.sum(arr > clip_upper))
            clipped_counts[lbl.replace("\n", " ")] = clipped
            plot_samples.append(np.minimum(arr, clip_upper))
        else:
            plot_samples.append(arr)

    parts = ax.violinplot(plot_samples, positions=pos, widths=0.66, showmeans=False, showmedians=False, showextrema=False)
    for body, col in zip(parts["bodies"], colors, strict=True):
        body.set_facecolor(col)
        body.set_edgecolor(col)
        body.set_alpha(0.28)
        body.set_linewidth(0.75)
        body.set_zorder(2)

    for i, (arr, col, lbl) in enumerate(zip(plot_samples, colors, labels, strict=True)):
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        # Jittered raw task points
        jx = pos[i] + rng.uniform(-0.14, 0.14, size=len(arr))
        ax.scatter(jx, arr, s=7.5, color=col, alpha=0.52, edgecolor="none", zorder=3)
        # Inner IQR box + crisp white median line
        ax.bar(pos[i], q75 - q25, bottom=q25, width=0.18, color=col, edgecolor=INK, linewidth=0.55, alpha=0.88, zorder=4)
        ax.plot([pos[i] - 0.11, pos[i] + 0.11], [med, med], color="white", lw=1.35, zorder=5)
        if clip_upper is not None:
            n_clip = clipped_counts[lbl.replace("\n", " ")]
            if n_clip > 0:
                ax.text(pos[i], clip_upper + 0.015 * (ylim[1] - ylim[0]), f"▲{n_clip}", ha="center", va="bottom", fontsize=6.1, color=col, fontweight="bold", zorder=6)

    style_value_axis(ax, zero_line=False)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, fontsize=6.2)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.58, len(labels) - 0.42)
    return clipped_counts


def draw_distribution_and_radar_profiles():
    """4-panel IEEE figure: 74-task NLL violin, 36-task regression violin, 6D radar, 21D spectrum."""
    apply_ieee_style()
    ev = load_result("evaluation.json.gz")
    pbe = load_result("platform_b_expansion.json.gz")
    reg_a = load_result("regression_recent.json.gz")
    lns = load_result("lazy_nystrom_scaling.json.gz")
    reg_b = load_result("metadrive_regression.json.gz")
    summary = load_result("summary_rq1_to_rq4.json")
    timing = load_result("controlled_timing.json")
    ne = load_result("naturalistic_exposure.json.gz")
    hd = load_result("high_dim_stress.json.gz")

    fig = plt.figure(figsize=(WIDTH, 5.75))
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.985, top=0.930, bottom=0.142, wspace=0.24, hspace=0.44)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_d = fig.add_subplot(gs[1, 1])

    # Panel a: 74-task held-out NLL vertical violin + box + scatter
    nll_methods = ("manifold", "hyperbo", "atslg", "rgpe_mean", "gp50", "strict", "huang_bo_rf")
    nll_labels = ["Ours", "HyperBO", "ATSLG", "RGPE-\nMean", "GP50", "Strict", "Huang-\nBO-RF"]
    nll_rows = [r for r in ev["rows"] if r.get("library") in ("A", "B")] + list(pbe["rows"]["discovery"])
    nll_map = _task_means(nll_rows, nll_methods, "nll")
    nll_samples = [np.asarray(nll_map[m], dtype=float) for m in nll_methods]
    panel_header(ax_a, 0, "Few-shot calibration across 74 tasks (NLL ↓)")
    nll_clipped = _draw_violin_box_scatter(
        ax_a,
        nll_labels,
        nll_samples,
        [METHOD_STYLE[m]["color"] for m in nll_methods],
        ylabel="Held-out NLL (↓)",
        ylim=(0.0, 0.96),
        clip_upper=0.86,
        seed=11,
    )

    # Panel b: 36-task cross-platform regression AUC@500 vertical violin + box + scatter
    reg_methods = ("manifold", "lazy_nystrom", "huang_bo_rf", "hyperbo", "sdc_scissor", "detour", "spectre", "birchler")
    reg_labels = ["Ours", "Lazy-\nNyström", "Huang-\nBO-RF", "HyperBO", "SDC-\nSciss.", "DETOUR", "SPEC-\nTRE", "Birchler"]
    auc_a_main = _task_means(reg_a["rows"], tuple(m for m in reg_methods if m != "lazy_nystrom"), "auc500")
    auc_a_lns = _task_means(lns["rows"], ("lazy_nystrom",), "auc500")
    auc_b = _task_means(reg_b["rows"], reg_methods, "auc500")
    reg_samples = []
    for m in reg_methods:
        va = auc_a_lns[m] if m == "lazy_nystrom" else auc_a_main[m]
        reg_samples.append(np.asarray(va + auc_b[m], dtype=float))
    panel_header(ax_b, 1, "Cross-platform regression across 36 tasks (AUC@500 ↑)")
    _draw_violin_box_scatter(
        ax_b,
        reg_labels,
        reg_samples,
        [METHOD_STYLE[m]["color"] for m in reg_methods],
        ylabel="Task mean AUC@500 (↑)",
        ylim=(0.0, 1.05),
        seed=23,
    )

    # Panel c: Polar 6-dimension normalized capability radar (free axes so check_alignment stays rectilinear!)
    pos_d = ax_d.get_position()
    pos_a = ax_a.get_position()
    # Anchor panel c header at the exact same physical baseline as panel_header(ax_d, ...)
    y_hdr = pos_d.y1 + 0.048 * pos_d.height
    fig.text(pos_a.x0, y_hdr, "c", ha="left", va="bottom", fontweight="bold", fontsize=9.6, color=INK)
    fig.text(pos_a.x0 + 0.022, y_hdr, "Six-dimension capability profile (normalized ↑)", ha="left", va="bottom", fontsize=8.3, color=INK)
    radar_w = pos_a.width * 0.68
    radar_h = pos_d.height * 0.70
    ax_c = fig.add_axes(
        [pos_a.x0 + 0.5 * (pos_a.width - radar_w), pos_d.y0 + 0.04 * pos_d.height, radar_w, radar_h],
        projection="polar",
    )

    radar_methods = ("manifold", "hyperbo", "huang_bo_rf", "atslg", "strict")
    dim_names = ("Main\nAURC", "Cold Start\n(t₀=5)", "Calib.\n(−NLL)", "Equal-Time\nHits", "Nat.\nW-AURC", "21D\nAURC")
    raw_radar: dict[str, list[float]] = {m: [] for m in radar_methods}

    for m in radar_methods:
        # 1. Main A+B8 AURC
        v1 = float(summary["rq1"]["A+B8"]["hyperbo"]["aurc"]["ours"] if m == "manifold" else summary["rq1"]["A+B8"][m]["aurc"]["reference"])
        # 2. Cold-start A+B8 AURC
        v2 = float(summary["cold_start"]["A+B8"]["hyperbo"]["aurc"]["ours"] if m == "manifold" else summary["cold_start"]["A+B8"][m]["aurc"]["reference"])
        # 3. Calibration (-NLL on A+B8)
        v3 = -float(summary["rq1"]["A+B8"]["hyperbo"]["nll"]["ours"] if m == "manifold" else summary["rq1"]["A+B8"][m]["nll"]["reference"])
        # 4. Controlled equal-time measured hits
        v4 = float(timing["mean"][m]["hits_measured"])
        # 5. Passive naturalistic W-AURC (74 tasks)
        g_ne = ne["groups"]["被动暴露 · 全部 74 项"]
        v5 = float(g_ne["manifold vs hyperbo"]["w_aurc"]["ours"] if m == "manifold" else g_ne[f"manifold vs {m}"]["w_aurc"]["reference"])
        # 6. 21D active AURC (B8)
        g_hd = hd["groups"]["21D 内部配对"]
        v6 = float(g_hd["21D.manifold vs 21D.hyperbo"]["aurc"]["ours"] if m == "manifold" else g_hd[f"21D.manifold vs 21D.{m}"]["aurc"]["reference"])
        raw_radar[m] = [v1, v2, v3, v4, v5, v6]

    raw_mat = np.asarray([raw_radar[m] for m in radar_methods], dtype=float)
    mins = raw_mat.min(axis=0)
    maxs = raw_mat.max(axis=0)
    norm_mat = 0.25 + 0.75 * (raw_mat - mins) / np.maximum(maxs - mins, 1e-12)

    angles = np.linspace(0.0, 2.0 * np.pi, len(dim_names), endpoint=False)
    angles_closed = np.concatenate([angles, [angles[0]]])
    ax_c.set_theta_offset(np.pi / 2.0)
    ax_c.set_theta_direction(-1)
    ax_c.set_xticks(angles)
    ax_c.set_xticklabels(dim_names, fontsize=6.4, color=INK)
    ax_c.tick_params(axis="x", pad=4.5)
    ax_c.set_ylim(0.0, 1.08)
    ax_c.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax_c.set_yticklabels(["", "0.5", "", "1.0"], fontsize=6.05, color="#64748B")
    ax_c.yaxis.grid(True, color="#CBD5E1", linestyle="--", linewidth=0.45)
    ax_c.xaxis.grid(True, color="#CBD5E1", linestyle="-", linewidth=0.45)
    ax_c.spines["polar"].set_color("#94A3B8")
    ax_c.spines["polar"].set_linewidth(0.6)

    for idx_m, m in enumerate(radar_methods):
        st = METHOD_STYLE[m]
        vals = np.concatenate([norm_mat[idx_m], [norm_mat[idx_m, 0]]])
        ax_c.plot(angles_closed, vals, color=st["color"], ls=st["ls"], lw=1.7 if m == "manifold" else 1.15, marker=st["marker"], ms=3.0 if m == "manifold" else 2.4, zorder=st["zorder"])
        if m == "manifold":
            ax_c.fill(angles_closed, vals, color=HERO_CRIMSON, alpha=0.14, zorder=2)

    # Panel d: Per-scenario 6D -> 21D grouped feature-gradient spectrum (signal vs noise dims)
    panel_header(ax_d, 3, "Per-scene 6D → 21D gradient contraction spectrum")
    sc_keys = ("MD-S1.21D", "MD-S2.21D", "MD-S3.21D", "MD-S4.21D")
    sc_lbls = ("MD-S1\nRamp", "MD-S2\nInter.", "MD-S3\nWeaving", "MD-S4\nL-Turn")
    sig_means, noi_means, contrs = [], [], []
    rng_d = np.random.default_rng(37)
    x_d = np.arange(len(sc_keys), dtype=float)
    bw = 0.34

    for i, sk in enumerate(sc_keys):
        g = hd["offline"][sk]["norms"]["gradient"]
        per_dim = np.asarray(g["per_dimension"], dtype=float)
        sig, noi = per_dim[:6], per_dim[6:]
        sm, nm = float(sig.mean()), float(noi.mean())
        c_pct = 100.0 * float(g["contraction"])
        sig_means.append(sm)
        noi_means.append(nm)
        contrs.append(c_pct)

        ax_d.bar(x_d[i] - bw / 2, sm, width=bw * 0.88, color=HERO_CRIMSON, alpha=0.78, zorder=3)
        ax_d.bar(x_d[i] + bw / 2, nm, width=bw * 0.88, color=GRAY_CTRL, alpha=0.82, zorder=3)
        ax_d.scatter(x_d[i] - bw / 2 + rng_d.uniform(-0.07, 0.07, len(sig)), sig, s=11, color=HERO_CRIMSON, edgecolor="white", lw=0.35, zorder=5)
        ax_d.scatter(x_d[i] + bw / 2 + rng_d.uniform(-0.07, 0.07, len(noi)), noi, s=9, color=SLATE_CTRL, edgecolor="white", lw=0.25, zorder=5)
        top_y = max(float(sig.max()), float(noi.max()))
        ax_d.text(x_d[i], top_y + 0.045, f"−{c_pct:.1f}%", ha="center", va="bottom", fontsize=6.45, fontweight="bold", color=HERO_NAVY, zorder=6)

    style_value_axis(ax_d, zero_line=True)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(sc_lbls, fontsize=6.7)
    ax_d.set_ylabel(r"Feature gradient $|\nabla_j \phi(x)|$")
    ax_d.set_xlim(-0.55, len(sc_keys) - 0.45)
    ax_d.set_ylim(0.0, 1.24)
    ax_d.legend(
        handles=[
            Patch(facecolor=HERO_CRIMSON, alpha=0.78, label="6 physical dims (mean + dots)"),
            Patch(facecolor=GRAY_CTRL, alpha=0.82, label="15 noise dims (mean + dots)"),
        ],
        loc="upper right",
        fontsize=6.25,
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
    )

    handles = [
        Line2D([], [], color=HERO_CRIMSON, lw=1.7, marker="o", ms=3.5, label="Ours"),
        Line2D([], [], color=METHOD_STYLE["hyperbo"]["color"], ls=":", lw=1.3, marker="D", ms=3.0, label="HyperBO"),
        Line2D([], [], color=METHOD_STYLE["huang_bo_rf"]["color"], ls="--", lw=1.3, marker="^", ms=3.2, label="Huang-BO-RF"),
        Line2D([], [], color=METHOD_STYLE["atslg"]["color"], ls="-.", lw=1.3, marker="v", ms=3.2, label="ATSLG"),
        Line2D([], [], color=METHOD_STYLE["strict"]["color"], ls=(0, (1.5, 1.5)), lw=1.15, marker="+", ms=4.0, label="Strict"),
        Patch(facecolor=HERO_NAVY, alpha=0.45, edgecolor=INK, lw=0.5, label="Violin KDE + IQR box (a, b)"),
    ]
    source_data = {
        "figure": "distribution_and_radar_profiles",
        "panel_a_nll_medians": {m: round(float(np.median(nll_map[m])), 5) for m in nll_methods},
        "panel_a_nll_clipped_above_0_86": nll_clipped,
        "panel_b_reg_auc500_medians": {m: round(float(np.median(reg_samples[i])), 5) for i, m in enumerate(reg_methods)},
        "panel_c_radar_raw": {m: [round(v, 5) for v in raw_radar[m]] for m in radar_methods},
        "panel_c_radar_normalized": {m: [round(float(v), 4) for v in norm_mat[i]] for i, m in enumerate(radar_methods)},
        "panel_d_contraction_pct": {sk: round(c, 3) for sk, c in zip(sc_keys, contrs)},
    }
    return save_manuscript_figure(
        fig,
        (ax_a, ax_b, ax_d),
        "distribution_and_radar_profiles",
        source_data,
        handles,
        ncol=3,
        legend_y=0.014,
        legend_fontsize=6.9,
        columnspacing=1.10,
    )
