"""RQ5 naturalistic exposure (4 datasets) and operational robustness / 21D stress."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.plotting.manuscript.data import extract_paired, load_result
from experiments.plotting.manuscript.theme import (
    GRAY_CTRL,
    HERO_CRIMSON,
    HERO_NAVY,
    INK,
    METHOD_STYLE,
    OCHRE_ADS,
    PLUM_BO,
    SLATE_CTRL,
    TEAL_ADS,
    apply_ieee_style,
    draw_grouped_interval_bars,
    draw_single_interval_bars,
    panel_header,
    save_manuscript_figure,
    style_value_axis,
)
from experiments.plotting.style import WIDTH, plt


def _gmm_contrasts(ax, discovery, labels, reference):
    """Plot sealed paired differences, retaining the ADS-block intervals and signs."""
    contrasts, bars = {}, []
    for key, title, color in (("positive", "Primary", HERO_CRIMSON), ("sparse", "True-Sparse", HERO_NAVY)):
        group = discovery[key]
        name = f"{title} ({group['tasks']} / {group['blocks']})"
        values = {}
        for arm, label in labels.items():
            method = METHOD_STYLE[arm]["label"] if reference == "baseline" else label.replace("\n", " ")
            values[method] = extract_paired(group["manifold"], arm, "aurc")
        contrasts[name] = values
        bars.append(dict(values=[v["estimate"] for v in values.values()],
                         ci_lo=[v["ci_lo"] for v in values.values()],
                         ci_hi=[v["ci_hi"] for v in values.values()], color=color))
    draw_grouped_interval_bars(
        ax, list(labels.values()), bars, ylabel=f"ΔAURC (Ours − {reference})",
        show_values=False, xlabel_fontsize=6.5, capsize=1.6, top_pad=0.10, bottom_pad=0.065,
    )
    # The last four effects are small compared with the first two intervals.
    if reference == "variant":
        anchor = max(max(row["ci_hi"][2:]) for row in bars)
        for j in range(2, len(labels)):
            for row, offset in zip(bars, (21, 13)):
                ax.annotate(f"{row['values'][j]:+.4f}".replace("-", "−"), (j, anchor),
                            xytext=(0, offset), textcoords="offset points", ha="center",
                            va="center", color=row["color"], fontsize=6.35)
    return contrasts


def _cold_start(ax, group):
    budgets = [10, 20, 50, 100, 180]
    curves = {}
    styles = {
        "no_offline_rss": dict(label="No offline RSS", color=HERO_NAVY, ls="--", marker="s"),
        "random": dict(METHOD_STYLE["random"], color=SLATE_CTRL, marker="o", ls=":"),
    }
    for arm in ("manifold", "hyperbo", "no_offline_rss", "huang_bo_rf", "rgpe_mean",
                "gp50", "atslg", "strict", "random"):
        style = styles[arm] if arm in styles else METHOD_STYLE[arm]
        hits = [group["means"][arm][f"hits{k}"] for k in budgets]
        curves[style["label"]] = hits
        ours = arm == "manifold"
        ax.plot(budgets, hits, label=style["label"], color=style["color"], ls=style["ls"],
                marker=style["marker"], ms=3.7 if ours else 3.1, lw=1.55 if ours else 1.05,
                markerfacecolor=HERO_CRIMSON if ours else "white", markeredgewidth=0.8,
                zorder=style.get("zorder", 5))
    ax.set(xlim=(4, 186), xticks=budgets, ylim=(0, 52), xlabel="Paid queries K", ylabel="Cumulative hits C(K)")
    style_value_axis(ax, zero_line=False)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.6, columnspacing=0.95,
              handlelength=2.15, handletextpad=0.48, labelspacing=0.45)
    return {"prefix": 5, "tasks": group["tasks"], "ADS blocks": group["blocks"], "K": budgets, "C(K)": curves}


def _calibration_throughput(ax, group):
    # "nll" uses all 1,180 remaining cases. "nll20" uses the separate 1,100-case longitudinal holdout.
    offsets = {
        "manifold": (6, 0), "hyperbo": (5, 0), "huang_bo_rf": (-3, -9),
        "atslg": (-5, 1), "gp50": (-5, 1), "strict": (-5, 0), "pooled": (5, -3),
        "static": (-5, 0), "scenario_fuzz": (0, 7), "rgpe_mean": (0, 0),
    }
    ax.set(xlim=(0.22, 0.67), xticks=np.arange(0.25, 0.66, 0.05), ylim=(51, 98),
           xlabel="NLL@20 (↓)", ylabel="Common-window hits (↑)")
    style_value_axis(ax, zero_line=False)
    points = {}
    for arm, (dx, dy) in offsets.items():
        m, style = group["means"][arm], METHOD_STYLE[arm]
        x, y, seconds = m["nll"], m["hits_measured"], m["decision_s"]
        device = "GPU" if m["gpu_mb"] else "CPU"
        label = style["label"]
        points[label] = {"NLL@20": x, "hits": y, "decision_s": seconds, "device": device}
        if x > ax.get_xlim()[1]:
            ax.annotate(f"{label} ({x:.3f}, {y:.1f}) →", (ax.get_xlim()[1], y),
                        xytext=(0, 21), textcoords="offset points", ha="right",
                        va="center", color=style["color"], fontsize=6.6)
            continue
        ours = arm == "manifold"
        ax.scatter(x, y, s=38 if ours else 24, marker=style["marker"] if arm not in ("static", "pooled") else "s",
                   color=PLUM_BO if arm == "pooled" else style["color"], linewidths=1, zorder=4)
        if ours:
            label = f"Ours  ({x:.3f}, {y:.2f})  ·  {seconds:.1f} s {device}"
        elif arm == "pooled":
            label += f"  ·  {seconds:.1f} s {device}"
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx > 0 else "right" if dx < 0 else "center", va="center",
                    color=HERO_CRIMSON if ours else INK, fontsize=6.8, fontweight="bold" if ours else "normal")
    return {"tasks": group["tasks"], "prefix": 20, "remaining_cases": 1180, "methods": points}


def draw_rq5_naturalistic_exposure():
    """Discovery, mechanism, cold start and calibration on one six-scene MetaDrive pool."""
    apply_ieee_style()
    report = load_result("naturalistic_gmm_benchmark.json.gz")
    discovery = report["groups"]["discovery"]
    cold = report["groups"]["cold_start"]["sparse"]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.75))
    fig.subplots_adjust(left=0.082, right=0.982, top=0.889, bottom=0.090, wspace=0.235, hspace=0.39)
    a, b, c, d = axes.flat
    panel_header(a, 0, "Unified MetaDrive 3D GMM discovery gain")
    panel_header(b, 1, "Mechanism ablations & M=6 vs. M=4")
    panel_header(c, 2, f"Cold-start t₀ = 5 on true-sparse ({cold['tasks']} / {cold['blocks']})")
    panel_header(d, 3, f"Calibration vs. common-window throughput ({discovery['all']['tasks']} tasks)")

    baselines = {
        "hyperbo": "HyperBO", "pooled": "Pooled\nGP", "huang_bo_rf": "Huang-\nBO-RF",
        "rgpe_mean": "RGPE-\nMean", "gp50": "GP50", "atslg": "ATSLG",
        "strict": "Strict", "scenario_fuzz": "Scenario\nFuzz",
    }
    variants = {
        "no_offline_rss": "No offline\nRSS", "manifold_m4": "Ours\n(M=4)", "prob_ucb": "Prob.\nUCB",
        "full_var_lq": "Full latent\nvar.", "flat_uniform": "Flat\nuniform", "latent_greedy": "Latent\ngreedy",
    }
    gains = _gmm_contrasts(a, discovery, baselines, "baseline")
    ablations = _gmm_contrasts(b, discovery, variants, "variant")
    handles = [Patch(facecolor=color, label=name) for name, color in zip(gains, (HERO_CRIMSON, HERO_NAVY))]
    handles.append(Line2D([], [], lw=0.75, marker="|", color=INK, label="95% paired ADS-block bootstrap CI"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.997), ncol=3,
               frameon=False, fontsize=7.25, columnspacing=2.0, handletextpad=0.6)
    source = {
        "figure": "rq5_naturalistic_exposure", "platform": "MetaDrive 3D", "seeds": report["seeds"],
        "bootstrap": report["bootstrap"], "cohort_counts": "tasks / ADS blocks",
        "panel_a": gains, "panel_b": ablations, "panel_c": _cold_start(c, cold),
        "panel_d": _calibration_throughput(d, discovery["all"]),
    }
    return save_manuscript_figure(fig, list(axes.flat), "rq5_naturalistic_exposure", source)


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
