"""RQ5 naturalistic exposure (4 datasets) and operational robustness / 21D stress."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from experiments.plotting.manuscript import AUDITS_DIR
from experiments.plotting.manuscript.data import extract_paired, load_result
from experiments.plotting.manuscript.theme import (
    GRAY_CTRL,
    HERO_CRIMSON,
    HERO_NAVY,
    INK,
    PLUM_BO,
    SLATE_CTRL,
    TEAL_ADS,
    apply_ieee_style,
    format_signed,
    panel_header,
    save_manuscript_figure,
    style_value_axis,
)
from experiments.plotting.style import WIDTH, plt
from experiments.storage import read_json


def adaptation_data():
    report = load_result("naturalistic_gmm_benchmark.json.gz")
    prediction = load_result("mechanism_calibration.json.gz")["f3a"]
    methods = ("manifold", "no_offline_rss", "hyperbo", "gp50", "pooled", "strict", "static")
    nll = {}
    for m in methods:
        scores = [prediction[m][str(k)] for k in (20, 50, 100)]
        assert all(sum(v["n"] for v in row["bins_width"]) == 48*5*1100 for row in scores)
        nll[m] = [r["nll"] for r in scores]
    cold = read_json(AUDITS_DIR / "naturalistic_cold_curves.json")
    group = report["groups"]["cold_start"]["sparse"]
    for arm, values in cold["hits"].items():
        assert len(values) == 181 and np.all(np.diff(values) >= 0)
        steps = (10, 20, 50, 100, 180)
        np.testing.assert_allclose([values[t] for t in steps],
                                   [group["means"][arm][f"hits{t}"] for t in steps])
    disc = report["groups"]["discovery"]
    scenes = list(report["scenes"])
    assert scenes == ["highD_LVD", "highD_CutIn", "exiD_Merging", "inD_SCP", "inD_LTAP", "rounD_Roundabout"]
    means = {arm: [disc[scene]["means"][arm]["aurc"] for scene in scenes]
             for arm in ("manifold", "hyperbo", "pooled", "huang_bo_rf")}
    paired = [extract_paired(disc[group]["manifold"], "hyperbo", "aurc") for group in ("positive", "sparse")]
    assert [(p["tasks"], p["n_ads"]) for p in paired] == [(42, 8), (20, 7)]
    return dict(figure="naturalistic_exposure", nll=nll, fixed_holdout=1100, cold=cold,
                scenes=scenes, aurc=means, paired=paired)


def draw_naturalistic_exposure():
    """Fig. 12. Fixed-set prediction, five-test warm-up and standard-budget effects."""
    apply_ieee_style(printed_width_mm=173)
    data = adaptation_data()
    fig, grid = plt.subplots(2, 2, figsize=(WIDTH, 5.34))
    fig.subplots_adjust(left=.086, right=.975, bottom=.169, top=.93, hspace=.85, wspace=.28)
    a, b, c, d = grid.flat
    panel_header(a, 0, "Fixed holdout    ·    48 tasks")
    panel_header(b, 1, "Cold start    ·    20 sparse tasks")
    panel_header(c, 2, "Discovery by scenario    ·    42 tasks")
    panel_header(d, 3, "AURC gain over HyperBO")
    styles = {
        "manifold": ("Ours", HERO_CRIMSON, "-", "o"),
        "no_offline_rss": ("No offline RSS", "#B36222", "--", "v"),
        "hyperbo": ("HyperBO§", HERO_NAVY, "--", "s"),
        "gp50": ("GP50", PLUM_BO, "-.", "^"),
        "pooled": ("Pooled GP", TEAL_ADS, ":", "D"),
        "strict": ("Strict target-only GP", SLATE_CTRL, "-", "P"),
        "static": ("Static prior", "#836A24", (0, (3, 2, 1, 2)), "x"),
        "huang_bo_rf": ("Huang-BO-RF", PLUM_BO, "--", "^"),
    }
    style_value_axis(c, zero_line=False)
    for arm, values in data["nll"].items():
        name, color, ls, marker = styles[arm]
        a.plot([20, 50, 100], values, color=color, marker=marker, ms=4, mew=.65, label=name,
               lw=1.65 if arm == "manifold" else 1.12, ls=ls)
    a.set(xlim=(12, 108), xticks=[20, 50, 100], ylim=(.168, .49), yticks=np.arange(.2, .49, .05),
          ylabel="Mean NLL ↓", xlabel="Target feedback count")
    for k, val in zip((20, 50, 100), data["nll"]["manifold"]):
        a.text(k, val-.017, f"{val:.4f}", ha="center", va="top", fontsize=7.75,
               color=HERO_CRIMSON, weight="bold")
    b.axvspan(0, 5, color="#DFE5EB")
    b.text(13, 46, f"{data['cold']['zero']} of {data['cold']['n']} runs had no hits\nin the first 5 tests",
           color=INK, fontsize=8.15, va="center", linespacing=1.35)
    hits_end = {k: v[-1] for k, v in data["cold"]["hits"].items()}
    b.text(13, 30, f"Final hits at test 180\nOurs {hits_end['manifold']:.2f}\nHyperBO {hits_end['hyperbo']:.2f}",
           color=INK, fontsize=8.15, va="center", linespacing=1.35)
    for arm, y in data["cold"]["hits"].items():
        name, color, ls, marker = styles[arm]
        b.plot(range(181), y, lw=1.52, color=color, ls=ls, marker=marker, ms=3.3,
               markevery=[20, 50, 100, 180], clip_on=False)
        above = arm == "manifold"
        b.text(178, y[-1]+(1.6 if above else -10.3), f"{name.rstrip(chr(167))}  {y[-1]:.2f}", color=color,
               ha="right", va="bottom" if above else "top", fontsize=8.5, weight="bold")
    b.set(xlim=(0, 180), xticks=[0, 20, 50, 100, 150, 180], ylim=(0, 56),
          ylabel="Mean cumulative hits ↑", xlabel="Target tests")
    # Several curves coincide at K=100. Put the exact readout under the matching
    # legend entry without moving observations or separating their vertical scales.
    key = fig.legend(*a.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.569, .566),
                     ncol=7, frameon=False, handlelength=1.58, handletextpad=.38,
                     columnspacing=1.05, fontsize=7.8)
    fig.canvas.draw()
    fig.text(.049, .018, "§ Non-native Bernoulli probability proxy (transplanted HyperBO).", fontsize=7.4, color=INK)
    fig.text(.049, .566, "Method", va="center", fontsize=7.8, weight="bold")
    fig.text(.049, .532, "NLL at 100", va="center", fontsize=7.8, weight="bold")
    for label, (arm, values) in zip(key.get_texts(), data["nll"].items()):
        box = label.get_window_extent().transformed(fig.transFigure.inverted())
        fig.text((box.x0+box.x1)/2, .532, f"{values[-1]:.4f}", ha="center", va="center",
                 fontsize=7.95, color=HERO_CRIMSON if arm == "manifold" else INK,
                 weight="bold" if arm == "manifold" else "normal")
    names = ["highD\nLVD", "highD\nCut-in", "exiD\nMerge", "inD\nSCP", "inD\nLTAP-OD", "rounD\nRound."]
    x = np.arange(len(names))
    for j, (arm, y) in enumerate(data["aurc"].items()):
        name, color, ls, marker = styles[arm]
        c.scatter(x+.173*(j-1.5), y, marker=marker, s=24, color=color, label=name.rstrip(chr(167)), linewidths=.4,
                  edgecolors="white")
    c.set_xticks(x, names, fontsize=7.45)
    c.set(xlim=(-.55, 5.55), ylim=(.08, .635), yticks=[.1, .2, .3, .4, .5, .6], ylabel="Mean AURC ↑")
    c.legend(loc="upper center", bbox_to_anchor=(.5, -.22), frameon=False, ncol=2, fontsize=7.8,
             handlelength=.75, handletextpad=.4)
    d.axhline(0, color=SLATE_CTRL, lw=.65)
    for i, pair in enumerate(data["paired"]):
        v, lo, hi = (pair[k]*100 for k in ("estimate", "ci_lo", "ci_hi"))
        col = [HERO_NAVY, HERO_CRIMSON][i]
        d.errorbar(i, v, yerr=[[v-lo], [hi-v]], color=col, lw=1.3, marker="o", ms=5.5, capsize=4)
        d.text(i+.095, v, f"+{v:.2f}", fontsize=8.35, color=col, weight="bold", va="center")
    d.set(xlim=(-.46, 1.55), ylim=(-.5, 14), yticks=[0, 3, 6, 9, 12], ylabel="AURC gain (pp) ↑")
    d.set_xticks([0, 1], ["All with collisions\n42 tasks · 8 ADS", "Budget-sparse\n20 tasks · 7 ADS"])
    d.text(.5, -.36, "95% paired ADS-block intervals", fontsize=7.9, ha="center",
           transform=d.transAxes, color=INK)
    return save_manuscript_figure(fig, tuple(grid.flat), data["figure"], data)


NOISE = ("boundary", "uniform05", "uniform10")
HD_ARMS = ("hyperbo", "huang_bo_rf", "atslg", "gp50", "gp50.ARD", "strict", "strict.ARD")


def stress_data():
    """Verify seed pairing, equal-ADS aggregation and both reference groups."""
    noise = load_result("noise_robustness.json.gz")
    high = load_result("high_dim_stress.json.gz")
    relative = noise["groups"]["相对无噪回执 · 43 项 / 17 块"]
    tasks = {}
    for row in noise["rows"]:
        key = row["ads"] + "/" + row["scene"]
        tasks.setdefault(key, {})[row["seed"]] = row["methods"]
    assert len(tasks) == 43 and len(noise["rows"]) == 215
    assert all(sorted(v) == [11, 23, 37, 53, 71] for v in tasks.values())
    paired, changes = {}, {}
    for metric in ("aurc", "nll"):
        changes[metric] = {}
        for regime in NOISE:
            method = regime + ".manifold"
            key = method + " vs manifold"
            effect = extract_paired(relative, key, metric)
            assert (effect["tasks"], effect["n_ads"]) == (43, 17)
            blocks, values = {}, {}
            for task, runs in sorted(tasks.items()):
                pair = np.mean([[r["manifold"][metric], r[method][metric]] for r in runs.values()], axis=0)
                blocks.setdefault(task.split("/")[0], []).append(pair)
                values[task] = pair.tolist()
                np.testing.assert_allclose(pair[1]-pair[0], relative[key][metric]["deltas"][task], atol=1e-12)
            np.testing.assert_allclose(np.mean([np.mean(v, axis=0) for v in blocks.values()], axis=0),
                                       [effect["reference"], effect["ours"]], atol=1e-12)
            if regime == "boundary":
                paired[metric] = values
            changes[metric][regime] = effect

    keys = [f"MD-S{i}.21D" for i in range(1, 5)]
    gradients = [high["offline"][k]["norms"]["gradient"] for k in keys]
    mat = np.array([g["per_dimension"] for g in gradients])
    assert mat.shape == (4, 21)
    contraction = 1 - mat[:, 6:].mean(axis=1)/mat[:, :6].mean(axis=1)
    np.testing.assert_allclose(contraction, [g["contraction"] for g in gradients])
    comparisons = {arm: extract_paired(high["groups"]["21D 内部配对"],
                                        "21D.manifold vs 21D." + arm, "aurc") for arm in HD_ARMS}
    comparisons["6D"] = extract_paired(high["groups"]["B8 · 26 项 / 8 块 · 相对纯六维重训"],
                                       "21D.manifold vs 6D.manifold", "aurc")
    assert all((r["tasks"], r["n_ads"]) == (26, 8) for r in comparisons.values())
    return dict(figure="robustness_and_highdim", paired=paired, changes=changes,
                pairing="Clean, boundary. Five paired seeds per task. Means weight ADS equally.",
                direction="Noisy minus clean in a and b. Ours in 21D minus comparator in d.",
                units="AURC stored as fractions. Plot differences in percentage points.",
                intervals="Paired 95% ADS-block intervals in a, b, d. Scene range in c.",
                gradient=dict(scenes=keys, per_dimension=mat.tolist(), contraction=contraction.tolist()),
                compared_21d=comparisons)


def _noise_pairs(ax, delta, data, metric, index):
    """Show every matched task. Outer half densities stop at observed extrema."""
    from scipy.stats import gaussian_kde

    aurc = metric == "aurc"
    values = np.array(list(data["paired"][metric].values()))
    effects = list(data["changes"][metric].values())
    panel_header(ax, index, "Discovery    ·    Ours" if aurc else "Prediction    ·    Ours")
    colors = (HERO_NAVY, HERO_CRIMSON)
    ax.grid(False)
    ax.set(xlim=(-.52, 1.52), ylabel="AURC ↑" if aurc else "NLL at 20 ↓",
           ylim=(.15, .94) if aurc else (0, .405),
           yticks=[.2, .4, .6, .8] if aurc else [0, .1, .2, .3, .4])
    ax.set_xticks([0, 1], ["Clean", "Boundary"])
    for left, right in values:
        ax.plot([0, 1], [left, right], lw=.62, color="#96A6B4", alpha=.7, zorder=1)
    for j, (col, mean) in enumerate(zip(colors, (effects[0]["reference"], effects[0]["ours"]))):
        y = values[:, j]
        grid = np.linspace(y.min(), y.max(), 180)
        density = gaussian_kde(y)(grid)
        sign = 2*j-1
        edge = j+sign*.095
        ax.fill_betweenx(grid, edge, edge+sign*.365*density/density.max(), color=col, alpha=.16, lw=0)
        ax.plot(edge+sign*.365*density/density.max(), grid, color=col, lw=.6)
        ax.scatter(np.full(len(y), j), y, s=10.5, color=col, lw=.25, edgecolors="white", zorder=3)
        ax.plot(j, mean, marker="D", ms=5.7, color=col, mec="white", mew=.65, zorder=5)
        ax.text(j, -.187, f"{mean:.4f}", ha="center", color=col, weight="bold",
                fontsize=8.6, transform=ax.get_xaxis_transform())
    ax.plot([0, 1], [effects[0]["reference"], effects[0]["ours"]], color=INK, lw=1.55, zorder=4)
    worsened = effects[0]["wtl"][2]
    ax.text(.5, .957, f"{worsened} of {len(values)} {'decreased' if aurc else 'increased'}",
            ha="center", va="center", transform=ax.transAxes, fontsize=8.1, color=INK)

    scale = 100 if aurc else 1
    delta.grid(False)
    delta.axhline(0, color=SLATE_CTRL, lw=.73)
    delta.set(xlim=(-.55, 2.55), ylim=(-4.35, .4) if aurc else (-.01, .165),
              yticks=[-4, -3, -2, -1, 0] if aurc else [0, .05, .1, .15])
    delta.set_xticks([0, 1, 2], ["Boundary", "5%", "10%"])
    delta.text(.5, -.187, "Noisy − clean", ha="center", transform=delta.transAxes, fontsize=8.25)
    delta.text(.5, 1.057, "ΔAURC (pp) ↑" if aurc else "ΔNLL ↓",
               transform=delta.transAxes, ha="center", fontsize=8.15)
    for j, p in enumerate(effects):
        v, lo, hi = [scale*p[k] for k in ("estimate", "ci_lo", "ci_hi")]
        col = HERO_CRIMSON if not j else TEAL_ADS
        delta.errorbar(j, v, yerr=[[v-lo], [hi-v]], color=col, marker="o" if not j else "s",
                       lw=1.05, ms=4, capsize=2.5)
        delta.annotate(format_signed(v, ".2f" if aurc else ".4f"), (j, lo if aurc else hi),
                       xytext=(0, -5 if aurc else 5), textcoords="offset points", fontsize=7.25,
                       ha="center", va="top" if aurc else "bottom", color=col)


def draw_robustness_and_highdim():
    """Fig. 13. Label corruption and the addition of irrelevant input dimensions."""
    data = stress_data()
    apply_ieee_style(printed_width_mm=179)
    fig = plt.figure(figsize=(WIDTH, 5.6))
    grid = fig.add_gridspec(2, 4, left=.071, right=.983, bottom=.138, top=.929,
                            wspace=.49, hspace=.64)
    a, da, b, db = (fig.add_subplot(grid[0, j]) for j in range(4))
    c, d = fig.add_subplot(grid[1, :2]), fig.add_subplot(grid[1, 2:])
    _noise_pairs(a, da, data, "aurc", 0)
    _noise_pairs(b, db, data, "nll", 1)
    keys = [Line2D([], [], color="#96A6B4", lw=.85, marker=".", ms=4, label="43 paired tasks"),
            Line2D([], [], color=INK, lw=1.45, marker="D", ms=4.2, label="Mean over 17 ADS"),
            Line2D([], [], color=HERO_CRIMSON, ls="none", marker="o", ms=4, label="Boundary flips"),
            Line2D([], [], color=TEAL_ADS, ls="none", marker="s", ms=4, label="Uniform flips (5%, 10%)")]
    fig.legend(handles=keys, loc="center", bbox_to_anchor=(.524, .527), ncol=4, frameon=False,
               handlelength=1.5, handletextpad=.42, columnspacing=1.9, fontsize=7.95)

    panel_header(c, 2, "Input gradients across four scenes")
    mat = np.asarray(data["gradient"]["per_dimension"])
    means = mat.mean(axis=0)
    x = np.arange(1, 22)
    c.grid(False)
    c.bar(x, means, color=[HERO_NAVY]*6 + [GRAY_CTRL]*15, width=.65)
    c.errorbar(x, means, yerr=[means-mat.min(axis=0), mat.max(axis=0)-means],
               fmt="none", color=INK, capsize=1.6, lw=.7, capthick=.65)
    c.axvline(6.5, color=SLATE_CTRL, lw=.68, ls="--")
    c.set(xlim=(.22, 21.8), ylim=(0, 1.23), xticks=[1, 6, 7, 11, 16, 21],
          yticks=[0, .2, .4, .6, .8, 1.0], xlabel="Input dimension", ylabel="Mean gradient magnitude")
    c.text(3.3, 1.11, "6 physical inputs", ha="center", color=HERO_NAVY, weight="bold", fontsize=8)
    c.text(14, 1.11, "15 noise dimensions", ha="center", color=SLATE_CTRL, weight="bold", fontsize=8)
    f = np.asarray(data["gradient"]["contraction"])
    c.text(14, .736, f"Gradient reduction\n{min(f):.1%}–{max(f):.1%}",
           ha="center", va="center", color=INK, fontsize=8.55, linespacing=1.35)

    panel_header(d, 3, "21D discovery    ·    Ours minus reference")
    d.grid(False)
    d.axhline(0, color=SLATE_CTRL, lw=.73)
    d.axvspan(6.5, 7.5, color="#F8F0EE", zorder=0)
    for i, effect in enumerate(data["compared_21d"].values()):
        v, lo, hi = [100*effect[k] for k in ("estimate", "ci_lo", "ci_hi")]
        col = HERO_CRIMSON if i == 7 else HERO_NAVY
        d.errorbar(i, v, yerr=[[v-lo], [hi-v]], color=col, lw=1.1, ms=4.8,
                   marker="D" if i == 7 else "o", capsize=3)
        d.annotate(format_signed(v, ".2f"), (i, lo if v < 0 else hi), ha="center",
                   va="top" if v < 0 else "bottom", textcoords="offset points",
                   xytext=(0, -5 if v < 0 else 5), color=col, fontsize=7.65, weight="bold")
    d.set(xlim=(-.5, 7.5), ylim=(-10.5, 24), yticks=[-5, 0, 5, 10, 15, 20], ylabel="ΔAURC (pp) ↑")
    d.set_xticks(range(8), ["HyperBO", "Huang-\nBO-RF", "ATSLG", "GP50", "GP50\nARD",
                            "Strict\nGP", "Strict\nARD", "Ours\n6D"])
    for axis, text in [(c, "c    Range across four scenes"),
                       (d, "a, b, d    95% paired ADS-block intervals")]:
        axis.text(.5, -.309, text, ha="center", transform=axis.transAxes, fontsize=7.85, color=INK)
    return save_manuscript_figure(fig, [a, da, b, db, c, d], data["figure"], data)
