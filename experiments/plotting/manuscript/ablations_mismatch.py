"""Figs. 8 and 10. Transfer components, fixed-prefix ranking and source adaptation."""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Patch

from experiments.plotting.manuscript.data import extract_paired, load_result
from experiments.plotting.manuscript.theme import (
    HERO_CRIMSON,
    HERO_NAVY,
    INK,
    SLATE_CTRL,
    TEAL_ADS,
    apply_ieee_style,
    format_count,
    format_signed,
    panel_header,
    save_manuscript_figure,
    style_value_axis,
)
from experiments.plotting.style import WIDTH, plt


def transfer_components():
    """Keep the fixed-set ranking separate from actual sequential discoveries."""
    ablations = load_result("platform_b_ablations.json.gz")
    main = load_result("benchmark_summary.json")
    calibration = load_result("mechanism_calibration.json.gz")
    assert ablations["calibration"] == main["calibration"] == calibration["calibration"]
    sparse = main["rq1"]["扩充低碰撞率合并"]
    ablated = ablations["groups"]["低碰撞率合并"]
    rss = {}
    for metric in ("aurc", "nll"):
        off = extract_paired(ablated, "manifold vs no_offline_rss", metric)
        strict = extract_paired(sparse, "strict", metric)
        assert (off["tasks"], off["n_ads"]) == (strict["tasks"], strict["n_ads"]) == (43, 17)
        np.testing.assert_allclose(off["ours"], strict["ours"], atol=1e-12, rtol=0)
        rss[metric] = [off["ours"], off["reference"], strict["reference"]]

    # The published ablation summary stratifies by platform. Recombine the
    # sealed seed-level rows for the 74-task estimate with the registered reducer.
    from experiments.manifold_transfer.statistics import paired

    ranking = {}
    for group, n, blocks in (("A+B8", 74, 20), ("扩充低碰撞率合并", 43, 17)):
        rows = [r for r in ablations["rows"] if group == "A+B8"
                or 0 < r["methods"]["manifold"]["total"] < r["budget"]]
        assert len(rows) == 5*n and all(len(r["initial"]) == 20 for r in rows)
        off = paired(rows, "no_offline_rss", "top20")
        assert (off["tasks"], off["n_ads"], off["pairs"]) == (n, blocks, 5*n)
        if n == 43:
            ref = ablated["manifold vs no_offline_rss"]["top20"]
            np.testing.assert_allclose(off["reference"], ref["reference"], atol=1e-12, rtol=0)
        values = {"manifold": off["ours"], "no_offline_rss": off["reference"]}
        for arm in ("hyperbo", "pooled", "gp50", "strict"):
            pair = extract_paired(main["rq1"][group], arm, "top20")
            assert (pair["tasks"], pair["n_ads"]) == (n, blocks)
            np.testing.assert_allclose(pair["ours"], values["manifold"], atol=1e-12, rtol=0)
            values[arm] = pair["reference"]
        ranking[str(n)] = values

    effects = {}
    for name, n, blocks in (("low", 43, 17), ("mismatch", 74, 20), ("positive", 42, 8),
                            ("sparse", 20, 7), ("mismatch_b_learning", 18, 5)):
        group = calibration["f1"][name]
        effects[name] = {}
        for arm in ("raw_residual_with_source_prior", "embed_only_no_source_prior"):
            diff = group[arm]["aurc"]
            assert (diff["tasks"], diff["n_ads"], diff["pairs"]) == (n, blocks, n*5)
            np.testing.assert_allclose(np.mean(list(diff["block_deltas"].values())), diff["estimate"])
            effects[name][arm] = dict(tasks=n, ads=blocks, estimate=100*diff["estimate"],
                                      interval=[100*x for x in diff["interval"]])
    return dict(figure="ablations_and_contest",
                title="Contributions of Shared Risk Representations and Source-Specific Failure Priors",
                calibration=main["calibration"], rss_sparse=rss,
                rss_order=["manifold", "no_offline_rss", "strict"], feedback_count=20,
                holdout={"HighwayEnv": 1800, "MetaDrive": 1100}, top20=ranking,
                contrast="Ours minus the indicated intervention, in percentage points. Non-additive.",
                intervals="Paired 95% ADS-block bootstrap, 10000 draws, seed 202",
                effects_pp=effects)


def draw_ablations_and_contest():
    """Fig. 8. Offline margins, ranking after 20 tests and conditional gains."""
    data = transfer_components()
    apply_ieee_style(printed_width_mm=152)
    fig = plt.figure(figsize=(WIDTH, 4.8))
    grid = fig.add_gridspec(2, 4, left=.076, right=.983, bottom=.161, top=.919,
                            height_ratios=[1, 1.18], width_ratios=[1, 1, 1.16, 1.16],
                            wspace=.46, hspace=.79)
    a, nll, b = (fig.add_subplot(grid[0, i]) for i in [0, 1, slice(2, 4)])
    c = fig.add_subplot(grid[1, :])
    panel_header(a, 0, "Offline RSS    ·    43 sparse tasks", dy=7)
    for ax, metric, title, limits, ticks in (
        (a, "aurc", "AURC ↑", (.48, .616), [.50, .55, .60]),
        (nll, "nll", "NLL at 20 ↓", (.05, .381), [.1, .2, .3]),
    ):
        ax.grid(False)
        ax.text(.5, .97, title, transform=ax.transAxes, ha="center", va="top",
                weight="bold", fontsize=8.65)
        for i, (value, color, marker) in enumerate(zip(data["rss_sparse"][metric],
                                                       [HERO_CRIMSON, HERO_NAVY, SLATE_CTRL], "os^")):
            ax.plot(i, value, marker, color=color, ms=5.3)
            ax.annotate(f"{value:.4f}", (i, value), xytext=(0, -5 if value > ticks[1] else 5),
                        textcoords="offset points", ha="center", va="top" if value > ticks[1] else "bottom",
                        fontsize=8.5, color=color, weight="bold" if not i else "normal")
        ax.set(xlim=(-.57, 2.57), ylim=limits, yticks=ticks)
        ax.set_xticks(range(3), ["Ours", "No\nRSS", "Strict\nGP"])
        ax.tick_params(pad=2, length=2)

    panel_header(b, 1, "Held-out top 20 after 20 tests", dy=7)
    b.grid(False)
    top = data["top20"]
    x = np.arange(6)
    for i, (full, low) in enumerate(zip(top["74"].values(), top["43"].values())):
        b.plot([i-.075, i+.075], [full, low], color="#ABB9C6", lw=.95)
    for cohort, label, color, marker, dy in (
        ("74", "All (74)", HERO_NAVY, "o", 5), ("43", "Sparse (43)", TEAL_ADS, "D", -5),
    ):
        y = list(top[cohort].values())
        offset = -.075 if dy > 0 else .075
        b.plot(x+offset, y, ls="none", color=color, marker=marker, label=label, ms=5,
               mfc="white" if dy < 0 else color, mew=1.1)
        for i, v in enumerate(y):
            b.annotate(format_count(v), (i+offset, v), xytext=(0, dy), textcoords="offset points", ha="center",
                       va="bottom" if dy > 0 else "top", fontsize=8.5, color=color,
                       weight="bold" if i == 0 else "normal")
    b.set(xlim=(-.5, 5.5), ylim=(9, 18), yticks=[10, 12, 14, 16, 18], ylabel="Mean hits ↑")
    b.set_xticks(x, ["Ours", "No\nRSS", "HyperBO", "Pooled\nGP", "GP50", "Strict\nGP"])
    b.legend(loc="upper center", bbox_to_anchor=(.5, -.252), ncol=2, handlelength=.7,
             frameon=False, columnspacing=1.3, handletextpad=.45)

    panel_header(c, 2, "Conditional AURC gains    ·    Ours minus each ablation", dy=6)
    style_value_axis(c)
    c.grid(False)
    c.axvspan(3.51, 4.5, color="#F8F0EE", zorder=0)
    x = np.arange(5)
    for arm, label, color, marker, dx in (
        ("raw_residual_with_source_prior", "Shared manifold residual", HERO_NAVY, "o", -.15),
        ("embed_only_no_source_prior", "Source-specific priors", HERO_CRIMSON, "D", .15),
    ):
        entries = [v[arm] for v in data["effects_pp"].values()]
        est = np.array([v["estimate"] for v in entries])
        lo, hi = np.array([v["interval"] for v in entries]).T
        c.errorbar(x+dx, est, yerr=[est-lo, hi-est], fmt=marker, color=color,
                   ms=5.7, mew=1.15, mfc=color if dx < 0 else "white", elinewidth=1.12,
                   capsize=3, label=label)
        for i, value in enumerate(est):
            lift = -6 if -.5 < value < 0 else 2 if 0 < value < 1 else 0
            c.annotate(format_signed(value, ".2f"), (i+dx, value), xytext=(7 if dx > 0 else -7, lift),
                       textcoords="offset points", ha="left" if dx > 0 else "right", va="center",
                       fontsize=8.8, color=color, weight="bold" if i == 4 else "normal")
    c.set(xlim=(-.5, 4.5), ylim=(-5, 7.5), yticks=[-4, -2, 0, 2, 4, 6], ylabel="ΔAURC (pp) ↑")
    c.set_xticks(x, ["Wide domain\nsparse (43)", "All mismatches\n(74)", "Naturalistic\npositive (42)",
                     "Naturalistic\nsparse (20)", "Single-source\nmismatch\n(18; 5 blk)"])
    c.legend(loc="center left", bbox_to_anchor=(.015, -.39), frameon=False, ncol=2, columnspacing=1.6,
             handletextpad=.35, handlelength=1.2)
    c.text(.985, -.39, "95% paired ADS-block intervals", transform=c.transAxes,
           ha="right", va="center", fontsize=8.8)
    return save_manuscript_figure(fig, [a, nll, b, c], data["figure"], data)


def _paired_gates(full, mismatch):
    """Collapse source branches before averaging seeds, scenes and then ADS."""
    def key(r):
        return r["scene"], r["ads"], r["seed"]

    source = {key(r): r for r in full["rows"]}
    runs = {}
    for r in mismatch["rows"]:
        if r["library"] != "B" or r["removed"] != "learning":
            continue
        ref = source[key(r)]
        assert r["sources"] == ["target_linear_mpc"]
        assert all(ref[k] == r[k] for k in ("initial", "budget", "digest", "calibration"))
        pair = []
        for values in (ref["weights"]["manifold"], r["weights"]["manifold_mismatch"]):
            w = np.asarray(values)
            z = np.c_[w[:, :-2].sum(axis=1), w[:, -2:]]
            np.testing.assert_allclose(z[0], [.5, .25, .25])
            np.testing.assert_allclose(z.sum(axis=1), 1.)
            pair.append(z)
        runs.setdefault(r["ads"], {}).setdefault(r["scene"], {})[r["seed"]] = pair
    assert len(runs) == 5 and sum(map(len, runs.values())) == 18
    means = []
    for tasks in runs.values():
        assert all(sorted(t) == [11, 23, 37, 53, 71] for t in tasks.values())
        means.append(np.mean([list(t.values()) for t in tasks.values()], axis=(0, 1)))
    return np.mean(means, axis=0)


def gate_data():
    mismatch = load_result("mismatch_gating.json.gz")
    paired = _paired_gates(load_result("platform_b_ablations.json.gz"), mismatch)
    controls = load_result("mechanism_calibration.json.gz")
    family = controls["family_only_gate"]["vs_strict"]
    counts = []
    for name, n in (("mismatch", 74), ("mismatch_multi", 56), ("mismatch_b_learning", 18)):
        v = family[name]
        assert all(row["tasks"] == n for row in v.values())
        keys = ("mismatch_a", "mismatch_b_planning") if n == 56 else (name,)
        bayes = sum(controls["f1"][k]["vs_strict"]["pure_bayes_no_share"]["wtl"][2] for k in keys)
        counts.append([v["frozen_init_gate"]["wtl"][2], bayes, v["family_only_gate"]["wtl"][2],
                       v["manifold"]["wtl"][2]])
    np.testing.assert_array_equal(np.add(*counts[1:]), counts[0])
    stress = load_result("dilution_stress.json.gz")
    sizes = [4, 8, 16, 32]
    curves = {m: [stress["curves"][f"端到端 · B/错配/{m}"][str(k)]["aurc"] for k in sizes]
              for m in ("manifold", "flat_uniform")}
    single = extract_paired(mismatch["groups"]["平台 B 学习型"],
                            "manifold_mismatch vs flat_uniform_mismatch", "aurc")
    return dict(figure="dilution_and_mismatch", tasks=18, ads=5, paired_seeds=90,
                weights_before_query=paired.tolist(), losses=counts, denominators=[74, 56, 18],
                order=["Fixed", "Bayes", "Family only", "Ours"], sizes=sizes,
                end_to_end=curves, single_source=single)


def draw_dilution_and_mismatch():
    """Fig. 10. Paired weight dynamics, losses to strict GP and contaminated retraining."""
    apply_ieee_style(printed_width_mm=152)
    data = gate_data()
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.15))
    fig.subplots_adjust(left=.084, right=.972, top=.93, bottom=.184, wspace=.27, hspace=.78)
    colors = [HERO_NAVY, "#4E9892", "#E8BC78"]
    for j, (ax, title) in enumerate(zip(axes[0], ["All four historical sources", "Mismatch    ·    Route-MPC only"])):
        panel_header(ax, j, title)
        w = np.array(data["weights_before_query"][j])
        x = np.arange(1, len(w)+1)
        ax.stackplot(x, *w.T, colors=colors, edgecolor="white", linewidth=.4)
        ax.axvline(21, color="white", lw=.9, ls=(0, (2, 2)))
        ax.scatter([21, 100, 180], w[[20, 99, 179], 0], s=15, c="white", edgecolor=HERO_NAVY,
                   lw=.6, clip_on=False, zorder=4)
        for t, dx, align in [(21, 4, "left"), (100, 0, "center"), (180, -3, "right")]:
            # Align the two readouts at each test so the panels can be compared directly.
            if t == 100:
                ax.vlines(t, .155, w[t-1, 0], lw=.7, color="white", alpha=.85)
            ax.text(t+dx, .089, f"{w[t-1, 0]:.1%}", color="white", fontsize=9,
                    va="center", ha=align, weight="bold")
        ax.set(xlim=(1, 180), xticks=[1, 21, 60, 100, 140, 180], ylim=(0, 1),
               yticks=np.arange(0, 1.1, .25), ylabel="Gate weight (%)", xlabel="Target test number")
        ax.set_yticklabels(["0", "25", "50", "75", "100"])
    labels = ("Historical sources", "Target · shared representation", "Target · raw features")
    fig.legend(handles=[Patch(color=c, label=s) for c, s in zip(colors, labels)],
               loc="center", bbox_to_anchor=(.53, .538), ncol=3, frameon=False, handlelength=1.4)
    ax, bx = axes[1]
    panel_header(ax, 2, "Negative transfer under mismatch")
    style_value_axis(ax, zero_line=False)
    for i, (n, row, c, marker, tag) in enumerate(zip(
            data["denominators"], data["losses"], [HERO_NAVY, TEAL_ADS, HERO_CRIMSON],
            "oD^", ("All", "Multiple", "Single"))):
        x = np.arange(4) + .244*(i-1)
        y = np.array(row)*100/n
        ax.vlines(x, 0, y, lw=1.4, color=c, alpha=.52)
        ax.plot(x, y, linestyle="none", marker=marker, color=c, ms=4.9, label=f"{tag} ({n})")
        for u, v in zip(x, y):
            ax.text(u, v+3.6, f"{v:.1f}", ha="center", color=c, fontsize=8.45)
    ax.grid(False)
    ax.set(xlim=(-.55, 3.55), ylim=(0, 61), yticks=[0, 10, 20, 30, 40, 50],
           ylabel="Negative transfer (%) ↓")
    ax.set_xticks(range(4), ["Fixed", "Bayes", "Family only", "Ours"])
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.304), frameon=False, ncol=3,
              handlelength=.7, handletextpad=.35, columnspacing=.9, fontsize=8.45)
    panel_header(bx, 3, "Retraining with added interference")
    style_value_axis(bx, zero_line=False)
    for arm, c, m, ls, label in (("manifold", HERO_CRIMSON, "o", "-", "Ours (Fixed-Share)"),
                                 ("flat_uniform", HERO_NAVY, "s", "--", "Flat-Uniform")):
        y = data["end_to_end"][arm]
        bx.plot(range(4), y, marker=m, ms=4.8, color=c, lw=1.45, ls=ls, mec="white", mew=.5, label=label)
        for i, v in enumerate(y):
            above = (arm == "manifold") == (i != 0)
            offset = [.0031, .0031, .0025, .0048][i] if above else -.0049
            bx.text(i-(.17 if i == 2 and not above else 0.), v+offset,
                    f"{v:.4f}", color=c, ha="center", fontsize=8.45)
    bx.grid(False)
    bx.set(xlim=(-.29, 3.29), ylim=(.588, .63), ylabel="Mean AURC ↑", yticks=[.59, .60, .61, .62])
    bx.set_xticks(range(4), data["sizes"])
    bx.set_xlabel("Nominal source count", labelpad=1.4)
    bx.legend(loc="upper center", bbox_to_anchor=(.5, -.304), frameon=False, ncol=2, fontsize=8.45)
    single = data["single_source"]
    fig.text(.53, .024, f"Single source, no added interference     Ours {single['ours']:.4f}     "
             f"Flat-Uniform {single['reference']:.4f}     Difference {100*single['estimate']:+.2f} pp",
             color=INK, fontsize=8.45, ha="center")
    return save_manuscript_figure(fig, tuple(axes.flat), data["figure"], data)
