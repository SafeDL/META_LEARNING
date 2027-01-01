"""Fig. 9. Actual query locations, cluster coverage, and the exploration bonus."""
import numpy as np
from matplotlib.lines import Line2D

from experiments.plotting.manuscript import AUDITS_DIR, RESULTS_DIR
from experiments.plotting.manuscript.data import extract_paired, load_result
from experiments.plotting.manuscript.theme import (
    HERO_CRIMSON,
    HERO_NAVY,
    INK,
    OCHRE_ADS,
    PLUM_BO,
    SLATE_CTRL,
    TEAL_ADS,
    apply_ieee_style,
    panel_header,
    save_manuscript_figure,
    style_value_axis,
)
from experiments.plotting.style import WIDTH, plt
from experiments.storage import read_json, sha256_file

ARMS = {"latent_greedy": "Greedy", "full_var_lq": "Full-Variance",
        "prob_ucb": "Probability-UCB", "manifold": "Ours", "lse_straddle": "Straddle"}


def acquisition_data():
    case = read_json(AUDITS_DIR / "acquisition_case.json")
    report = load_result("platform_b_ablations.json.gz")
    paths = case["queries"]
    path = "paid/A/cut_in_onset/decision_transformer/11/result.json.gz"
    if sha256_file(RESULTS_DIR/path) != case["receipt"]:
        raise ValueError("Receipt changed")
    chosen = load_result(path)["result"]["queries"]
    assert [q["index"] for q in chosen] == paths["manifold"]
    assert all(x[:20] == paths["manifold"][:20] for x in paths.values())
    active = chosen[20:]
    assert [q["query"] for q in active] == list(range(21, 201))
    metrics = {}
    for arm, name in ARMS.items():
        key = "manifold vs " + (arm if arm != "manifold" else "full_var_lq")
        group = report["groups"]["低碰撞率合并"]
        pair = [extract_paired(group, key, m) for m in ("aurc", "cluster100")]
        assert all(p["tasks"] == 43 and p["n_ads"] == 17 for p in pair)
        metrics[name] = [p["ours" if arm == "manifold" else "reference"] for p in pair]
    return dict(figure="acquisition_tradeoff", source="acquisition_case.json", sparse=metrics,
                center=[q["center"] for q in active], bonus=[q["score"]-q["center"] for q in active],
                coverage={ARMS[k]: [bool(set(g).intersection(v[:100])) for g in case["clusters"]]
                          for k, v in paths.items()}), case


def projected(x, y):
    """Spread coincidences deterministically inside each integer-valued cell."""
    xy = np.array([x, y], float)
    _, bins = np.unique(xy.T, axis=0, return_inverse=True)
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        width = int(np.ceil(np.sqrt(len(idx))))
        offsets = np.linspace(-.405, .405, width) if width > 1 else np.array([0.])
        xy[:, idx] += np.array(np.meshgrid(offsets, offsets)).reshape(2, -1)[:, :len(idx)]
    return xy


def draw_acquisition_tradeoff():
    data, case = acquisition_data()
    apply_ieee_style(printed_width_mm=166)
    fig = plt.figure(figsize=(WIDTH, 5.15))
    gs = fig.add_gridspec(2, 4, left=.085, right=.974, bottom=.149, top=.88,
                          wspace=.325, hspace=1.01, height_ratios=[1, 1.03])
    top = [fig.add_subplot(gs[0, j]) for j in range(4)]
    ax, bx = fig.add_subplot(gs[1, :2]), fig.add_subplot(gs[1, 2:])
    x, y = projected(case["ego_speed_mps"], case["closing_speed_mps"])
    truth = np.asarray(case["collision"])
    panel_header(top[0], 0, "Cut-in    ·    Decision-Transformer    ·    6D encoded (12 clusters)    ·    First 100 tests", dy=24)
    for j, (a, arm) in enumerate(zip(top, ARMS)):
        name = ARMS[arm]
        idx = np.asarray(case["queries"][arm][:100])
        cov = data["coverage"][name]
        a.set_facecolor("#F6F8FA")
        a.scatter(x, y, color="#D1DBE4", s=1.15, lw=0, rasterized=True)
        a.scatter(x[truth], y[truth], s=5.6, color="#DD7235", lw=0)
        for group, marker, c in [(idx[:20], "s", "#44566B"), (idx[20:], "o", HERO_NAVY)]:
            a.scatter(x[group], y[group], marker=marker, s=12 if marker == "s" else 10.5, edgecolors=c, linewidths=.82,
                      facecolors="none")
        a.set(xlim=(19.15, 34.85), ylim=(-.85, 12.85), xticks=[20, 24, 28, 32], yticks=[0, 4, 8, 12])
        if j == 0:
            a.set_ylabel("Closing speed (m/s)")
        a.text(0, 1.065, name, transform=a.transAxes, fontsize=8.9, weight="bold",
               color=HERO_CRIMSON if arm == "manifold" else INK)
        a.text(.5, -.285, f"{truth[idx].sum()} hits  ·  {sum(cov)}/{len(cov)} clusters",
               transform=a.transAxes, ha="center", fontsize=8.25, weight="bold")
        a.scatter(np.linspace(.07, .93, len(cov)), [-.397]*len(cov), marker="s", s=22,
                  c=[TEAL_ADS if found else "#D5DAE2" for found in cov], lw=.75,
                  edgecolors=[TEAL_ADS if found else "#D5DAE2" for found in cov],
                  transform=a.transAxes, clip_on=False)
    fig.text(.98, .958, "Horizontal axis    Ego speed (m/s)", ha="right", color=INK, fontsize=8.4)
    handles = [
        Line2D([], [], ls="", marker=m, ms=4.5, mec=c, mfc=c if fill else "none", label=label)
        for m, c, fill, label in (
            ("o", "#DD7235", True, "Pool collision"),
            ("s", "#44566B", False, "Tests 1–20"),
            ("o", HERO_NAVY, False, "Tests 21–100"),
            ("s", TEAL_ADS, True, "Cluster found"),
            ("s", "#D5DAE2", True, "Cluster missed"),
        )
    ]
    fig.legend(handles=handles, frameon=False, ncol=5, loc="center", bbox_to_anchor=(.53, .476),
               handlelength=.8, columnspacing=1.35, handletextpad=.38)
    panel_header(ax, 1, "Discovery and cluster coverage")
    ax.set(xlim=(.34, .61), ylim=(75, 89), xticks=[.35, .40, .45, .50, .55, .60],
           yticks=[76, 80, 84, 88], xlabel="Mean AURC ↑", ylabel="Cluster recall at 100 (%) ↑")
    labels = [(.439, 76.15), (.414, 78.7), (.406, 84.85), (.49, 81.2), (.382, 87.6)]
    for (name, (u, v)), (lx, ly), marker, c in zip(data["sparse"].items(), labels,
                                                    "^sDoP", [SLATE_CTRL, PLUM_BO, TEAL_ADS,
                                                               HERO_CRIMSON, OCHRE_ADS]):
        ax.scatter(u, v*100, color=c, marker=marker, s=27, edgecolors="white", lw=.5, zorder=4)
        ax.annotate(name, (u, v*100), xytext=(lx, ly), va="center", fontsize=8.3, color=c,
                    weight="bold", arrowprops=dict(arrowstyle="-", lw=.5, ls=(0, (1.2, 1.6)), color="#7B8794", shrinkA=2, shrinkB=3))
    panel_header(bx, 2, "Acquisition terms    ·    Same run as a")
    steps = np.arange(21, 201)
    bx.plot(steps, data["center"], color=HERO_NAVY, lw=1.1, label="Latent mean")
    bx.plot(steps, data["bonus"], color=HERO_CRIMSON, lw=1.32, label="Exploration bonus")
    style_value_axis(bx)
    bx.set(xlim=(21, 200), xticks=[21, 50, 100, 150, 200], yticks=[-1, 0, 1, 2, 3, 4],
           ylabel="Latent score", xlabel="Target test number")
    bx.legend(loc="upper center", bbox_to_anchor=(.5, -.255), frameon=False, ncol=2,
              columnspacing=1, handletextpad=.35, handlelength=1.5, fontsize=8.25)
    fig.text(.282, .033, "43 sparse tasks across 17 target ADS", fontsize=8.15, color=INK, ha="center")
    return save_manuscript_figure(fig, (*top, ax, bx), data["figure"], data)
