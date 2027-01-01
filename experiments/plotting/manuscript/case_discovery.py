"""Link the eight first-contact views in Fig. 4 to their actual discovery trajectories."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.plotting.manuscript import AUDITS_DIR, RESULTS_DIR
from experiments.plotting.manuscript.discovery_data import LABELS
from experiments.plotting.manuscript.discovery_performance import GRAY, STYLES
from experiments.plotting.manuscript.discovery_traces import TRACE_PATH
from experiments.plotting.manuscript.evaluation_tasks import SCENES
from experiments.plotting.manuscript.highway_replays import HIGHWAY_CASES
from experiments.plotting.manuscript.metadrive_replays import CANONICAL_SHOWCASE, _paid_path_for
from experiments.plotting.manuscript.theme import (
    GRID_COLOR,
    HERO_NAVY,
    INK,
    apply_ieee_style,
    panel_header,
    save_manuscript_figure,
)
from experiments.plotting.style import WIDTH, plt
from experiments.storage import read_json, sha256_file

NAME = "case_discovery"
ARMS = ("manifold", "hyperbo", "strict", "random")
GOLD = "#FFBF35"
PREFIX = "#E9EDF1"


def case_data():
    index = AUDITS_DIR / "closed_loop_evaluation_tasks_data.json"
    evidence = read_json(index)
    traces = read_json(TRACE_PATH)
    pairs = [(s["scene"], s["ads_key"]) for s in HIGHWAY_CASES] + list(CANONICAL_SHOWCASE)
    cases = []
    for i, ((scene, key), case) in enumerate(zip(
        pairs, evidence["highway"]["cases"] + evidence["metadrive"]["cases"], strict=True
    )):
        platform = "HighwayEnv" if i < 4 else "MetaDrive"
        row, = [r for r in traces if (r["platform"], r["scene"], r["ads"], r["seed"])
                == (platform, SCENES[scene], case["ads"], case["seed"])]
        receipt = (RESULTS_DIR / "paid/A" / scene / key / "11/result.json.gz"
                   if i < 4 else _paid_path_for(scene, key))
        methods = row["methods"]
        t = case["paid_query"]
        q = read_json(receipt)["result"]["queries"][t - 1]
        if (case["seed"] != 11 or sha256_file(receipt) != methods["manifold"]["sha256"]
                or q["index"] != case["case_index"] or q["query"] != t or not q["feedback"]["collision"]):
            raise ValueError(f"First contact not found at the recorded test for {scene}")
        hits = {}
        for arm in ARMS:
            bits = methods[arm]["collisions"]
            if (len(bits) != (200 if i < 4 else 180) or set(bits) - {"0", "1"}
                    or bits[:20] != methods["manifold"]["collisions"][:20]):
                raise ValueError(f"Invalid paired trace for {scene}")
            hits[arm] = np.cumsum([0, *map(int, bits)]).tolist()
        # The ledger stores the pre-query count. The star is on the post-query step.
        if hits["manifold"][t - 1:t + 1] != [q["hits"], q["hits"] + 1]:
            raise ValueError(f"Discovery marker does not match the ledger for {scene}")
        cases.append(dict(platform=platform, scene=SCENES[scene], ads=case["ads"], seed=case["seed"],
                          gif=case["gif"], case_index=q["index"], paid_query=t, C_tot=row["C_tot"],
                          hits=hits, origins={a: methods[a]["source"] for a in ARMS},
                          hits100={a: v[100] for a, v in hits.items()}))
    return dict(figure=NAME, cases=cases, prefix=20, index_sha256=sha256_file(index),
                traces_sha256=sha256_file(TRACE_PATH), methods={a: LABELS[a] for a in ARMS})


def _panel(ax, case, i):
    left = case["platform"] == "HighwayEnv"
    end, maximum, tick = (200, 200, 50) if left else (180, 120, 30)
    hits, k = case["hits"], case["paid_query"]
    panel_header(ax, i, case["scene"], dy=12)
    ax.annotate(case["ads"], (1, 1), xycoords="axes fraction", xytext=(0, 12),
                textcoords="offset points", ha="right", va="bottom", color=HERO_NAVY, fontsize=8.4)
    ax.set(xlim=(0, end), ylim=(0, maximum * 1.04), xticks=[0, 20, 50, 100, 150, end],
           yticks=np.arange(0, maximum + 1, tick))
    ax.tick_params(length=2.5, pad=2.5)
    ax.grid(axis="y", lw=.48, ls="-", color=GRID_COLOR)
    ax.axvspan(0, 20, color=PREFIX, zorder=-3)
    ax.axvline(100, color="#96A6B4", lw=.7, ls=(0, (3, 2)))
    ax.step(range(21), hits["manifold"][:21], where="post", color=INK, lw=1.1, zorder=5)
    # Dashed portions remain visible even if the curves agree on every query.
    for arm in ("random", "strict", "manifold", "hyperbo"):
        color, ls, lw = STYLES[arm]
        ax.step(range(20, end + 1), hits[arm][20:], where="post", color=color, ls=ls, lw=lw,
                solid_capstyle="round")
    y = hits["manifold"][k]
    ax.plot(k, y, "*", color=GOLD, mec=INK, mew=.58, ms=8.5, zorder=9, clip_on=False)
    label_position = (39, 75) if left else (k - 17, 75 if k == 61 else 105)
    ax.annotate(f"t = {k}", (k, y), xytext=label_position, textcoords="data",
                ha="center", va="center", fontsize=7.9, color=INK,
                arrowprops=dict(arrowstyle="-", lw=.72, color=INK, shrinkB=5, shrinkA=1))
    for x, txt, color, side in (
        (0, f"Case {case['case_index']}   ·   {case['C_tot']:,} pool collisions", GRAY, "left"),
        (1, f"At 100 tests    {hits['manifold'][100]} vs {hits['hyperbo'][100]} hits", INK, "right"),
    ):
        ax.annotate(txt, (x, 1), xycoords="axes fraction", xytext=(0, 1.7), textcoords="offset points",
                    va="bottom", ha=side, color=color, fontsize=7.7, annotation_clip=False)


def draw_case_discovery():
    apply_ieee_style(printed_width_mm=170)
    data = case_data()
    fig, grid = plt.subplots(4, 2, figsize=(WIDTH, 8.05), gridspec_kw={
        "left": .095, "right": .979, "bottom": .126, "top": .90, "wspace": .20, "hspace": .59,
    })
    for col, name in enumerate(("HighwayEnv", "MetaDrive")):
        box = grid[0, col].get_position()
        fig.text(box.x0, .975, name, fontsize=10.6, color=HERO_NAVY, weight="bold", va="center")
        fig.text(box.x1, .975, "Seed 11", fontsize=8.3, color=GRAY, ha="right", va="center")
        fig.add_artist(Line2D([box.x0, box.x1], [.958] * 2, color="#9FB0BF", lw=.75))
        for row in range(4):
            _panel(grid[row, col], data["cases"][4 * col + row], 2 * row + col)
        grid[-1, col].set_xlabel("Target tests, $t$", labelpad=3)
    fig.text(.021, .514, "Cumulative collisions found, $C(t)$ ↑", rotation=90,
             va="center", ha="center", fontsize=9.4)
    handles = [Line2D([], [], color=STYLES[a][0], ls=STYLES[a][1], lw=STYLES[a][2],
                      label=LABELS[a]) for a in ARMS]
    handles.extend([Patch(facecolor=PREFIX, label="Shared prefix"),
                    Line2D([], [], ls="none", marker="*", color=GOLD, mec=INK, mew=.58,
                           ms=8.5, label="Case test (as Fig. 6)")])
    fig.text(.5, .022, "Hit counts at 100 tests compare Ours with HyperBO, in that order.",
             fontsize=7.9, ha="center", color=GRAY)
    return save_manuscript_figure(fig, list(grid.flat), NAME, data, handles, supplement=True,
                                  legend_y=.044, legend_fontsize=7.8, columnspacing=1.35)


if __name__ == "__main__":
    print(draw_case_discovery()[0])
