"""Paired changes in ranking and prediction across the 74 wide-domain tasks."""

from collections import defaultdict

import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

from experiments.low_rate.paired import effect
from experiments.plotting.manuscript import AUDITS_DIR
from experiments.plotting.manuscript.discovery_traces import TRACE_PATH
from experiments.plotting.manuscript.evaluation_tasks import SEEDS
from experiments.plotting.manuscript.theme import (
    HERO_CRIMSON,
    HERO_NAVY,
    INK,
    SLATE_CTRL,
    TEAL_ADS,
    apply_ieee_style,
    format_count,
    panel_header,
    save_manuscript_figure,
)
from experiments.plotting.style import WIDTH, plt
from experiments.storage import read_json, sha256_file

NAME = "feedback_transfer"
EVIDENCE = AUDITS_DIR / "feedback_evidence.json"
GAIN, LOSS, SAME = "#7197AB", "#BF6627", "#50586B"


def _summary(tasks):
    by_ads = defaultdict(list)
    for t in tasks:
        by_ads[t["ads"]].append(t["values"])
    blocks = np.array([np.mean(by_ads[k], axis=0) for k in sorted(by_ads)])
    task_values = np.array([t["values"] for t in tasks])
    out = {}
    for j, key in enumerate(("initial", "prediction", "ranking")):
        change = task_values[:, j, 1] - task_values[:, j, 0]
        better = -change if key == "prediction" else change
        avg = blocks[:, j, :].mean(axis=0)
        diff = effect([(b-a, 1) for a, b in blocks[:, j, :]])
        out[key] = dict(means=avg.tolist(), gain_tie_loss=[
            int((better > 1e-12).sum()), int((np.abs(better) <= 1e-12).sum()), int((better < -1e-12).sum())
        ], change=diff)
    return out


def feedback_data():
    evidence = read_json(EVIDENCE)
    if evidence["traces_sha256"] != sha256_file(TRACE_PATH) or evidence["feedback"] != [0, 20]:
        raise ValueError("Feedback evidence does not match the current queries")
    groups = defaultdict(list)
    for row in evidence["rows"]:
        groups[row["platform"], row["scene"], row["ads"]].append(row)
    tasks = []
    for (platform, scene, ads), rows in groups.items():
        if sorted(r["seed"] for r in rows) != SEEDS:
            raise ValueError(f"Incomplete matched observations in {scene}/{ads}")
        sparse, = {r["sparse"] for r in rows}
        pairs = [[[r["expected_random_top20"], r["before"]["top20"]],
                  [r["before"]["nll"], r["after"]["nll"]],
                  [r["before"]["top20"], r["after"]["top20"]]] for r in rows]
        tasks.append(dict(platform=platform, scene=scene, ads=ads, sparse=sparse,
                          values=np.mean(pairs, axis=0).tolist()))
    sparse = [t for t in tasks if t["sparse"]]
    if (len(tasks), len(sparse)) != (74, 43):
        raise ValueError("Unexpected cohort")
    ceiling = sum(t["values"][2] == [20, 20] for t in tasks)
    return dict(figure=NAME, source=EVIDENCE.name, sha256=sha256_file(EVIDENCE),
                panels=["Random expectation vs prior Top20", "NLL at 0 vs 20", "Top20 at 0 vs 20"],
                holdout={"HighwayEnv": 1800, "MetaDrive": 1100}, ceiling=ceiling,
                aggregation="Five seeds per task, then scenarios per ADS, then equal weights across ADS.",
                interval="Right minus left. Paired ADS bootstrap, 10000 draws, seed 202.",
                tasks=tasks, all_tasks=_summary(tasks), sparse_tasks=_summary(sparse))


def _paired(ax, j, data, key, title):
    nll = key == "prediction"
    panel_header(ax, j, title, dy=19)
    info = data["all_tasks"][key]
    win, tie, loss = info["gain_tie_loss"]
    note = (f"{win} above random  ·  {loss} below" if j == 0 else
            f"Lower NLL in {win} of {len(data['tasks'])} tasks" if nll else f"{win} better  ·  {tie} tied  ·  {loss} worse")
    ax.annotate(note, (0, 1), xycoords="axes fraction", xytext=(0, 5.5),
                textcoords="offset points", color=SLATE_CTRL, fontsize=7.9, annotation_clip=False)
    ax.set(xlim=(-.49, 1.49), ylim=(0, 1.25 if nll else 21),
           yticks=np.arange(0, 1.21, .3) if nll else [0, 5, 10, 15, 20])
    ax.set_ylabel("Held-out NLL ↓" if nll else "Collisions in top 20 ↑", labelpad=3)
    ax.set_xticks([0, 1], ["Random", "0 tests"] if j == 0 else ["0 tests", "20 tests"])
    ax.tick_params(length=2.5, pad=3)
    ax.grid(False)
    v = np.asarray([t["values"][j] for t in data["tasks"]])
    for a, b in v:
        improvement = (a - b) if nll else (b - a)
        col = SAME if abs(improvement) < 1e-12 else GAIN if improvement > 0 else LOSS
        ax.plot([0, 1], [a, b], color=col, alpha=.53 if col == GAIN else .83,
                lw=.62 if col == GAIN else .82, zorder=1 if col == GAIN else 2)
    colors = (TEAL_ADS, HERO_NAVY) if j == 0 else (HERO_NAVY, HERO_CRIMSON)
    for x, (mean, col) in enumerate(zip(info["means"], colors)):
        points = v[:, x]
        y = np.linspace(points.min(), points.max(), 200)
        density = gaussian_kde(points)(y)
        side = 2*x - 1
        start = x + side*.08
        end = start + side*.365*density/density.max()
        ax.fill_betweenx(y, start, end, fc=col, alpha=.15, lw=0)
        ax.plot(end, y, lw=.65, color=col)
        ax.scatter(np.full(len(v), x), points, s=9.5, color=col, lw=.26,
                   edgecolors="white", zorder=3)
        ax.plot(x, mean, "D", ms=6.1, color=col, mec="white", mew=.7, zorder=6)
        value = f"{mean:.4f}" if nll else format_count(mean)
        ax.annotate(value, (x, 0), xycoords=ax.get_xaxis_transform(), xytext=(0, -20.5),
                    textcoords="offset points", ha="center", va="center", color=col,
                    weight="bold", fontsize=9.3, annotation_clip=False)
    ax.plot([0, 1], info["means"], color="white", lw=3.25, zorder=4)
    ax.plot([0, 1], info["means"], color=INK, lw=1.8, zorder=5)


def draw_feedback_transfer():
    data = feedback_data()
    apply_ieee_style(printed_width_mm=170)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.72), gridspec_kw={
        "left": .075, "right": .988, "top": .852, "bottom": .312, "wspace": .38,
    })
    for i, (key, title) in enumerate(zip(data["all_tasks"], (
        "Initial ranking", "Probability prediction", "Updated ranking"
    ), strict=True)):
        _paired(axes[i], i, data, key, title)
    handles = [Line2D([], [], lw=1.75, color=INK, marker="D", ms=4.8,
                      label="Mean across 20 ADS")]
    handles.extend(Line2D([], [], lw=1.2, color=c, label=k) for c, k in (
        (GAIN, "Improved"), (SAME, "Unchanged"), (LOSS, "Worsened")))
    fig.text(.5, .066, "Thin lines link task means over five seeds. Random denotes the expected count under uniform sampling.",
             ha="center", fontsize=7.85, color=INK)
    fig.text(.5, .026, f"All {data['ceiling']} tied tasks in c reached 20 out of 20 both before and after feedback.",
             ha="center", fontsize=7.85, color=INK)
    return save_manuscript_figure(fig, axes, NAME, data, handles, supplement=True, legend_y=.103,
                                  columnspacing=1.9, legend_fontsize=8.1, handlelength=2.1)


if __name__ == "__main__":
    print(draw_feedback_transfer()[0])
