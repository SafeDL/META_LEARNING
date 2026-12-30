"""Fig. 5. Limited-budget collision discovery and equal-time trade-offs."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation

from experiments.plotting.manuscript.discovery_data import SHARED_TIMES, STATISTICS
from experiments.plotting.manuscript.discovery_traces import TRACE_PATH
from experiments.plotting.manuscript.theme import (
    GRID_COLOR,
    HERO_NAVY,
    INK,
    ZERO_COLOR,
    apply_ieee_style,
    format_count,
    panel_header,
    save_manuscript_figure,
    style_value_axis,
)
from experiments.plotting.style import WIDTH, plt
from experiments.storage import read_json, sha256_file

RED = "#C22535"
BLUE = "#16588A"
TEAL = "#087B72"
OCHRE = "#B36A18"
GRAY = "#616D7B"
STYLES = {
    "manifold": (RED, "-", 1.45),
    "hyperbo": (BLUE, (0, (5, 2)), 1.14),
    "atslg": (OCHRE, (0, (2.2, 1.0)), 1.0),
    "pooled": (TEAL, (0, (4.6, 1.5, 1.0, 1.5)), 1.03),
    "strict": ("#7F5994", (0, (1, 1.4)), 1.15),
    "random": (GRAY, (0, (5, 2, 1, 2, 1, 2)), 1.0),
}
SHORT = {"Huang-BO-RF": "Huang-\nBO-RF", "Standardized Pooled GP": "Pooled\nGP",
         "Strict Target-only GP": "Strict\nTarget-only"}


def _readout(ax, methods, ticks):
    """Use the curve's own x transform. The values below the ticks are counts."""
    transform = ax.get_xaxis_transform()
    ours = np.array(methods["manifold"]["hits"])
    ref = np.array(methods["hyperbo"]["hits"])
    for offset, name, values, color in (
        (-21, "Ours", ours, RED), (-31, "HyperBO", ref, BLUE), (-42, "Δ hits", ours - ref, INK)
    ):
        weight = "bold" if name == "Δ hits" else "normal"
        labels = [(t, format_count(values[t], signed=name == "Δ hits")) for t in ticks]
        for pos, text in [(0, name), *labels]:
            ax.annotate(text, xy=(pos, 0), xycoords=transform,
                        xytext=(-2 if pos == 0 else 0, offset), textcoords="offset points",
                        ha="right" if pos == 0 else "center", va="center", annotation_clip=False,
                        fontsize=7.3, fontweight=weight, color=color)
    for offset in (-15.5, -36.5):
        shifted = transform + ScaledTranslation(0, offset / 72, ax.figure.dpi_scale_trans)
        ax.plot([0, ticks[-1]], [0, 0], transform=shifted, lw=.5, color="#BBC8D3", clip_on=False)


def _discovery(ax, index, name, data, prefix):
    methods, end = data["methods"], data["budget"]
    ticks = [*SHARED_TIMES, end]
    panel_header(ax, index, name)
    ax.annotate(f'{data["tasks"]} tasks  ·  {data["n_ads"]} ADS', (1, 1), xycoords="axes fraction",
                xytext=(0, 5.5), textcoords="offset points", ha="right", va="bottom",
                fontsize=7.5, color=GRAY)
    ax.set_xlim(0, end)
    ax.set_xticks([0, *ticks])
    step = .1 if name == "HighwayEnv" else .2
    ax.set_ylim(0, 5.25 * step)
    ax.set_yticks(np.arange(6) * step)
    ax.set_ylabel("Cumulative collision recall, $R(t)$ ↑")
    ax.set_xlabel("Target tests, $t$", labelpad=37)
    for y in ax.get_yticks()[1:]:
        ax.hlines(y, prefix, end, lw=.45, color=GRID_COLOR, ls=(0, (2, 2)), zorder=-1)
    ax.axvspan(0, prefix, facecolor="#E9EDF1", zorder=-2)
    ax.axvline(prefix, color="#929EAB", lw=.65, ls=(0, (3, 2)))
    ax.text(prefix / 2, .62, "Shared random tests", transform=ax.get_xaxis_transform(),
            rotation=90, ha="center", va="center", fontsize=7.1, color=ZERO_COLOR)
    for t in ticks[1:-1]:
        ax.axvline(t, lw=.45, color=GRID_COLOR, ls=(0, (2, 2)), zorder=-1)
    for j, (arm, (color, ls, lw)) in enumerate(STYLES.items()):
        y = methods[arm]["recall"]
        ax.plot(range(prefix, end + 1), y[prefix:], color=color, ls=ls, lw=lw,
                zorder=10-j, solid_capstyle="round")
    ax.plot(range(prefix + 1), methods["manifold"]["recall"][:prefix + 1],
            color=INK, lw=1.15, zorder=11)
    for arm, marker, color in (("manifold", "o", RED), ("hyperbo", "s", BLUE)):
        # At t=50 the two HighwayEnv markers would overlap. Keep both full lines.
        nodes = ticks[2:] if index == 0 and arm == "hyperbo" else ticks[1:]
        ax.plot(nodes, [methods[arm]["recall"][i] for i in nodes], marker=marker,
                color=color, ms=3.0, mec="white", mew=.38, ls="none", clip_on=False, zorder=12)
    _readout(ax, methods, ticks)


def _interval(ax, x, point, color, marker, hollow=False):
    mu = point["estimate"]
    ax.errorbar(x, mu, yerr=[[mu - point["ci_lo"]], [point["ci_hi"] - mu]],
                fmt=marker, ms=4.6, mfc="white" if hollow else color, mec=color,
                mew=.95, color=color, elinewidth=.95, capsize=2.5, zorder=4)


def _gains(ax, rows):
    panel_header(ax, 2, "AURC gain (Ours − baseline)")
    ax.set_xlim(-.55, len(rows) - .45)
    ax.set_xticks(range(len(rows)), [SHORT.get(r["method"], r["method"]) for r in rows])
    ax.set_ylim(0, 11.25)
    ax.set_yticks(range(0, 11, 2))
    ax.set_ylabel("AURC gain (percentage points) ↑")
    style_value_axis(ax, zero_line=False)
    for i, row in enumerate(rows):
        _interval(ax, i - .135, row["all"], HERO_NAVY, "o")
        _interval(ax, i + .135, row["sparse"], OCHRE, "D", hollow=True)
    ax.legend(handles=[
        Line2D([], [], color=HERO_NAVY, ls="none", marker="o", ms=4.6, label="All tasks (74)"),
        Line2D([], [], color=OCHRE, ls="none", marker="D", ms=4.6, mfc="white",
               label="Budget-sparse tasks (43)"),
    ], loc="upper center", bbox_to_anchor=(.5, -.225), ncol=2, frameon=False,
        handlelength=1, handletextpad=.4, columnspacing=1.4, borderaxespad=0)


def _time(ax, rows):
    panel_header(ax, 3, "Equal-time gain (Ours − HyperBO)")
    ax.set_xlim(-.5, 4.5)
    ax.set_xticks(range(5), ["Measured", *(r["cost"] + " s" for r in rows[1:])])
    ax.set_ylim(-23, 8.5)
    ax.set_yticks(range(-20, 6, 5))
    ax.set_ylabel("Additional collisions found ↑")
    ax.axhline(0, color=ZERO_COLOR, lw=.72, zorder=1)
    for y in (-5, -10, -15):
        ax.axhline(y, color=GRID_COLOR, lw=.45, ls=(0, (2, 2)), zorder=-1)
    ax.axvspan(-.5, .5, facecolor="#F0F3F6", zorder=-2)
    ax.axvline(.5, color="#A2AEBB", ls=(0, (3, 2)), lw=.6, zorder=1)
    for i, r in enumerate(rows):
        measured = r["cost"] == "measured"
        color = HERO_NAVY if measured else TEAL
        _interval(ax, i, r, color, "s" if measured else "o", hollow=not measured)
        up = r["estimate"] >= 0
        ax.annotate(format_count(r["estimate"], signed=True), (i, r["ci_hi" if up else "ci_lo"]),
                    xytext=(0, 3.8 if up else -3.8), textcoords="offset points",
                    ha="center", va="bottom" if up else "top",
                    color=color, fontsize=7.5, fontweight="bold")
    shifted = ax.get_xaxis_transform() + ScaledTranslation(0, -17 / 72, ax.figure.dpi_scale_trans)
    ax.plot([.65, 4.35], [0, 0], transform=shifted, lw=.6, color=TEAL, clip_on=False)
    ax.annotate("Assumed simulation time per test", (2.5, 0), xycoords=ax.get_xaxis_transform(),
                xytext=(0, -30), textcoords="offset points", ha="center", va="center",
                color=TEAL, fontsize=7.7)


def draw_discovery_and_efficiency():
    apply_ieee_style()
    data = read_json(STATISTICS)
    if data["traces_sha256"] != sha256_file(TRACE_PATH):
        raise ValueError("Traces changed. Regenerate discovery_data before plotting.")
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.98), dpi=300,
                             gridspec_kw={"height_ratios": [1.17, 1]})
    fig.subplots_adjust(left=.075, right=.971, top=.950, bottom=.136, wspace=.238, hspace=.83)
    a, b, c, d = axes.flat
    for i, (ax, name) in enumerate(zip((a, b), ("HighwayEnv", "MetaDrive"), strict=True)):
        _discovery(ax, i, name, data["curves"][name], data["shared_random"])
    _gains(c, data["aurc_gain_pp"])
    _time(d, data["equal_time_hits"])
    methods = data["curves"]["HighwayEnv"]["methods"]
    markers = {"manifold": "o", "hyperbo": "s"}
    handles = [Line2D([], [], color=color, lw=lw, ls=ls, label=methods[arm]["method"],
                      marker=markers.get(arm, "none"), ms=3.2, mec="white", mew=.38)
               for arm, (color, ls, lw) in STYLES.items()]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .467), frameon=False, ncol=6,
               fontsize=7.4, columnspacing=1.22, handletextpad=.5, handlelength=2.35)
    fig.text(.5, .016, "Whiskers show 95% confidence intervals from paired bootstrap resampling of ADS.",
             ha="center", va="bottom", fontsize=7.3, color=ZERO_COLOR)
    source = {k: data[k] for k in ("figure", "title", "curves", "aurc_gain_pp", "equal_time_hits",
                                   "definition", "aggregation", "uncertainty", "timing", "contrast",
                                   "sparse", "shared_random", "sources", "traces_sha256")}
    source["statistics_sha256"] = sha256_file(STATISTICS)
    source["readout_tests"] = {name: [*SHARED_TIMES, row["budget"]]
                               for name, row in data["curves"].items()}
    return save_manuscript_figure(fig, list(axes.flat), data["figure"], source)


if __name__ == "__main__":
    print(draw_discovery_and_efficiency()[0])
