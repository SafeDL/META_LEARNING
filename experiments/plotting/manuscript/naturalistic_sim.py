"""Four-domain MetaDrive collision frames, synchronized BEV and paid discovery recall."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.plotting.manuscript.metadrive_replays import _plot_view, _scale_bar
from experiments.plotting.manuscript.theme import (
    ACCENT_GOLD,
    CARD_EDGE,
    INK,
    METHOD_STYLE,
    SLATE_CTRL,
    apply_ieee_style,
    panel_header,
    save_manuscript_figure,
    style_value_axis,
)
from experiments.plotting.replays.artwork import (
    add_vehicles,
    paint_map,
    update_vehicles,
    vehicle_legend,
)
from experiments.plotting.style import WIDTH, plt

ARMS = ("manifold", "hyperbo", "huang_bo_rf", "random")
PREFIX_FILL = "#E9EFF5"


def _chase_view(ax, rgb):
    """Crop the sensor's field of view to the panel without stretching the cars."""
    h, w = rgb.shape[:2]
    ratio = ax.bbox.width / ax.bbox.height
    span_x, span_y = min(w, h * ratio), min(h, w / ratio)
    ax.imshow(rgb, origin="upper", extent=(0, w, 0, h), aspect="auto", interpolation="antialiased")
    ax.set(xticks=[], yticks=[], xlim=((w - span_x) / 2, (w + span_x) / 2),
           ylim=((h - span_y) / 2, (h + span_y) / 2))
    for spine in ax.spines.values():
        spine.set(color=CARD_EDGE, linewidth=0.5)


def _impact_view(ax, replay):
    paint_map(ax, replay)
    positions = np.stack([a[replay.collision, :2] for a in replay.actors.values()])
    center = (positions.min(axis=0) + positions.max(axis=0)) / 2
    # Include the conflict geometry as well as the three full vehicle footprints.
    topology = replay.source["map"]
    width = {"SSSS": 36, "SrS": 40, "SX": 67, "O": 53}[topology]
    if topology == "SX":
        center[1] = 8.75  # Midline of the six 3.5 m lanes in the native crossing.
    _plot_view(ax, center, width)
    update_vehicles(replay, replay.collision, add_vehicles(ax, replay))
    _scale_bar(ax, width)


def _recall_panel(ax, replay, prefix):
    """A step counts only when the matching paid query has returned a collision."""
    ax.axvspan(1, prefix, facecolor=PREFIX_FILL, zorder=0)
    ax.axvline(prefix, color=SLATE_CTRL, lw=0.6, ls=":", zorder=1)
    lines = []
    for arm in ARMS:
        style = METHOD_STYLE[arm]
        label = style["label"]
        values = replay.curves[label]
        ks = np.arange(1, len(values) + 1)
        line, = ax.step(ks, values, where="post", label=label, ls=style["ls"],
                        lw=1.45 if arm == "manifold" else 1.15,
                        color=style["color"], zorder=style["zorder"] + 1)
        lines.append(line)
    k = replay.source["paid_query"]
    ax.scatter([k], [replay.curves["Ours"][k - 1]], marker="*", s=55,
               color=ACCENT_GOLD, edgecolor=INK, linewidth=0.42, zorder=9)
    style_value_axis(ax, zero_line=False)
    ax.set(xlim=(1, len(ks)), ylim=(-0.035, 1.07), xticks=[20, 60, 100, 140, 180], yticks=[0, .25, .5, .75, 1])
    ax.set_xlabel("Paid queries K", fontsize=7.2, labelpad=1.2)
    ax.set_ylabel("R(K)", fontsize=7.6, labelpad=1.7)
    ax.tick_params(labelsize=6.6, pad=2.0)
    return lines


def render_naturalistic_simulator_figure(rows, prefix):
    """Draw the exact contact tick used by each GIF and the same task's seed-specific recall."""
    apply_ieee_style()
    fig, grid = plt.subplots(4, 3, figsize=(WIDTH, 6.90), gridspec_kw={
        "left": .022, "right": .978, "top": .919, "bottom": .125, "wspace": .235, "hspace": .495,
    })
    for ax, header in zip(grid[0], ("MetaDrive 3D chase camera", "Bird’s-eye view at impact",
                                    f"Closed-loop recall · seed {rows[0][0].source['seed']}")):
        fig.text(ax.get_position().x0, .981, header, fontsize=8.3, color=INK, fontweight="bold", va="top")

    cases = []
    for i, ((replay, rgb), (front, plan, recall)) in enumerate(zip(rows, grid, strict=True)):
        meta = replay.source
        dataset, scenario = meta["scene"].split(" ", 1)
        panel_header(front, 3 * i, f"{dataset} → {meta['map']} · {scenario}", dy=4.0)
        panel_header(plan, 3 * i + 1, f"{meta['ads']} · t = {meta['collision_time_s']:.1f} s", dy=4.0)
        panel_header(recall, 3 * i + 2, f"Case {meta['case_index']} · K = {meta['paid_query']}", dy=4.0)
        _chase_view(front, rgb)
        _impact_view(plan, replay)
        lines = _recall_panel(recall, replay, prefix)
        cases.append({**meta, "pool_collisions": replay.total_collisions, "R(K)": replay.curves})

    vehicles = vehicle_legend()
    vehicles[1].set_label("Colliding vehicle")
    vehicles[2].set_label("Background traffic")
    fig.legend(handles=vehicles, loc="lower center", bbox_to_anchor=(.5, .043),
               frameon=False, fontsize=7, ncol=5, columnspacing=1.35, handletextpad=.42)
    handles = [
        *lines,
        Patch(facecolor=PREFIX_FILL, edgecolor=CARD_EDGE, label=f"Shared prefix (K ≤ {prefix})"),
        Line2D([], [], marker="*", ms=7.5, ls="none", color=ACCENT_GOLD, mec=INK, mew=.42, label="Case discovery"),
    ]
    source = {
        "figure": "naturalistic_simulator_executions", "platform": "MetaDrive 3D",
        "prefix": prefix, "K": list(range(1, len(cases[0]["R(K)"]["Ours"]) + 1)), "cases": cases,
    }
    return save_manuscript_figure(
        fig, list(grid.flat), "naturalistic_simulator_executions", source, handles,
        supplement=True,
        ncol=6, legend_y=.011, legend_fontsize=7.0, columnspacing=1.15, handlelength=2.15,
    )
