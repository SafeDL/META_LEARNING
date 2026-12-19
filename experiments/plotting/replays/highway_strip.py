"""Wide, annotated HighwayEnv views drawn from sealed trajectory samples."""

import numpy as np

from experiments.plotting.animation import body_vertices
from experiments.plotting.replays.artwork import (
    INK,
    TRAIL_SECONDS,
    add_vehicles,
    paint_map,
    update_vehicles,
)

ROLE_LABELS = {"ego": "Ego", "lead": "Lead", "cut_in": "Cut-in", "guard_front": "Front",
               "guard_rear": "Rear", "intruder": "Intruder", "obstacle": "Obstacle"}


def strip_window(ax, replay, indices):
    start = np.searchsorted(replay.times, replay.times[min(indices)] - TRAIL_SECONDS)
    end = max(indices) + 1
    x_min = min(np.min(poses[start:end, 0] - poses[start:end, 3] / 2) for poses in replay.actors.values())
    x_max = max(np.max(poses[start:end, 0] + poses[start:end, 3] / 2) for poses in replay.actors.values())
    y_min, y_max = replay.surfaces[0][:, 1].min(), replay.surfaces[0][:, 1].max()
    rect = ax.get_position()
    ratio = rect.width * ax.figure.get_figwidth() / (rect.height * ax.figure.get_figheight())
    width = max(x_max - x_min + 10, (y_max - y_min + 7) * ratio)
    x, y = (x_min + x_max) / 2, (y_min + y_max) / 2
    return (x - width / 2, x + width / 2), (y + width / (2 * ratio), y - width / (2 * ratio))


def metric_axes(ax, replay, *, x_label=False):
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.xaxis.set_zorder(17.5)
    ax.yaxis.set_zorder(17.5)
    x0, y0 = replay.actors["ego"][0, :2]
    span = xlim[1] - xlim[0]
    step = 10 if span <= 65 else 20 if span <= 140 else 30
    x_values = np.arange(np.ceil((xlim[0] - x0) / step) * step, xlim[1] - x0, step, dtype=int)
    edges = np.unique([line[0, 1] for line, _, _ in replay.markings])
    lanes = (edges[:-1] + edges[1:]) / 2
    y_values = lanes if len(lanes) > 1 else np.array([edges[0], lanes[0], edges[-1]])
    ax.set_xticks(x0 + x_values, [str(value) for value in x_values])
    ax.set_yticks(y_values, [f"{value - y0:.0f}" for value in y_values])
    ax.set(xlim=xlim, ylim=ylim, ylabel="$y$ (m)")
    if x_label:
        ax.set_xlabel("$x$ (m)")
    for spine in ax.spines.values():
        spine.set(visible=True, color="#616B73", linewidth=.52)
    ax.tick_params(top=False, right=False, direction="out", pad=2)


def draw_highway_strip(ax, replay, index, window, *, x_label=False):
    paint_map(ax, replay)
    # Keep the map, trajectories and collision marker in one raster beneath the editable text.
    ax.set_rasterization_zorder(17)
    ax.axhspan(*window[1], facecolor=ax.get_facecolor(), edgecolor="none", zorder=.1)
    ax.set(xlim=window[0], ylim=window[1])
    metric_axes(ax, replay, x_label=x_label)
    update_vehicles(replay, index, add_vehicles(ax, replay))

    for role, poses in replay.actors.items():
        pose = dict(zip(("x", "y", "heading", "length", "width"), poses[index], strict=True))
        polygon = body_vertices(pose, origin=0)
        below = role == replay.partner
        y = polygon[:, 1].max() if below else polygon[:, 1].min()
        ax.annotate(ROLE_LABELS[role], (pose["x"], y), xytext=(0, -5.3 if below else 5.3),
                    textcoords="offset points", ha="center", va="top" if below else "bottom",
                    fontsize=6.6, color=INK, zorder=18,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": .65})
