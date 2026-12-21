"""Metric bird's-eye maps of the archived road and vehicle geometry."""

from itertools import product

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.path import Path

HIGHWAY_SCENES = frozenset(
    ("car_following_braking_onset", "cut_in_onset", "cut_out_rear_gap", "side_encroachment")
)

EGO = "#9B3B48"
TRAFFIC = "#2C4D6E"
OTHER = "#667587"
IMPACT = "#842E3B"
INK = "#1F2937"
TRAIL_SECONDS = 1.55
HIGHWAY_GROUND = "#FFFFFF"
HIGHWAY_ROAD = "#777B7F"
HIGHWAY_EDGE = "#575D62"
HIGHWAY_STRIPE = "#BEC3C6"

# Coordinates are fractions of the recorded length and width around the vehicle centre.
BODY = np.array([[-.50, -.32], [-.43, -.47], [-.30, -.50], [.34, -.50], [.47, -.39],
                 [.50, -.27], [.50, .27], [.47, .39], [.34, .50], [-.30, .50],
                 [-.43, .47], [-.50, .32]])
GLASS = np.array([[-.32, -.25], [-.25, -.36], [.13, -.36], [.30, -.25],
                  [.30, .25], [.13, .36], [-.25, .36], [-.32, .25]])
ROOF = np.array([[-.16, -.27], [.09, -.29], [.14, -.25],
                 [.14, .25], [.09, .29], [-.16, .27]])
HEADLAMPS = np.array([[[.39, side * .40], [.48, side * .28]] for side in (-1, 1)])
STOP_BLOCK = np.array([[-.50, -.50], [.50, -.50], [.50, .50], [-.50, .50]])


def paint_map(ax, replay):
    highway = replay.scene in HIGHWAY_SCENES
    ax.set_facecolor(HIGHWAY_GROUND if highway else "#F5F7F2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.yaxis.set_inverted(highway)
    # PDF QA treats the complete clipped map as artwork and can still inspect all text.
    ax.set_rasterization_zorder(2)
    for spine in ax.spines.values():
        spine.set(color="#BCC4C2", linewidth=.46)
    if replay.sidewalks:
        ax.add_collection(PolyCollection(replay.sidewalks,
                                         facecolors="#DDE4DB", edgecolors="none", zorder=.5))
    ax.add_collection(PolyCollection(replay.surfaces, facecolors=HIGHWAY_ROAD if highway else "#EBEFF1",
                                     edgecolors="none", antialiaseds=False, zorder=0.6))
    for broken, yellow in product((False, True), repeat=2):
        lines = [line for line, b, y in replay.markings if (b, y) == (broken, yellow)]
        if not lines:
            continue
        color = "#AC915A" if yellow else "#9EADB5" if broken else "#758891"
        if highway:
            color = HIGHWAY_STRIPE if broken else HIGHWAY_EDGE
        ax.add_collection(LineCollection(lines, colors=color, linewidths=.39 if broken else .53,
                                         capstyle="butt", joinstyle="round", zorder=1))


def corner_segments(lo, hi, arm):
    corners = []
    for left, bottom in product((True, False), repeat=2):
        x, y = lo[0] if left else hi[0], lo[1] if bottom else hi[1]
        dx, dy = arm * np.array([1 if left else -1, 1 if bottom else -1])
        corners.append([(x + dx, y), (x, y), (x, y + dy)])
    return corners


def vehicle_legend(include_other=True):
    corners = corner_segments((-1, -1), (1, 1), .68)
    event = Path(np.reshape(corners, (-1, 2)), [Path.MOVETO, Path.LINETO, Path.LINETO] * 4)
    handles = [Line2D([], [], lw=0, marker="s", markersize=5, color=EGO, label="Ego ADS"),
               Line2D([], [], lw=0, marker="s", markersize=5, color=TRAFFIC, label="Scenario vehicle"),
               Line2D([], [], lw=.85, color=EGO, alpha=.66, label="Recorded trail"),
               Line2D([], [], lw=0, marker=event, mfc="none", mew=.78, markersize=7, color=IMPACT,
                      label="Native collision")]
    if include_other:
        handles.insert(2, Line2D([], [], lw=0, marker="s", markersize=5, color=OTHER,
                                 label="Other traffic / obstacle"))
    return handles


def add_vehicles(ax, replay):
    highway = replay.scene in HIGHWAY_SCENES
    colors = {"ego": EGO, replay.scenario_actor: TRAFFIC}
    artists = {}
    for name in replay.actors:
        color = colors.get(name, OTHER)
        rgb = np.asarray(to_rgb(color))
        trail = LineCollection([], linewidths=.96 if name == "ego" else .80, zorder=2.1,
                               capstyle="round", joinstyle="round", rasterized=True)
        ax.add_collection(trail)
        casing = Polygon(np.zeros((4, 2)), zorder=2.2, facecolor="white",
                         alpha=.93, edgecolor="white", linewidth=.95, joinstyle="round")
        body = Polygon(np.zeros((4, 2)), facecolor=color,
                       edgecolor="#353E45" if highway else rgb * .65, linewidth=.48 if highway else .39,
                       joinstyle="round")
        glass = Polygon(np.zeros((4, 2)), facecolor="#344A58", edgecolor="none")
        roof = Polygon(np.zeros((4, 2)), facecolor=rgb * .79 + .21, edgecolor="none")
        lamps = LineCollection([], colors="#F5F0D8", linewidths=.46, capstyle="round")
        for patch in (casing, body, glass, roof):
            patch.set_rasterized(True)
            ax.add_patch(patch)
        lamps.set_rasterized(True)
        ax.add_collection(lamps)
        if highway:
            casing.set_visible(False)
        if highway or name == "obstacle":
            for artist in (glass, roof, lamps):
                artist.set_visible(False)
        artists[name] = (trail, casing, body, glass, roof, lamps, rgb)
    outline = LineCollection([], colors="white", linewidths=1.70, capstyle="round", joinstyle="round", zorder=15)
    contact = LineCollection([], colors=IMPACT, linewidths=.71, capstyle="round", joinstyle="round", zorder=16)
    ax.add_collection(outline)
    ax.add_collection(contact)
    return artists, outline, contact


def update_vehicles(replay, index, artwork):
    artists, outline, contact = artwork
    highway = replay.scene in HIGHWAY_SCENES
    starts = np.searchsorted(replay.times, replay.times[index] - TRAIL_SECONDS * np.array([1, .75, .5, .25]))
    ordered = sorted(replay.actors, key=lambda n: replay.actors[n][index, 1])
    footprints = {}
    for i, name in enumerate(ordered):
        pose = replay.actors[name][index]
        x, y, heading, length, width = pose
        trail, casing, body, glass, roof, lamps, color = artists[name]
        c, s = np.cos(heading), np.sin(heading)
        rotation = np.array([[c, s], [-s, c]])

        def footprint(points):
            return (points * [length, width]) @ rotation + [x, y]

        boundary = footprint(STOP_BLOCK if highway or name == "obstacle" else BODY)
        footprints[name] = boundary
        # Continuous nested paths avoid dark joins at every trajectory sample.
        trail.set_segments([replay.actors[name][start:index + 1, :2] for start in starts])
        peak = .80 if name == "ego" else .70 if name == replay.scenario_actor else .58
        base = .16
        overlay = 1 - ((1 - peak) / (1 - base)) ** (1 / 3)
        trail.set_color([(*color, opacity) for opacity in (base, overlay, overlay, overlay)])
        casing.set_xy(boundary)
        zorder = 3.0 + i
        body.set_xy(boundary)
        glass.set_xy(footprint(GLASS))
        roof.set_xy(footprint(ROOF))
        lamps.set_segments(footprint(HEADLAMPS))
        for level, artist in enumerate((body, glass, roof, lamps)):
            artist.set_zorder(zorder + .13 * level)
    corners = []
    if index >= replay.collision:
        pair = np.concatenate((footprints["ego"], footprints[replay.partner]))
        lo, hi = pair.min(axis=0) - .92, pair.max(axis=0) + .92
        corners = corner_segments(lo, hi, np.clip(.23 * (hi - lo), 1.0, 1.8))
    outline.set_segments(corners)
    contact.set_segments(corners)
