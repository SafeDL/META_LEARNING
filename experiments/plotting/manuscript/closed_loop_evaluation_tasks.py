"""Closed-Loop Testing Environments and Cross-System Evaluation Tasks (Fig. 4)."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.path import Path
from matplotlib.ticker import NullLocator

from experiments.plotting import PNG_DPI
from experiments.plotting.manuscript import AUDITS_DIR
from experiments.plotting.manuscript import highway_replays as highway
from experiments.plotting.manuscript import metadrive_replays as md
from experiments.plotting.manuscript.evaluation_tasks import SCENES, SEEDS, evaluation_tasks
from experiments.plotting.manuscript.theme import INK, apply_ieee_style, save_manuscript_figure
from experiments.plotting.replays.artwork import IMPACT, corner_segments
from experiments.plotting.style import WIDTH, plt
from experiments.storage import read_json, sha256_file

NAME = "closed_loop_evaluation_tasks"
TITLE = "Closed-Loop Testing Environments and Cross-System Evaluation Tasks"
# Use the native viewport pixel grid to preserve the native view pairs at 1:1.
W, H = round(WIDTH * PNG_DPI), 2270
LEFT, RIGHT = 44, W - 44
NAVY, MUTED, RULE = "#162F49", "#43586D", "#A5B7C5"
MARKERS = {
    "Rule-based": ("s", "#16796D"),
    "Planning": ("^", "#CB6B1A"),
    "Tree search": ("D", "#8055A3"),
    "Learning": ("o", "#285E96"),
}


def _text(fig, x, y, label, size=8, *, align="left", color=INK, bold=False):
    return fig.text(x / W, 1 - y / H, label, fontsize=size, color=color, ha=align, va="center",
                    fontweight="bold" if bold else "normal")


def _heading(fig, y, tag, title, note):
    _text(fig, LEFT, y, tag, 11.5, color=NAVY, bold=True)
    _text(fig, LEFT + 54, y, title, 10.5, color=NAVY, bold=True)
    _text(fig, RIGHT, y, note, 8.3, align="right", color=MUTED)
    fig.add_artist(Line2D([LEFT / W, RIGHT / W], [1 - (y + 33) / H] * 2,
                          transform=fig.transFigure, color=RULE, lw=.65))


def _platform_note(tasks, platform):
    group = [t for t in tasks if t["platform"] == platform]
    n_ads = len({t["ads"] for t in group})
    pool, = {t["pool_size"] for t in group}
    budget, = {t["T"] for t in group}
    return f"{n_ads} target ADS     {len(group)} tasks     {pool:,} cases per pool     $T = {budget}$"


def _cut_in(fig, ax, replay, spec):
    raw = read_json(spec["exec_dir"] / f"{spec['case_index']:06d}.json.gz")
    params = raw["scenario"]["parameters"]
    gap, closing, duration = (params[k] for k in ("gap_m", "closing_speed_mps", "lateral_duration_s"))
    ego, other = (replay.actors[k][0] for k in ("ego", replay.partner))
    front, rear = ego[0] + ego[3] / 2, other[0] - other[3] / 2
    speeds = {a["actor_id"]: a["speed"] for a in raw["trajectory"][0]["actors"]}
    if not np.allclose([rear - front, speeds["ego"] - speeds[replay.partner]], [gap, closing]):
        raise ValueError("Cut-in parameters disagree with the initial vehicle states")
    # Outlines mark initial footprints. The gap is bumper to bumper, not centre to centre.
    for pose, paint in ((ego, highway.EGO), (other, highway.PARTNER)):
        x, y, _, length, width = pose
        ax.add_patch(Rectangle((x - length / 2, y - width / 2), length, width,
                               edgecolor=paint[1], fc="none", ls="--", lw=.7, zorder=5))
    ax.plot([front, rear], [2, 2], marker="|", ms=3.6, mew=.7, color=NAVY, lw=.65, zorder=6)
    ax.text((front + rear) / 2, .28, r"$g_0$", color=NAVY, fontsize=8.3, ha="center", va="center")
    label = (rf"Initial gap $g_0 = {gap}$ m      $\Delta v = {closing}$ m/s"
             rf"      $t_{{\mathrm{{lat}}}} = {duration:.2f}$ s")
    _text(fig, RIGHT, 378, label, 8, align="right")
    return dict(gap_m=gap, closing_speed_mps=closing, lateral_duration_s=duration)


def _highway(fig):
    # Equal metric spans and equal plot rectangles even where the road has only one lane.
    width, gap = 1012, 48
    h = width * 12.7 / highway.SPAN
    grid = fig.add_gridspec(2, 2, left=LEFT / W, right=RIGHT / W, top=1 - 159 / H,
                            bottom=1 - (462 + h) / H, wspace=gap / width, hspace=303 / h - 1)
    cases = []
    for i, spec in enumerate(highway.HIGHWAY_CASES):
        replay, meta = highway._load_highway_replay(spec)
        row, col = divmod(i, 2)
        x, y = LEFT + col * (width + gap), 159 + row * 303
        ax = fig.add_subplot(grid[row, col], label=f"a{i+1}")
        tick = replay.collision
        highway._road(ax, replay, tick, replay.actors["ego"][tick, 0], highway.SPAN)
        mid = sum(replay.y_bounds) / 2
        ax.set_ylim(mid + 6.35, mid - 6.35)
        # The extra height above the two-lane roads belongs to the common metric viewport.
        label_y = y - 33 + row * 17
        _text(fig, x, label_y, SCENES[spec["scene"]], 8.8, bold=True, color=NAVY)
        _text(fig, x + width, label_y, f"{meta['ads']}    {meta['collision_time_s']:.2f} s",
              8, align="right", color=MUTED)
        for actor, paint in (("ego", highway.EGO), (replay.partner, highway.PARTNER)):
            path = replay.actors[actor]
            k = max(1, tick - (16 if actor == "ego" and i in (0, 2) else 12))
            # Direction follows the measured displacement, including the lateral component.
            dx, dy = path[k, :2] - path[k - 1, :2]
            angle = np.degrees(np.arctan2(-dy, dx))
            ax.plot(*path[k, :2], marker=(3, 0, angle - 90), ms=4.6,
                    color=paint[0], mew=0, zorder=4)
        if i == 0:
            left = LEFT / W
            highway._bar(fig, left, 1 - 337 / H, width / W * 10 / highway.SPAN, "10 m")
            _text(fig, x + width, 337, "Trails show up to 1 s before contact", 7.7,
                  align="right", color=MUTED)
        if i == 1:
            meta["initial_conditions"] = _cut_in(fig, ax, replay, spec)
        cases.append(meta)
    return cases


def _metadrive(fig):
    """Use the locked replay viewports, including their original metric bars."""
    catalog = read_json(AUDITS_DIR / "metadrive_replay_catalog.json")
    cases = []
    with np.load(md.CONTACT_VIEWS) as bundle:
        pairs = {k: bundle[k] for k in bundle.files}
    width, height = 488, 295
    # Avoid Agg rounding 295.0000000000001 up to 296 pixels and resampling the second row.
    eps = .001
    grid = fig.add_gridspec(2, 4, left=(LEFT + eps) / W, right=(RIGHT - eps) / W, top=1 - (810 + eps) / H,
                            bottom=1 - (810 + 2 * height + 10 - eps) / H,
                            wspace=40 / width, hspace=10 / height)
    for col, (scene, key) in enumerate(md.CANONICAL_SHOWCASE):
        _, record = md._select_task_case(scene, key)
        if record not in catalog["tasks"]:
            raise ValueError(f"Native record disagrees with the replay catalog for {scene}")
        pair = pairs[md.view_key(record)]
        if pair.shape != (2, height, width, 4) or pair.dtype != np.uint8:
            raise ValueError(f"Unexpected view pair for {scene}")
        case = dict(record, view_key=md.view_key(record))
        cases.append(case)
        center = LEFT + width / 2 + col * (width + 40)
        _text(fig, center, 746, SCENES[scene], 8.5, align="center", color=NAVY, bold=True)
        _text(fig, center, 785, f"{case['ads']}    {case['collision_time_s']:.1f} s",
              7.6, align="center", color=MUTED)
        for row, frame in enumerate(pair):
            ax = fig.add_subplot(grid[row, col], label=f"b{col+1}_{row+1}")
            ax.imshow(frame, interpolation="none", aspect="auto")
            ax.set_axis_off()
    return dict(views=md.CONTACT_VIEWS.name, sha256=sha256_file(md.CONTACT_VIEWS), cases=cases)


def _vehicle_key(fig):
    event = Path(np.reshape(corner_segments((-1, -1), (1, 1), .68), (-1, 2)),
                 [Path.MOVETO, Path.LINETO, Path.LINETO] * 4)
    handles = [
        Line2D([], [], lw=0, marker="s", color=paint, ms=5.7, label=label)
        for label, paint in (("Ego ADS", md.EGO), ("Collision partner", md.TRAFFIC),
                             ("Other traffic or obstacle", md.OTHER))
    ]
    handles += [Line2D([], [], lw=0, marker=event, mfc="none", mec=IMPACT, ms=7,
                       mew=.95, label="First contact")]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, 1 - 1450 / H), frameon=False,
               ncol=4, fontsize=7.9, handlelength=1.1, handletextpad=.4, columnspacing=2.1)



def _swarm(ax, group, center):
    """Pack markers only along x, retaining even exactly tied native counts."""
    scale = ax.figure.dpi / 72
    radius = 3.15 * scale
    offset = [0] + [sign * i * radius for i in range(1, 18) for sign in (-1, 1)]
    occupied = []
    ordered = sorted(group, key=lambda t: (t["ratio"], t["ads"]))
    for task in ordered:
        x0, y = ax.transData.transform((center, task["ratio"]))
        dx = next(d for d in offset if all(np.hypot(d - u, y - v) >= 2 * radius - 1e-6
                                           for u, v in occupied))
        x = ax.transData.inverted().transform((x0 + dx, y))[0]
        if abs(x - center) > .45:
            raise ValueError(f"Scatter points exceed the width for {task['scene']}")
        occupied.append((dx, y))
        marker, color = MARKERS[task["paradigm"]]
        ax.plot(x, task["ratio"], marker=marker, ms=5.9 if marker == "^" else 5.1,
                ls="none", mfc=color, mec="white", mew=.45, zorder=4)
        # Identify the two ends of the same scenario illustrated by the initial gap in a.
        if task["scene"] == "Cut-in" and task in (ordered[0], ordered[-1]):
            ax.annotate(task["ads"], (x, task["ratio"]), xytext=(5, -4.2),
                        textcoords="offset points", ha="left", va="center", color=NAVY, fontsize=7.5)


def _distribution(fig, tasks):
    grid = fig.add_gridspec(1, 1, left=176 / W, right=RIGHT / W, top=1 - 1620 / H, bottom=175 / H)
    ax = fig.add_subplot(grid[0], label="c")
    ax.set_yscale("log")
    ax.set(xlim=(-.5, 7.5), ylim=(.19, 11.75))
    ticks = [.2, .5, 1, 2, 5, 10]
    ax.set_yticks(ticks, [f"{v:g}" for v in ticks], fontsize=8)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel(r"$C_{\mathrm{tot}}/T$  (log scale)", fontsize=9, labelpad=6)
    ax.axhspan(.19, 1, color="#E5F3F0", zorder=0)
    for v in ticks:
        if v != 1:
            ax.axhline(v, color="#D6E0E6", lw=.48, zorder=1)
    ax.axhline(1, color="#245F5C", ls=(0, (4, 2.4)), lw=1.05, zorder=2)
    ax.axvline(3.5, color=RULE, lw=.75, zorder=1)
    for label, x in (("HighwayEnv", .25), ("MetaDrive", .75)):
        subset = [t for t in tasks if t["platform"] == label]
        count = sum(t["budget_sparse"] for t in subset)
        ax.text(x, 1.065, f"{label}     {count} of {len(subset)} budget-sparse",
                fontsize=8.2, color=NAVY, fontweight="bold", transform=ax.transAxes, ha="center", va="center")
    labels = ["Lead-vehicle\nbraking", "Cut-in", "Cut-out", "Side\nencroachment",
              "Ramp\nmerging", "Unsignalized\nintersection", "Highway\nweaving", "Unprotected\nleft turn"]
    ax.set_xticks(range(8), labels, fontsize=7.8)
    ax.tick_params(axis="x", length=0, pad=5)
    for i, scene in enumerate(SCENES.values()):
        _swarm(ax, [t for t in tasks if t["scene"] == scene], i)
    handles = [Line2D([], [], ls="none", marker=marker, ms=5.2, color=color, label=label)
               for label, (marker, color) in MARKERS.items()]
    handles.append(Line2D([], [], color="#245F5C", ls=(0, (4, 2.4)), lw=1.05,
                          label=r"$C_{\mathrm{tot}} = T$"))
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, 1 - 2225 / H), frameon=False,
               ncol=5, fontsize=8, handlelength=1.75, columnspacing=1.7, handletextpad=.35)


def draw_closed_loop_evaluation_tasks():
    """Combine real first-contact views with the budget sparsity of every admitted task."""
    apply_ieee_style()
    tasks = evaluation_tasks()
    fig = plt.figure(figsize=(WIDTH, H / PNG_DPI), dpi=PNG_DPI)
    _heading(fig, 47, "a", "HighwayEnv", _platform_note(tasks, "HighwayEnv"))
    a = _highway(fig)
    _heading(fig, 668, "b", "MetaDrive", _platform_note(tasks, "MetaDrive"))
    b = _metadrive(fig)
    _vehicle_key(fig)
    sparse = sum(t["budget_sparse"] for t in tasks)
    _heading(fig, 1513, "c", "Pool collisions relative to test budget",
             f"{sparse} of {len(tasks)} tasks are budget-sparse")
    _distribution(fig, tasks)
    source = dict(figure=NAME, title=TITLE,
                  highway=dict(cases=a, span_m=highway.SPAN, trail_s=1),
                  metadrive=b, tasks=tasks, seeds_checked=SEEDS,
                  budget_sparse_rule="1 <= C_tot < T", budget_sparse_count=sparse,
                  scale="logarithmic y; horizontal offsets separate overlapping points")
    return save_manuscript_figure(fig, fig.axes, NAME, source)


if __name__ == "__main__":
    print(draw_closed_loop_evaluation_tasks()[0])
