"""Export paper-ready scene panels and real-time GIFs from paid discovery records."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageSequence

from experiments.plotting.animation import save_gif
from experiments.plotting.export import finish, panel_label
from experiments.plotting.replays.artwork import (
    IMPACT,
    INK,
    add_vehicles,
    paint_map,
    update_vehicles,
    vehicle_legend,
)
from experiments.plotting.replays.data import (
    RELEASE,
    SCENE_LABELS,
    load_replays,
    paired_discovery,
)
from experiments.plotting.replays.highway_camera import highway_camera
from experiments.plotting.replays.highway_strip import draw_highway_strip, metric_axes, strip_window
from experiments.plotting.replays.metadrive_camera import chase_camera
from experiments.plotting.style import REPLAY_FRAME_SIZE, STYLE, WIDTH, plt
from experiments.protocol import ROOT
from experiments.storage import write_json

OUTPUT = ROOT / "figures/scene_replays"
PLATFORMS = {"highway": "HighwayEnv", "metadrive": "MetaDrive"}
JOINT = "#B32F40"
ABLATION = "#4C667D"
REPLAY_LABELS = {"highway": "HighwayEnv 2D replay", "metadrive": "MetaDrive chase camera"}
CAMERAS = {"highway": highway_camera, "metadrive": chase_camera}
MAP_LABEL = "Bird’s-eye view"


def plot_view(ax, center, width):
    rect = ax.get_position()
    height = width * rect.height * ax.figure.get_figheight() / (rect.width * ax.figure.get_figwidth())
    x, y = center
    vertical = -height if ax.yaxis_inverted() else height
    ax.set_xlim(x - width / 2, x + width / 2)
    ax.set_ylim(y - vertical / 2, y + vertical / 2)


def scale_bar(ax, width):
    left, mid, right = .047 + np.array([0, 5, 10]) / width
    y = .085
    ax.plot([left, right], [y, y], color="white", lw=2.9, transform=ax.transAxes, zorder=8)
    ax.plot([left, mid], [y, y], color=INK, lw=1.6, transform=ax.transAxes, zorder=9)
    ax.plot([mid, right], [y, y], color="#8FA0A8", lw=1.6, transform=ax.transAxes, zorder=9)
    ax.plot([left, mid, right], [y] * 3, "|", color=INK, markeredgewidth=.6, ms=3.3,
            transform=ax.transAxes, zorder=10)
    ax.annotate("10 m", (right, y), xycoords="axes fraction", xytext=(4.0, 0), textcoords="offset points",
                va="center", color=INK, fontsize=6.6, zorder=10,
                bbox={"facecolor": "#FBFCFA", "edgecolor": "none", "pad": .5, "alpha": .92})


def impact_center(replay):
    return (replay.actors["ego"][replay.collision, :2] + replay.actors[replay.partner][replay.collision, :2]) / 2


def atlas_view(replay, platform):
    center = impact_center(replay)
    if platform == "highway":
        center[1] = (replay.surfaces[0][0, 1] + replay.surfaces[0][2, 1]) / 2
        if replay.scene == "cut_in_onset":
            center[0] += 21
            return center, 94
        if replay.scene == "cut_out_rear_gap":
            center[0] += 8
            return center, 56
        return center, 34 if replay.scene == "car_following_braking_onset" else 42
    if replay.scene == "roundabout_yield":
        center += [-7, 4]
    elif replay.scene == "ramp_merge":
        center += [-10, 1]
    elif replay.scene == "curve_following":
        center += [-7, -1.5]
    return center, 70


def draw_bev(ax, replay, index, center, width):
    paint_map(ax, replay)
    plot_view(ax, center, width)
    update_vehicles(replay, index, add_vehicles(ax, replay))


def rgb_panel(ax, image):
    w, h = REPLAY_FRAME_SIZE
    rect = ax.get_position()
    ratio = rect.width * ax.figure.get_figwidth() / (rect.height * ax.figure.get_figheight())
    span = min(w, h * ratio)
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(color="#BCC4C2", linewidth=.46)
    artist = ax.imshow(image, origin="upper", extent=(0, w, 0, h), aspect="auto", interpolation="antialiased")
    plot_view(ax, (w / 2, h / 2), span)
    return artist


def collision_atlas(platform, replays, stills):
    if platform == "highway":
        return highway_atlas(replays)
    fig, grid = plt.subplots(2, 4, figsize=(WIDTH, 3.0),
                             gridspec_kw=dict(left=.021, right=.979, bottom=.117, top=.826,
                                              hspace=.43, wspace=.092))
    for col, ax in enumerate(grid[0]):
        fig.text(ax.get_position().x0, .965, REPLAY_LABELS[platform] if col % 2 == 0 else MAP_LABEL,
                 fontsize=7.5, fontweight="bold", va="top", color=INK)
    for case, replay in enumerate(replays):
        left, right = grid[case // 2, (case % 2) * 2:][:2]
        rgb_panel(left, stills[replay.scene][replay.collision])
        center, width = atlas_view(replay, platform)
        draw_bev(right, replay, replay.collision, center, width)
        scale_bar(right, width)
        panel_label(left, 2 * case, SCENE_LABELS[replay.scene], y=1.045)
        panel_label(right, 2 * case + 1, y=1.045)
        right.text(1, 1.045, f"{replay.source['collision_time_s']:.2f} s   ·   $K$ = {replay.source['paid_query']}",
                   transform=right.transAxes, ha="right", va="bottom", fontsize=6.9, color=INK)
    return finish(fig, grid.flat, f"{platform}_collision_scenes",
                  vehicle_legend(include_other=platform == "highway"))


def highway_frame_note(replay, index):
    return f"$t$ = {replay.times[index]:.2f} s   ·   Ego speed {replay.ego_speed[index]:.1f} m/s"


def highway_atlas(replays):
    fig, axes = plt.subplots(4, 1, figsize=(WIDTH, 6.0),
                             gridspec_kw=dict(left=.091, right=.976, bottom=.123, top=.942, hspace=.64))
    for i, (ax, replay) in enumerate(zip(axes, replays, strict=True)):
        index = replay.collision
        draw_highway_strip(ax, replay, index, strip_window(ax, replay, (index,)), x_label=i == len(axes) - 1)
        panel_label(ax, i, SCENE_LABELS[replay.scene], y=1.055)
        annotation = f"{highway_frame_note(replay, index)}   ·   $K$ = {replay.source['paid_query']}"
        ax.text(1, 1.055, annotation, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7, color=INK)
    return finish(fig, axes, "highway_collision_scenes", vehicle_legend())


def draw_paid_discovery(ax, comparison):
    budget = comparison["budget"]
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DDE3E5", lw=.52)
    ax.axvspan(0, comparison["number_initial"], facecolor="#EDF0F1", lw=0, zorder=0)
    for method, color, line_style in (("collision_only", ABLATION, (0, (4, 2))), ("joint", JOINT, "-")):
        run = comparison[method]
        ax.step(np.arange(budget + 1), run["curve"], color=color, linestyle=line_style, lw=1.3, where="post")
        hit = run["case_query"]
        if hit is not None:
            ax.plot(hit, run["curve"][hit], marker="D", ls="none", ms=4.3, mec=color, mew=.85, mfc="white")
    ax.set(xlim=(0, budget), ylim=(0, 1.05 * max(comparison[m]["collisions_at_budget"]
                                               for m in ("joint", "collision_only"))),
           xlabel="Paid queries", ylabel="Collisions found", xticks=np.linspace(0, budget, 5))
    ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(top=False, right=False)


def keyframe_indices(replay):
    impact_time = replay.times[replay.collision]
    return tuple(int(np.argmin(np.abs(replay.times - (impact_time - offset)))) for offset in (1.0, 0.0))


def keyframes(featured, stills):
    fig = plt.figure(figsize=(WIDTH, 7.85))
    layout = fig.add_gridspec(4, 3, left=.078, right=.977, bottom=.106, top=.90, hspace=.60, wspace=.27)
    highway_views = [fig.add_subplot(layout[row, :2]) for row in range(2)]
    views = [[fig.add_subplot(layout[row, col]) for col in range(2)] for row in (2, 3)]
    curves = [fig.add_subplot(layout[:2, 2]), fig.add_subplot(layout[2:, 2])]
    timelines = []
    for row, (platform, replay, comparison) in enumerate(featured):
        impact_time = replay.times[replay.collision]
        indices = keyframe_indices(replay)
        timelines.append([round(float(replay.times[i]), 6) for i in indices])
        highway = platform == "highway"
        view_top = (highway_views[0] if highway else views[0][0]).get_position().y1
        heading_y = view_top + (.049 if highway else .026)
        fig.text(.078, heading_y, f"{PLATFORMS[platform]}  /  {SCENE_LABELS[replay.scene]}",
                 fontsize=8.5, fontweight="bold", va="bottom")
        meta = f"Case {replay.source['case_index']}  ·  RSS margin {replay.source['observed_rss_margin']:+.3f}"
        fig.text(views[0][1].get_position().x1, heading_y, meta,
                 fontsize=7.2, ha="right", va="bottom", color=INK)
        if highway:
            window = strip_window(highway_views[0], replay, indices)
        else:
            center = impact_center(replay) + [0, 3]
        for phase, index in enumerate(indices):
            event = phase == 1
            label = "First collision" if event else f"−{impact_time - replay.times[index]:.2f} s"
            if highway:
                ax = highway_views[phase]
                draw_highway_strip(ax, replay, index, window, x_label=event)
                panel_label(ax, 2 * phase, label, y=1.04)
                note = highway_frame_note(replay, index)
            else:
                left, ax = views[phase]
                rgb_panel(left, stills[replay.scene][index])
                draw_bev(ax, replay, index, center, 55)
                scale_bar(ax, 55)
                panel_label(left, 3 + 3 * phase, f"{label}  ·  Chase camera", y=1.04)
                panel_label(ax, 4 + 3 * phase, MAP_LABEL, y=1.04)
                note = f"{replay.times[index]:.2f} s"
            ax.text(1, 1.04, note, transform=ax.transAxes,
                    ha="right", va="bottom", color=IMPACT if event else INK, fontsize=7.0)
        panel_label(curves[row], 1 if highway else 5, "Paired discovery", y=1.0145)
        draw_paid_discovery(curves[row], comparison)
    handles = [*vehicle_legend(), Line2D([], [], color=JOINT, label="HRT-JF"),
               Line2D([], [], color=ABLATION, ls="--", label="Collision only"),
               Line2D([], [], color=INK, marker="D", mfc="white", ls="none", ms=4.4, label="Case found")]
    axes = [highway_views[0], curves[0], highway_views[1], *views[0], curves[1], *views[1]]
    return finish(fig, axes, "collision_keyframes", handles, ncol=4), timelines


def animate(platform, replay, comparison, capture, selected):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.55), dpi=123)
    highway = platform == "highway"
    fig.subplots_adjust(left=.018, right=.982, bottom=.229 if highway else .189, top=.819,
                        wspace=.12 if highway else .03)
    left, bev = axes
    raster = rgb_panel(left, np.zeros((1, 1, 3), dtype=np.uint8))
    if highway:
        left.spines[["top", "right"]].set_visible(True)
    for ax, name in zip(axes, (REPLAY_LABELS[platform], MAP_LABEL), strict=True):
        ax.text(0, 1.025, name, transform=ax.transAxes, va="bottom", fontsize=8.8, color=INK)

    world_center, width = atlas_view(replay, platform)
    span = max(width, 54)
    if platform == "metadrive":
        poses = np.concatenate(tuple(replay.actors.values()))[:, :2]
        lower, upper = poses.min(axis=0), poses.max(axis=0)
        world_center = (lower + upper) / 2
        rect = bev.get_position()
        ratio = rect.width * fig.get_figwidth() / (rect.height * fig.get_figheight())
        padding = upper - lower + 12.0
        span = max(span, padding[0], padding[1] * ratio)
    paint_map(bev, replay)
    plot_view(bev, world_center, span)
    scale_bar(bev, span)
    actors = add_vehicles(bev, replay)
    fig.text(.018, .95, f"{PLATFORMS[platform]}  /  {SCENE_LABELS[replay.scene]}",
             fontweight="bold", fontsize=13, va="top", color=INK)
    case = replay.source
    fig.text(.018, .885, f"{replay.ads}    ·    Case {case['case_index']}    ·    HRT-JF query {case['paid_query']}",
             va="top", fontsize=8.6, color=INK)
    time_text = fig.text(.982, .95, "", ha="right", va="top", fontsize=12, color=INK)
    status = fig.text(.982, .885, "", ha="right", va="top", fontsize=8.6, color=IMPACT)
    feedback = fig.text(.018, .124, "", va="center", fontsize=8.8, color=INK)
    if comparison is not None:
        baseline_hit = comparison["collision_only"]["case_query"]
        baseline = f"query {baseline_hit}" if baseline_hit else f"unqueried at {comparison['budget']}"
        fig.text(.982, .124, f"Same case under collision-only testing  ·  {baseline}",
                 ha="right", va="center", fontsize=8.2, color=ABLATION)
    handles = vehicle_legend(include_other=len(replay.actors) > 2)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .023), ncol=len(handles),
               frameon=False, columnspacing=1.45, fontsize=8)
    images = []
    for index, time in enumerate(replay.times):
        frame = capture(index)
        raster.set_data(frame)
        if index in selected:
            selected[index] = frame
        if highway:
            world_center[0] = replay.actors["ego"][index, 0] + (17 if replay.scene == "cut_in_onset" else 7)
            plot_view(bev, world_center, span)
            metric_axes(bev, replay, x_label=True)
        update_vehicles(replay, index, actors)
        time_text.set_text(f"{time:.2f} s")
        status.set_text("Native collision" if index >= replay.collision else "")
        if index == len(replay.times) - 1:
            feedback.set_text(f"Paid feedback  ·  Collision = 1    ·    RSS margin {case['observed_rss_margin']:+.3f}")
        else:
            feedback.set_text(f"Pre-query collision probability  ·  {case['prequery_collision_probability']:.1%}")
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
    plt.close(fig)

    path = OUTPUT / platform / f"{replay.scene}.gif"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        playback = save_gif(images, replay.times, staged)
        with Image.open(staged) as encoded:
            durations = [frame.info["duration"] for frame in ImageSequence.Iterator(encoded)]
        if durations != playback["frame_interval_ms"] + [playback["final_hold_ms"]]:
            raise ValueError(f"GIF frame times differ from the recorded trajectory at {path}")
        staged.replace(path)
    return path, playback


def main():
    replays = {platform: list(load_replays(platform)) for platform in PLATFORMS}
    featured = []
    for platform, scene in (("highway", "cut_in_onset"), ("metadrive", "unsignalized_intersection")):
        replay = next(r for r in replays[platform] if r.scene == scene)
        featured.append((platform, replay, paired_discovery(platform, replay)))
    comparisons = {replay.scene: comparison for _, replay, comparison in featured}
    stills = {}
    assets = {}
    with plt.rc_context(STYLE):
        for platform, group in replays.items():
            rows = []
            for replay in group:
                comparison = comparisons.get(replay.scene)
                native = platform == "metadrive"
                selected = dict.fromkeys(keyframe_indices(replay) if comparison else (replay.collision,))
                with CAMERAS[platform](replay) as capture:
                    path, playback = animate(platform, replay, comparison, capture, selected)
                stills[replay.scene] = selected
                playback["left_view"] = "MetaDrive RGBCamera" if native else "HighwayEnv native 2D graphics"
                playback["rgb_buffer_px"] = list(REPLAY_FRAME_SIZE)
                playback["trajectory"] = "archived poses; render only"
                rows.append({**replay.source, "gif": path.relative_to(ROOT).as_posix(),
                             "playback": playback})
                print(f"Rendered {path.relative_to(ROOT)} ({len(replay.times)} measured frames)", flush=True)
            plate = collision_atlas(platform, group, stills)
            assets[platform] = {"scene_plate": plate.relative_to(ROOT).as_posix(), "cases": rows}
        plate, timelines = keyframes(featured, stills)
        assets["keyframes"] = {"figure": plate.relative_to(ROOT).as_posix(), "rows": [
            {"scene": replay.scene, "case_index": replay.source["case_index"], "times_s": times,
             "comparison": comparison} for (_, replay, comparison), times in zip(featured, timelines, strict=True)]}
    write_json(RELEASE / "manuscript_evidence/scene_replay_cases.json", assets)


if __name__ == "__main__":
    main()
