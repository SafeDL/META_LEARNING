"""HighwayEnv first contacts and 20 Hz replays from the same four paid executions."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib.transforms import Affine2D
from PIL import Image

from experiments.plotting.animation import save_gif
from experiments.plotting.manuscript.theme import apply_ieee_style, save_manuscript_figure
from experiments.plotting.style import WIDTH, plt
from experiments.protocol import ROOT
from experiments.storage import read_json

RESULTS_DIR = ROOT / "results/manifold_transfer"
GIF_DIR = ROOT / "figures/scene_replays/highway"
SPAN = 68.0
INK = "#152F48"
ASPHALT = "#CDD8E2"
EDGE = "#8BA3B7"
CONTACT = "#B11D36"
# Body paint, outline and roof highlight. Keep the red / blue / grey role encoding.
EGO = ("#EC4825", "#993314", "#FF8754")
PARTNER = ("#3177B1", "#194972", "#6FA9D5")
BACKGROUND = ("#8599AA", "#485F72", "#B5C5D1")
ROLE = {
    "lead": "Lead vehicle",
    "cut_in": "Merging vehicle",
    "guard_rear": "Rear vehicle",
    "intruder": "Adjacent vehicle",
}

HIGHWAY_CASES = (
    {
        "scene": "car_following_braking_onset",
        "title": "Lead-vehicle braking",
        "ads_key": "online_mc_ppo",
        "ads_display": "MC-PPO",
        "case_index": 279,
        "exec_dir": ROOT / "results/public_ads/physical/target/car_following_braking_onset/online_mc_ppo/executions",
    },
    {
        "scene": "cut_in_onset",
        "title": "Cut-in",
        "ads_key": "target_linear_mpc",
        "ads_display": "Linear-MPC",
        "case_index": 1434,
        "exec_dir": ROOT / "results/k_shot_adaptation/physical/target/cut_in_onset/target_linear_mpc/executions",
    },
    {
        "scene": "cut_out_rear_gap",
        "title": "Cut-out with rear traffic",
        "ads_key": "continuous_sac",
        "ads_display": "SAC",
        "case_index": 1295,
        "exec_dir": ROOT / "results/public_ads/physical/target/cut_out_rear_gap/continuous_sac/executions",
    },
    {
        "scene": "side_encroachment",
        "title": "Side encroachment",
        "ads_key": "target_idm_mobil",
        "ads_display": "IDM-MOBIL",
        "case_index": 657,
        "exec_dir": ROOT / "results/k_shot_adaptation/physical/target/side_encroachment/target_idm_mobil/executions",
    },
)

def _load_highway_replay(spec: dict) -> tuple[SimpleNamespace, dict]:
    scene, ads_key, idx = spec["scene"], spec["ads_key"], int(spec["case_index"])
    paid = read_json(RESULTS_DIR / f"paid/A/{scene}/{ads_key}/11/result.json.gz")["result"]["queries"]
    paid_k = next(int(q["query"]) for q in paid[20:] if int(q["index"]) == idx and q["feedback"]["collision"])

    raw = read_json(spec["exec_dir"] / f"{idx:06d}.json.gz")
    traj = raw["trajectory"]
    times = np.asarray([float(fr["time_s"]) for fr in traj], dtype=float)
    tick = next(i for i, fr in enumerate(traj) if fr.get("collision"))
    partner = str(traj[tick]["collision_partner"])

    actor_ids = [a["actor_id"] for a in traj[0]["actors"]]
    actors: dict[str, np.ndarray] = {}
    ego_speed_col = 0.0
    for aid in actor_ids:
        arr = np.zeros((len(traj), 5), dtype=float)
        for t, fr in enumerate(traj):
            entry = next(a for a in fr["actors"] if a["actor_id"] == aid)
            arr[t] = [entry["x"], entry["y"], entry["heading"], entry["length"], entry["width"]]
            if aid == "ego" and t == tick:
                ego_speed_col = float(entry["speed"])
        actors[aid] = arr

    # Use the same lane layout as CollisionWorld, even when a lane is empty.
    from driving_envs.highway.collision_env import default_lane_centers

    lanes = default_lane_centers(scene)
    if scene == "side_encroachment":
        lanes = (0, 4) if raw["scenario"]["categories"]["side"] == "left" else (4, 8)
    gif = f"{scene}/{spec['ads_display']}.gif"
    meta = {
        "scene": spec["title"],
        "ads": spec["ads_display"],
        "seed": 11,
        "case_index": idx,
        "paid_query": paid_k,
        "collision_time_s": round(float(times[tick]), 2),
        "ego_speed_mps": round(ego_speed_col, 1),
        "collision_partner": partner,
        "lane_centers_m": lanes,
        "frames": len(times),
        "gif": gif,
    }
    replay = SimpleNamespace(
        scene=scene,
        ads=spec["ads_display"],
        times=times,
        actors=actors,
        speeds=[float(next(a["speed"] for a in f["actors"] if a["actor_id"] == "ego")) for f in traj],
        partner=partner,
        collision=tick,
        y_bounds=(min(lanes) - 2, max(lanes) + 2),
        source=meta,
    )
    return replay, meta


def _car(ax, pose, paint, *, obstacle=False):
    """Draw in body coordinates, scaled and rotated by the recorded footprint."""
    x, y, angle, length, width = pose
    body, edge, highlight = paint
    transform = Affine2D().scale(length / 2, width / 2).rotate(angle).translate(x, y)
    corners = transform.transform([(-1, -1), (-1, 1), (1, 1), (1, -1)])
    style = dict(transform=transform + ax.transData, zorder=5)

    def shape(points, fill, outline="none"):
        ax.add_patch(Polygon(points, fc=fill, ec=outline, lw=0.36, **style))

    if obstacle:
        shape([(-1, -1), (1, -1), (1, 1), (-1, 1)], body, edge)
        for sign in (-1, 1):
            ax.plot([-.7, .7], [-.7 * sign, .7 * sign], color="white", lw=.6, **style)
        return corners
    contour = [(-1, -.65), (-.9, -.95), (-.68, -1), (.68, -1), (.91, -.86),
               (1, -.52), (1, .52), (.91, .86), (.68, 1), (-.68, 1), (-.9, .95), (-1, .65)]
    shape(contour, body, edge)
    glass = "#243B50"
    shape([(-.73, -.65), (-.51, -.87), (.35, -.86), (.61, -.62),
           (.61, .62), (.35, .86), (-.51, .87), (-.73, .65)], glass)
    shape([(.31, -.65), (.53, -.55), (.55, .39)], "#526D82")
    shape([(-.44, -.63), (.22, -.63), (.29, -.45), (.29, .45),
           (.22, .63), (-.44, .63), (-.5, .48), (-.5, -.48)], highlight, edge)
    shape([(-.46, .4), (.25, -.36), (.25, .42), (.18, .58), (-.42, .58)], body)
    for sign in (-1, 1):
        shape([(-.03, .64 * sign), (.03, .64 * sign),
               (.03, .92 * sign), (-.03, .92 * sign)], body)
        shape([(.81, .85 * sign), (.96, .47 * sign), (.88, .45 * sign)], "#FFF6D4")
        shape([(-.96, .39 * sign), (-.95, .72 * sign), (-.84, .83 * sign),
               (-.87, .43 * sign)], "#A82B2F")
    return corners


def _road(ax, replay, index, center, span):
    low, high = replay.y_bounds
    left, right = center - span / 2, center + span / 2
    ax.set(xlim=(left, right), ylim=(high + .35, low - .35), aspect="equal")
    ax.set_axis_off()
    ax.add_patch(Rectangle((left, low), span, high - low, fc=ASPHALT, ec="none"))
    ax.hlines([low, high], left, right, color=EDGE, lw=.8)
    starts = np.arange(np.floor(left / 6) * 6, right, 6)
    for y in np.arange(low + 4, high, 4):
        ax.hlines(np.full_like(starts, y), starts, starts + 3, color="white", lw=.82)
    start = np.searchsorted(replay.times, replay.times[index] - 1 - 1e-8)
    pair = []
    for actor, poses in replay.actors.items():
        paint = EGO if actor == "ego" else PARTNER if actor == replay.partner else BACKGROUND
        trail = poses[start:index + 1]
        ax.plot(*trail[:, :2].T, color=paint[0], lw=1.35 if actor == "ego" else .96,
                solid_capstyle="round", zorder=3)
        corners = _car(ax, poses[index], paint, obstacle=actor == "obstacle")
        if actor in ("ego", replay.partner):
            pair.extend(corners)
    if index >= replay.collision:
        x0, y0 = np.min(pair, axis=0) - .34
        x1, y1 = np.max(pair, axis=0) + .34
        for x, dx in ((x0, 1), (x1, -1)):
            for y, dy in ((y0, 1), (y1, -1)):
                ax.plot([x + .88 * dx, x, x], [y, y, y + .63 * dy], color=CONTACT,
                        lw=1, zorder=8, solid_capstyle="butt")


def _bar(fig, left, y, size, label):
    for x, dx, dy in [(left, size, 0), (left, 0, .007), (left + size, 0, .007)]:
        fig.add_artist(Line2D([x, x + dx], [y - dy, y + dy],
                              transform=fig.transFigure, color=INK, lw=1.05))
    fig.text(left + size + .012, y, label, va="center", fontsize=7.6, color=INK)


def _legend():
    return [
        Line2D([], [], lw=0, marker="s", ms=6, color=p[0], label=label)
        for p, label in [(EGO, "Ego ADS"), (PARTNER, "Collision partner"), (BACKGROUND, "Other traffic / obstacle")]
    ] + [
        Line2D([], [], lw=1.2, color=EGO[0], label="1 s trail"),
        Line2D([], [], lw=0, marker="s", mfc="none", mec=CONTACT, ms=6, label="Contact"),
    ]


def draw_highway_collision_scenes():
    """Export the first native collision in each run at a common metric scale."""
    apply_ieee_style()
    rows = [_load_highway_replay(spec) for spec in HIGHWAY_CASES]
    heights = [r.y_bounds[1] - r.y_bounds[0] + .7 for r, _ in rows]
    fig, axes = plt.subplots(4, 1, figsize=(WIDTH, 5.72), height_ratios=heights)
    fig.subplots_adjust(left=.022, right=.978, top=.947, bottom=.088, hspace=.52)
    for i, (ax, (replay, meta)) in enumerate(zip(axes, rows, strict=True)):
        _road(ax, replay, replay.collision, replay.actors["ego"][replay.collision, 0], SPAN)
        ax.annotate(f"{'abcd'[i]}    {meta['scene']}", (0, 1), xycoords="axes fraction",
                    xytext=(0, 3), textcoords="offset points", va="bottom",
                    color=INK, fontsize=9, fontweight="bold")
        info = (f"{meta['ads']}    /    Ours K = {meta['paid_query']}    /    "
                f"{meta['collision_time_s']:.2f} s    /    {meta['ego_speed_mps']:.1f} m/s")
        ax.annotate(info, (1, 1), xycoords="axes fraction", xytext=(0, 3),
                    textcoords="offset points", ha="right", va="bottom", color=INK, fontsize=7.7)
    _bar(fig, .022, .035, .956 * 10 / SPAN, "10 m")
    fig.legend(handles=_legend(), ncol=5, loc="center right", bbox_to_anchor=(.99, .035),
               frameon=False, fontsize=7.6, columnspacing=1.1, handlelength=1.3, handletextpad=.4)
    name = "highway_collision_scenes"
    return save_manuscript_figure(
        fig, axes, name, dict(figure=name, span_m=SPAN, trail_s=1, cases=[m for _, m in rows])
    )


def _animation_frame(replay, index, overview):
    """Compare an ego-centred view with a fixed view of the full recorded road."""
    meta = replay.source
    ego_x = replay.actors["ego"][index, 0]
    height = replay.y_bounds[1] - replay.y_bounds[0] + .7
    px = 1220
    h1, h2 = px * height / SPAN, px * height / overview[1]
    total = round(306 + h1 + h2)
    dpi = 160
    fig = plt.figure(figsize=(1280 / dpi, total / dpi), dpi=dpi, facecolor="#FAFBFC")
    try:
        def text(x, y, label, *, size=9, bold=False, color=INK, align="left"):
            fig.text(x / 1280, 1 - y / total, label, va="center", ha=align, color=color,
                     fontsize=size, fontweight="bold" if bold else "normal")

        def rule(y, end, color, width):
            fig.add_artist(Line2D([30 / 1280, end / 1280], [1 - y / total] * 2,
                                  transform=fig.transFigure, color=color, lw=width))
        text(30, 34, f"HighwayEnv    /    {meta['scene']}", size=13.5, bold=True)
        text(1095, 34, f"{meta['ads']}    /    Ours K = {meta['paid_query']}", align="right")
        text(1250, 34, f"{replay.times[index]:.2f} s", size=13, bold=True, align="right")
        rule(63, 1250, "#CCD9E4", .8)
        text(30, 99, "Ego view", color=PARTNER[1], size=11, bold=True)
        text(1250, 99, f"Ego speed   {replay.speeds[index]:.1f} m/s", align="right")
        text(30, 167 + h1, "Full scene", color=PARTNER[1], size=11, bold=True)
        label = ROLE[replay.partner]
        if index >= replay.collision:
            text(1250, 167 + h1, f"Contact    /    {label}", color=CONTACT, align="right", bold=True)
        else:
            text(1250, 167 + h1, f"{label}    /    {overview[1]:.0f} m view", align="right")
        for top, h, center, span in [(127, h1, ego_x, SPAN), (196 + h1, h2, *overview)]:
            ax = fig.add_axes([30 / 1280, 1 - (top + h) / total, px / 1280, h / total])
            _road(ax, replay, index, center, span)
        _bar(fig, 30 / 1280, 57 / total, px / 1280 * 10 / SPAN, "10 m  (ego view)")
        fig.legend(handles=_legend(), loc="center", bbox_to_anchor=(.58, 57 / total),
                   ncol=5, fontsize=8, frameon=False, columnspacing=1, handlelength=1, handletextpad=.4)
        text(1250, total - 57, "20 Hz", align="right")
        rule(total - 21, 1250, "#CEDAE4", 1.7)
        rule(total - 21, 30 + px * replay.times[index] / replay.times[-1], INK, 1.7)
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]).quantize(
            colors=192, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE
        )
    finally:
        plt.close(fig)


def render_replays():
    apply_ieee_style()
    for spec in HIGHWAY_CASES:
        replay, meta = _load_highway_replay(spec)
        x = np.concatenate([a[:, 0] for a in replay.actors.values()])
        overview = (x.max() + x.min()) / 2, max(SPAN, np.ceil(np.ptp(x) + 14))
        path = GIF_DIR / meta["gif"]
        path.parent.mkdir(parents=True, exist_ok=True)
        images = [_animation_frame(replay, i, overview) for i in range(len(replay.times))]
        save_gif(images, replay.times, path)


if __name__ == "__main__":
    draw_highway_collision_scenes()
    render_replays()
