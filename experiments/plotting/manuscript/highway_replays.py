"""Reproducible HighwayEnv (Platform A) four-scene collision atlas in unified IEEE styling."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath

from experiments.plotting.manuscript.theme import (
    INK,
    apply_ieee_style,
    panel_header,
    save_manuscript_figure,
)
from experiments.plotting.replays.artwork import (
    EGO,
    IMPACT,
    OTHER,
    TRAFFIC,
    add_vehicles,
    corner_segments,
    paint_map,
    update_vehicles,
)
from experiments.plotting.style import WIDTH, plt
from experiments.protocol import ROOT
from experiments.storage import read_json

RESULTS_DIR = ROOT / "results" / "manifold_transfer"

HIGHWAY_CASES = (
    {
        "scene": "car_following_braking_onset",
        "title": "Lead-vehicle braking",
        "ads_key": "online_mc_ppo",
        "ads_display": "MC-PPO",
        "case_index": 279,
        "exec_dir": ROOT / "results/public_ads/physical/target/car_following_braking_onset/online_mc_ppo/executions",
        "lanes": (0.0,),
        "x_span": (-45.0, 20.0),
    },
    {
        "scene": "cut_in_onset",
        "title": "Cut-in",
        "ads_key": "target_linear_mpc",
        "ads_display": "Linear-MPC",
        "case_index": 1434,
        "exec_dir": ROOT / "results/k_shot_adaptation/physical/target/cut_in_onset/target_linear_mpc/executions",
        "lanes": (0.0, 4.0, 8.0),
        "x_span": (-32.0, 38.0),
    },
    {
        "scene": "cut_out_rear_gap",
        "title": "Cut-out with rear traffic",
        "ads_key": "continuous_sac",
        "ads_display": "SAC",
        "case_index": 1295,
        "exec_dir": ROOT / "results/public_ads/physical/target/cut_out_rear_gap/continuous_sac/executions",
        "lanes": (-4.0, 0.0),
        "x_span": (-28.0, 52.0),
    },
    {
        "scene": "side_encroachment",
        "title": "Side encroachment",
        "ads_key": "target_idm_mobil",
        "ads_display": "IDM-MOBIL",
        "case_index": 657,
        "exec_dir": ROOT / "results/k_shot_adaptation/physical/target/side_encroachment/target_idm_mobil/executions",
        "lanes": (0.0, 4.0),
        "x_span": (-42.0, 28.0),
    },
)

ROLE_LABEL = {
    "ego": "Ego",
    "lead": "Lead",
    "cut_in": "Cut-in",
    "guard_front": "Front",
    "guard_rear": "Rear",
    "obstacle": "Obstacle",
    "intruder": "Intruder",
}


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

    ys_all = np.concatenate([a[:, 1] for a in actors.values()])
    lane_centers = sorted({round(float(y) / 4.0) * 4.0 for y in ys_all} | set(spec["lanes"]))
    y_top = min(lane_centers) - 2.0
    y_bot = max(lane_centers) + 2.0
    x_min = float(min(a[:, 0].min() for a in actors.values())) - 60.0
    x_max = float(max(a[:, 0].max() for a in actors.values())) + 80.0

    surfaces = [np.array([[x_min, y_top], [x_max, y_top], [x_max, y_bot], [x_min, y_bot]], dtype=float)]
    markings = [
        (np.array([[x_min, y_top], [x_max, y_top]]), False, False),
        (np.array([[x_min, y_bot], [x_max, y_bot]]), False, False),
    ]
    for c0, c1 in zip(lane_centers[:-1], lane_centers[1:]):
        y_div = 0.5 * (c0 + c1)
        for x0 in np.arange(x_min, x_max, 6.0):
            markings.append((np.array([[x0, y_div], [x0 + 3.0, y_div]]), True, False))

    meta = {
        "scene": spec["title"],
        "ads": spec["ads_display"],
        "seed": 11,
        "case_index": idx,
        "paid_query": paid_k,
        "collision_time_s": round(float(times[tick]), 2),
        "ego_speed_mps": round(ego_speed_col, 1),
        "collision_partner": partner,
    }
    replay = SimpleNamespace(
        scene=scene,
        ads=spec["ads_display"],
        times=times,
        actors=actors,
        scenario_actor=partner,
        partner=partner,
        collision=tick,
        surfaces=surfaces,
        sidewalks=[],
        markings=markings,
        y_bounds=(y_top, y_bot),
        source=meta,
    )
    return replay, meta


def draw_highway_collision_scenes():
    """Export 4-row metric HighwayEnv collision atlas matching unified IEEE palette & fonts."""
    apply_ieee_style()
    fig, axes = plt.subplots(4, 1, figsize=(WIDTH, 5.95))
    fig.subplots_adjust(left=0.088, right=0.985, top=0.945, bottom=0.115, hspace=0.58)

    metas = []
    for idx_row, (ax, spec) in enumerate(zip(axes, HIGHWAY_CASES, strict=True)):
        replay, meta = _load_highway_replay(spec)
        metas.append(meta)
        paint_map(ax, replay)

        x_ego = float(replay.actors["ego"][replay.collision, 0])
        dx0, dx1 = spec["x_span"]
        x_lo, x_hi = x_ego + dx0, x_ego + dx1
        y_top, y_bot = replay.y_bounds
        pad_y = 3.2
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_bot + pad_y, y_top - pad_y)
        update_vehicles(replay, replay.collision, add_vehicles(ax, replay))

        # Restore metric ticks and crisp frame per INVARIANTS Rule 9
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#64748B")
            sp.set_linewidth(0.65)
        ax.xaxis.set_major_locator(plt.MaxNLocator(6, integer=True))
        ax.set_yticks([y_top, 0.5 * (y_top + y_bot), y_bot])
        ax.set_yticklabels([f"{y_top:.0f}", f"{0.5 * (y_top + y_bot):.0f}", f"{y_bot:.0f}"], fontsize=6.8)
        ax.tick_params(axis="x", labelsize=6.8)
        ax.set_ylabel("y (m)", fontsize=7.6)
        if idx_row == 3:
            ax.set_xlabel("x (m)", fontsize=7.8)

        # Label visible actors clearly above/below vehicle footprint
        for aid, arr in replay.actors.items():
            px, py = float(arr[replay.collision, 0]), float(arr[replay.collision, 1])
            if not (x_lo + 2.0 <= px <= x_hi - 2.0):
                continue
            lbl = ROLE_LABEL.get(aid, aid)
            above = aid in ("ego", "cut_in", "guard_front") or py <= 0.5 * (y_top + y_bot)
            y_off = -2.25 if above else 2.25
            va = "bottom" if above else "top"
            ax.text(
                px,
                py + y_off,
                lbl,
                ha="center",
                va=va,
                fontsize=6.5,
                fontweight="bold" if aid == "ego" else "normal",
                color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.45, "alpha": 0.88},
                zorder=18,
            )

        panel_header(ax, idx_row, spec["title"], dy=5.0)
        ax.annotate(
            f"{meta['ads']} · t = {meta['collision_time_s']:.2f} s · Ego {meta['ego_speed_mps']:.1f} m/s · Ours K = {meta['paid_query']}",
            xy=(1.0, 1.0),
            xycoords="axes fraction",
            xytext=(0.0, 5.0),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=7.0,
            color=INK,
            annotation_clip=False,
        )

    corners = corner_segments((-1, -1), (1, 1), 0.68)
    event = MplPath(np.reshape(corners, (-1, 2)), [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO] * 4)
    handles = [
        Line2D([], [], lw=0, marker="s", markersize=5.4, color=EGO, label="Ego ADS"),
        Line2D([], [], lw=0, marker="s", markersize=5.4, color=TRAFFIC, label="Colliding vehicle"),
        Line2D([], [], lw=0, marker="s", markersize=5.4, color=OTHER, label="Background traffic / obstacle"),
        Line2D([], [], lw=1.05, color=EGO, alpha=0.78, label="Recorded trail"),
        Line2D([], [], lw=0, marker=event, mfc="none", mew=0.85, markersize=7.0, color=IMPACT, label="Native collision"),
    ]
    source_data = {"figure": "highway_collision_scenes", "cases": metas}
    return save_manuscript_figure(
        fig,
        list(axes),
        "highway_collision_scenes",
        source_data,
        handles,
        ncol=5,
        legend_y=0.012,
        legend_fontsize=7.0,
        columnspacing=1.0,
    )
