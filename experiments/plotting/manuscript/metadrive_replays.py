"""Zero-step MetaDrive 0.4.3 replay renderer for all 26 Platform B tasks + rounD roundabout.

Groups replays by static map topology (SrS, SX, SSrS, O) so Panda3D opens at most one
MetaDriveEnv per topology, rendering:
  1) All 26 effective Platform B (scene x ADS) scientific GIFs in scenario subfolders;
  2) Five top-level canonical showcase GIFs (MD-S1..MD-S4 + rounD multi-lane roundabout);
  3) Publication collision atlas figures/manuscript/metadrive_collision_scenes.png;
  4) Pure-MetaDrive 3D naturalistic showcase figures/manuscript/naturalistic_simulator_executions.png.

Run with the pinned runtime:
  $env:PYTHONPATH=".;cache\\metadrive_agents\\metadrive;cache\\metadrive_agents\\physics_runtime"
  cache\\metadrive_agents\\runtime\\Scripts\\python.exe -B -m experiments.plotting.manuscript.metadrive_replays
"""

from __future__ import annotations

import os
import shutil
from collections import defaultdict
from math import atan2, cos, sin, tan
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as MplPath
from PIL import Image

from experiments.plotting.animation import save_gif
from experiments.plotting.export import finish
from experiments.plotting.manuscript import AUDITS_DIR, FIGURES_DIR
from experiments.plotting.manuscript.naturalistic_sim import (
    render_naturalistic_simulator_figure,
)
from experiments.plotting.manuscript.theme import (
    INK,
    apply_ieee_style,
    check_forbidden_text,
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
from experiments.plotting.replays.metadrive_camera import (
    CHASE_DISTANCE_M,
    CHASE_HEIGHT_M,
    HORIZONTAL_FOV_DEG,
    LOOK_AHEAD_M,
    LOOK_HEIGHT_M,
    distinguish_traffic,
    place_wheel_meshes,
)
from experiments.plotting.style import REPLAY_FRAME_SIZE, WIDTH, plt
from experiments.protocol import ROOT
from experiments.storage import read_json, write_json

GIF_DIR = ROOT / "figures" / "scene_replays" / "metadrive"
RESULTS_DIR = ROOT / "results" / "manifold_transfer"
SEED = 11

ADS_DISPLAY = {
    "cbf_qp": "CBF-QP",
    "frenet_lattice": "Frenet-Lattice",
    "md_idm_policy": "IDM-MD",
    "coptidice": "COptiDICE",
    "di_drive_macro_dqn": "Macro-DQN",
    "ccppo_round": "CCPPO",
    "cl_inter": "CL-PPO",
    "md_ppo_hist": "PPO-MD",
}

ADS_PARADIGM = {
    "CBF-QP": "Planning",
    "Frenet-Lattice": "Planning",
    "IDM-MD": "Rule",
    "COptiDICE": "Constrained RL",
    "Macro-DQN": "Macro RL",
    "CCPPO": "Constrained RL",
    "CL-PPO": "Curriculum RL",
    "PPO-MD": "RL",
}

SCENE_CONFIG = {
    "ramp_arrival_strata": {
        "slot": "MD-S1",
        "slug": "ramp_merge",
        "title": "MD-S1 · Ramp merge",
        "map_spec": "SrS",
        "view_offset": (-8.0, 1.5),
        "view_width": 66.0,
    },
    "two_vehicle_unsignalized_intersection": {
        "slot": "MD-S2",
        "slug": "unsignalized_intersection",
        "title": "MD-S2 · Unsignalized intersection",
        "atlas_title": "MD-S2 · Intersection",
        "map_spec": "SX",
        "view_offset": (-3.0, 0.0),
        "view_width": 68.0,
    },
    "two_vehicle_t_junction_merge": {
        "slot": "MD-S3",
        "slug": "highway_weaving",
        "title": "MD-S3 · Highway weaving",
        "map_spec": "SSrS",
        "view_offset": (-6.0, 0.0),
        "view_width": 72.0,
    },
    "two_vehicle_unprotected_left_turn": {
        "slot": "MD-S4",
        "slug": "unprotected_left_turn",
        "title": "MD-S4 · Unprotected left turn",
        "map_spec": "SX",
        "view_offset": (2.5, 4.5),
        "view_width": 74.0,
    },
}

# Pre-verified smooth showcase cases with all 3 traffic vehicles naturally separated in 3D & BEV.
CANONICAL_SHOWCASE = {
    ("ramp_arrival_strata", "coptidice"): 1006,
    ("two_vehicle_unsignalized_intersection", "cbf_qp"): 115,
    ("two_vehicle_t_junction_merge", "cbf_qp"): 332,
    ("two_vehicle_unprotected_left_turn", "frenet_lattice"): 400,
}

# Custom chase camera distance (m) for wide-angle 3-vehicle framing where needed.
JOB_CHASE_DIST = {
    "two_vehicle_t_junction_merge::cbf_qp": 11.2,
    "roundabout_showcase": 11.5,
}


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _native_dir_for(scene: str, ads_key: str) -> Path:
    for cand in (
        ROOT / f"results/low_rate/pilot/{scene}/target/native/{ads_key}",
        ROOT / f"results/low_rate/confirmation/banks/{scene}/target/native/{ads_key}",
        RESULTS_DIR / f"platform_b_expansion/native/{scene}/{ads_key}",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Missing native directory for ({scene}, {ads_key})")


def _paid_path_for(scene: str, ads_key: str) -> Path:
    for cand in (
        RESULTS_DIR / f"paid/B/{scene}/{ads_key}/{SEED}/result.json.gz",
        RESULTS_DIR / f"platform_b_expansion/paid/{scene}/{ads_key}/{SEED}/discovery/manifold.json.gz",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Missing paid ledger for ({scene}, {ads_key})")


def _build_replay_from_native(
    native: dict,
    *,
    scene: str,
    slot: str,
    title: str,
    ads_display: str,
    case_idx: int,
    paid_query: int | None,
    tilt_query: int | None,
    w_nat: float,
    gif_rel: str,
) -> tuple[SimpleNamespace, dict]:
    trace = native["trace"]
    tick = int(native["contacts"][0][0])
    partner_raw = native["contacts"][0][1]
    partner = str(partner_raw[0] if isinstance(partner_raw, list) else partner_raw)
    actor_names = list(trace[0].keys())
    if "ego" not in actor_names or partner not in actor_names:
        raise RuntimeError(f"Unexpected actor roster in {scene} idx={case_idx}: {actor_names}")

    actors = {
        name: np.asarray(
            [[fr[name][0], fr[name][1], fr[name][4], fr[name][5], fr[name][6]] for fr in trace],
            dtype=float,
        )
        for name in actor_names
    }
    ego_speed = np.asarray([float(np.hypot(fr["ego"][2], fr["ego"][3])) for fr in trace], dtype=float)
    times = np.arange(len(trace), dtype=float) * 0.1
    if "first_collision_s" in native and abs(times[tick] - float(native["first_collision_s"])) > 1e-6:
        raise ValueError(f"Clock mismatch in {scene}: {times[tick]} != {native['first_collision_s']}")

    yaws = actors["ego"][:tick, 2]
    dyaw = _wrap_angle(np.diff(yaws))
    flip_rate = float(np.mean(dyaw[:-1] * dyaw[1:] < -1e-5)) if len(dyaw) > 2 else 0.0
    rms_ddyaw = float(np.sqrt(np.mean(np.diff(dyaw) ** 2))) if len(dyaw) > 1 else 0.0

    meta = {
        "slot": slot,
        "scene": title,
        "ads": ads_display,
        "paradigm": ADS_PARADIGM.get(ads_display, "ADS"),
        "seed": SEED,
        "case_index": int(case_idx),
        "paid_query": int(paid_query) if paid_query is not None else None,
        "tilt_query": int(tilt_query) if tilt_query is not None else None,
        "collision_time_s": round(float(times[tick]), 2),
        "collision_partner": partner,
        "naturalistic_weight": round(float(w_nat), 6),
        "steering_flip_rate": round(flip_rate, 4),
        "rms_yaw_accel": round(rms_ddyaw, 5),
        "frames": len(trace),
        "gif": gif_rel,
    }
    replay = SimpleNamespace(
        scene=scene,
        ads=ads_display,
        times=times,
        actors=actors,
        scenario_actor=partner,
        partner=partner,
        collision=tick,
        surfaces=[],
        sidewalks=[],
        markings=[],
        ego_speed=ego_speed,
        source=meta,
    )
    return replay, meta


def _select_task_case(scene: str, ads_key: str) -> tuple[SimpleNamespace, dict]:
    """Select the smoothest post-prefix (K > 20) Ours collision case for one Platform B task."""
    cfg = SCENE_CONFIG[scene]
    ads_display = ADS_DISPLAY[ads_key]
    nat_weights = np.asarray(read_json(RESULTS_DIR / "naturalistic" / f"{scene}.json.gz")["weights"], dtype=float)
    native_dir = _native_dir_for(scene, ads_key)
    paid = read_json(_paid_path_for(scene, ads_key))["result"]

    tilt_path = RESULTS_DIR / f"paid/exposure_tilt/{scene}/{ads_key}/{SEED}/log_nat_tilt.json.gz"
    tilt_map = {}
    if tilt_path.exists():
        for q in read_json(tilt_path)["result"]["queries"][20:]:
            if q["feedback"]["collision"]:
                tilt_map[int(q["index"])] = int(q["query"])

    pinned = CANONICAL_SHOWCASE.get((scene, ads_key))
    if pinned is not None:
        match = next(
            (q for q in paid["queries"][20:] if int(q["index"]) == pinned and q["feedback"]["collision"]),
            None,
        )
        if match is None:
            raise RuntimeError(f"Pinned case {pinned} missing from post-prefix collisions of ({scene}, {ads_key})")
        chosen_idx, chosen_k = pinned, int(match["query"])
        chosen_native = read_json(native_dir / f"{chosen_idx:04d}.json.gz")
    else:
        best_rank = None
        chosen_idx, chosen_k, chosen_native = -1, -1, None
        for min_tick in (14, 8, 1):
            for q in paid["queries"][20:]:
                if not q["feedback"]["collision"]:
                    continue
                idx = int(q["index"])
                nat = read_json(native_dir / f"{idx:04d}.json.gz")
                if not nat["collision"] or nat.get("background_contact", False):
                    continue
                tick = int(nat["contacts"][0][0])
                if tick < min_tick:
                    continue
                yaws = np.asarray([fr["ego"][4] for fr in nat["trace"][:tick]], dtype=float)
                dy = _wrap_angle(np.diff(yaws))
                flips = float(np.mean(dy[:-1] * dy[1:] < -1e-5)) if len(dy) > 2 else 0.0
                ddyaw = float(np.sqrt(np.mean(np.diff(dy) ** 2))) if len(dy) > 1 else 0.0
                rank = (round(flips, 3), round(ddyaw, 4), -float(nat_weights[idx]), int(q["query"]))
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    chosen_idx, chosen_k, chosen_native = idx, int(q["query"]), nat
            if chosen_native is not None:
                break
        if chosen_native is None:
            raise RuntimeError(f"No valid post-prefix collision found for ({scene}, {ads_key})")

    gif_rel = f"{cfg['slug']}/{ads_display}.gif"
    return _build_replay_from_native(
        chosen_native,
        scene=scene,
        slot=cfg["slot"],
        title=cfg["title"],
        ads_display=ads_display,
        case_idx=chosen_idx,
        paid_query=chosen_k,
        tilt_query=tilt_map.get(chosen_idx),
        w_nat=float(nat_weights[chosen_idx]),
        gif_rel=gif_rel,
    )


def _load_roundabout_showcase() -> tuple[SimpleNamespace, dict]:
    """Load sealed rounD-calibrated MetaDrive roundabout collision with all 3 cars visible."""
    case_idx = 105
    native_path = (
        RESULTS_DIR / "symmetric_benchmark/native/screen/Roundabout/tight/coptidice" / f"{case_idx:06d}.json.gz"
    )
    native = read_json(native_path)
    rd_nat = read_json(RESULTS_DIR / "symmetric_benchmark/natural/Roundabout.json.gz")["levels"]["tight"]["weights"]
    w_nat = float(rd_nat[case_idx]) if case_idx < len(rd_nat) else float(np.median(rd_nat))
    return _build_replay_from_native(
        native,
        scene="roundabout_yield",
        slot="rounD",
        title="rounD · Multi-lane roundabout",
        ads_display="COptiDICE",
        case_idx=case_idx,
        paid_query=None,
        tilt_query=None,
        w_nat=w_nat,
        gif_rel="multi_lane_roundabout.gif",
    )


def _paint_vehicle_body(vehicle, rgba: tuple[float, float, float, float]) -> None:
    """Recolor a private copy of a MetaDrive vehicle's carpaint material."""
    from panda3d.core import Material

    stock = next((child for child in vehicle.origin.getChildren() if child.find("**/body_carpaint_0")), None)
    if stock is None:
        return
    model = stock.copyTo(vehicle.origin)
    stock.detachNode()
    paint = model.find("**/body_carpaint_0")
    mat = paint.findMaterial("carpaint")
    material = Material(mat) if mat is not None else Material()
    material.setBaseColor(rgba)
    paint.setMaterial(material, 1)


def _paint_gray_vehicle(vehicle) -> None:
    """Recolor a background traffic vehicle to refined cool slate-silver for 3D contrast."""
    _paint_vehicle_body(vehicle, (0.64, 0.69, 0.75, 1.0))


def _paint_ego_vehicle(vehicle) -> None:
    """Recolor Ego ADS to muted claret-burgundy matching the unified figure palette."""
    _paint_vehicle_body(vehicle, (0.58, 0.19, 0.24, 1.0))


def _capture_map_batch(
    map_spec: str,
    jobs: list[tuple[str, SimpleNamespace, list[int]]],
) -> dict[str, dict[int, np.ndarray]]:
    """Open ONE MetaDriveEnv for map_spec and capture zero-step RGB frames for every job."""
    from direct.task import Task
    from metadrive import MetaDriveEnv
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle

    from experiments.metadrive_transfer.gate_zero import SEED as MAP_SEED
    from experiments.metadrive_transfer.gate_zero import initialize_runtime, road_config

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    initialize_runtime()

    config = road_config(map_spec, 150)
    config.update(
        image_observation=True,
        sensors={"rgb_camera": (RGBCamera, *REPLAY_FRAME_SIZE)},
        random_spawn_lane_index=False,
        show_interface=False,
        window_size=(64, 64),
        multi_thread_render=False,
    )
    config["vehicle_config"].update(
        image_source="rgb_camera",
        show_navi_mark=False,
        show_dest_mark=False,
        show_line_to_dest=False,
        show_line_to_navi_mark=False,
    )

    env = MetaDriveEnv(config)
    outputs: dict[str, dict[int, np.ndarray]] = {}
    try:
        env.reset(seed=MAP_SEED)
        road_map = env.current_map
        features = road_map.get_map_features(interval=0.5).values()
        surfaces = [np.asarray(f["polygon"])[:, :2] for f in features if f["type"].startswith("LANE_SURFACE_")]
        sidewalks = [np.asarray(f["polygon"])[:, :2] for f in features if f["type"] == "ROAD_EDGE_SIDEWALK"]
        markings = [
            (np.asarray(f["polyline"])[:, :2], False, "YELLOW" in f["type"])
            for f in features
            if f["type"].startswith("ROAD_LINE_SOLID_")
        ]
        for feature in road_map.get_boundary_line_vector(interval=2).values():
            if feature["type"].startswith("ROAD_LINE_BROKEN_"):
                pts = np.asarray(feature["polyline"])[:, :2]
                markings.extend(
                    (pts[i : i + 2], True, "YELLOW" in feature["type"]) for i in range(0, len(pts) - 1, 2)
                )

        engine = env.engine
        sensor = engine.get_sensor("rgb_camera")
        cam = sensor.get_cam()
        cam.reparentTo(engine.render)
        sensor.get_lens().setFov(HORIZONTAL_FOV_DEG)
        engine.cam.node().setLens(sensor.get_lens())
        _paint_ego_vehicle(env.agent)
        ego_height = place_wheel_meshes(env.agent)

        for job_id, replay, frame_indices in jobs:
            replay.surfaces = surfaces
            replay.sidewalks = sidewalks
            replay.markings = markings

            vehicles = {"ego": env.agent}
            heights = {"ego": ego_height}
            spawned_ids: list[str] = []
            try:
                for name, arr in replay.actors.items():
                    if name == "ego":
                        continue
                    p0 = arr[0]
                    obj = engine.spawn_object(
                        TrafficDefaultVehicle,
                        position=(float(p0[0]), float(p0[1])),
                        heading=float(p0[2]),
                        vehicle_config={"navigation_module": None},
                    )
                    if name == replay.partner:
                        distinguish_traffic(obj)
                    else:
                        _paint_gray_vehicle(obj)
                    vehicles[name] = obj
                    heights[name] = place_wheel_meshes(obj)
                    spawned_ids.append(obj.id)

                for name, v in vehicles.items():
                    np.testing.assert_allclose(
                        replay.actors[name][:, 3:5],
                        np.broadcast_to((v.LENGTH, v.WIDTH), replay.actors[name][:, 3:5].shape),
                        atol=1e-3,
                    )

                focus = replay.actors[replay.partner]
                chase_dist = float(JOB_CHASE_DIST.get(job_id, CHASE_DISTANCE_M))
                chase_h = CHASE_HEIGHT_M + 0.14 * max(0.0, chase_dist - CHASE_DISTANCE_M)
                frames: dict[int, np.ndarray] = {}
                for idx in frame_indices:
                    for name, v in vehicles.items():
                        x, y, yaw = map(float, replay.actors[name][idx, :3])
                        v.set_position((x, y), height=heights[name])
                        v.set_heading_theta(yaw)
                    ex, ey, eyaw = map(float, replay.actors["ego"][idx, :3])
                    dx, dy = cos(eyaw), sin(eyaw)
                    tx, ty = focus[idx, :2] - (ex, ey)
                    cam.setPos(ex - chase_dist * dx, ey - chase_dist * dy, chase_h)
                    forward = tx * dx + ty * dy + chase_dist
                    side = -tx * dy + ty * dx
                    yaw_off = float(np.clip(0.25 * atan2(side, max(8.0, forward)), -0.18, 0.18))
                    offset = (LOOK_AHEAD_M + chase_dist) * tan(yaw_off)
                    cam.lookAt(
                        ex + LOOK_AHEAD_M * dx - offset * dy,
                        ey + LOOK_AHEAD_M * dy + offset * dx,
                        LOOK_HEIGHT_M,
                    )
                    engine.camera.setPos(cam.getPos())
                    engine.camera.setHpr(cam.getHpr())
                    engine.pssm.update(Task)
                    engine.graphicsEngine.renderFrame()
                    img = sensor.perceive(to_float=False)[..., ::-1]
                    if img.shape != (*REPLAY_FRAME_SIZE[::-1], 3) or np.ptp(img) < 16:
                        raise RuntimeError(f"Invalid RGB frame for {job_id} at frame {idx}")
                    frames[idx] = np.ascontiguousarray(img)
                outputs[job_id] = frames
            finally:
                if spawned_ids:
                    engine.clear_objects(spawned_ids)
    finally:
        env.close()
    return outputs


def _plot_view(ax, center, width: float) -> None:
    rect = ax.get_position()
    fig = ax.figure
    height = width * rect.height * fig.get_figheight() / (rect.width * fig.get_figwidth())
    cx, cy = center
    ax.set_xlim(cx - width / 2.0, cx + width / 2.0)
    ax.set_ylim(cy - height / 2.0, cy + height / 2.0)


def _scale_bar(ax, width: float) -> None:
    left, mid, right = 0.05 + np.array([0.0, 5.0, 10.0]) / width
    y = 0.09
    ax.plot([left, right], [y, y], color="white", lw=2.8, transform=ax.transAxes, zorder=8)
    ax.plot([left, mid], [y, y], color=INK, lw=1.6, transform=ax.transAxes, zorder=9)
    ax.plot([mid, right], [y, y], color="#8FA0A8", lw=1.6, transform=ax.transAxes, zorder=9)
    ax.plot([left, mid, right], [y] * 3, "|", color=INK, markeredgewidth=0.6, ms=3.2, transform=ax.transAxes, zorder=10)
    ax.annotate(
        "10 m",
        (right, y),
        xycoords="axes fraction",
        xytext=(3.5, 0.0),
        textcoords="offset points",
        va="center",
        color=INK,
        fontsize=6.4,
        zorder=10,
        bbox={"facecolor": "#FBFCFA", "edgecolor": "none", "pad": 0.4, "alpha": 0.9},
    )


def _render_gif(
    title: str,
    view_offset: tuple[float, float],
    view_width: float,
    replay: SimpleNamespace,
    rgb_frames: dict[int, np.ndarray],
    out_path: Path,
) -> Path:
    """Save a crisp side-by-side 3D chase + metric bird's-eye GIF at native 0.1 s cadence."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    center = (
        (replay.actors["ego"][replay.collision, :2] + replay.actors[replay.partner][replay.collision, :2]) / 2.0
        + np.asarray(view_offset, dtype=float)
    )
    ads_name = replay.source["ads"]
    paid_k = replay.source["paid_query"]
    k_str = f"Ours K = {paid_k}" if paid_k is not None else f"Screen #{replay.source['case_index']}"

    fig = plt.figure(figsize=(8.0, 3.0), dpi=120)
    ax_rgb = fig.add_axes([0.015, 0.08, 0.56, 0.80])
    ax_bev = fig.add_axes([0.59, 0.08, 0.395, 0.80])
    ax_rgb.set(xticks=[], yticks=[])
    for sp in ax_rgb.spines.values():
        sp.set(color="#94A3B8", linewidth=0.6)
    indices = sorted(rgb_frames.keys())
    first = rgb_frames[indices[0]]
    if float(first[:20, :, 2].mean()) <= float(first[-20:, :, 2].mean()):
        raise RuntimeError(f"Camera image appears inverted for {title} ({ads_name})")
    img_artist = ax_rgb.imshow(first, origin="upper", interpolation="antialiased")
    paint_map(ax_bev, replay)
    _plot_view(ax_bev, center, view_width)
    _scale_bar(ax_bev, view_width)
    artists = add_vehicles(ax_bev, replay)

    title_txt = fig.text(
        0.5,
        0.935,
        f"{title}  ·  {ads_name}  ·  {k_str}  ·  t = 0.0 s",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=INK,
    )
    fig.legend(
        handles=[
            Patch(facecolor=EGO, label="Ego ADS"),
            Patch(facecolor=TRAFFIC, label="Colliding vehicle"),
            Patch(facecolor=OTHER, label="Background traffic"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.008),
        ncol=3,
        frameon=False,
        fontsize=8.0,
    )

    pil_frames: list[Image.Image] = []
    try:
        for idx in indices:
            img_artist.set_data(rgb_frames[idx])
            update_vehicles(replay, idx, artists)
            tag = "  [COLLISION]" if idx == replay.collision else ""
            title_txt.set_text(f"{title}  ·  {ads_name}  ·  {k_str}  ·  t = {replay.times[idx]:.1f} s{tag}")
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
            pil_frames.append(Image.fromarray(buf))
    finally:
        plt.close(fig)

    save_gif(pil_frames, [float(replay.times[i]) for i in indices], out_path)
    return out_path


def _render_atlas(
    showcase_order: list[tuple[str, str]],
    replays_by_key: dict[tuple[str, str], SimpleNamespace],
    collision_rgb_by_key: dict[tuple[str, str], np.ndarray],
) -> None:
    """Export the 2x4 publication collision atlas matching INVARIANTS Rule 9 as 300 dpi PNG."""
    apply_ieee_style()
    fig, grid = plt.subplots(
        2,
        4,
        figsize=(WIDTH, 3.45),
        gridspec_kw={"left": 0.02, "right": 0.98, "bottom": 0.120, "top": 0.825, "hspace": 0.48, "wspace": 0.085},
    )
    for col, ax in enumerate(grid[0]):
        pos = ax.get_position()
        fig.text(
            pos.x0,
            0.962,
            "MetaDrive 3D chase camera" if col % 2 == 0 else "Bird's-eye view",
            fontsize=8.0,
            fontweight="bold",
            va="top",
            color=INK,
        )

    metas = []
    for case_idx, key in enumerate(showcase_order):
        scene, _ = key
        cfg = SCENE_CONFIG[scene]
        replay = replays_by_key[key]
        metas.append(replay.source)
        left, right = grid[case_idx // 2, (case_idx % 2) * 2 :][:2]
        img = collision_rgb_by_key[key]
        w, h = REPLAY_FRAME_SIZE
        rect = left.get_position()
        ratio = rect.width * fig.get_figwidth() / (rect.height * fig.get_figheight())
        span = min(w, h * ratio)
        left.set(xticks=[], yticks=[])
        for sp in left.spines.values():
            sp.set(color="#94A3B8", linewidth=0.55)
        left.imshow(img, origin="upper", extent=(0, w, 0, h), aspect="auto", interpolation="antialiased")
        left.set_xlim((w - span) / 2.0, (w + span) / 2.0)
        left.set_ylim(0, h)

        paint_map(right, replay)
        center = (
            (replay.actors["ego"][replay.collision, :2] + replay.actors[replay.partner][replay.collision, :2]) / 2.0
            + np.asarray(cfg["view_offset"], dtype=float)
        )
        width = float(cfg["view_width"])
        _plot_view(right, center, width)
        update_vehicles(replay, replay.collision, add_vehicles(right, replay))
        _scale_bar(right, width)

        panel_header(left, 2 * case_idx, cfg.get("atlas_title", cfg["title"]), dy=4.8)
        panel_header(right, 2 * case_idx + 1, "", dy=4.8)
        right.annotate(
            f"{replay.source['ads']} · {replay.source['collision_time_s']:.1f} s · K = {replay.source['paid_query']}",
            xy=(1.0, 1.0),
            xycoords="axes fraction",
            xytext=(0.0, 4.8),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=6.6,
            color=INK,
            annotation_clip=False,
        )

    corners = corner_segments((-1, -1), (1, 1), 0.68)
    event = MplPath(np.reshape(corners, (-1, 2)), [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO] * 4)
    handles = [
        Line2D([], [], lw=0, marker="s", markersize=5.2, color=EGO, label="Ego ADS"),
        Line2D([], [], lw=0, marker="s", markersize=5.2, color=TRAFFIC, label="Colliding vehicle"),
        Line2D([], [], lw=0, marker="s", markersize=5.2, color=OTHER, label="Background traffic"),
        Line2D([], [], lw=1.0, color=EGO, alpha=0.75, label="Recorded trail"),
        Line2D([], [], lw=0, marker=event, mfc="none", mew=0.85, markersize=7.0, color=IMPACT, label="Native collision"),
    ]

    source_data = {"figure": "metadrive_collision_scenes", "cases": metas}
    png_path, _ = save_manuscript_figure(
        fig,
        list(grid.flat),
        "metadrive_collision_scenes",
        source_data,
        handles,
        ncol=5,
        legend_y=0.012,
        legend_fontsize=7.0,
        columnspacing=1.05,
    )
    print(f"[OK] atlas: {png_path}", flush=True)


def main() -> None:
    ev = read_json(RESULTS_DIR / "evaluation.json.gz")
    pbe = read_json(RESULTS_DIR / "platform_b_expansion.json.gz")
    b_tasks = sorted(
        {(r["scene"], r["ads"]) for r in ev["rows"] if r.get("library") == "B"}
        | {(r["scene"], r["ads"]) for r in pbe["rows"]["discovery"]},
        key=lambda x: (SCENE_CONFIG[x[0]]["slot"], ADS_DISPLAY[x[1]]),
    )
    if len(b_tasks) != 26:
        raise RuntimeError(f"Expected 26 Platform B tasks, found {len(b_tasks)}")

    replays_by_key: dict[tuple[str, str], SimpleNamespace] = {}
    catalog_entries: list[dict] = []
    jobs_by_map: dict[str, list[tuple[str, SimpleNamespace, list[int]]]] = defaultdict(list)

    for sc, ads_key in b_tasks:
        replay, meta = _select_task_case(sc, ads_key)
        replays_by_key[(sc, ads_key)] = replay
        catalog_entries.append(meta)
        job_id = f"{sc}::{ads_key}"
        jobs_by_map[SCENE_CONFIG[sc]["map_spec"]].append((job_id, replay, list(range(len(replay.times)))))

    # rounD multi-lane roundabout ('O') full GIF + collision frame
    round_replay, round_meta = _load_roundabout_showcase()
    jobs_by_map["O"].append(("roundabout_showcase", round_replay, list(range(len(round_replay.times)))))

    collision_rgb_by_key: dict[tuple[str, str], np.ndarray] = {}
    round_rgb: np.ndarray | None = None

    for map_spec in ("SrS", "SX", "SSrS", "O"):
        jobs = jobs_by_map[map_spec]
        print(f"Opening MetaDrive map '{map_spec}' for {len(jobs)} zero-step replay jobs...", flush=True)
        rgb_batch = _capture_map_batch(map_spec, jobs)
        for job_id, replay, _ in jobs:
            frames = rgb_batch[job_id]
            if job_id == "roundabout_showcase":
                round_rgb = frames[replay.collision]
                gif_path = _render_gif(
                    "rounD · Multi-lane roundabout",
                    (0.0, 0.0),
                    74.0,
                    replay,
                    frames,
                    GIF_DIR / "multi_lane_roundabout.gif",
                )
                print(f"  [OK] {gif_path.name} ({gif_path.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
                continue

            sc, ads_key = job_id.split("::")
            cfg = SCENE_CONFIG[sc]
            out_path = GIF_DIR / cfg["slug"] / f"{ADS_DISPLAY[ads_key]}.gif"
            _render_gif(cfg["title"], cfg["view_offset"], cfg["view_width"], replay, frames, out_path)
            if (sc, ads_key) in CANONICAL_SHOWCASE:
                top_gif = GIF_DIR / f"{cfg['slug']}.gif"
                shutil.copy2(out_path, top_gif)
                collision_rgb_by_key[(sc, ads_key)] = frames[replay.collision]
            print(
                f"  [OK] {cfg['slug']}/{ADS_DISPLAY[ads_key]}.gif "
                f"(K={replay.source['paid_query']}, flip={replay.source['steering_flip_rate']:.2f}, "
                f"{out_path.stat().st_size / (1024 * 1024):.2f} MB)",
                flush=True,
            )

    showcase_order = [
        ("ramp_arrival_strata", "coptidice"),
        ("two_vehicle_unsignalized_intersection", "cbf_qp"),
        ("two_vehicle_t_junction_merge", "cbf_qp"),
        ("two_vehicle_unprotected_left_turn", "frenet_lattice"),
    ]
    _render_atlas(showcase_order, replays_by_key, collision_rgb_by_key)

    s1_key = ("ramp_arrival_strata", "coptidice")
    s3_key = ("two_vehicle_t_junction_merge", "cbf_qp")
    s2_key = ("two_vehicle_unsignalized_intersection", "cbf_qp")
    assert round_rgb is not None
    render_naturalistic_simulator_figure(
        replays_by_key[s1_key],
        collision_rgb_by_key[s1_key],
        replays_by_key[s3_key],
        collision_rgb_by_key[s3_key],
        replays_by_key[s2_key],
        collision_rgb_by_key[s2_key],
        round_replay,
        round_rgb,
    )

    catalog = {
        "platform": "MetaDrive",
        "seed": SEED,
        "total_task_gifs": len(catalog_entries),
        "showcase_gifs": [
            "ramp_merge.gif",
            "unsignalized_intersection.gif",
            "highway_weaving.gif",
            "unprotected_left_turn.gif",
            "multi_lane_roundabout.gif",
        ],
        "tasks": catalog_entries,
        "roundabout_screening_showcase": round_meta,
    }
    check_forbidden_text(catalog, "metadrive_replay_catalog")
    write_json(AUDITS_DIR / "metadrive_replay_catalog.json", catalog)
    print(f"[OK] catalog: {AUDITS_DIR / 'metadrive_replay_catalog.json'} ({len(catalog_entries)} tasks + 1 roundabout)")


if __name__ == "__main__":
    main()
