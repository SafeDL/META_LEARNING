"""Isolated Scheme 1 MetaDrive conflict-aligned interactive scenes."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import qmc

from controllers.metadrive.macro_dqn import WEIGHT as MACRO_DQN_WEIGHT
from controllers.metadrive.published import MANIFEST, checked_file

METADRIVE_HISTORY_ADS = (
    "md_ppo_expert",
    "ts2c_bc_teacher",
    "copo_inter",
    "coptidice",
)
METADRIVE_TARGET_ADS = (
    "md_idm_policy",
    "target_linear_mpc",
    "ccppo_round",
    "di_drive_macro_dqn",
    "md_ppo_hist",
    "md_sac_hist",
    "md_cdt",
)
METADRIVE_ALL_ADS = METADRIVE_HISTORY_ADS + METADRIVE_TARGET_ADS


@dataclass(frozen=True)
class MetaDriveSceneSpec:
    name: str
    base_scene: str
    routes: tuple[int, ...]
    continuous_fields: tuple[str, ...]
    bounds: dict[str, tuple[float, float]]


METADRIVE_SPECS: dict[str, MetaDriveSceneSpec] = {
    "ramp_merge_conflict": MetaDriveSceneSpec(
        name="ramp_merge_conflict",
        base_scene="ramp_merge",
        routes=(0, 1, 2),
        continuous_fields=("v_ego_mps", "v_traffic_mps", "t_ego_arr_s", "dt_conflict_s"),
        bounds={
            "v_ego_mps": (5.0, 10.5),
            "v_traffic_mps": (7.0, 14.0),
            "t_ego_arr_s": (2.0, 4.0),
            "dt_conflict_s": (-1.4, 0.4),
        },
    ),
    "roundabout_yield_conflict": MetaDriveSceneSpec(
        name="roundabout_yield_conflict",
        base_scene="roundabout_yield",
        routes=(0, 1),
        continuous_fields=("v_ego_mps", "v_traffic_mps", "t_ego_arr_s", "dt_conflict_s"),
        bounds={
            "v_ego_mps": (4.5, 8.5),
            "v_traffic_mps": (5.0, 10.5),
            "t_ego_arr_s": (2.2, 4.2),
            "dt_conflict_s": (-1.4, 0.4),
        },
    ),
    "unsignalized_intersection_conflict": MetaDriveSceneSpec(
        name="unsignalized_intersection_conflict",
        base_scene="unsignalized_intersection",
        routes=(0, 1),
        continuous_fields=("v_ego_mps", "v_traffic_mps", "t_ego_arr_s", "dt_conflict_s"),
        bounds={
            "v_ego_mps": (5.0, 10.5),
            "v_traffic_mps": (5.0, 10.0),
            "t_ego_arr_s": (2.5, 4.5),
            "dt_conflict_s": (-1.5, 1.5),
        },
    ),
    "curve_following_conflict": MetaDriveSceneSpec(
        name="curve_following_conflict",
        base_scene="curve_following",
        routes=(0, 1),
        continuous_fields=("v_ego_mps", "v_traffic_mps", "initial_gap_m", "lead_station_offset_m"),
        bounds={
            "v_ego_mps": (6.5, 11.5),
            "v_traffic_mps": (2.5, 7.5),
            "initial_gap_m": (12.0, 28.0),
            "lead_station_offset_m": (8.0, 24.0),
        },
    ),
}

METADRIVE_SCENE_ORDER = tuple(METADRIVE_SPECS.keys())


def verify_independent_metadrive_actors() -> dict[str, str]:
    """Verify all published MetaDrive checkpoints in the Scheme 1 roster have distinct SHA-256."""
    catalog = json.loads(MANIFEST.read_text(encoding="utf-8"))
    osrl_catalog = json.loads(MANIFEST.with_name("osrl_candidates.json").read_text(encoding="utf-8"))
    profiles = catalog["profiles"] | catalog["candidates"] | osrl_catalog
    identities: dict[str, str] = {}
    for name in METADRIVE_ALL_ADS:
        if name in ("md_idm_policy", "target_linear_mpc"):
            identities[name] = f"analytic:{name}"
            continue
        if name == "di_drive_macro_dqn":
            identities[name] = MACRO_DQN_WEIGHT["sha256"]
            continue
        entry = profiles[name]
        path = checked_file(entry["checkpoint"])
        identities[name] = entry["checkpoint"]["sha256"]
        if not path.exists():
            raise FileNotFoundError(f"Missing checkpoint for {name}: {path}")
    if len(set(identities.values())) != len(METADRIVE_ALL_ADS):
        raise ValueError("MetaDrive Scheme 1 roster contains duplicate actor weights")
    return identities


def conflict_to_rollout(scene: str, coord: tuple[Any, ...]) -> tuple[int, float, float, float, float]:
    """Map conflict-aligned coordinates to Rollout/CurveRollout (route, d_ego, d_traffic, v_ego, v_traffic)."""
    route = int(coord[0])
    if scene == "curve_following_conflict":
        _, v_ego, v_traffic, initial_gap_m, lead_offset_m = coord
        d_traffic = round(float(lead_offset_m), 2)
        d_ego = round(float(lead_offset_m) + float(initial_gap_m), 2)
        return (route, d_ego, d_traffic, float(v_ego), float(v_traffic))
    _, v_ego, v_traffic, t_ego_arr, dt_conflict = coord
    d_ego = round(float(v_ego) * float(t_ego_arr), 2)
    d_traffic = round(float(v_traffic) * (float(t_ego_arr) + float(dt_conflict)), 2)
    return (route, d_ego, d_traffic, float(v_ego), float(v_traffic))


def load_scene_routes(scene: str) -> dict[int, Any]:
    """Load ConflictRoutes for each variant of a MetaDrive scene."""
    from metadrive import MetaDriveEnv

    from experiments.collection.metadrive.gate_zero import SEED, road_config
    from experiments.collection.metadrive.scenes import HORIZON, MAPS, ConflictRoutes, conflict_routes
    from driving_envs.metadrive.scenario.adapters import curve

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    spec = METADRIVE_SPECS[scene]
    map_spec = "SC" if spec.base_scene == "curve_following" else MAPS[spec.base_scene]
    cfg = road_config(map_spec, HORIZON, False)
    cfg["random_spawn_lane_index"] = False
    env = MetaDriveEnv(cfg)
    try:
        env.reset(seed=SEED)
        routes: dict[int, Any] = {}
        for variant in spec.routes:
            if spec.base_scene == "curve_following":
                rt, st = curve.following_route(env, variant)
                routes[variant] = ConflictRoutes(rt, rt, st, st)
            else:
                routes[variant] = conflict_routes(env, spec.base_scene, variant)
        return routes
    finally:
        env.close()


def passes_metadrive_prefilter(
    scene: str,
    coord: tuple[Any, ...],
    routes: dict[int, Any] | None = None,
) -> bool:
    """Enforce geometric feasibility and minimum 12 m initial separation / > 1.2 s TTC."""
    rollout_coord = conflict_to_rollout(scene, coord)
    route, d_ego, d_traffic, v_ego, v_traffic = rollout_coord
    if scene == "curve_following_conflict":
        _, _, _, initial_gap_m, _ = coord
        if initial_gap_m < 12.0 or d_traffic < 5.0:
            return False
        if (initial_gap_m - 5.0) / max(v_ego - v_traffic, 1e-6) <= 1.2:
            return False
        if routes is not None:
            station = float(routes[route].ego_conflict_m)
            if d_ego > station - 6.0:
                return False
        return True

    _, _, _, t_ego_arr, dt_conflict = coord
    if t_ego_arr + dt_conflict < 1.8:
        return False
    if d_ego < 12.0 or d_traffic < 12.0:
        return False
    if routes is not None:
        cr = routes[route]
        if d_ego > cr.ego_conflict_m - 5.0 or d_traffic > cr.traffic_conflict_m - 4.0:
            return False
        pos_ego = cr.ego.position_at_s(cr.ego_conflict_m - d_ego)
        pos_tr = cr.traffic.position_at_s(cr.traffic_conflict_m - d_traffic)
        if float(np.linalg.norm(pos_ego - pos_tr)) < 12.0:
            return False
    return True


def sample_metadrive_sobol_candidates(
    scene: str,
    count: int,
    seed: int,
    excluded: set[tuple[Any, ...]] | tuple[tuple[Any, ...], ...] = (),
    routes: dict[int, Any] | None = None,
) -> list[dict[str, Any]]:
    """Sample count deterministic Sobol conflict-aligned candidates."""
    spec = METADRIVE_SPECS[scene]
    excluded_set = {tuple(x) for x in excluded}
    dim = 1 + len(spec.continuous_fields)
    engine = qmc.Sobol(d=dim, scramble=True, seed=seed)
    candidates: list[dict[str, Any]] = []
    batch = max(64, count * 4)
    idx = 0
    while len(candidates) < count:
        pts = engine.random(batch)
        for row in pts:
            route_idx = min(len(spec.routes) - 1, int(row[0] * len(spec.routes)))
            route = spec.routes[route_idx]
            vals = []
            for k, field in enumerate(spec.continuous_fields):
                lo, hi = spec.bounds[field]
                vals.append(round(float(lo + row[k + 1] * (hi - lo)), 2))
            coord = (route, *vals)
            idx += 1
            if coord in excluded_set:
                continue
            if not passes_metadrive_prefilter(scene, coord, routes=routes):
                continue
            excluded_set.add(coord)
            candidates.append(
                {
                    "coordinate": list(coord),
                    "rollout_coordinate": list(conflict_to_rollout(scene, coord)),
                    "features": [float(x) for x in coord],
                }
            )
            if len(candidates) >= count:
                break
        if idx > count * 200:
            raise RuntimeError(f"Sobol pre-filter rejected too many MetaDrive samples for {scene}")
    return candidates


def make_rollout(scene: str, profile: str):
    """Instantiate native MetaDrive Rollout or CurveRollout with consistent CDT penalty config."""
    from experiments.collection.metadrive.curve_collection import CurveRollout
    from experiments.collection.metadrive.rollout import Rollout

    spec = METADRIVE_SPECS[scene]
    if spec.base_scene == "curve_following":
        trial = CurveRollout(profile)
        if profile == "md_cdt":
            trial.env.config["crash_vehicle_penalty"] = 0.0
        return trial
    return Rollout(spec.base_scene, profile)


def execute_metadrive_batch(
    scene: str,
    profile: str,
    candidates: list[dict[str, Any]],
    *,
    include_collision_time: bool = False,
) -> list[dict[str, Any]]:
    """Run a batch of conflict-aligned MetaDrive candidates in one reused Rollout."""
    from experiments.collection.metadrive.audit_feedback import recompute
    from experiments.collection.metadrive.feedback import minimum_envelope_clearance, rss_margin
    from experiments.collection.metadrive.physical import validate_row

    trial = make_rollout(scene, profile)
    rows: list[dict[str, Any]] = []
    try:
        for item in candidates:
            rcoord = tuple(item["rollout_coordinate"])
            started = time.perf_counter()
            row = trial.run(rcoord, with_traffic=True)
            route = trial.routes[rcoord[0]].ego
            row["rss_margin"] = rss_margin(row["trajectory"], route)
            row["rss_recompute_error"] = abs(row["rss_margin"] - recompute(row["trajectory"], route))
            row["minimum_envelope_clearance_m"] = minimum_envelope_clearance(row["trajectory"])
            validate_row(row)
            collision = bool(row["crash_vehicle"])
            out_of_road = bool(row["out_of_road"])
            rows.append(
                {
                    "coordinate": item["coordinate"],
                    "rollout_coordinate": item["rollout_coordinate"],
                    "features": item["features"],
                    "collision": collision,
                    "out_of_road": out_of_road,
                    "noncollision_offroad": bool(out_of_road and not collision),
                    "traffic_left_road": bool(row["traffic_left_road"]),
                    "rss_margin": float(row["rss_margin"]),
                    "rss_risk": float(-row["rss_margin"]),
                    "rss_recompute_error": float(row["rss_recompute_error"]),
                    "minimum_clearance_m": float(row["minimum_envelope_clearance_m"]),
                    "steps": int(row["steps"]),
                    "events": list(row["events"]),
                    "wall_s": float(time.perf_counter() - started),
                }
            )
            if include_collision_time:
                config = trial.env.config
                dt = config["physics_world_step_size"] * config["decision_repeat"]
                rows[-1]["first_collision_s"] = next(
                    (round(tick * dt, 6) for tick, events in row["events_by_tick"]
                     if "crash_vehicle" in events),
                    None,
                )
        return rows
    finally:
        trial.close()
