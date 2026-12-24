"""Isolated Scheme 1 HighwayEnv high-dimensional multi-actor interactive scenes."""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Obstacle
from scipy.stats import qmc

from experiments.rss import trajectory_margin
from experiments.schema import Scenario
from driving_envs.highway.collision_env import (
    CollisionWorld,
    ScheduledVehicle,
    collision_ttc,
)
from driving_envs.highway.observation import VehicleState
from driving_envs.highway.timing import DECISION_HZ

ROOT = Path(__file__).resolve().parents[3]
LANES = (0.0, 4.0, 8.0)
DURATION_S = 10.0
ENVIRONMENT_SEED = 81001

HIGHWAY_HISTORY_ADS = (
    "history_idm_mobil",
    "history_fvdm_lane",
    "history_linear_mpc",
    "history_nonlinear_trajectory",
)
HIGHWAY_TARGET_ADS = (
    "target_idm_mobil",
    "target_linear_mpc",
    "target_uct",
    "target_ppo",
    "online_mc_ppo",
    "continuous_sac",
    "social_attention_ddqn",
    "decision_transformer",
)
HIGHWAY_ALL_ADS = HIGHWAY_HISTORY_ADS + HIGHWAY_TARGET_ADS


@dataclass(frozen=True)
class HighwaySceneSpec:
    kind: str
    continuous_fields: tuple[str, ...]
    bounds: dict[str, tuple[float, float]]
    has_side: bool = True


HIGHWAY_SPECS: dict[str, HighwaySceneSpec] = {
    "double_squeeze_cut_in": HighwaySceneSpec(
        kind="double_squeeze_cut_in",
        continuous_fields=(
            "ego_speed_mps",
            "cutin_gap_m",
            "cutin_rel_speed_mps",
            "cutin_brake_delay_s",
            "cutin_decel_mps2",
            "escape_rear_gap_m",
        ),
        bounds={
            "ego_speed_mps": (22.0, 32.0),
            "cutin_gap_m": (10.0, 28.0),
            "cutin_rel_speed_mps": (-7.0, 1.0),
            "cutin_brake_delay_s": (0.4, 2.0),
            "cutin_decel_mps2": (3.5, 8.0),
            "escape_rear_gap_m": (12.0, 36.0),
        },
        has_side=True,
    ),
    "occluded_cutout_corridor": HighwaySceneSpec(
        kind="occluded_cutout_corridor",
        continuous_fields=(
            "ego_speed_mps",
            "lead_gap_m",
            "obstacle_dist_m",
            "rear_gap_m",
            "rear_speed_mps",
        ),
        bounds={
            "ego_speed_mps": (20.0, 30.0),
            "lead_gap_m": (18.0, 36.0),
            "obstacle_dist_m": (72.0, 130.0),
            "rear_gap_m": (14.0, 40.0),
            "rear_speed_mps": (20.0, 33.0),
        },
        has_side=False,
    ),
    "cooperative_lane_change_gap": HighwaySceneSpec(
        kind="cooperative_lane_change_gap",
        continuous_fields=(
            "ego_speed_mps",
            "lead_gap_m",
            "lead_speed_mps",
            "adj_front_gap_m",
            "adj_rear_gap_m",
            "adj_rear_speed_mps",
        ),
        bounds={
            "ego_speed_mps": (22.0, 32.0),
            "lead_gap_m": (16.0, 38.0),
            "lead_speed_mps": (10.0, 20.0),
            "adj_front_gap_m": (14.0, 42.0),
            "adj_rear_gap_m": (14.0, 42.0),
            "adj_rear_speed_mps": (22.0, 34.0),
        },
        has_side=True,
    ),
    "wide_open_lane_change_gap": HighwaySceneSpec(
        kind="wide_open_lane_change_gap",
        continuous_fields=(
            "ego_speed_mps",
            "lead_gap_m",
            "lead_speed_mps",
            "adj_front_gap_m",
            "adj_rear_gap_m",
            "adj_rear_speed_mps",
        ),
        bounds={
            "ego_speed_mps": (22.0, 32.0),
            "lead_gap_m": (22.0, 54.0),
            "lead_speed_mps": (16.0, 24.0),
            "adj_front_gap_m": (16.0, 48.0),
            "adj_rear_gap_m": (16.0, 48.0),
            "adj_rear_speed_mps": (22.0, 34.0),
        },
    ),
    "staggered_multi_lane_braking": HighwaySceneSpec(
        kind="staggered_multi_lane_braking",
        continuous_fields=(
            "ego_speed_mps",
            "lead_gap_m",
            "lead_decel_mps2",
            "brake_onset_s",
            "adj_offset_m",
            "adj_speed_mps",
        ),
        bounds={
            "ego_speed_mps": (22.0, 32.0),
            "lead_gap_m": (12.0, 28.0),
            "lead_decel_mps2": (4.5, 8.5),
            "brake_onset_s": (0.2, 1.8),
            "adj_offset_m": (-22.0, 22.0),
            "adj_speed_mps": (18.0, 33.0),
        },
        has_side=True,
    ),
}

HIGHWAY_SCENE_ORDER = tuple(HIGHWAY_SPECS.keys())


class StagedScheduledVehicle(ScheduledVehicle):
    """ScheduledVehicle with separate lane-change and braking onset times."""

    def __init__(
        self,
        road,
        x,
        y,
        speed,
        *,
        lane_change_time=math.inf,
        brake_time=math.inf,
        deceleration=0.0,
        ramp=0.5,
        destination_y=None,
        duration=2.0,
        reactive=False,
    ):
        super().__init__(
            road,
            x,
            y,
            speed,
            event_time=brake_time,
            deceleration=deceleration,
            ramp=ramp,
            destination_y=destination_y,
            duration=duration,
            reactive=reactive,
        )
        self.lane_change_time = lane_change_time
        self.brake_time = brake_time

    def act(self, action=None):
        if action is not None:
            raise ValueError("Background intent has exactly one owner")
        t_brake = max(0.0, self.elapsed - self.brake_time)
        fraction = (
            float(self.elapsed >= self.brake_time)
            if self.ramp == 0
            else min(1.0, t_brake / self.ramp)
        )
        acceleration = -self.deceleration * fraction
        target_y, lateral_speed = self.initial_y, 0.0
        if self.destination_y is not None and self.elapsed >= self.lane_change_time:
            t_lc = max(0.0, self.elapsed - self.lane_change_time)
            s = min(1.0, t_lc / self.duration)
            delta = self.destination_y - self.initial_y
            target_y += delta * (10 * s**3 - 15 * s**4 + 6 * s**5)
            lateral_speed = delta * 30 * s**2 * (1 - s) ** 2 / self.duration
        from controllers.highway.control import Control

        heading_ref = np.clip(
            math.atan2(lateral_speed + 2.0 * (target_y - self.position[1]), max(self.speed, 2)),
            -0.45,
            0.45,
        )
        steering = math.atan(self.LENGTH * 3 * (heading_ref - self.heading) / max(self.speed, 2))
        if self.reactive:
            fronts = [
                v
                for v in self.road.vehicles
                if v is not self
                and v.position[0] > self.position[0]
                and abs(v.position[1] - self.position[1]) < 2.2
            ]
            free = 2.0 * (1.0 - (self.speed / max(self.cruise_speed, 1.0)) ** 4)
            if fronts:
                front = min(fronts, key=lambda v: v.position[0])
                gap = max(
                    0.1,
                    front.position[0] - self.position[0] - (self.LENGTH + front.LENGTH) / 2.0,
                )
                wanted = 2.0 + max(
                    0.0,
                    1.5 * self.speed
                    + self.speed * (self.speed - front.speed) / (2.0 * math.sqrt(6.0)),
                )
                free -= 2.0 * (wanted / gap) ** 2
            acceleration = min(acceleration, free)
        command = Control(float(acceleration), steering).limited(self.speed, self.LENGTH)
        self.longitudinal_acceleration = command.acceleration
        Vehicle.act(self, command.__dict__.copy())


def validate_interactive(scenario: Scenario) -> None:
    if scenario.kind not in HIGHWAY_SPECS:
        raise ValueError(f"Unsupported interactive HighwayEnv scenario: {scenario.kind}")
    spec = HIGHWAY_SPECS[scenario.kind]
    for field in spec.continuous_fields:
        if field not in scenario.parameters or not math.isfinite(scenario.parameters[field]):
            raise ValueError(f"Missing or non-finite parameter {field} for {scenario.kind}")
    if spec.has_side and scenario.categories.get("side") not in ("left", "right"):
        raise ValueError(f"Missing or invalid side category for {scenario.kind}")


def build_initial_states(scenario: Scenario) -> list[VehicleState]:
    """Construct initial VehicleStates purely for fast kinematic pre-filtering."""
    validate_interactive(scenario)
    p = scenario.parameters
    kind = scenario.kind
    ego_v = float(p["ego_speed_mps"])
    states = [VehicleState("ego", 100.0, 4.0, ego_v, 0.0)]
    if kind == "double_squeeze_cut_in":
        y_cut = 0.0 if scenario.categories["side"] == "left" else 8.0
        y_esc = 8.0 if y_cut == 0.0 else 0.0
        v_cut = max(10.0, ego_v + float(p["cutin_rel_speed_mps"]))
        states.append(VehicleState("cut_in", 105.0 + float(p["cutin_gap_m"]), y_cut, v_cut, 0.0))
        states.append(
            VehicleState(
                "escape_rear",
                95.0 - float(p["escape_rear_gap_m"]),
                y_esc,
                min(36.0, ego_v + 4.0),
                0.0,
            )
        )
    elif kind == "occluded_cutout_corridor":
        states.append(
            VehicleState("lead", 106.5 + float(p["lead_gap_m"]), 4.0, ego_v, 0.0, length=8.0, width=2.5)
        )
        states.append(VehicleState("obstacle", 100.0 + float(p["obstacle_dist_m"]), 4.0, 0.0, 0.0))
        states.append(
            VehicleState("escape_rear", 95.0 - float(p["rear_gap_m"]), 8.0, float(p["rear_speed_mps"]), 0.0)
        )
        states.append(VehicleState("cutout_guard", 80.0, 0.0, ego_v, 0.0))
    elif kind in ("cooperative_lane_change_gap", "wide_open_lane_change_gap"):
        y_side = 0.0 if scenario.categories["side"] == "left" else 8.0
        y_other = 8.0 if y_side == 0.0 else 0.0
        v_lead = float(p["lead_speed_mps"])
        v_rear = float(p["adj_rear_speed_mps"])
        states.append(VehicleState("lead", 105.0 + float(p["lead_gap_m"]), 4.0, v_lead, 0.0))
        states.append(
            VehicleState("adj_front", 105.0 + float(p["adj_front_gap_m"]), y_side, max(12.0, v_rear - 1.0), 0.0)
        )
        states.append(VehicleState("adj_rear", 95.0 - float(p["adj_rear_gap_m"]), y_side, v_rear, 0.0))
        if kind == "wide_open_lane_change_gap":
            states.append(VehicleState(
                "other_rear", 95.0 - float(p["adj_rear_gap_m"]), y_other, min(34.0, ego_v + 2.0), 0.0
            ))
        else:
            states.append(VehicleState("other_blocker", 105.0 + float(p["lead_gap_m"]), y_other, v_lead, 0.0))
    elif kind == "staggered_multi_lane_braking":
        y_side = 0.0 if scenario.categories["side"] == "left" else 8.0
        y_other = 8.0 if y_side == 0.0 else 0.0
        states.append(VehicleState("lead", 105.0 + float(p["lead_gap_m"]), 4.0, ego_v, 0.0))
        states.append(
            VehicleState(
                "adj_main", 100.0 + float(p["adj_offset_m"]), y_side, float(p["adj_speed_mps"]), 0.0
            )
        )
        states.append(
            VehicleState(
                "adj_other", 100.0 - float(p["adj_offset_m"]), y_other, max(14.0, ego_v - 3.0), 0.0
            )
        )
    return states


def passes_kinematic_prefilter(scenario: Scenario) -> bool:
    """Reject initial intersections and unavoidable kinematic corner collisions (TTC <= 1.2 s)."""
    states = build_initial_states(scenario)
    ego = states[0]
    others = states[1:]
    polys = [s.polygon() for s in states]
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            if polys[i].intersects(polys[j]):
                return False
    for other in others:
        if abs(other.y - ego.y) < 2.2:
            clearance = abs(other.x - ego.x) - (ego.length + other.length) / 2.0
            if clearance < 12.0:
                return False
            if collision_ttc(ego, other) <= 1.2:
                return False
    p = scenario.parameters
    if scenario.kind == "double_squeeze_cut_in":
        v_cut = max(10.0, float(p["ego_speed_mps"]) + float(p["cutin_rel_speed_mps"]))
        if float(p["cutin_gap_m"]) / max(float(p["ego_speed_mps"]) - v_cut, 1e-6) <= 1.2:
            return False
    elif scenario.kind == "occluded_cutout_corridor":
        if float(p["obstacle_dist_m"]) < float(p["lead_gap_m"]) + 22.0:
            return False
        if (float(p["obstacle_dist_m"]) - 5.0) / max(float(p["ego_speed_mps"]), 1e-6) <= 1.8:
            return False
    elif scenario.kind in ("cooperative_lane_change_gap", "wide_open_lane_change_gap"):
        if float(p["lead_gap_m"]) / max(float(p["ego_speed_mps"]) - float(p["lead_speed_mps"]), 1e-6) <= 1.2:
            return False
    return True


class InteractiveCollisionWorld(CollisionWorld):
    """Isolated 3-lane CollisionWorld for Scheme 1 multi-actor interactive scenarios."""

    def __init__(
        self,
        scenario: Scenario,
        *,
        environment_seed: int = ENVIRONMENT_SEED,
        duration_s: float = DURATION_S,
        config: dict[str, Any] | None = None,
        render_mode: str | None = None,
    ):
        validate_interactive(scenario)
        if duration_s <= 0 or not math.isclose(
            duration_s * DECISION_HZ, round(duration_s * DECISION_HZ)
        ):
            raise ValueError("Episode duration must be a positive multiple of the decision interval")
        self.scenario = scenario
        self.environment_seed = environment_seed
        self.duration_s = duration_s
        self.lane_centers = LANES
        AbstractEnv.__init__(self, config=config, render_mode=render_mode)

    def add(self, role, x, y, speed, **schedule):
        actor = StagedScheduledVehicle(self.road, x, y, speed, **schedule)
        actor.actor_id = role
        self.actors[role] = actor
        return actor

    def _create_traffic(self):
        p, kind = self.scenario.parameters, self.scenario.kind
        ego_v = float(p["ego_speed_mps"])
        if kind == "double_squeeze_cut_in":
            y_cut = 0.0 if self.scenario.categories["side"] == "left" else 8.0
            y_esc = 8.0 if y_cut == 0.0 else 0.0
            v_cut = max(10.0, ego_v + float(p["cutin_rel_speed_mps"]))
            self.add(
                "cut_in",
                105.0 + float(p["cutin_gap_m"]),
                y_cut,
                v_cut,
                lane_change_time=0.0,
                destination_y=4.0,
                duration=2.0,
                brake_time=float(p["cutin_brake_delay_s"]),
                deceleration=float(p["cutin_decel_mps2"]),
                ramp=0.5,
            )
            self.add(
                "escape_rear",
                95.0 - float(p["escape_rear_gap_m"]),
                y_esc,
                min(36.0, ego_v + 4.0),
                reactive=False,
            )
        elif kind == "occluded_cutout_corridor":
            lead = self.add(
                "lead",
                106.5 + float(p["lead_gap_m"]),
                4.0,
                ego_v,
                lane_change_time=0.0,
                destination_y=0.0,
                duration=1.8,
            )
            lead.LENGTH = 8.0
            lead.WIDTH = 2.5
            obstacle = Obstacle(self.road, [100.0 + float(p["obstacle_dist_m"]), 4.0])
            obstacle.actor_id = "obstacle"
            self.actors["obstacle"] = obstacle
            self.add(
                "escape_rear",
                95.0 - float(p["rear_gap_m"]),
                8.0,
                float(p["rear_speed_mps"]),
                reactive=False,
            )
            self.add("cutout_guard", 80.0, 0.0, ego_v, reactive=False)
        elif kind == "cooperative_lane_change_gap":
            y_side = 0.0 if self.scenario.categories["side"] == "left" else 8.0
            y_other = 8.0 if y_side == 0.0 else 0.0
            v_lead = float(p["lead_speed_mps"])
            v_rear = float(p["adj_rear_speed_mps"])
            self.add("lead", 105.0 + float(p["lead_gap_m"]), 4.0, v_lead)
            self.add(
                "adj_front",
                105.0 + float(p["adj_front_gap_m"]),
                y_side,
                max(12.0, v_rear - 1.0),
            )
            self.add(
                "adj_rear",
                95.0 - float(p["adj_rear_gap_m"]),
                y_side,
                v_rear,
                reactive=False,
            )
            self.add("other_blocker", 105.0 + float(p["lead_gap_m"]), y_other, v_lead)
        elif kind == "wide_open_lane_change_gap":
            for actor in build_initial_states(self.scenario)[1:]:
                self.add(actor.actor_id, actor.x, actor.y, actor.speed,
                         reactive=actor.actor_id in ("lead", "adj_front"))
        elif kind == "staggered_multi_lane_braking":
            y_side = 0.0 if self.scenario.categories["side"] == "left" else 8.0
            y_other = 8.0 if y_side == 0.0 else 0.0
            self.add(
                "lead",
                105.0 + float(p["lead_gap_m"]),
                4.0,
                ego_v,
                brake_time=float(p["brake_onset_s"]),
                deceleration=float(p["lead_decel_mps2"]),
                ramp=0.4,
            )
            self.add(
                "adj_main",
                100.0 + float(p["adj_offset_m"]),
                y_side,
                float(p["adj_speed_mps"]),
            )
            self.add(
                "adj_other",
                100.0 - float(p["adj_offset_m"]),
                y_other,
                max(14.0, ego_v - 3.0),
            )
        else:
            raise ValueError(f"Unsupported interactive scenario: {kind}")


def scenario_coordinate(scenario: Scenario) -> tuple[Any, ...]:
    spec = HIGHWAY_SPECS[scenario.kind]
    vals = [round(float(scenario.parameters[f]), 2) for f in spec.continuous_fields]
    if spec.has_side:
        return (scenario.categories["side"], *vals)
    return tuple(vals)


def scenario_feature_vector(scenario: Scenario) -> list[float]:
    spec = HIGHWAY_SPECS[scenario.kind]
    vec = [float(scenario.parameters[f]) for f in spec.continuous_fields]
    if spec.has_side:
        vec.append(0.0 if scenario.categories["side"] == "left" else 1.0)
    return vec


def sample_sobol_candidates(
    scene: str,
    count: int,
    seed: int,
    excluded: set[tuple[Any, ...]] | tuple[tuple[Any, ...], ...] = (),
) -> list[Scenario]:
    """Generate count deterministic Sobol candidates passing pre-filter and blacklist."""
    spec = HIGHWAY_SPECS[scene]
    excluded_set = {tuple(x) for x in excluded}
    dim = len(spec.continuous_fields) + (1 if spec.has_side else 0)
    engine = qmc.Sobol(d=dim, scramble=True, seed=seed)
    candidates: list[Scenario] = []
    batch = max(64, count * 4)
    idx = 0
    while len(candidates) < count:
        pts = engine.random(batch)
        for row in pts:
            params: dict[str, float] = {}
            for k, field in enumerate(spec.continuous_fields):
                lo, hi = spec.bounds[field]
                params[field] = round(float(lo + row[k] * (hi - lo)), 2)
            cats: dict[str, str] = {}
            if spec.has_side:
                cats["side"] = "left" if row[-1] < 0.5 else "right"
            sc = Scenario(f"{scene}_{seed}_{idx:05d}", scene, params, cats)
            idx += 1
            coord = scenario_coordinate(sc)
            if coord in excluded_set:
                continue
            if not passes_kinematic_prefilter(sc):
                continue
            excluded_set.add(coord)
            candidates.append(sc)
            if len(candidates) >= count:
                break
        if idx > count * 200:
            raise RuntimeError(f"Sobol pre-filter rejected too many samples for {scene}")
    return candidates


def _ensure_highway_paths() -> None:
    paths = (
        ROOT / "cache/highway_agents/dependencies",
        ROOT / "cache/highway_agents/upstream/rl-agents-84df15ea977271e6a4d015f10f9f355f7e866890",
        ROOT / "cache/highway_agents/highway_dt",
    )
    for p in paths:
        sp = str(p)
        if sp not in sys.path:
            sys.path.append(sp)


def load_highway_ads(sut_id: str):
    """Load any Scheme 1 HighwayEnv ADS behind the common visible-world interface."""
    _ensure_highway_paths()
    if sut_id == "continuous_sac":
        from controllers.highway.continuous_sac import create as create_sac

        return create_sac()
    if sut_id in ("online_mc_ppo", "social_attention_ddqn", "decision_transformer"):
        from controllers.highway.public_agents import create as create_public

        return create_public(sut_id)
    from controllers.highway.factory import create as create_factory

    return create_factory(sut_id)


def execute_interactive(
    policy,
    scenario: Scenario,
    *,
    environment_seed: int = ENVIRONMENT_SEED,
    duration_s: float = DURATION_S,
    include_collision_time: bool = False,
) -> dict[str, Any]:
    """Execute one episode in InteractiveCollisionWorld and compute native + RSS metrics."""
    started = time.perf_counter()
    world = InteractiveCollisionWorld(
        scenario=scenario,
        environment_seed=environment_seed,
        duration_s=duration_s,
    )
    try:
        world.reset(seed=environment_seed)
        while not world.terminal:
            world.advance(policy.act(world.visible_world()))
        rss = trajectory_margin(world.trace)
        collision = bool(world.ego.crashed)
        road_dep = "road_departure" in world.violations
        result = {
            "coordinate": list(scenario_coordinate(scenario)),
            "features": scenario_feature_vector(scenario),
            "collision": collision,
            "road_departure": road_dep,
            "noncollision_offroad": bool(road_dep and not collision),
            "rss_margin": float(rss["minimum_margin"]),
            "rss_risk": float(rss["risk"]),
            "min_clearance": float(world.min_clearance),
            "min_ttc": float(world.min_ttc) if math.isfinite(world.min_ttc) else None,
            "collision_partner": world.collision_partner,
            "steps": int(world.decisions),
            "wall_s": float(time.perf_counter() - started),
        }
        if include_collision_time:
            result["first_collision_s"] = next(
                (frame["time_s"] for frame in world.trace if frame["collision"]), None
            )
        return result
    finally:
        world.close()
