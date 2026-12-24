"""Run one physical MetaDrive case and capture native termination and trajectory data."""

import math
import os
import time

import numpy as np

from controllers.metadrive.macro_dqn import MacroDQN
from controllers.metadrive.planner_transfer import PLANNER_ID, RouteMPC
from controllers.metadrive.published import CDTPolicy, load_profile_for_audit
from controllers.metadrive.shield import BrakingShield
from experiments.collection.metadrive.gate_zero import SEED, road_config
from experiments.collection.metadrive.scenes import HORIZON, MAPS, conflict_routes, spawn_on_route
from experiments.collection.metadrive.verify_candidates import load_osrl
from driving_envs.metadrive.scenario.route_geometry import wrap_to_pi

HISTORIES = ("md_ppo_expert", "ts2c_bc_teacher", "copo_inter", "coptidice")
TARGET_CANDIDATES = ("ccppo_round", "md_idm_policy", "di_drive_macro_dqn", "md_cdt", "shielded_policy")
EXTRA_CANDIDATES = ("aim_ppo_teacher", PLANNER_ID)
EVENTS = ("crash_vehicle", "crash_object", "crash_building", "crash_sidewalk", "crash_human",
          "out_of_road", "arrive_dest", "max_step")


def traffic_action(vehicle, route, speed):
    projection = route.projection(vehicle.position, vehicle.heading_theta)
    lookahead = max(3.0, vehicle.speed * 0.5)
    target = route.position_at_s(projection.s_m + lookahead)
    relative = target - vehicle.position
    error = wrap_to_pi(math.atan2(relative[1], relative[0]) - vehicle.heading_theta)
    wheelbase = vehicle.FRONT_WHEELBASE + vehicle.REAR_WHEELBASE
    steer = math.atan2(2 * wheelbase * math.sin(error), lookahead)
    remaining = max(0, route.length_m - projection.s_m - 3.0)
    desired_speed = min(speed, math.sqrt(4.0 * remaining))
    return np.clip([steer / math.radians(vehicle.max_steering), (desired_speed - vehicle.speed) / 2], -1, 1)


def vehicle_state(vehicle):
    return [*vehicle.position, *vehicle.velocity, vehicle.heading_theta, vehicle.LENGTH, vehicle.WIDTH]


class Rollout:
    def __init__(self, scene, profile):
        from metadrive import MetaDriveEnv

        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        config = road_config(MAPS[scene], HORIZON, profile == "md_ppo_expert")
        config.update(random_spawn_lane_index=False)
        if profile in ("shielded_policy", PLANNER_ID):
            config["vehicle_config"]["lidar"]["num_others"] = 1
        if profile == "md_cdt":
            config["crash_vehicle_penalty"] = 0.0
        self.env = MetaDriveEnv(config)
        self.profile = profile
        self.scene = scene
        self.routes = {}
        self.traffic = None

    def close(self):
        self.env.close()

    def make_policy(self):
        from metadrive.policy.idm_policy import IDMPolicy

        name, env = self.profile, self.env
        if name == "md_idm_policy":
            policy = IDMPolicy(env.agent, SEED)
            return lambda obs, tick: policy.act(), policy
        if name == "di_drive_macro_dqn":
            policy = MacroDQN(env)
            return lambda obs, tick: policy.act(tick), policy
        if name == "md_cdt":
            policy = CDTPolicy()
            return lambda obs, tick: policy.act(obs), policy
        if name == "shielded_policy":
            policy = BrakingShield(load_profile_for_audit("md_ppo_hist"), env.agent)
            return lambda obs, tick: policy.act(obs), policy
        if name == PLANNER_ID:
            policy = RouteMPC(env)
            return lambda obs, tick: policy.act(env.agent, tick, obs), policy
        if name == "coptidice":
            policy = load_osrl(name)
        else:
            policy = load_profile_for_audit("md_ppo_hist" if name == "aim_ppo_teacher" else name)
        return lambda obs, tick: policy(obs), policy

    def run(self, coordinate, with_traffic=True, on_frame=None):
        from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle

        start = time.perf_counter()
        variant, ego_distance, traffic_distance, ego_speed, traffic_speed = coordinate
        env = self.env
        if self.traffic is not None:
            env.engine.clear_objects([self.traffic.id])
            self.traffic = None
        if not self.routes:
            env.reset(seed=SEED)
        if variant not in self.routes:
            self.routes[variant] = conflict_routes(env, self.scene, variant)
        routes = self.routes[variant]
        spawn = spawn_on_route(env, routes.ego, routes.ego_conflict_m - ego_distance, ego_speed)
        env.config["agent_configs"]["default_agent"].update(spawn)
        obs, info = env.reset(seed=SEED)
        ego = env.agent
        if tuple(ego.config["spawn_lane_index"]) != spawn["spawn_lane_index"]:
            raise ValueError("Simulator did not apply the designated ego spawn lane")
        traffic = None
        if with_traffic:
            traffic_spawn = spawn_on_route(
                env, routes.traffic, routes.traffic_conflict_m - traffic_distance, traffic_speed,
            )
            traffic_spawn.update(navigation_module=None)
            traffic = env.engine.spawn_object(TrafficDefaultVehicle, vehicle_config=traffic_spawn)
            self.traffic = traffic
        observation = env.observations["default_agent"]
        obs = observation.observe(ego)
        policy, detail = self.make_policy()
        trajectory = [[vehicle_state(ego), vehicle_state(traffic) if traffic is not None else None]]
        if on_frame:
            on_frame(env)
        actions = []
        first_visible = None
        minimum_distance = math.inf
        traffic_left_road = False
        traffic_deviation = 0.0
        events_by_tick = []
        for tick in range(HORIZON):
            if traffic is not None and first_visible is None and traffic in observation.detected_objects:
                first_visible = tick
            action = np.asarray(policy(obs, tick), dtype=np.float64)
            if action.shape != (2,) or not np.isfinite(action).all():
                raise ValueError(f"Invalid action from {self.profile} at decision {tick}")
            action = np.clip(action, -1, 1)
            if traffic is not None:
                traffic.before_step(traffic_action(traffic, routes.traffic, traffic_speed))
            obs, reward, terminated, truncated, info = env.step(action)
            if traffic is not None:
                traffic.after_step()
                projected = routes.traffic.projection(traffic.position, traffic.heading_theta)
                traffic_deviation = max(traffic_deviation, abs(projected.lateral_m))
                traffic_left_road |= traffic_deviation > 2.0 and not bool(info["crash_vehicle"])
                minimum_distance = min(minimum_distance, float(np.linalg.norm(ego.position - traffic.position)))
            if self.profile == "md_cdt":
                detail.feedback(obs, ego.speed_km_h, reward, info["cost"])
            actions.append(action.tolist())
            trajectory.append([vehicle_state(ego), vehicle_state(traffic) if traffic is not None else None])
            current_events = [key for key in EVENTS if info.get(key, False)]
            if current_events:
                events_by_tick.append([tick + 1, current_events])
            if on_frame:
                on_frame(env)
            if terminated or truncated:
                break
        ego_end = routes.ego.projection(ego.position, ego.heading_theta)
        native_events = {key for _, current in events_by_tick for key in current}
        return {
            "coordinate": list(coordinate), "with_traffic": with_traffic,
            "steps": len(actions), "terminated": bool(terminated), "truncated": bool(truncated),
            "events": sorted(native_events), "crash_vehicle": "crash_vehicle" in native_events,
            "events_by_tick": events_by_tick,
            "out_of_road": "out_of_road" in native_events,
            "progress_m": ego_end.s_m - (routes.ego_conflict_m - ego_distance),
            "passed_conflict": ego_end.s_m >= routes.ego_conflict_m,
            "traffic_left_road": traffic_left_road, "first_visible_tick": first_visible,
            "maximum_traffic_route_deviation_m": traffic_deviation if with_traffic else None,
            "traffic_passed_conflict": projected.s_m >= routes.traffic_conflict_m if with_traffic else None,
            "minimum_center_distance_m": minimum_distance if with_traffic else None,
            "actions": actions, "trajectory": trajectory,
            "macro_commands": getattr(detail, "commands", None),
            "shield_interventions": getattr(detail, "interventions", None),
            "wall_s": time.perf_counter() - start,
        }
