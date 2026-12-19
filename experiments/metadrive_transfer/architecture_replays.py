"""Development replays for a Transformer, physical skill tracker and paired MPC."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

import numpy as np

from controllers.metadrive.planner_transfer import PLANNER_ID, RouteMPC
from controllers.metadrive.published import MANIFEST, LegacyObservation, load_cdt
from controllers.metadrive.skill_transfer import ASAP_COMMIT, ASAP_WEIGHT, PhysicalSkillPolicy
from experiments.metadrive_transfer.gate_zero import (
    REPORT,
    SEED,
    independent_run,
    initialize_runtime,
    road_config,
    source_revision,
)
from experiments.metadrive_transfer.road_interfaces import MAPS

MODULE = "experiments.metadrive_transfer.architecture_replays"
POLICIES = ("cdt", "asap", "mpc")
STRAIGHT = "straight_60m"
PARKED = "straight_parked"
LEAD_DISTANCE_M = 30.0


class Trial:
    def __init__(self, name, road):
        from metadrive import MetaDriveEnv
        from metadrive.envs.top_down_env import TopDownMetaDrive

        self.name = name
        self.parked = road == PARKED
        self.straight = road in (STRAIGHT, PARKED)
        cfg = road_config("S" if self.straight else road, 120 if self.parked else 1000)
        if self.parked:
            cfg["vehicle_config"]["lidar"]["num_others"] = 1
        if self.straight:
            del cfg["map"]
            cfg["map_config"] = {
                "type": "block_sequence",
                "config": "S",
                "lane_num": 1,
                "lane_width": 4.0,
            }
        if name == "cdt":
            cfg["crash_vehicle_penalty"] = 0.0
        env_type = MetaDriveEnv
        if name == "asap":
            cfg.update(frame_stack=3, post_stack=10, frame_skip=1, resolution_size=200, distance=50)
            env_type = TopDownMetaDrive
        self.env = env_type(cfg)
        self.transform = LegacyObservation() if name == "cdt" else None
        self.digest = hashlib.sha256()
        self.steps = 0
        self.collision = self.offroad = False
        self.crash_types = set()
        self.reached_at_120 = False
        self.reward_scale = 1.0
        self.reward_sum = self.cost_sum = 0.0

    def observation(self, value):
        value = self.transform(value) if self.transform else value
        self.digest.update(value.tobytes())
        return value

    def reset(self):
        value, self.info = self.env.reset(seed=SEED)
        self.start = np.array(self.env.agent.position)
        self.start_speed = self.env.agent.speed
        if self.parked:
            from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle

            ego = self.env.agent
            self.lead = self.env.engine.spawn_object(
                TrafficDefaultVehicle,
                vehicle_config={},
                position=self.start + [LEAD_DISTANCE_M, 0],
                heading=0.0,
            )
            self.lead_start_x = float(self.lead.position[0])
            self.min_gap = LEAD_DISTANCE_M - (ego.LENGTH + self.lead.LENGTH) / 2
            value = self.env.observations["default_agent"].observe(ego)
        return self.observation(value), {}

    def step(self, action):
        action = np.asarray(action)
        if action.shape != (2,) or not np.all(np.isfinite(action) & (np.abs(action) <= 1)):
            raise ValueError(f"Illegal action: {action}")
        self.digest.update(action.tobytes())
        value, reward, terminated, truncated, self.info = self.env.step(action)
        cost = self.info["cost"]
        policy_cost = cost
        ego = self.env.agent
        if self.name == "cdt":
            # DSRL's EasySparse evaluator reads km/h and the nearest of 240 visible rays.
            policy_cost += max(0.0, 0.01 * (ego.speed_km_h - 10.0))
            policy_cost += 0.01 * max(0.0, 0.1 - float(np.min(value[-240:]))) ** 2
        if self.parked and (self.steps + 1) % 2 == 0:
            gap = self.lead.position[0] - ego.position[0] - (ego.LENGTH + self.lead.LENGTH) / 2
            self.min_gap = min(self.min_gap, gap)
        self.digest.update(
            np.asarray(
                [*ego.position, ego.heading_theta, ego.speed, reward, cost, policy_cost],
                dtype="<f8",
            ).tobytes()
        )
        self.steps += 1
        self.reward_sum += reward
        self.cost_sum += cost
        self.collision |= bool(self.info["crash"])
        self.crash_types.update(
            key
            for key in (
                "crash_vehicle",
                "crash_object",
                "crash_building",
                "crash_sidewalk",
                "crash_human",
            )
            if self.info.get(key)
        )
        self.offroad |= bool(self.info["out_of_road"])
        self.progress = float((self.env.agent.position - self.start)[0])
        self.arrived = self.progress >= 60 if self.straight else bool(self.info["arrive_dest"])
        if self.steps <= 120:
            self.reached_at_120 = self.arrived
        return (
            self.observation(value),
            reward * self.reward_scale,
            terminated or self.arrived,
            truncated,
            {"cost": policy_cost},
        )


def metadrive_run(name, road):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    versions = initialize_runtime()
    trial = Trial(name, road)
    details = {}
    try:
        if name == "cdt":
            from osrl.algorithms.cdt import CDTTrainer

            model, cfg = load_cdt()
            trial.reward_scale = cfg["reward_scale"]
            target, budget = cfg["target_returns"][0]
            trainer = CDTTrainer(
                model,
                trial,
                reward_scale=cfg["reward_scale"],
                cost_scale=cfg["cost_scale"],
                cost_reverse=cfg["cost_reverse"],
            )
            _, length, total_cost = trainer.rollout(
                model, trial, target * trial.reward_scale, budget * cfg["cost_scale"]
            )
            if length != trial.steps:
                raise ValueError("CDT episode length differs from the simulator")
            details.update(target_return=target, target_cost=budget, sequence_length=model.seq_len)
            details["dsrl_cost_sum"] = total_cost
        else:
            obs, _ = trial.reset()
            policy = PhysicalSkillPolicy() if name == "asap" else RouteMPC(trial.env)
            while True:
                ego = trial.env.agent
                action = (
                    policy.act(obs, ego) if name == "asap" else policy.act(ego, trial.steps, obs)
                )
                obs, _, terminal, truncated, _ = trial.step(action)
                if terminal or truncated:
                    break
            if name == "asap":
                details["skills"] = policy.skills
            else:
                details.update(planner_calls=policy.solves, emergency_brakes=policy.emergencies)
                if trial.parked:
                    details.update(
                        visible_planner_calls=policy.visible_solves,
                        first_brake_s=policy.first_brake_s,
                        min_longitudinal_gap_m=float(trial.min_gap),
                        final_speed_m_s=float(trial.env.agent.speed),
                        lead_displacement_m=float(trial.lead.position[0] - trial.lead_start_x),
                        crash_vehicle=bool(trial.info["crash_vehicle"]),
                    )
        if trial.straight:
            details["longitudinal_progress_m"] = trial.progress
        return dict(
            **versions,
            **details,
            steps=trial.steps,
            elapsed_s=trial.steps / 10,
            start_speed_m_s=trial.start_speed,
            reached=trial.arrived,
            reached_within_12s=trial.reached_at_120,
            native_destination=bool(trial.info["arrive_dest"]),
            native_route_completion=float(trial.info["route_completion"]),
            collision=trial.collision,
            crash_types=sorted(trial.crash_types),
            out_of_road=trial.offroad,
            native_reward_sum=trial.reward_sum,
            native_cost_sum=trial.cost_sum,
            trace_sha256=trial.digest.hexdigest(),
        )
    finally:
        trial.env.close()


def highway_straight(road):
    from highway_env.envs.highway_env import HighwayEnv
    from highway_env.vehicle.kinematics import Vehicle

    from controllers.highway.factory import create
    from simulator.highway.collision_env import vehicle_state
    from simulator.highway.observation import observe

    parked = road == PARKED

    class StationaryStart(HighwayEnv):
        def _create_vehicles(self):
            super()._create_vehicles()
            self.vehicle.speed = 0.0
            if parked:
                self.lead = Vehicle(
                    self.road, self.vehicle.position + [LEAD_DISTANCE_M, 0], speed=0
                )
                self.road.vehicles.append(self.lead)

    env = StationaryStart(
        config={
            "simulation_frequency": 20,
            "policy_frequency": 5,
            "duration": 12 if parked else 100,
            "lanes_count": 1,
            "vehicles_count": 0,
            "action": {
                "type": "ContinuousAction",
                "acceleration_range": [-8, 3],
                "steering_range": [-0.45, 0.45],
            },
        }
    )
    try:
        env.reset(seed=SEED)
        driver = create(PLANNER_ID)
        start = env.vehicle.position.copy()
        digest = hashlib.sha256()
        offroad = collision = False
        visible_calls, first_brake = 0, None
        if parked:
            min_gap = LEAD_DISTANCE_M - (env.vehicle.LENGTH + env.lead.LENGTH) / 2
        for step in range(1, 61 if parked else 501):
            ego = vehicle_state("ego", env.vehicle)
            states = [ego, vehicle_state("neighbor", env.lead)] if parked else [ego]
            world = observe((step - 1) / 5, states, sensor_range_m=50, lane_centers=(start[1],))
            visible_calls += bool(world.vehicles)
            command = driver.act(world).limited(ego.speed, ego.length)
            if first_brake is None and command.acceleration < -0.05:
                first_brake = (step - 1) / 5
            action = [2 * (command.acceleration + 8) / 11 - 1, command.steering / 0.45]
            _, _, done, truncated, _ = env.step(np.array(action, dtype=np.float32))
            digest.update(
                np.asarray(
                    [*env.vehicle.position, env.vehicle.heading, env.vehicle.speed, *action],
                    dtype="<f8",
                ).tobytes()
            )
            progress = float(env.vehicle.position[0] - start[0])
            if parked:
                gap = (
                    env.lead.position[0]
                    - env.vehicle.position[0]
                    - (env.vehicle.LENGTH + env.lead.LENGTH) / 2
                )
                min_gap = min(min_gap, gap)
            offroad |= not env.vehicle.on_road
            collision |= env.vehicle.crashed
            if progress >= 60 or done or truncated:
                break
        details = (
            dict(
                visible_planner_calls=visible_calls,
                planner_calls=step,
                first_brake_s=first_brake,
                min_longitudinal_gap_m=float(min_gap),
                final_speed_m_s=float(env.vehicle.speed),
                lead_displacement_m=float(env.lead.position[0] - start[0] - LEAD_DISTANCE_M),
                crash_vehicle=bool(collision),
            )
            if parked
            else {}
        )
        return dict(
            **details,
            highway_env=version("highway-env"),
            steps=step,
            elapsed_s=step / 5,
            start_speed_m_s=0.0,
            longitudinal_progress_m=progress,
            reached=progress >= 60,
            collision=bool(collision),
            out_of_road=bool(offroad),
            trace_sha256=digest.hexdigest(),
        )
    finally:
        env.close()


def repeat(job):
    name, road = job
    first = independent_run(name, MODULE, "--road", road)
    second = independent_run(name, MODULE, "--road", road)
    if first != second:
        raise ValueError(f"Non-reproducible replay for {name}, {road}: {first}, {second}")
    return name, road, [first, second]


def audit():
    manifest = json.loads(MANIFEST.read_text())
    pins = {
        k: source_revision(k, manifest["repositories"][k]["commit"])
        for k in ("metadrive", "OSRL", "DSRL", "metadrive_clean")
    }
    pins["asaprl"] = source_revision("asaprl", ASAP_COMMIT)
    cdt = manifest["profiles"]["md_cdt"]
    report = dict(
        seed=SEED,
        traffic_density=0,
        default_route_horizon_s=100,
        sources=pins,
        runs={},
        cdt_checkpoint=cdt["checkpoint"],
        cdt_config=cdt["config"],
        asap_checkpoint=ASAP_WEIGHT,
        planner=PLANNER_ID,
        paired_straight="from rest, one 4 m lane, 60 metres, 5 Hz planner (20/50 Hz physics)",
    )
    report["paired_parked"] = (
        "same straight, both cars at rest, lead centre 30 m ahead, 12 s; longitudinal bumper gap sampled at 5 Hz"
    )
    jobs = [(p, road) for p in POLICIES for road in MAPS] + [
        (p, road) for p in ("mpc", "highway_mpc") for road in (STRAIGHT, PARKED)
    ]
    with ThreadPoolExecutor(max_workers=3) as workers:
        for name, road, runs in workers.map(repeat, jobs):
            report["runs"].setdefault(name, {})[road] = runs
    path = REPORT.with_name("architecture_replays.json")
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", choices=(*POLICIES, "highway_mpc"))
    parser.add_argument("--road", choices=(*MAPS, STRAIGHT, PARKED))
    args = parser.parse_args()
    if args.episode:
        if (
            not args.road
            or (args.episode == "highway_mpc" and args.road not in (STRAIGHT, PARKED))
            or (args.episode in ("asap", "cdt") and args.road not in MAPS)
        ):
            parser.error("A compatible road is required")
        print(
            json.dumps(
                highway_straight(args.road)
                if args.episode == "highway_mpc"
                else metadrive_run(args.episode, args.road)
            )
        )
    else:
        audit()
