"""Cold-world native Bullet rollouts for the two P3-3 logical scenarios."""
from dataclasses import replace
from importlib.util import find_spec
from itertools import combinations
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from controllers.highway.low_rate_planners import PLANNERS
from experiments.collection.metadrive.audit_feedback import recompute
from experiments.collection.metadrive.feedback import minimum_envelope_clearance, rss_margin
from experiments.collection.metadrive.gate_zero import SEED, road_config
from experiments.collection.metadrive.rollout import EVENTS, traffic_action, vehicle_state
from experiments.collection.metadrive.scenes import HORIZON, spawn_on_route
from experiments.low_rate.junction_conflicts import Junction, classify
from experiments.low_rate.metadrive import NeighborsMPC, PLANNER_ID, Ramp
from experiments.low_rate.planner_checks import RoutePlanner
from experiments.low_rate.route_checks import CROSS, LEFT, check, crossing, route, routes

from .coupled_traffic_design import STATIONS, design_key, placements

ROLES = {"H1": ("lead_braker", "cutin_car", "flank_blocker"),
         "H2": ("left_crosser", "right_crosser", "opposite_vehicle")}
MAPS = {"H1": "SSSS", "H2": "SX"}


def initialize():
    # The Windows venv inherits system packages, including a different Panda3D.
    cache = Path(__file__).resolve().parents[2] / "cache/metadrive_agents"
    for folder in (cache / "physics_runtime", cache / "metadrive"):
        if folder.is_dir() and str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from metadrive.version import VERSION, asset_version
    from panda3d.core import PandaSystem
    import random
    import torch

    panda = PandaSystem.getVersionString()
    if VERSION != "0.4.3" or asset_version() != VERSION or panda != "1.10.13":
        raise RuntimeError("P3-3 requires MetaDrive and assets 0.4.3 with Panda3D 1.10.13")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    return dict(metadrive=VERSION, panda3d=panda, numpy=np.__version__)


def cubic(fraction):
    u = min(1., max(0., fraction))
    return u*u*(3-2*u)


def profile(scene, row, t):
    """Return three speed targets and fraction of the adjacent-lane shift."""
    if scene == "H1":
        lead = row[3]*(1 - .65*cubic((t-row[4])/2))
        flank = row[10]*(1 - .35*cubic((t-row[11])/2))
        return (lead, row[6], flank), cubic((t-row[7])/row[8])
    if scene != "H2":
        raise ValueError(scene)
    def pulse(i):
        phase = min(2., max(0., t-row[i+2]))
        return min(15., max(2., row[i] - 1.2*math.sin(math.pi*phase/2)**2))
    return tuple(map(pulse, (3, 6, 9))), 0.


class ThreeNeighborsMPC(NeighborsMPC):
    def visible_neighbor(self, ego, observation):
        if observation.shape != (271,):
            raise ValueError("Expected three four-value LiDAR slots")
        states = []
        for i in (19, 23, 27):
            single = np.r_[observation[:19], observation[i:i+4], observation[31:]]
            states.extend(super().visible_neighbor(ego, single))
        states.sort(key=lambda s: (s.x, s.y, s.speed, s.heading))
        return tuple(replace(s, actor_id=f"neighbor_{i}") for i, s in enumerate(states, 1))


class ThreeRoutePlanner(RoutePlanner, ThreeNeighborsMPC):
    """RoutePlanner.act with the three-slot decoder."""


def paths_for(env, scene, variant):
    if scene == "H1":
        nodes = (">>>", "1S0_0_", "2S0_0_", "3S0_0_", "4S0_0_")
        main = route(env, nodes, 1)
        return main, main, route(env, nodes, 2*variant), route(env, nodes, 2-2*variant)
    kind = LEFT if variant else CROSS
    paths, stations = routes(env, kind)
    check(kind, paths, stations)
    ego, first, second = paths
    # Turning traffic exits on an outer lane distinct from the through car.
    if variant:
        turn = route(env, ("-2X0_1_", "-2X0_0_", "-1S0_0_", "->>>"), 2)
        actors = second, turn, first
    else:
        turn = route(env, ("-2X1_1_", "-2X1_0_", "2X0_0_", "2X0_1_"), 2)
        actors = first, second, turn
    np.testing.assert_allclose([crossing(ego, p) for p in actors], STATIONS[variant], atol=1e-7, rtol=0)
    return ego, *actors


class Shift:
    """Move only the pure-pursuit reference. Bullet integrates the car."""
    def __init__(self, side, main):
        self.projection = side.projection
        self.length_m = side.length_m
        self.side = side
        self.delta = main.points[0] - side.points[0]
        self.fraction = 0.

    def position_at_s(self, s):
        return self.side.position_at_s(s) + self.fraction*self.delta


class Coupled12D(Junction):
    def __init__(self, scene, profile):
        self.versions = initialize()
        from metadrive import MetaDriveEnv

        self.scene, self.profile = scene, profile
        config = road_config(MAPS[scene], HORIZON, profile == "md_ppo_expert")
        config["random_spawn_lane_index"] = False
        if profile in (PLANNER_ID, *PLANNERS):
            config["vehicle_config"]["lidar"]["num_others"] = 3
        self.env = MetaDriveEnv(config)
        self.vehicles, self.routes, self.pairs = {}, {}, set()

    def make_policy(self):
        if self.profile in PLANNERS:
            lanes = (-3.5, 0., 3.5) if self.scene == "H1" else (-7., -3.5, 0.)
            driver = ThreeRoutePlanner(self.env, self.profile, lanes)
        elif self.profile == PLANNER_ID:
            driver = ThreeNeighborsMPC(self.env)
        else:
            # Colab stages the OSRL checkout without the Windows editable install.
            if self.profile == "coptidice" and find_spec("osrl") is None:
                source = Path(__file__).resolve().parents[2] / "cache/metadrive_agents/OSRL"
                if (source / "osrl/__init__.py").is_file():
                    sys.path.insert(0, str(source))
            return Ramp.make_policy(self)
        return lambda obs, tick: driver.act(self.env.agent, tick, obs), driver

    def run(self, row, *, empty=False):
        from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle
        if self.routes:
            raise RuntimeError("Use a fresh world per case")
        start = perf_counter()
        key = design_key(self.scene, row)
        env = self.env
        self.setup()  # Junction installs the native PythonCallbackObject for substep contacts.
        paths = paths_for(env, self.scene, row[0])
        self.routes[row[0]] = paths
        poses = placements(self.scene, row)
        spawn = spawn_on_route(env, paths[0], *poses[0])
        env.config["agent_configs"]["default_agent"].update(spawn)
        env.reset(seed=SEED)
        ego = env.agent
        if tuple(ego.config["spawn_lane_index"]) != spawn["spawn_lane_index"]:
            raise ValueError("Ego spawn lane mismatch")
        roles = () if empty else ROLES[self.scene]
        for i, role in enumerate(roles, 1):
            cfg = spawn_on_route(env, paths[i], *poses[i])
            cfg["navigation_module"] = None
            self.vehicles[role] = env.engine.spawn_object(TrafficDefaultVehicle, vehicle_config=cfg)
        cars = dict(ego=ego, **self.vehicles)
        self.nodes = {v.chassis.node(): k for k, v in cars.items()}
        if len(self.nodes) != len(cars):
            raise ValueError("Ambiguous native identities")

        def frame():
            return {k: np.asarray(vehicle_state(v), float).tolist() for k, v in cars.items()}

        trace, events, contacts, actions = [frame()], [], [], []
        clearance = min((minimum_envelope_clearance([[a, b]])
                         for a, b in combinations(trace[0].values(), 2)), default=None)
        if clearance is not None and not clearance > .6:
            raise ValueError("Frame-zero envelope clearance <= 0.6 m")
        observation = env.observations["default_agent"]
        obs = observation.observe(ego)
        policy, _ = self.make_policy()
        visible, deviations = dict.fromkeys(roles), dict.fromkeys(roles, 0.)
        dynamic = env.engine.physics_world.dynamic_world
        shift = Shift(paths[2], paths[0]) if self.scene == "H1" else None
        for tick in range(HORIZON):
            self.pairs.clear()
            action = np.asarray(policy(obs, tick), float)
            if action.shape != (2,) or not np.isfinite(action).all():
                raise ValueError("Invalid ADS action")
            action = np.clip(action, -1, 1)
            speeds, fraction = profile(self.scene, row, tick/10)
            if shift:
                shift.fraction = fraction
            for i, (role, car) in enumerate(self.vehicles.items()):
                if visible[role] is None and car in observation.detected_objects:
                    visible[role] = tick
                ref = shift if role == "cutin_car" else paths[i+1]
                speed = speeds[i]
                if shift and i < 2 and tick/10 >= row[7]:
                    # Keep the merging pair separated after braking, including near the road end.
                    other = self.vehicles[roles[1-i]]
                    gap = other.position[0] - car.position[0]
                    if gap > 0:
                        speed = min(speed, max(0., other.speed + .55*(gap-10)))
                car.before_step(traffic_action(car, ref, speed))
            obs, _, terminated, truncated, info = env.step(action)
            for i, (role, car) in enumerate(self.vehicles.items(), 1):
                car.after_step()
                point = paths[i].projection(car.position, car.heading_theta)
                offset = shift.delta[1]*fraction if role == "cutin_car" else 0.
                deviations[role] = max(deviations[role], float(abs(point.lateral_m-offset)))
            for node in self.nodes:
                for contact in dynamic.contactTest(node, True).getContacts():
                    a, b = contact.getNode0(), contact.getNode1()
                    if a in self.nodes and b in self.nodes:
                        self.pairs.add(tuple(sorted((self.nodes[a], self.nodes[b]))))
            partners, background = classify(self.pairs, roles)
            if bool(partners) != bool(info["crash_vehicle"]):
                raise ValueError(("Native contact mismatch", key, tick, partners))
            if self.pairs:
                contacts.append([tick+1, partners, background])
            flags = [k for k in EVENTS if info.get(k)]
            if flags:
                events.append([tick+1, flags])
            trace.append(frame())
            actions.append(action.tolist())
            if terminated or truncated:
                break

        margins, errors, clearances = {}, [], []
        for role in roles:
            pairs = [(f["ego"], f[role]) for f in trace]
            margins[role] = rss_margin(pairs, paths[0])
            errors.append(abs(margins[role] - recompute(pairs, paths[0])))
            clearances.append(minimum_envelope_clearance(pairs))
        if not all(e < 1e-12 for e in errors):
            raise ValueError("Independent RSS audit failed")
        hits = [t for t, flags in events if "crash_vehicle" in flags]
        offroad = any("out_of_road" in flags for _, flags in events)
        progress = paths[0].projection(ego.position, ego.heading_theta).s_m - poses[0][0]
        return dict(scene=self.scene, ads=self.profile, coordinate=row, key=key, versions=self.versions,
                    clearance0_m=clearance, min_clearance_m=min(clearances, default=None),
                    collision=bool(hits), first_collision_s=hits[0]/10 if hits else None,
                    background_contact=any(bg for _, _, bg in contacts), contacts=contacts,
                    noncollision_offroad=offroad and not hits, events=events, steps=len(actions),
                    seconds=len(actions)/10, first_visible=visible, deviations=deviations,
                    progress_m=float(progress), margins=margins, rss=min(margins.values(), default=None),
                    error=max(errors, default=0.), wall_s=perf_counter()-start, actions=actions, trace=trace)


def rollout(scene, ads, row, *, empty=False):
    world = Coupled12D(scene, ads)
    try:
        return world.run(row, empty=empty)
    finally:
        world.close()
