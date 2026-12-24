"""Dual-vehicle ramp execution with native contacts at environment-step resolution."""

import importlib.util
import os
import time
from dataclasses import replace

import numpy as np

from controllers.metadrive.planner_transfer import PLANNER_ID, RouteMPC
from controllers.metadrive.published import CACHE, LegacyObservation
from experiments.collection.metadrive.feedback import rss_margin, minimum_envelope_clearance
from experiments.collection.metadrive.gate_zero import SEED, road_config
from experiments.collection.metadrive.rollout import Rollout, traffic_action, vehicle_state, EVENTS
from experiments.collection.metadrive.scenes import merge_routes, polyline, spawn_on_route, HORIZON
from .design import GEOMETRY, MD, native_key

COPO = CACHE/"decisionforce_CoPO/copo_code/copo"
ADAPTED = ("ippo_inter", "cl_inter")
ROLES = ("ramp_merger", "adj_passer")


def actor_path(name):
    if name not in ADAPTED:
        raise KeyError(name)
    return COPO/"best_checkpoints"/f"{name}.npz"


def adapted(name):
    spec = importlib.util.spec_from_file_location("copo_numpy", COPO/"eval/get_policy_function.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    with np.load(actor_path(name), allow_pickle=False) as f:
        params = dict(f)
    transform = LegacyObservation()
    indices = 19 + np.rint(np.arange(72)*240/72).astype(int)

    def act(obs, tick):
        if obs.shape != (259,) or obs.dtype != np.float32 or not np.isfinite(obs).all():
            raise ValueError("Expected native 259-element lidar vector")
        x = transform(obs)
        inp = np.r_[x[:19], np.minimum(1, x[indices]*50/40)]
        action = upstream._compute_actions_for_tf_policy(
            params, inp[None], deterministic=True, policy_name="default", layer_name_suffix="")[0]
        return np.clip(action, -1, 1)
    return act


class NeighborsMPC(RouteMPC):
    def visible_neighbor(self, ego, observation):
        if observation.shape in ((259,), (263,)):
            return super().visible_neighbor(ego, observation)
        if observation.shape != (267,):
            raise ValueError("Expected two four-value slots")
        states = []
        for offset in (19, 23):
            one = np.r_[observation[:19], observation[offset:offset+4], observation[27:]]
            states.extend(super().visible_neighbor(ego, one))
        states.sort(key=lambda a: (a.x, a.y, a.speed, a.heading))
        return tuple(replace(s, actor_id="neighbor" if i == 0 else "neighbor_2")
                     for i, s in enumerate(states))


def classify(pairs):
    partners, background = set(), set()
    for a, b in pairs:
        if a == b or not {a,b} <= {"ego", *ROLES}:
            raise ValueError("Unknown contact identity")
        if "ego" in (a,b):
            partners.add(b if a == "ego" else a)
        else:
            background.add(tuple(sorted((a,b))))
    return sorted(partners), sorted(background)


def role_margins(trace, route):
    return {role:rss_margin([(f["ego"], f.get(role)) for f in trace], route) for role in ROLES}


class Ramp(Rollout):
    def __init__(self, profile):
        from metadrive import MetaDriveEnv
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        config = road_config("SrS", HORIZON, profile == "md_ppo_expert")
        config["random_spawn_lane_index"] = False
        if profile == PLANNER_ID:
            config["vehicle_config"]["lidar"]["num_others"] = 2
        self.env = MetaDriveEnv(config)
        self.profile = profile
        self.vehicles = {}
        self.routes = {}
        self.pairs = set()

    def make_policy(self):
        if self.profile == PLANNER_ID:
            driver = NeighborsMPC(self.env)
            return lambda obs, tick: driver.act(self.env.agent, tick, obs), driver
        if self.profile in ADAPTED:
            return adapted(self.profile), None
        return super().make_policy()

    def setup(self):
        from metadrive.engine.core.collision_callback import collision_callback
        from metadrive.constants import MetaDriveType
        from panda3d.core import PythonCallbackObject
        env = self.env
        env.reset(seed=SEED)
        for i, distances in enumerate(GEOMETRY):
            routes = merge_routes(env, i)
            np.testing.assert_allclose([routes.ego_conflict_m, routes.traffic_conflict_m],
                                       distances, atol=1e-8, rtol=0)
            self.routes[i] = routes
        self.adj = polyline(env, [(a,b,1) for a,b,_ in self.routes[0].ego.lane_indices])

        def observe(contact):
            collision_callback(contact)
            a, b = contact.getNode0(), contact.getNode1()
            if a.getName() == b.getName() == MetaDriveType.VEHICLE:
                self.pairs.add(tuple(sorted((self.nodes.get(a, "?"), self.nodes.get(b, "?")))))

        self.nodes = {}
        self.observer = PythonCallbackObject(observe)
        world = env.engine.physics_world.dynamic_world
        world.clearContactAddedCallback()
        world.setContactAddedCallback(self.observer)

    def run(self, row, roles=ROLES):
        from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle
        start = time.perf_counter()
        env = self.env
        if not self.routes:
            self.setup()
        if self.vehicles:
            env.engine.clear_objects([v.id for v in self.vehicles.values()])
            self.vehicles.clear()
        variant, d, m, v, u, behind, passing = native_key(MD, row)
        r = self.routes[variant]
        s = r.ego_conflict_m
        spawn = spawn_on_route(env, r.ego, s-d, v)
        env.config["agent_configs"]["default_agent"].update(spawn)
        env.reset(seed=SEED)
        ego = env.agent
        if tuple(ego.config["spawn_lane_index"]) != spawn["spawn_lane_index"]:
            raise ValueError("Incorrect spawn lane")
        scripts = {"ramp_merger":(r.traffic,r.traffic_conflict_m-m,u),
                   "adj_passer":(self.adj,s-behind,passing)}
        if len(set(roles)) != len(roles) or not set(roles) <= set(ROLES):
            raise ValueError("Unknown or duplicate role")
        # Bullet integration depends on insertion order. Always insert by role.
        roles = tuple(role for role in ROLES if role in roles)
        for role in roles:
            route, start_s, speed = scripts[role]
            cfg = spawn_on_route(env, route, start_s, speed)
            cfg.update(navigation_module=None)
            self.vehicles[role] = env.engine.spawn_object(TrafficDefaultVehicle, vehicle_config=cfg)
        cars = {"ego":ego, **self.vehicles}
        self.nodes = {car.chassis.node():role for role,car in cars.items()}
        if len(self.nodes) != len(roles)+1:
            raise ValueError("Invalid vehicle identities")
        observation = env.observations["default_agent"]
        obs = observation.observe(ego)
        policy, detail = self.make_policy()
        trace, actions, events, contacts = [], [], [], []
        first_visible = dict.fromkeys(roles)
        deviations = dict.fromkeys(roles, 0.)
        def frame():
            return {role:np.asarray(vehicle_state(car), dtype=float).tolist() for role,car in cars.items()}
        trace.append(frame())
        for i, a in enumerate(cars):
            for b in list(cars)[i+1:]:
                if minimum_envelope_clearance([[trace[0][a],trace[0][b]]]) <= 0:
                    raise ValueError("Overlapping spawns")
        dynamic = env.engine.physics_world.dynamic_world
        for tick in range(HORIZON):
            self.pairs.clear()
            for role, car in self.vehicles.items():
                if first_visible[role] is None and car in observation.detected_objects:
                    first_visible[role] = tick
            action = np.asarray(policy(obs,tick), dtype=np.float64)
            if action.shape != (2,) or not np.isfinite(action).all():
                raise ValueError("Invalid action")
            action = np.clip(action, -1, 1)
            for role, car in self.vehicles.items():
                route, _, speed = scripts[role]
                car.before_step(traffic_action(car, route, speed))
            obs, _, terminated, truncated, info = env.step(action)
            for role, car in self.vehicles.items():
                car.after_step()
                projection = scripts[role][0].projection(car.position, car.heading_theta)
                deviations[role] = max(deviations[role], float(abs(projection.lateral_m)))
            # Match BaseVehicle._state_check as well as substep callback contacts.
            for node in self.nodes:
                for contact in dynamic.contactTest(node, True).getContacts():
                    a, b = contact.getNode0(), contact.getNode1()
                    if a in self.nodes and b in self.nodes:
                        self.pairs.add(tuple(sorted((self.nodes[a], self.nodes[b]))))
            partners, background = classify(self.pairs)
            if self.pairs:
                contacts.append([tick+1, partners, background])
            current = [k for k in EVENTS if info.get(k, False)]
            if current:
                events.append([tick+1,current])
            if bool(partners) != bool(info["crash_vehicle"]):
                raise ValueError(("Native partner mismatch", row, tick, partners, current))
            actions.append(action.tolist())
            trace.append(frame())
            if terminated or truncated:
                break
        hits = [t for t,flags in events if "crash_vehicle" in flags]
        offroad = any("out_of_road" in flags for _,flags in events)
        margins = role_margins(trace,r.ego)
        progress = float(r.ego.projection(ego.position,ego.heading_theta).s_m-(s-d))
        return dict(ads=self.profile, coordinate=row, collision=bool(hits),
                    first_collision_s=hits[0]/10 if hits else None, contacts=contacts,
                    background_contact=any(bg for _,_,bg in contacts), events=events,
                    noncollision_offroad=offroad and not hits, first_visible=first_visible,
                    deviations=deviations, steps=len(actions), seconds=len(actions)/10,
                    progress_m=progress, rss=min(margins.values()), margins=margins,
                    actions=actions, trace=trace, wall_s=time.perf_counter()-start)
