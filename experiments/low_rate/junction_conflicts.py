"""Two-background MetaDrive adapter for the public routes in route_checks."""
import os
import time
import numpy as np

from controllers.highway.low_rate_planners import PLANNERS
from controllers.metadrive.planner_transfer import PLANNER_ID
from experiments.collection.metadrive.gate_zero import SEED,road_config
from experiments.collection.metadrive.scenes import spawn_on_route,HORIZON
from experiments.collection.metadrive.rollout import vehicle_state,traffic_action,EVENTS
from experiments.collection.metadrive.feedback import minimum_envelope_clearance,rss_margin
from experiments.collection.metadrive.audit_feedback import recompute
from .metadrive import Ramp
from .planner_checks import RoutePlanner
from .route_checks import ROLES,MAPS,WEAVE,routes,check


def classify(pairs,expected):
    partners,background = set(),set()
    for a,b in pairs:
        if a==b or not {a,b}<={"ego",*expected}:
            raise ValueError("Unidentified native contact")
        if "ego" in (a,b):
            partners.add(b if a=="ego" else a)
        else:
            background.add(tuple(sorted((a,b))))
    return sorted(partners),sorted(background)


def placements(row,stations):
    """Ego distance to first reference point. Background timing is relative to the ego at each point."""
    variant,d,v,u,dt,w,lag = row
    if not all(np.isfinite(row)) or min(d,v,u,w)<=0 or len(stations)!=2:
        raise ValueError("Invalid physical coordinates")
    s0 = stations[0][0]-d
    values = [(s0,v)]
    for (s,t),speed,offset in zip(stations,(u,w),(dt,lag),strict=True):
        distance = round(speed*((s-s0)/v+offset),2)
        if distance<=0:
            raise ValueError("Already beyond conflict point")
        values.append((t-distance,speed))
    if any(x<0 for x,_ in values):
        raise ValueError("Outside approach route")
    return values


class Junction(Ramp):
    def __init__(self,profile,kind):
        from metadrive import MetaDriveEnv
        os.environ.setdefault("SDL_VIDEODRIVER","dummy")
        self.kind = kind
        config = road_config(MAPS[kind],HORIZON,profile=="md_ppo_expert")
        config["random_spawn_lane_index"] = False
        if profile in (PLANNER_ID,*PLANNERS):
            config["vehicle_config"]["lidar"]["num_others"] = 2
        self.env = MetaDriveEnv(config)
        self.profile = profile
        self.vehicles = {}
        self.routes = {}
        self.pairs = set()

    def make_policy(self):
        if self.profile not in PLANNERS:
            return super().make_policy()
        lanes = (0.,3.5,7.) if self.kind==WEAVE else (-7.,-3.5,0.)
        policy = RoutePlanner(self.env,self.profile,lanes)
        return lambda obs,tick:policy.act(self.env.agent,tick,obs),policy

    def setup(self):
        from metadrive.engine.core.collision_callback import collision_callback
        from metadrive.constants import MetaDriveType
        from panda3d.core import PythonCallbackObject
        env = self.env
        env.reset(seed=SEED)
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


    def run(self,row,roles=None):
        from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle
        if self.routes:
            raise RuntimeError("Cold native world required for each execution")
        start = time.perf_counter()
        env = self.env
        self.setup()
        expected = ROLES[self.kind]
        roles = expected if roles is None else tuple(roles)
        if type(row[0])!=int or row[0] not in range(3 if self.kind==WEAVE else 1):
            raise ValueError("Unknown route")
        paths,stations = routes(env,self.kind,row[0])
        check(self.kind,paths,stations)
        self.routes[row[0]] = paths
        ego_route = paths[0]
        values = placements(row,stations)
        start_s_ego,v = values[0]
        spawn = spawn_on_route(env,ego_route,start_s_ego,v)
        env.config["agent_configs"]["default_agent"].update(spawn)
        env.reset(seed=SEED)
        ego = env.agent
        if tuple(ego.config["spawn_lane_index"])!=spawn["spawn_lane_index"]:
            raise ValueError("Incorrect spawn lane")
        scripts = {k:(p,s,u) for k,p,(s,u) in zip(expected,paths[1:],values[1:],strict=True)}
        if len(set(roles)) != len(roles) or not set(roles) <= set(expected):
            raise ValueError("Unknown or duplicate role")
        # Bullet integration depends on insertion order. Always insert by role.
        roles = tuple(role for role in expected if role in roles)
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
            partners, background = classify(self.pairs,expected)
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
        margins = {role:rss_margin([(f["ego"],f[role]) for f in trace],ego_route) for role in roles}
        error = max((abs(recompute([[f["ego"],f[k]] for f in trace],ego_route)-margins[k]) for k in roles),
                    default=0.)
        if not error<1e-12:
            raise ValueError("RSS projection drift")
        progress = float(ego_route.projection(ego.position,ego.heading_theta).s_m-start_s_ego)
        # The merge point is the start of the exit. For a left turn require clearance
        # past both crossings and entry into the outbound lane of the frozen route.
        exit_s = max(max(p[0] for p in stations)+5.,float(ego_route.lane_end_s_m[1])+2.)
        if self.kind==WEAVE:
            exit_s = max(p[0] for p in stations)+16.
        exit_pose = ego_route.projection(ego.position,ego.heading_theta)
        passed = (exit_pose.s_m>=exit_s and abs(exit_pose.lateral_m)<9.
                  and not hits and not offroad)
        return dict(ads=self.profile, coordinate=row, collision=bool(hits),
                    first_collision_s=hits[0]/10 if hits else None, contacts=contacts,
                    background_contact=any(bg for _,_,bg in contacts), events=events,
                    noncollision_offroad=offroad and not hits, first_visible=first_visible,
                    deviations=deviations, steps=len(actions), seconds=len(actions)/10,
                    progress_m=progress,passed_conflicts=bool(passed),exit_station_m=exit_s,
                    rss=min(margins.values(),default=None), margins=margins,error=error,
                    arrival=any("arrive_dest" in ev for _,ev in events),
                    actions=actions, trace=trace, wall_s=time.perf_counter()-start)
