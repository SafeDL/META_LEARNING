"""Native cold-world execution and ADS-free geometry for the joint pilot."""
from dataclasses import dataclass
from itertools import combinations
from math import atan, atan2, radians
from time import perf_counter

import numpy as np

from experiments.low_rate.design import MD, native_key
from experiments.low_rate.junction_conflicts import Junction, classify
from experiments.low_rate.route_checks import CROSS, LEFT as LEFT_KIND, route, routes
from experiments.collection.metadrive.audit_feedback import recompute
from experiments.collection.metadrive.feedback import minimum_envelope_clearance, rss_margin
from experiments.collection.metadrive.gate_zero import SEED, road_config
from experiments.collection.metadrive.rollout import EVENTS, traffic_action, vehicle_state
from experiments.collection.metadrive.scenes import HORIZON, conflict_routes, polyline, spawn_on_route
from driving_envs.metadrive.scenario.route_geometry import RoutePolyline, wrap_to_pi
from .naturalistic_gmm import LVD, CUT, MERGE, SCP, LEFT, ROUND

MAPS = {LVD: "SSSS", CUT: "SSSS", MERGE: "SrS", SCP: "SX", LEFT: "SX", ROUND: "O"}
VARIANTS = {LVD: 2, CUT: 2, MERGE: 3, SCP: 1, LEFT: 1, ROUND: 2}
ROLES = {
    LVD: ("lead_braker", "adj_passer"), CUT: ("cutin_challenger", "adj_blocker"),
    MERGE: ("ramp_merger", "adj_passer"), SCP: ("left_crosser", "right_crosser"),
    LEFT: ("opposite_straight", "lateral_crosser"), ROUND: ("circulating", "following"),
}
NODES = (">>", ">>>", "1S0_0_", "2S0_0_", "3S0_0_", "4S0_0_")
LANES = (-3.5, 0., 3.5)
START = 39.
LENGTH, WIDTH = 4.515, 1.852
PLANNERS = ("target_linear_mpc", "route_idm_mobil", "route_fvdm_lane", "cbf_qp", "frenet_lattice")
CLEARANCE_SCENES = (SCP, LEFT, ROUND)
CLEARANCE_M = 22.


@dataclass(frozen=True)
class Geometry:
    paths: tuple
    stations: tuple


def straight(env):
    paths = tuple(route(env, NODES, lane) for lane in range(3))
    ego_route = paths[1]
    for s in (START, 150., 300.):
        offsets = tuple(ego_route.projection(p.position_at_s(s), 0.).lateral_m for p in paths)
        # MetaDrive numbers lanes from left to right. Frenet positive is left.
        np.testing.assert_allclose(offsets, LANES[::-1], rtol=0, atol=1e-8)
        np.testing.assert_allclose(sorted(offsets), LANES, rtol=0, atol=1e-8)
    np.testing.assert_allclose(ego_route.length_m, 305.16, atol=.005, rtol=0)
    return paths


def geometry(env, scene, variant):
    if variant not in range(VARIANTS[scene]):
        raise ValueError("Invalid route number")
    if scene in (LVD, CUT):
        paths = straight(env)
        first, second = (1, 2 * variant) if scene == LVD else (2 * variant, 2 - 2 * variant)
        return Geometry((paths[1], paths[first], paths[second]), ())
    if scene in (SCP, LEFT):
        return Geometry(*routes(env, CROSS if scene == SCP else LEFT_KIND))
    pair = conflict_routes(env, "ramp_merge" if scene == MERGE else "roundabout_yield", variant)
    s, t = pair.ego_conflict_m, pair.traffic_conflict_m
    if scene == MERGE:
        adj = polyline(env, [(a, b, 1) for a, b, _ in pair.ego.lane_indices])
        return Geometry((pair.ego, pair.traffic, adj), ((s, t), (s, s)))
    return Geometry((pair.ego, pair.traffic, pair.traffic), ((s, t), (s, t)))


def placements(scene, row, stations):
    """Return centre stations and longitudinal speeds in insertion order."""
    if scene in (LVD, CUT):
        _, v, gap, u, _, shift, w = row
        return ((START, v), (START + LENGTH + gap, u), (START + shift, w))
    if scene == MERGE:
        _, d, m, v, u, behind, w = native_key(MD, row)
        s, t = stations[0]
        return ((s - d, v), (t - m, u), (s - behind, w))
    _, d, v, u, dt, w, lag = row
    start = stations[0][0] - d
    return ((start, v), *((t - round(speed * ((s - start) / v + offset), 2), speed)
                          for (s, t), speed, offset in zip(stations, (u, w), (dt, lag), strict=True)))


def braking_time(t):
    """Integral of a smoothstep acceleration ramp from 0.5 to 0.8 s."""
    x = np.clip((t - .5) / .3, 0., 1.)
    return .3 * (x ** 3 - .5 * x ** 4) + np.maximum(t - .8, 0.)


def refresh_lane(env, car):
    """Expose the map's actual lane object to IDM even with navigation disabled."""
    network = env.current_map.road_network
    idx, _ = network.get_closest_lane_index(car.position)
    # In 0.4.3 car.lane and car.lane_index are read-only views of current_lane.
    # BaseNavigation.reset stores just this lane. No route is planned or followed.
    if car.navigation is None:
        from metadrive.component.navigation_module.base_navigation import BaseNavigation

        car.navigation = BaseNavigation()
        car.navigation.current_ref_lanes = None
    car.navigation.reset(network.get_lane(idx))


def cut_motion(t, duration, shift):
    x = np.clip((t - .4) / duration, 0., 1.)
    y = shift * x ** 3 * (10 - 15 * x + 6 * x ** 2)
    vy = shift * 30 * x ** 2 * (1 - x) ** 2 / duration
    ay = shift * 60 * x * (1 - x) * (1 - 2 * x) / duration ** 2
    return y, vy, ay


def scripted_action(car, path, speed, role, row, tick):
    action = traffic_action(car, path, speed)
    t = tick / 10
    if role == "lead_braker" and t >= .5:
        desired = max(2.5, speed - row[4] * min(braking_time(t + .1), 2.))
        # Bullet brake is an impulse per wheel per physics substep.
        dv = desired - car.speed
        if dv < 0:
            action[1] = max(-1., dv * car.MASS / (5 * 4 * car.config["max_brake_force"]))
        else:
            action[1] = min(1., dv / 2)
    if role == "cutin_challenger" and t >= .4:
        shift = -3.5 if row[0] == 0 else 3.5
        y, vy, _ = cut_motion(t, row[4], shift)
        _, _, ay = cut_motion(t + .05, row[4], shift)
        point = path.projection(car.position, car.heading_theta)
        error = wrap_to_pi(atan2(vy, speed) - point.heading_error)
        curvature = speed * ay / (speed ** 2 + vy ** 2) ** 1.5
        look = max(3., .45 * car.speed)
        curvature += 2 * ((y - point.lateral_m) / look + error) / look
        wheelbase = car.FRONT_WHEELBASE + car.REAR_WHEELBASE
        action[0] = np.clip(atan(wheelbase * curvature) / radians(car.max_steering), -1, 1)
    return action


def flip_rate(trace, collision):
    yaw = np.array([frame["ego"][4] for frame in trace])
    change = np.diff(np.unwrap(yaw[:-1] if collision else yaw))
    return float(np.mean(change[:-1] * change[1:] < -1e-5)) if len(change) > 2 else 0.


def audit_margin(trajectory, path):
    """Project independently in world space, then audit RSS on the unrolled route."""
    actors = np.array(trajectory, dtype=float)
    start = path.points[:-1]
    delta = np.diff(path.points, axis=0)
    length2 = np.einsum("ij,ij->i", delta, delta)
    position = actors[:, :, None, :2]
    t = np.clip(np.einsum("tnsi,si->tns", position - start, delta) / length2, 0., 1.)
    # Adjacent segments share a vertex. Form the foot before subtracting it
    # so both endpoint distances tie exactly and argmin picks the first tangent.
    foot = start + t[..., None] * delta
    offset = position - foot
    idx = np.argmin(np.sum(offset ** 2, axis=-1), axis=-1)
    length = np.sqrt(length2[idx])
    tangent = delta[idx] / length[..., None]
    normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)
    along = np.take_along_axis(t, idx[..., None], axis=2)[..., 0]
    residual = np.take_along_axis(offset, idx[..., None, None], axis=2)[:, :, 0]
    actors[..., 0] = path.arc_lengths_m[idx] + along * length
    actors[..., 1] = (residual * normal).sum(-1)
    velocity = actors[..., 2:4].copy()
    actors[..., 2] = (velocity * tangent).sum(-1)
    actors[..., 3] = (velocity * normal).sum(-1)
    actors[..., 4] -= np.arctan2(tangent[..., 1], tangent[..., 0])
    end = path.length_m
    axis = RoutePolyline((("start", "end", 0),), np.array([[0., 0.], [end, 0.]]), np.array([0., end]), (end,))
    return recompute(actors, axis)


def margins(trace, roles, path):
    values, errors = {}, []
    for role in roles:
        trajectory = [(f["ego"], f[role]) for f in trace]
        value, audit = rss_margin(trajectory, path), audit_margin(trajectory, path)
        if not np.isfinite([value, audit]).all() or not abs(value - audit) < 1e-12:
            raise ValueError(("RSS recomputation failed", role, value, audit))
        values[role] = value
        errors.append(abs(value - audit))
    return dict(rss=min(values.values(), default=None), margins=values, error=max(errors, default=0.))


class Native(Junction):
    def __init__(self, scene, profile):
        from metadrive import MetaDriveEnv

        self.scene, self.profile = scene, profile
        self.kind = {MERGE: None, SCP: CROSS, LEFT: LEFT_KIND}.get(scene, scene)
        self.vehicles, self.routes, self.pairs = {}, {}, set()
        cfg = road_config(MAPS[scene], HORIZON, official=profile == "md_ppo_expert")
        cfg["random_spawn_lane_index"] = False
        if profile in PLANNERS:
            cfg["vehicle_config"]["lidar"]["num_others"] = 2
        self.dim = 259 + 4 * cfg["vehicle_config"]["lidar"]["num_others"]
        self.env = MetaDriveEnv(cfg)

    def setup(self, variant):
        super().setup()  # Includes native collision callback and Bullet substep observer.
        self.design = geometry(self.env, self.scene, variant)

    def make_policy(self):
        from .platform_b_expand import ROUTE, RouteDriver
        from experiments.low_rate.planner_checks import RoutePlanner

        lanes = LANES if self.scene in (LVD, CUT) else (
            (0., 3.5, 7.) if self.scene == MERGE else (0.,))
        if self.profile in ROUTE:
            driver = RouteDriver(self.env, self.profile, self.kind)
            driver.lanes = lanes
        elif self.profile in ("cbf_qp", "frenet_lattice"):
            driver = RoutePlanner(self.env, self.profile, lanes)
        else:
            return super().make_policy()
        return lambda obs, tick: driver.act(self.env.agent, tick, obs), driver

    def run(self, row, empty=False):
        from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle

        self.setup(row[0])
        env = self.env
        paths = self.design.paths
        positions = placements(self.scene, row, self.design.stations)
        start, speed = positions[0]
        spawn = spawn_on_route(env, paths[0], start, speed)
        env.config["agent_configs"]["default_agent"].update(spawn)
        env.reset(seed=SEED)
        ego = env.agent
        if tuple(ego.config["spawn_lane_index"]) != spawn["spawn_lane_index"]:
            raise ValueError("Unexpected spawn lane")
        roles = () if empty else ROLES[self.scene]
        for i, role in enumerate(roles, 1):
            cfg = spawn_on_route(env, paths[i], *positions[i])
            cfg.update(navigation_module=None)
            car = env.engine.spawn_object(TrafficDefaultVehicle, vehicle_config=cfg)
            refresh_lane(env, car)
            self.vehicles[role] = car
        cars = {"ego": ego, **self.vehicles}
        self.nodes = {car.chassis.node(): role for role, car in cars.items()}

        def frame():
            return {key: np.asarray(vehicle_state(car), float).tolist() for key, car in cars.items()}

        trace, actions, events, contacts = [frame()], [], [], []
        gaps = [minimum_envelope_clearance([[a, b]]) for a, b in combinations(trace[0].values(), 2)]
        if any(g <= .6 for g in gaps):
            raise ValueError(("Native initial envelope", row, gaps))
        obs = env.observations["default_agent"].observe(ego)
        policy, detail = self.make_policy()
        world = env.engine.physics_world.dynamic_world
        for tick in range(HORIZON):
            self.pairs.clear()
            if obs.shape != (self.dim,) or not np.isfinite(obs).all():
                raise ValueError(("Invalid lidar", obs.shape))
            action = np.asarray(policy(obs, tick), float)
            if action.shape != (2,) or not np.isfinite(action).all():
                raise ValueError("Invalid action")
            action = np.clip(action, -1, 1)
            for i, role in enumerate(roles, 1):
                car = self.vehicles[role]
                car.before_step(scripted_action(car, paths[i], positions[i][1], role, row, tick))
            obs, reward, done, limit, info = env.step(action)
            if not np.isfinite(reward) or not np.isfinite(obs).all():
                raise ValueError("Nonfinite simulator output")
            for car in self.vehicles.values():
                car.after_step()
                refresh_lane(env, car)
            for node in self.nodes:
                for entry in world.contactTest(node, True).getContacts():
                    a, b = entry.getNode0(), entry.getNode1()
                    if a in self.nodes and b in self.nodes:
                        self.pairs.add(tuple(sorted((self.nodes[a], self.nodes[b]))))
            partners, background = classify(self.pairs, roles)
            if bool(partners) != bool(info["crash_vehicle"]):
                raise ValueError(("Native partner mismatch", row, tick, partners))
            if self.pairs:
                contacts.append([tick + 1, partners, background])
            flags = [k for k in EVENTS if info.get(k, False)]
            if flags:
                events.append([tick + 1, flags])
            actions.append(action.tolist())
            trace.append(frame())
            if done or limit or partners:
                break
            if self.scene in CLEARANCE_SCENES:
                current_progress = paths[0].projection(ego.position, ego.heading_theta).s_m - start
                if current_progress >= row[1] + CLEARANCE_M:
                    events.append([tick + 1, ["conflict_cleared"]])
                    break
        collision = any(hits for _, hits, _ in contacts)
        offroad = any("out_of_road" in flags for _, flags in events)
        progress = paths[0].projection(ego.position, ego.heading_theta).s_m - start
        return dict(scene=self.scene, ads=self.profile, row=row, observation_dim=self.dim,
                    steps=len(actions), seconds=len(actions) / 10, collision=collision, offroad=offroad,
                    background_contact=any(bg for _, _, bg in contacts), spawn_gaps=gaps,
                    progress_m=float(progress), steering_flip_rate=flip_rate(trace, collision),
                    events=events, contacts=contacts, trace=trace, actions=actions,
                    **margins(trace, roles, paths[0]))


def execute(job):
    import psutil

    scene, name, row, empty = job
    start = perf_counter()
    native = Native(scene, name)
    try:
        result = native.run(row, empty)
    finally:
        native.close()
    result.update(wall_s=perf_counter() - start, peak_bytes=psutil.Process().memory_info().peak_wset)
    return result


def spawn_state(env, path, s, speed):
    """Native spawn pose from lane geometry alone, including the circular-lane heading."""
    cfg = spawn_on_route(env, path, s, speed)
    lane = env.current_map.road_network.get_lane(cfg["spawn_lane_index"])
    x = cfg["spawn_longitude"]
    pos = lane.position(x, cfg["spawn_lateral"])
    yaw = lane.heading_theta_at(x)
    return [*pos, speed * np.cos(yaw), speed * np.sin(yaw), yaw, LENGTH, WIDTH]


def nominal(path, station, speed, role, row, times):
    """Centre and tangent along the public reference, with the native end-stop speed cap."""
    s = station + speed * times
    lateral, vy = np.zeros_like(times), np.zeros_like(times)
    if role == "lead_braker":
        velocity = np.maximum(2.5, speed - row[4] * np.minimum(braking_time(times), 2.))
        s = station + np.r_[0., np.cumsum(np.diff(times) * .5 * (velocity[1:] + velocity[:-1]))]
    else:
        # v(s) = min(v0, sqrt(4 * remaining)), i.e. braking at 2 m/s².
        stop = path.length_m - 3
        onset = (stop - station - speed ** 2 / 4) / speed
        s = np.where(times <= onset, s, stop - np.maximum(0., speed / 2 - (times - onset)) ** 2)
    if role == "cutin_challenger":
        lateral, vy, _ = cut_motion(times, row[4], -3.5 if row[0] == 0 else 3.5)
    idx = np.searchsorted(path.arc_lengths_m, s, side="right") - 1
    delta = np.diff(path.points, axis=0)
    tangent = delta / np.linalg.norm(delta, axis=1)[:, None]
    unit = tangent[idx]
    center = path.points[idx] + unit * (s - path.arc_lengths_m[idx])[:, None]
    center += lateral[:, None] * np.column_stack((-unit[:, 1], unit[:, 0]))
    angle = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    yaw = angle[idx] + np.arctan2(vy, speed)
    trace = np.zeros((len(times), 7))
    trace[:, :2], trace[:, 4], trace[:, 5:] = center, yaw, (LENGTH, WIDTH)
    # Total variation bounds turning between adjacent samples, even across vertices.
    turn = np.r_[0., np.cumsum(abs(np.diff(angle)))][idx]
    rotation = float(np.max(np.diff(turn)))
    if role == "cutin_challenger":
        rotation += .02 * 6 * 3.5 / (row[4] ** 2 * speed)
    vmax = speed + (1.875 * 3.5 / row[4] if role == "cutin_challenger" else 0.)
    return trace, .01 * vmax + .5 * np.hypot(LENGTH, WIDTH) * rotation


def clearance_check(initial, forecasts, motion_bound=0.):
    gaps = [minimum_envelope_clearance([[a, b]]) for a, b in combinations(initial, 2)]
    if not min(gaps) > .6:
        return "spawn"
    gap = minimum_envelope_clearance(np.stack(forecasts, axis=1))
    # A separating axis at the nearest sample remains valid between ticks
    # if both support functions and both centres move by less than the surplus.
    if not gap - motion_bound > .8:
        return "background"
    return dict(spawn_m=gaps, background_m=gap, between_samples_bound_m=float(motion_bound))


def gate(env, design, scene, row):
    positions = placements(scene, row, design.stations)
    if any(not 0 <= s <= path.length_m - 5 for path, (s, _) in zip(design.paths, positions, strict=True)):
        return "route"
    if design.stations:
        distances = [t - p[0] for (_, t), p in zip(design.stations, positions[1:], strict=True)]
        if min(distances) <= 0 or (scene == MERGE and distances[0] < 17):
            return "approach"
        if scene == ROUND and distances[1] <= distances[0]:
            return "following_order"
    initial = [spawn_state(env, path, *pos) for path, pos in zip(design.paths, positions, strict=True)]
    times = np.arange(HORIZON * 5 + 1) / 50
    paths, bounds = zip(*(nominal(design.paths[i], *positions[i], role, row, times)
                          for i, role in enumerate(ROLES[scene], 1)))
    return clearance_check(initial, paths, sum(bounds))
