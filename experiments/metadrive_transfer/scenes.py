"""Local, conflict-relative scenario coordinates for the three selected PG maps."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from simulator.metadrive.scenario.adapters.intersection import IntersectionScenarioAdapter
from simulator.metadrive.scenario.adapters.roundabout import RoundaboutScenarioAdapter
from simulator.metadrive.scenario.route_geometry import RoutePolyline

MAPS = {"ramp_merge": "SrS", "roundabout_yield": "O", "unsignalized_intersection": "SX"}
FIELDS = ("route", "ego_distance_m", "traffic_distance_m", "ego_speed_mps", "traffic_speed_mps")
HORIZON = 150
DOMAIN = {
    "ramp_merge": (range(3), range(18, 39), range(28, 55), range(5, 12), range(5, 12)),
    "roundabout_yield": (range(2), range(12, 29), range(14, 37), range(4, 10), range(4, 10)),
    "unsignalized_intersection": (
        range(2), range(19, 41), range(20, 44), range(5, 13), range(5, 13),
    ),
}


@dataclass(frozen=True)
class ConflictRoutes:
    ego: RoutePolyline
    traffic: RoutePolyline
    ego_conflict_m: float
    traffic_conflict_m: float


def polyline(env, indices):
    return RoutePolyline.from_env(env, {"lane_sequence": indices}, samples_per_lane=101)


def merge_routes(env, variant):
    upstream = (("1S0_0_", "2r0_0_", 2),)
    downstream = (
        ("2r0_0_", "2r0_1_", 2),
        ("2r0_1_", "2r0_2_", 2),
        ("2r0_2_", "3S0_0_", 2),
    )
    branch = (
        ("2r1_0_", "2r1_1_", 0),
        ("2r1_1_", "2r1_2_", 0),
        ("2r1_2_", "2r1_3_", 0),
        ("2r1_3_", "2r0_0_", 0),
    )
    ego = polyline(env, (*upstream, *downstream))
    traffic = polyline(env, (*branch, *downstream))
    lane = env.current_map.road_network.get_lane(downstream[0])
    merge_start, merge_length = 8.0 + 8.0 * variant, 28.0
    points_per_lane = len(traffic.points[1:]) // len(traffic.lane_indices)
    transition = len(branch) * points_per_lane
    segment_end = transition + points_per_lane + 1
    points = traffic.points.copy()
    distance = np.linspace(0, lane.length, segment_end - transition)
    fraction = np.clip((distance - merge_start) / merge_length, 0, 1)
    offset = points[transition] - lane.position(0.0, 0.0)
    weight = 1 - fraction ** 2 * (3 - 2 * fraction)
    points[transition:segment_end] = [lane.position(s, 0.0) for s in distance] + weight[:, None] * offset
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    traffic = RoutePolyline(traffic.lane_indices, points, arc, tuple(arc[points_per_lane::points_per_lane]))
    point = lane.position(merge_start + merge_length / 2, 0.0)
    return ConflictRoutes(ego, traffic, ego.conflict_s(point), traffic.conflict_s(point))


def conflict_routes(env, scene, variant):
    if scene == "ramp_merge":
        return merge_routes(env, variant)
    if scene == "roundabout_yield":
        road = env.current_map.road_network
        entry = variant + 1
        ego = polyline(env, RoundaboutScenarioAdapter._route(road, entry, 2, 0))
        traffic = polyline(env, RoundaboutScenarioAdapter._route(road, entry - 1, 2, 0))
        shared = next(lane for lane in ego.lane_indices if lane in traffic.lane_indices)
        point = road.get_lane(shared).position(4.0, 0.0)
        return ConflictRoutes(ego, traffic, ego.conflict_s(point), traffic.conflict_s(point))
    ego, traffic = (polyline(env, indices) for indices in IntersectionScenarioAdapter.routes(variant))
    squared = np.sum((ego.points[:, None] - traffic.points[None, :]) ** 2, axis=2)
    i, j = np.unravel_index(squared.argmin(), squared.shape)
    if squared[i, j] > 0.25:
        raise ValueError("Intersection routes have no centreline crossing")
    return ConflictRoutes(ego, traffic, float(ego.arc_lengths_m[i]), float(traffic.arc_lengths_m[j]))


def spawn_on_route(env, route, distance_m, speed):
    if not 0 <= distance_m < route.length_m:
        raise ValueError(f"Spawn {distance_m:.3f} m outside the reference route")
    segment = int(np.searchsorted(route.lane_end_s_m, distance_m, side="right"))
    index = route.lane_indices[segment]
    lane = env.current_map.road_network.get_lane(index)
    longitudinal, lateral = lane.local_coordinates(route.position_at_s(distance_m))
    return dict(
        spawn_lane_index=index,
        spawn_longitude=float(longitudinal),
        spawn_lateral=float(lateral),
        spawn_velocity=[float(speed), 0.0],
        spawn_velocity_car_frame=True,
        destination=route.lane_indices[-1][1],
    )


def sample_coordinates(scene, size, seed, excluded=()):
    excluded = set(map(tuple, excluded))
    eligible = [row for row in product(*DOMAIN[scene]) if row not in excluded]
    draw = np.random.default_rng(seed).choice(len(eligible), size=size, replace=False)
    return [eligible[int(i)] for i in draw]
