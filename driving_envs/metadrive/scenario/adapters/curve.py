"""Shared-lane following on the forward circular block of MetaDrive's SC map."""

from driving_envs.metadrive.scenario.route_geometry import RoutePolyline


def following_route(env, lane):
    if lane not in (0, 1):
        raise ValueError("SC following uses the inside and middle lanes")
    nodes = (">>>", "1S0_0_", "2C0_0_", "2C0_1_")
    indices = [(start, end, lane) for start, end in zip(nodes[:-1], nodes[1:])]
    route = RoutePolyline.from_env(env, {"lane_sequence": indices}, samples_per_lane=101)
    # The transverse gate is halfway around the bend along the chosen lane.
    station = (route.lane_end_s_m[0] + route.lane_end_s_m[1]) / 2
    return route, station
