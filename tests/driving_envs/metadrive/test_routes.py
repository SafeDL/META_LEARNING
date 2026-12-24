from types import SimpleNamespace

import numpy as np
import pytest

from driving_envs.metadrive.scenario.adapters.curve import following_route
from driving_envs.metadrive.scenario.adapters.intersection import intersection_routes
from driving_envs.metadrive.scenario.adapters.roundabout import roundabout_route


def test_intersection_route_variants_have_contiguous_lanes():
    straight = intersection_routes(False)
    turn = intersection_routes(True)

    assert straight[0][-1][1] == "2X1_1_"
    assert turn[0][-1][1] == "2X2_1_"
    for ego, traffic in (straight, turn):
        for route in (ego, traffic):
            assert all(lane[1] == successor[0] for lane, successor in zip(route, route[1:]))


def test_roundabout_route_checks_the_native_road_graph():
    nodes = ("-1O0_3_", "-1O0_2_", "1O1_0_", "1O1_1_", "1O2_0_", "1O2_1_", "1O2_2_", "1O2_3_")
    graph = {start: {end: [object()]} for start, end in zip(nodes, nodes[1:])}
    road = SimpleNamespace(graph=graph)

    route = roundabout_route(road, 1, 2, 0)
    assert route == tuple((start, end, 0) for start, end in zip(nodes, nodes[1:]))
    with pytest.raises(RuntimeError, match="absent"):
        roundabout_route(road, 1, 2, 1)


def test_curve_route_uses_arc_length_to_locate_the_gate():
    origins = {">>>": 0.0, "1S0_0_": 10.0, "2C0_0_": 20.0}

    def lane(index):
        return SimpleNamespace(
            length=10.0,
            position=lambda distance, offset: (origins[index[0]] + distance, 4.0 * index[2] + offset),
        )

    env = SimpleNamespace(current_map=SimpleNamespace(road_network=SimpleNamespace(get_lane=lane)))
    route, station = following_route(env, 1)
    assert route.length_m == pytest.approx(30.0)
    assert station == pytest.approx(15.0)
    np.testing.assert_allclose(route.position_at_s(station), (15.0, 4.0))
    assert not route.projection((15.0, 7.0), 0.0).on_route
    with pytest.raises(ValueError, match="inside and middle"):
        following_route(env, 2)
