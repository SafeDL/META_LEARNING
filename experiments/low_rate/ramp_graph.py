"""ScenarioFuzz graphs from MetaDrive's public routes and scenario parameters."""

from itertools import pairwise, product, combinations
from .design import native_key, MD, MD_FIELDS

import numpy as np
import torch

from experiments.collection.metadrive.scenes import HORIZON
from testing_methods.baselines.scenario_fuzz.graphs import ScenarioGraph


def graph(scenario, *, routes):
    paths = routes[scenario.categories["route"]]
    _, d, m, v, u, behind, passing = native_key(MD, [int(scenario.categories["route"]),
        *(scenario.parameters[k] for k in MD_FIELDS)])
    ego_xy = np.asarray(paths[0]["xy_m"])
    origin = np.array([np.interp(paths[0]["conflict_m"], paths[0]["arc_m"], axis) for axis in ego_xy.T])
    nodes, edges, attributes = [], [], []

    def node(xy, kind=0, appearance=0, time_s=0, speed=0):
        x, y = xy - origin
        nodes.append((x, y, 0, kind, 0, appearance, time_s / 10, speed / 40))
        return len(nodes) - 1

    def edge(a, b, kind=0):
        dx = nodes[b][0] - nodes[a][0]
        dy = nodes[b][1] - nodes[a][1]
        edges.append((a, b))
        attributes.append((np.hypot(dx, dy), kind, 1 if dy < -0.1 else 2 if dy > 0.1 else 0))

    roads = []
    for actor, path, gap, speed in zip(("ego", "merger", "passer"), paths, (d,m,behind), (v,u,passing), strict=True):
        arc_m = np.asarray(path["arc_m"])
        xy_m = np.asarray(path["xy_m"])
        conflict = path["conflict_m"]
        start = conflict - gap
        road_m = np.unique(np.clip(conflict + np.arange(-60, 61, 10), 0, arc_m[-1]))
        actor_times = np.arange(0, HORIZON / 10 + 1, 3)
        actor_m = np.minimum(start + speed * actor_times, arc_m[-1])
        road_points, actor_points = (
            np.column_stack([np.interp(distance, arc_m, axis) for axis in xy_m.T])
            for distance in (road_m, actor_m)
        )
        road = [node(point) for point in road_points]
        roads.append(road)
        for left, right in pairwise(road):
            edge(left, right)
        actor_nodes = [node(point, 3 if actor != "ego" else 1 if t == 0 else 2, 1, t, speed)
                       for t, point in zip(actor_times, actor_points, strict=True)]
        for left, right in pairwise(actor_nodes):
            edge(left, right, 1 if actor == "ego" else 2)
        for i, distance in zip(actor_nodes, actor_m, strict=True):
            nearby = road[np.abs(road_m - distance).argmin()]
            edge(i, nearby)
            edge(nearby, i)
    for left, right in (pair for lanes in combinations(roads, 2) for pair in product(*lanes)):
        if np.linalg.norm(np.subtract(nodes[left][:2], nodes[right][:2])) <= 4:
            edge(left, right)
            edge(right, left)
    outgoing = [[] for _ in nodes]
    for i, (start, _) in enumerate(edges):
        outgoing[start].append(i)
    line_edges = [(i, j) for i, (_, end) in enumerate(edges) for j in outgoing[end]]
    return ScenarioGraph(
        x=torch.tensor(nodes, dtype=torch.float32),
        edge_index=torch.tensor(edges, dtype=torch.long).T.contiguous(),
        edge_attr=torch.tensor(attributes, dtype=torch.float32),
        edge_graph_index=torch.tensor(line_edges, dtype=torch.long).T.contiguous(),
        weather_attr=torch.zeros(1, 8),
    )
