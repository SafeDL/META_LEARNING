"""Road graph and scheduled paths available before any HW-S2 execution."""
import math

import torch

from testing_methods.baselines.scenario_fuzz.graphs import ScenarioGraph

from .design import HW_ALT


def graph(scenario,*,routes):
    if routes["scene"]!=scenario.kind:
        raise ValueError("Incorrect public geometry")
    nodes, edges, attributes = [], [], []

    def node(x, y, kind=0, appearance=0, *, time_s=0, speed=0):
        nodes.append([float(x), float(y), 0.0, kind, 0, appearance, time_s / 10, speed / 40])
        return len(nodes) - 1

    def edge(a, b, kind=0):
        x, y = nodes[b][0] - nodes[a][0], nodes[b][1] - nodes[a][1]
        direction = 1 if y < -0.1 else 2 if y > 0.1 else 0
        edges.append((a, b))
        attributes.append([math.hypot(x, y), kind, direction])

    # The fixed map is a three-lane straight road. Node coordinates are ego-relative.
    lanes = (-4, 0, 4)
    road = {(x, y): node(x, y) for x in (-100, 0, 100, 200, 400) for y in lanes}
    for (x, y), source in road.items():
        if x < 400:
            following = {-100: 0, 0: 100, 100: 200, 200: 400}[x]
            edge(source, road[following, y])
        for neighbor in (y - 4, y + 4):
            if (x, neighbor) in road:
                edge(source, road[x, neighbor])

    def connect(index):
        nearest = min(
            road.values(),
            key=lambda j: (
                (nodes[j][0] - nodes[index][0]) ** 2 + (nodes[j][1] - nodes[index][1]) ** 2
            ),
        )
        edge(index, nearest)
        edge(nearest, index)

    p = scenario.parameters
    ego_start = node(0, 0, 1, 1, speed=p["ego_speed_mps"])
    ego_end = node(p["ego_speed_mps"] * 10, 0, 2, 1, time_s=10, speed=p["ego_speed_mps"])
    edge(ego_start, ego_end, 1)
    connect(ego_start)
    connect(ego_end)

    def background_path(x0, y0, speed):
        path = [node(x0 + speed * t, y0, 3, 1, time_s=t, speed=speed) for t in (0, 10)]
        edge(*path, 2)
        for index in path:
            connect(index)


    v = p["ego_speed_mps"]
    side = -4 if scenario.categories["side"]=="left" else 4
    background_path(p["lead_gap_m"]+5,0,v-p["closing_mps"])
    background_path(-5-p["rear_gap_m"],-side,v+p["rear_gain_mps"])
    delay = p["delay_s"]
    speed = v if scenario.kind==HW_ALT else v-p["closing_mps"]
    start = p["merge_gap_m"]+5
    path = []
    for t in (0.,delay,delay+1,delay+2,10.):
        # Nominal planned trajectory. Integrate a 0.5 s linear acceleration ramp then brake to rest.
        dt = max(0.,t-delay-1) if scenario.kind==HW_ALT else 0.
        ramp = min(dt,.5)
        braking = min(max(0.,dt-.5),(speed-1.)/4.)
        s = speed*(t-dt+ramp)-4*ramp**3/3+(speed-1)*braking-2*braking**2
        u = max(0.,speed-4*ramp**2-4*braking)
        fraction = min(1.,max(0.,(t-delay)/2))
        y = side*(1-10*fraction**3+15*fraction**4-6*fraction**5)
        j = node(start+s,y,3,1,time_s=t,speed=u)
        connect(j)
        if path:
            edge(path[-1],j,2)
        path.append(j)
    # Edge features are themselves graph entities. Their adjacency is the line graph.
    line_edges = [
        (i, j)
        for i, (_, end) in enumerate(edges)
        for j, (start, _) in enumerate(edges)
        if end == start
    ]
    return ScenarioGraph(
        x=torch.tensor(nodes, dtype=torch.float32),
        edge_index=torch.tensor(edges, dtype=torch.long).T.contiguous(),
        edge_attr=torch.tensor(attributes, dtype=torch.float32),
        edge_graph_index=torch.tensor(line_edges, dtype=torch.long).T.contiguous(),
        weather_attr=torch.zeros(1, 8),
    )
