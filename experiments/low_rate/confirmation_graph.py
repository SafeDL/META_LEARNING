"""Nominal paths for ScenarioFuzz. No rollout or policy output is used."""
from itertools import pairwise,product,combinations
import numpy as np
import torch

from testing_methods.baselines.scenario_fuzz.graphs import ScenarioGraph
from .highway_conflicts import script,FIELDS,DOUBLE,CUTOUT
from .junction_conflicts import placements
from .route_checks import MAPS,WEAVE,routes,check,SEED


def geometry(kind):
    if kind in FIELDS:
        return {"kind":kind,"lanes":[0.,4.,8.],"road_stations":[0.,100.,200.,300.,500.]}
    from experiments.collection.metadrive.gate_zero import initialize_runtime,road_config
    initialize_runtime()
    from metadrive import MetaDriveEnv
    env = MetaDriveEnv(road_config(MAPS[kind],150))
    try:
        env.reset(seed=SEED)
        variants = {}
        for j in range(3 if kind==WEAVE else 1):
            paths,stations = routes(env,kind,j)
            check(kind,paths,stations)
            variants[str(j)] = dict(stations=stations,paths=[
                 dict(xy=p.points.tolist(),arc=p.arc_lengths_m.tolist()) for p in paths])
        return dict(kind=kind,variants=variants)
    finally:
        env.close()


def displacement(speed,time,brake,deceleration):
    if time<=brake:
        return speed*time,speed
    dt = time-brake
    ramp = min(dt,.5)
    velocity = speed-deceleration*ramp**2
    steady = min(max(0.,dt-.5),velocity/deceleration)
    dist = speed*(brake+ramp)-deceleration*ramp**3/3+velocity*steady-.5*deceleration*steady**2
    return dist,max(0.,velocity-deceleration*steady)


def highway_paths(kind,scenario,config):
    p = scenario.parameters
    row = [scenario.categories["side"],*(p[k] for k in FIELDS[kind])]
    v = p["ego_speed_mps"]
    trajectories = [[(100.,4.,0.,v),(100.+10*v,4.,10.,v)]]
    for role,(x,y,u,t,finish) in script(kind,row).items():
        brake,rate = float("inf"),0.
        if kind==DOUBLE and role=="second_cutin":
            # Earliest scheduled handoff. Actual handoff and reaction are not observed at selection time.
            t = p["delay_s"]+2.2+p["reaction_lag_s"]
        if kind==CUTOUT and role=="revealed_braker":
            brake,rate = p["delay_s"]+p["braking_lag_s"],p["deceleration_mps2"]
        times = {0.,10.}
        if t is not None:
            times.update((t,t+1.,t+2.))
        if rate:
            times.update((brake,brake+.5,brake+.25+u/rate))
        points = []
        for s in sorted(z for z in times if z<=10.):
            dist,velocity = displacement(u,s,brake,rate)
            lateral = y
            if t is not None:
                a = np.clip((s-t)/2.,0.,1.)
                lateral += (finish-y)*a**3*(10.-15.*a+6.*a*a)
            points.append((x+dist,lateral,s,velocity))
        trajectories.append(points)
    roads = [[(x,y) for x in config["road_stations"]] for y in config["lanes"]]
    return (100.,4.),roads,trajectories


def junction_paths(scenario,config):
    p = scenario.parameters
    variant = scenario.categories["route"]
    definition = config["variants"][variant]
    keys = ["ego_distance_m","ego_speed_mps","first_speed_mps","first_offset_s","second_speed_mps","second_offset_s"]
    values = placements([int(variant),*(p[k] for k in keys)],definition["stations"])
    roads,trajectories = [],[]
    for j,(route,(s,u)) in enumerate(zip(definition["paths"],values,strict=True)):
        arc = route["arc"]
        xy = np.asarray(route["xy"])
        def point(z):
            return tuple(np.interp(z,arc,col) for col in xy.T)
        station = definition["stations"][max(0,j-1)][int(j>0)]
        if j==0:
            origin = point(station)
        roads.append([point(z) for z in np.unique(np.clip(station+np.arange(-60,61,10),0.,arc[-1]))])
        trajectories.append([(*point(min(s+t*u,arc[-1])),t,u) for t in (0.,3.,6.,9.,12.,15.)])
    return origin,roads,trajectories


def graph(scenario,*,routes):
    kind = routes["kind"]
    if kind in FIELDS:
        origin,roads,paths = highway_paths(kind,scenario,routes)
    else:
        origin,roads,paths = junction_paths(scenario,routes)
    nodes,edges,attrs = [],[],[]
    def node(x,y,t=0.,u=0.,flag=0):
        nodes.append((x-origin[0],y-origin[1],0.,flag,0.,float(flag!=0),t/10.,u/40.))
        return len(nodes)-1
    def distance(i,j):
        return float(np.hypot(nodes[i][0]-nodes[j][0],nodes[i][1]-nodes[j][1]))
    def edge(i,j,tag=0):
        dy = nodes[j][1]-nodes[i][1]
        edges.append((i,j))
        attrs.append((distance(i,j),tag,1 if dy<-.1 else 2 if dy>.1 else 0))
    network = [[node(*point) for point in road] for road in roads]
    for lane in network:
        for i,j in pairwise(lane):
            edge(i,j)
    for a,b in combinations(network,2):
        for i,j in product(a,b):
            if distance(i,j)<=4.:
                edge(i,j)
                edge(j,i)
    for k,points in enumerate(paths):
        line = [node(*p,3 if k else (1 if i==0 else 2)) for i,p in enumerate(points)]
        for i,j in pairwise(line):
            edge(i,j,2 if k else 1)
        for i in line:
            near = min((n for lane in network for n in lane),key=lambda n:distance(i,n))
            edge(i,near)
            edge(near,i)
    adjacency = [[] for _ in nodes]
    for k,(i,j) in enumerate(edges):
        adjacency[i].append(k)
    dual = [(k,n) for k,(_,j) in enumerate(edges) for n in adjacency[j]]
    return ScenarioGraph(x=torch.tensor(nodes,dtype=torch.float32),
        edge_index=torch.tensor(edges,dtype=torch.long).T.contiguous(),
        edge_attr=torch.tensor(attrs,dtype=torch.float32),
        edge_graph_index=torch.tensor(dual,dtype=torch.long).T.contiguous(),weather_attr=torch.zeros(1,8))
