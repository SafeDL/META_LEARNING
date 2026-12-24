"""Public map-only route geometry for the planned MetaDrive confirmation slots."""
from itertools import pairwise
from pathlib import Path

import numpy as np
from shapely.geometry import LineString
from experiments.collection.metadrive.gate_zero import SEED,road_config,initialize_runtime
from experiments.collection.metadrive.scenes import polyline
from experiments.storage import freeze,sha256_file
from driving_envs.metadrive.scenario.adapters.intersection import intersection_routes
from driving_envs.metadrive.scenario.route_geometry import RoutePolyline
from .design import OUT

CROSS = "two_vehicle_unsignalized_intersection"
TEE = "two_vehicle_t_junction_merge"
LEFT = "two_vehicle_unprotected_left_turn"
WEAVE = "two_vehicle_highway_weaving"
MAPS = {CROSS:"SX",TEE:"ST",LEFT:"SX",WEAVE:"SSrS"}
ROLES = {CROSS:("left_crosser","right_crosser"),TEE:("main_stream","side_merger"),
         LEFT:("opposite_straight","lateral_crosser"),WEAVE:("main_stream","side_merger")}


def crossing(a,b):
    e,t = LineString(a.points),LineString(b.points)
    p = e.intersection(t)
    if p.is_empty or p.geom_type!="Point":
        raise ValueError("Expected a single conflict point")
    return float(e.project(p)),float(t.project(p))


def route(env,nodes,lane):
    return polyline(env,[(a,b,lane) for a,b in pairwise(nodes)])


def weaving(env,variant):
    # Physical indices differ from SrS. Keep the same 28 m cubic ramp-to-through transition.
    main = ("2S0_0_","3r0_0_","3r0_1_","3r0_2_","4S0_0_")
    entry = ("3r1_0_","3r1_1_","3r1_2_","3r1_3_",*main[1:])
    ego = route(env,main,2)
    adjacent = route(env,main,1)
    # Reconstruct the shared downstream segments on through lane 2, replacing the default blend.
    indices = [(a,b,0 if j<4 else 2) for j,(a,b) in enumerate(pairwise(entry))]
    traffic = polyline(env,indices)
    points = traffic.points.copy()
    lane = env.current_map.road_network.get_lane(indices[4])
    start = 8.+8.*variant
    distance = np.linspace(0,lane.length,101)
    t = np.clip((distance-start)/28.,0.,1.)
    offset = points[400]-lane.position(0.,0.)
    points[400:501] = np.array([lane.position(s,0.) for s in distance])+(1.-t*t*(3.-2.*t))[:,None]*offset
    arc = np.r_[0.,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()]
    merged = RoutePolyline(tuple(indices),points,arc,tuple(arc[100::100]))
    point = lane.position(start+14.,0.)
    s = ego.conflict_s(point)
    return (ego,adjacent,merged),((s,s),(s,merged.conflict_s(point)))


def routes(env,scene,variant=0):
    if scene==WEAVE:
        return weaving(env,variant)
    if scene==TEE:
        ego = route(env,(">>>","1S0_0_","2T1_0_","2T1_1_"),0)
        stream = route(env,(">>>","1S0_0_","2T1_0_","2T1_1_"),1)
        side = route(env,("-2T2_1_","-2T2_0_","2T1_0_","2T1_1_"),0)
        s = float(ego.lane_end_s_m[1])
        t = float(side.lane_end_s_m[1])
        if np.linalg.norm(ego.position_at_s(s)-side.position_at_s(t))>1e-6:
            raise ValueError("T merge alignment")
        return (ego,stream,side),((s,s),(s,t))
    if scene not in (LEFT,CROSS):
        raise ValueError(scene)
    ego_indices,side_indices = intersection_routes(scene==LEFT)
    ego,side = polyline(env,ego_indices),polyline(env,side_indices)
    if scene==LEFT:
        other = route(env,("-2X1_1_","-2X1_0_","-1S0_0_","->>>"),0)
    else:
        other = route(env,("-2X2_1_","-2X2_0_","2X0_0_","2X0_1_"),0)
    return (ego,other,side),(crossing(ego,other),crossing(ego,side))


def check(scene,paths,stations):
    ego = paths[0]
    details = {}
    for role,path,(s,t) in zip(ROLES[scene],paths[1:],stations,strict=True):
        center = ego.position_at_s(s)
        vehicle = path.position_at_s(t)
        direction = path.tangent_at_s(t)
        tangent = ego.tangent_at_s(s)
        speed = [float(np.dot(tangent,direction)),float(np.cross(np.r_[tangent,0],np.r_[direction,0])[2])]
        projected = ego.projection(vehicle,float(np.arctan2(*direction[::-1])))
        if not np.isclose(sum(u*u for u in speed),1.,atol=1e-10,rtol=0):
            raise ValueError("Invalid speed projection")
        if scene==CROSS and abs(speed[0])>.01:
            raise ValueError("Expected transverse passage")
        if scene==LEFT and role=="opposite_straight" and speed[0]>=0:
            raise ValueError("Reversed velocity projection")
        if scene in (CROSS,LEFT) and np.linalg.norm(vehicle-center)>.01:
            raise ValueError("Missing centerline crossing")
        probes = np.linspace(1.,path.length_m-1.,40)
        error = max(abs(path.projection(path.position_at_s(v),0.).s_m-v) for v in probes)
        if not error<1e-8:
            raise ValueError("Route round trip drift")
        details[role] = dict(ego_station_m=s,actor_station_m=t,path_length_m=path.length_m,
            ego_xy=center.tolist(),actor_xy=vehicle.tolist(),speed_unit_frenet=speed,
            projected_s_m=projected.s_m,lateral_m=projected.lateral_m,round_trip_error=error)
    if scene==CROSS and not (details["left_crosser"]["speed_unit_frenet"][1]<0<
                             details["right_crosser"]["speed_unit_frenet"][1]):
        raise ValueError("Crosser directions")
    return dict(ego_length_m=ego.length_m,lanes=[p.lane_indices for p in paths],geometry=details)


def run():
    initialize_runtime()
    from metadrive import MetaDriveEnv
    output = {}
    for topology in sorted(set(MAPS.values())):
        env = MetaDriveEnv(road_config(topology,150))
        try:
            env.reset(seed=SEED)
            for scene,kind in MAPS.items():
                if topology==kind:
                    output[scene] = [check(scene,*routes(env,scene,v)) for v in range(3 if scene==WEAVE else 1)]
                    print(scene,[[(round(r["ego_station_m"],2),round(r["actor_station_m"],2))
                                  for r in item["geometry"].values()] for item in output[scene]],flush=True)
        finally:
            env.close()
    freeze(OUT/"geometry/metadrive.json",dict(script=sha256_file(Path(__file__)),seed=SEED,maps=MAPS,
           purpose="Static map inspection only. No policy, coordinates, simulator steps or admission decisions.",
           routes=output))


if __name__=="__main__":
    run()
