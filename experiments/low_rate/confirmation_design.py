"""Draft physical designs only. Sampling never opens an ADS response or starts a rollout."""
from collections import Counter

import numpy as np

from experiments.source_registration import verify_sources
from experiments.storage import read_json
from .design import LEVELS,OUT
from .highway_conflicts import WEAVING,DOUBLE,CUTOUT,FIELDS,script
from .junction_conflicts import placements
from .route_checks import CROSS,LEFT,TEE,WEAVE,MAPS

SLOTS = {WEAVING:(WEAVING,WEAVING+"_staggered"),
         DOUBLE:(DOUBLE,DOUBLE+"_delayed"),
         CUTOUT:(CUTOUT,CUTOUT+"_gentle"),
         CROSS:(CROSS,CROSS+"_reverse_order"),
         TEE:(TEE,WEAVE),
         LEFT:(LEFT,LEFT+"_slow_approach")}
KINDS = {name:(WEAVE if name==WEAVE else kind) for kind,pair in SLOTS.items() for name in pair}
ORDER = list(KINDS)
JUNCTION_FIELDS = ["ego_distance_m","ego_speed_mps","first_speed_mps","first_offset_s",
                   "second_speed_mps","second_offset_s"]
# Counts out of 200 for first and second pressure strata. Remaining cases use separated arrivals.
SHARES = {
    WEAVING: [(16,12),(12,10),(20,16),(8,8),(24,22)],
    DOUBLE: [(18,12),(12,10),(22,16),(10,6),(30,20)],
    CUTOUT: [(14,10),(10,8),(18,14),(8,6),(24,18)],
    CROSS: [(14,14),(10,10),(18,18),(8,6),(24,24)],
    TEE: [(18,12),(12,10),(24,16),(8,8),(32,20)],
    WEAVE: [(16,14),(12,10),(24,16),(10,6),(32,20)],
    LEFT: [(12,12),(8,10),(16,16),(6,6),(22,22)]}


def highway_bounds(name):
    kind = KINDS[name]
    alternate = name!=kind
    # Bumper gaps. The first two cars share the same initial speed.
    if kind==CUTOUT:
        lag = (2.7,3.8) if alternate else (2.1,3.)
        return [
            [(24,30),(19,31),(3,6),(9,17),(.35,1.1),(25,52),(3,6),lag,(4,6) if alternate else (5,8)],
            [(25,31),(31,53),(2,4),(12,24),(.5,1.4),(13,26),(5,7),lag,(3,5) if alternate else (4,6)],
            [(29,31),(83,101),(1,3),(40,54),(1.1,2.),(57,78),(2,4),(3.6,4.5),(2,3.5)]]
    if kind==WEAVING:
        lag = (1.5,2.4) if alternate else (.4,1.3)
        near,delay = (10,20),(.2,1.2)
    else:
        lag = (1.,1.8) if alternate else (.2,.8)
        near,delay = (21,33),(.2,.9)
    return [
        [(24,30),near,(4,7),(12,22),delay,(21,45),(3,6),lag],
        [(25,31),(29,47),(3,6),(16,24),(.4,1.2),(14,28),(5,7),lag],
        [(29,31),(96,119),(3,5),(18,35),(.45,1.6),(55,79),(2,4),lag]]


def junction_bounds(name):
    kind = KINDS[name]
    if kind==CROSS:
        # Traffic either clears well before the ego or enters behind it.
        common = [(28,39),(9,12)]
        timings = [((-.55,.55),(1.9,3.)),((-1.95,-1.4),(-.55,.55)),
                   ((-2.15,-1.55),(2.05,3.35))]
        if name!=kind:
            timings = [((-.55,.55),(-2.,-1.45)),((2.,3.1),(-.55,.55)),
                       ((2.05,3.35),(-2.15,-1.55))]
        return [[*common,(6,9),a,(6,9),b] for a,b in timings]
    if kind==LEFT:
        common = [(21,30),(7.5,9.5)] if name==kind else [(19,26),(6.5,8.)]
        return [[*common,(6,9),a,(5,7),b] for a,b in [
            ((-.55,.55),(1.7,2.8)),((-1.85,-1.25),(-.45,.55)),((-2.15,-1.65),(1.85,3.))]]
    if kind==TEE:
        return [[(42,57),(9,12),(8,12),a,(6,9),b] for a,b in [
            ((-2.6,-1.4),(-.5,.75)),((1.4,2.6),(.65,1.45)),((-2.9,-1.9),(2.3,3.8))]]
    if kind==WEAVE:
        return [[(31,45),(8,11),(10,14),a,(7,11),b] for a,b in [
            ((-2.4,-1.3),(-.55,.65)),((.65,1.65),(.65,1.7)),((-2.85,-1.65),(2.1,3.6))]]
    raise KeyError(name)


def highway_key(kind,row):
    tasks = script(kind,row)
    _,v,gap,closing,between,t,rear,gain,lag,*extra = row
    if v+gain>38 or rear/gain<=1.5 or gap/closing<=max(1.6,t+.8):
        return "approach"
    if kind in (WEAVING,DOUBLE):
        # Keep the overtaking guard clear until the actor in its initial lane has merged.
        change = t+2.+(lag if kind==WEAVING else 0.)
        if rear+gap+between+10.-(closing+gain)*change<=10.:
            return "guard"
        if kind==DOUBLE and gap/closing<=t+2.2+lag+.3:
            return "late_second"
    if kind==CUTOUT and (lag<2.1 or t+lag>=9.):
        return "brake"
    return (kind,*(tuple(round(u,6) if u is not None else None for u in task)
                   for task in tasks.values()),lag,*extra)


def geometry():
    path = OUT/"geometry/metadrive.json"
    record = read_json(path)
    if (not verify_sources({"experiments/low_rate/route_checks.py": record["script"]})
            or record["maps"]!=MAPS):
        raise ValueError("Changed route geometry")
    return {k:[[(q["ego_station_m"],q["actor_station_m"]) for q in row["geometry"].values()]
               for row in group] for k,group in record["routes"].items()}


def junction_key(kind,row,stations):
    variant,d,v,u,dt,w,lag = row
    points = stations[kind][variant]
    try:
        values = placements(row,points)
    except ValueError:
        return "approach"
    if min(s for s,_ in values)<4.:
        return "lane_start"
    dist1,dist2 = (pt[1]-s for pt,(s,_) in zip(points,values[1:],strict=True))
    if min(dist1,dist2)<9.:
        return "initial_distance"
    if kind==LEFT:
        # Crossing between backgrounds lies at (x of lateral route, y of opposite route).
        lead = dist1/u-(points[0][1]-55.5)/u
        follow = dist2/w+(52.-points[1][1])/w
        if follow-lead<2.25:
            return "background_crossing"
    if kind in (TEE,WEAVE):
        if abs(dist1-d)<10. or dist2<(33. if kind==TEE else 17.):
            return "merge"
    return (MAPS[kind],variant,d,v,round(dist1,2),u,round(dist2,2),w)


def sample(name,level,n,seed,seen,stations):
    if n<=0 or n%200:
        raise ValueError("Whole physical blocks required")
    kind = KINDS[name]
    highway = kind in FIELDS
    limits = highway_bounds(name) if highway else junction_bounds(name)
    variants = ("left","right") if highway else tuple(range(3 if kind==WEAVE else 1))
    rng = np.random.default_rng(seed)
    first,second = SHARES[kind][LEVELS.index(level)]
    groups,rows,rejected = [],[],Counter()
    for group,count in enumerate((first,second,200-first-second)):
        bounds = np.rint(np.array(limits[group])*100).astype(int)
        for i in range(count*(n//200)):
            for _ in range(10000):
                row = [variants[i%len(variants)],*(rng.integers(bounds[:,0],bounds[:,1]+1)/100).tolist()]
                key = highway_key(kind,row) if highway else junction_key(kind,row,stations)
                if isinstance(key,str) or key in seen:
                    rejected[key if isinstance(key,str) else "duplicate"] += 1
                    continue
                seen.add(key)
                groups.append(group)
                rows.append(row)
                break
            else:
                raise ValueError((name,level,group,rejected))
    indices = rng.permutation(n)
    return dict(seed=seed,coordinates=[rows[i] for i in indices],strata=[groups[i] for i in indices],
                rejected=dict(rejected))


def draft():
    stations = geometry()
    seen = set()
    return {name:{level:sample(name,level,200,85000+100*j+i,seen,stations)
                  for i,level in enumerate(LEVELS)} for j,name in enumerate(ORDER)}


if __name__=="__main__":
    for scene,tiers in draft().items():
        print(scene,[sum(t["rejected"].values()) for t in tiers.values()])
