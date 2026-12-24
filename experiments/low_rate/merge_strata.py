"""Additional HW-S2 blind designs after both registered candidates fail."""
from pathlib import Path
import numpy as np
from controllers.highway.low_rate_planners import PLANNERS
from experiments.storage import freeze, read_json, sha256_file
from .design import (ROOT,OUT,HW,HW_ALT,HW_H,HW_T,HW_FIELDS,LEVELS,native_key,feasible,register)

SCREEN = OUT/"screen/merge_strata"
NAMES = ("merge_closure_strata","merge_rear_strata")
# Collision rates never enter the sampler. Tuples give close merge and rear pressure per 200.
QUOTAS = {
    NAMES[0]:[(16,12),(12,10),(20,16),(10,8),(24,20)],
    NAMES[1]:[(12,20),(8,16),(16,24),(6,12),(20,30)]}
BOUNDS = {
    NAMES[0]:[
        [(23,30),(34,56),(5.5,8),(9,18),(.25,1.2),(17,37),(4,7)],
        [(25,31),(50,74),(4,6),(22,39),(.7,1.7),(16,30),(5,7)],
        [(29,31),(121,149),(4,5.5),(94,115),(.4,1.8),(56,79),(2,4)]],
    NAMES[1]:[
        [(24,31),(36,57),(5,8),(10,20),(.3,1.55),(31,49),(3,6)],
        [(26,31),(47,70),(4,6.5),(23,38),(.5,1.6),(14,26),(5,7)],
        [(28,31),(128,154),(4,5),(103,119),(.4,1.8),(50,75),(2,4)]]}


def exclude():
    source = register()["banks"]
    return {native_key(HW,row) for name in (HW,HW_ALT)
            for batch in source[name].values() for row in batch["coordinates"]}


def sample(name,level,n,seed,seen):
    if n<=0 or n%200:
        raise ValueError("Strata require complete blocks")
    close,rear = QUOTAS[name][LEVELS.index(level)]
    rng = np.random.default_rng(seed)
    points,groups,rejections = [],[],[]
    for j,quota in enumerate((close,rear,200-close-rear)):
        bounds = np.rint(np.array(BOUNDS[name][j])*100).astype(int)
        rejected = 0
        for i in range(quota*(n//200)):
            for _ in range(10000):
                p = rng.integers(bounds[:,0],bounds[:,1]+1)/100
                row = [("left","right")[i%2],*p.tolist()]
                key = native_key(HW,row)
                # Keep nominal longitudinal closure after the early phase of lateral motion.
                if (not feasible(HW,row) or key in seen or row[4]/row[3]<=row[5]+.65
                        or (j==0 and row[2]/row[3]>10)):
                    rejected += 1
                    continue
                seen.add(key)
                points.append(row)
                groups.append(j)
                break
            else:
                raise RuntimeError("Physical rejection sampler exhausted")
        rejections.append(rejected)
    order = rng.permutation(n)
    return dict(seed=seed,coordinates=[points[i] for i in order],
                strata=[groups[i] for i in order],rejected=rejections)


def preregister():
    seen = exclude()
    design = {name:{level:sample(name,level,200,76100+100*j+i,seen)
                    for i,level in enumerate(LEVELS)} for j,name in enumerate(NAMES)}
    roster = HW_H+HW_T+list(PLANNERS)
    drivers = {}
    for a in roster:
        path = OUT/"qualification"/("planners/highway" if a in PLANNERS else "highway")/a/"qualification.json"
        record = read_json(path)
        if not record["qualified"]:
            raise ValueError("Incomplete driving admission")
        drivers[a] = dict(qualification=sha256_file(path),lineage=a if a in PLANNERS else record["actor"]["lineage"])
    paths = ["experiments/low_rate/merge_strata.py","experiments/low_rate/merge_screen.py",
             "experiments/low_rate/highway.py","experiments/low_rate/screen_gate.py",
             "experiments/collection/interactive/highway_scenes.py","experiments/rss.py",
             "controllers/highway/low_rate_planners.py","driving_envs/highway/collision_env.py"]
    return freeze(SCREEN/"registration.json",dict(
        plan=sha256_file(OUT/"registration.json"),code={p:sha256_file(ROOT/p) for p in paths},
        scope="HW-S2 supplements. Only activate after exhaustion or physical exclusion of both earlier designs.",
        original=HW,history=HW_H,roster=roster,drivers=drivers,order=NAMES,
        roles=["lead","merge_competitor","overtake_rear"],horizon_s=10,hz=[20,5],
        fields=["side",*HW_FIELDS],resolution=.01,levels=LEVELS,quota=QUOTAS,bounds=BOUNDS,
        sampling="PCG64, 0.01 physical ticks inclusive, alternating sides within each stratum, shuffled",
        strata=["within-horizon lead closure and close merger","fast adjacent pass","separated arrivals"],
        feasibility="v+gain<=38, lead-gap>=12, rear/gain>1.5, gap/closing>max(1.35,delay+.65), "
                    "first stratum lead/closing<=10",
        scripts="lead and merger cruise at ego speed minus closing, 2 s quintic into center "
                "after delay, opposite rear at ego speed plus gain. Initial bumper gaps. "
                "No merger braking or longitudinal catch-up to the lead.",
        sequence="base, then open if union>50 or more targets above than below core else tight. "
                 "Second repeat direction from latest counts with _more. Then next candidate. "
                 "Halt for physical review or admission. Same gate as parent. CBF-QP sole safety-filter.",
        previous="All original HW domains, including unused tiers, excluded. "
                 "W1 has two backgrounds and different initial states and scripts.",
        design=design))
