"""Supplemental blind ramp candidates after the original pilot designs are exhausted."""

import time
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import psutil

from controllers.highway.low_rate_planners import PLANNERS
from experiments.collection.metadrive.gate_zero import initialize_runtime
from experiments.collection.metadrive.audit_feedback import recompute
from experiments.parallel import prepare_processes
from experiments.storage import freeze, read_json, sha256_file, write_json
from .design import OUT, MD, MD_H, MD_T, MD_ALT, LEVELS, native_key, feasible, register
from .md_cold import COLD, DIRECTORY, protocol, isolated
from .metadrive import ROLES
from .planner_checks import DEST, PlannerRamp, specification
from .screen_gate import classify

SCENES = ["ramp_arrival_strata", "ramp_overtake_strata"]
ROOT = OUT/"screen"/"stratified_ramp"
# Counts per 200. Each tier contains near-synchronous arrivals, overtaking, then delayed arrivals.
QUOTAS = {
    SCENES[0]: [(36,12),(28,10),(42,16),(24,8),(48,18)],
    SCENES[1]: [(32,14),(24,12),(40,18),(20,10),(46,20)],
}
BOUNDS = {
    SCENES[0]: [
        [(25,42),(7.5,11),(7,11),(-1,.12),(12,23),(2.5,5)],
        [(25,42),(9,11),(8,12),(.8,2.8),(12,18),(4,5.5)],
        [(23,38),(7,10),(8,11),(1.6,4),(23,31),(1,2.7)]],
    SCENES[1]: [
        [(23,39),(8,11),(7,10),(-1.1,-.1),(13,26),(2,4.8)],
        [(23,39),(9,11),(7,10),(-.7,.4),(12,16),(4.3,5.6)],
        [(25,40),(7,9),(8,11),(1.8,4),(22,33),(1,2.5)]],
}


def blocked_keys():
    banks = register()["banks"]
    seen = {native_key(MD,x) for s in (MD,MD_ALT) for tier in banks[s].values() for x in tier["coordinates"]}
    points = [*read_json(DIRECTORY/"development.json"),*protocol()["rows"],*specification()["rows"]]
    seen.update(native_key(MD,x) for x in points)
    return seen


def sample(scene,level,n,seed,blocked):
    if n%200:
        raise ValueError("Preserve pre-registered stratum fractions")
    rng = np.random.default_rng(seed)
    counts = list(QUOTAS[scene][LEVELS.index(level)])
    counts.append(200-sum(counts))
    points, strata, rejected = [], [], []
    for group,quota in enumerate(counts):
        limits = np.rint(np.array(BOUNDS[scene][group])*100).astype(int)
        failures = 0
        for _ in range(quota*(n//200)):
            for attempt in range(10000):
                values = rng.integers(limits[:,0],limits[:,1]+1)/100
                row = [len(points)%3,*values.tolist()]
                key = native_key(MD,row)
                if key in blocked or not feasible(MD,row):
                    failures += 1
                    continue
                blocked.add(key)
                strata.append(group)
                points.append(row)
                break
            else:
                raise RuntimeError("Exhausted joint physical domain")
        rejected.append(failures)
    order = rng.permutation(n)
    return dict(coordinates=[points[i] for i in order],strata=[strata[i] for i in order],
                seed=seed,rejected=rejected)


def preregister():
    blocked = blocked_keys()
    design = {s:{level:sample(s,level,200,74100+100*j+i,blocked)
                 for i,level in enumerate(LEVELS)} for j,s in enumerate(SCENES)}
    paths = {a:COLD/a/"qualification.json" for a in MD_H+MD_T}
    paths.update({a:DEST/"metadrive"/a/"qualification.json" for a in PLANNERS})
    roster = [a for a,p in paths.items() if read_json(p)["qualified"]]
    if not set(MD_H+list(PLANNERS))<=set(roster):
        raise RuntimeError("Incomplete driving qualifications")
    return freeze(ROOT/"registration.json",dict(
        source=sha256_file(Path(__file__)), parent=sha256_file(OUT/"registration.json"),
        gate_code=sha256_file(Path(__file__).with_name("screen_gate.py")),
        isolated=sha256_file(COLD/"registration.json"), planners=sha256_file(DEST/"registration.json"),
        drivers={a:sha256_file(p) for a,p in paths.items()}, roster=roster,
        criteria="inherit all pilot criteria. CBF-QP designated safety-filter target only. "
                 "Adjust stratum quotas, not coordinates. Physical flags stop for diagnosis. "
                 "Trigger once original and leading-passer designs exhausted or physically excluded.",
        history=MD_H, order=SCENES, levels=LEVELS, quotas_per_200=QUOTAS,
        quota_order=["synchronous","overtaking","delayed remainder"],
        route="original SrS 3 variants round-robin pre-shuffle, adjacent lane 1 passer initially behind",
        bounds=BOUNDS,design=design))


def episode(a,row):
    if a not in PLANNERS:
        return isolated(a,row)
    start = time.perf_counter()
    env = PlannerRamp(a)
    try:
        r = env.run(row)
        route = env.routes[row[0]].ego
        r["error"] = max(abs(recompute([[f["ego"],f[k]] for f in r["trace"]],route)-r["margins"][k])
                         for k in ROLES)
    finally:
        env.close()
    r["elapsed"] = time.perf_counter()-start
    return r


def case(a,row,path,digest):
    warnings.filterwarnings("once",message="Values in x were outside bounds")
    if not path.exists():
        r = episode(a,row)
        r.update(registration=digest,peak_rss=psutil.Process().memory_info().peak_wset)
        write_json(path,r)
    r = read_json(path)
    if (r["registration"]!=digest or r["ads"]!=a or r["coordinate"]!=row or not r["error"]<1e-12
            or r["collision"]!=any(p for _,p,_ in r["contacts"]) or len(r["trace"])!=r["steps"]+1):
        raise ValueError(path)
    for k in ("trace","actions","lateral_m"):
        r.pop(k,None)
    return dict(**r,file_sha256=sha256_file(path),size=path.stat().st_size)


def collect(root,coords,roster,digest,workers):
    prepare_processes()
    jobs = {}
    records = {a:[None]*len(coords) for a in roster}
    start = time.perf_counter()
    with ProcessPoolExecutor(workers,initializer=initialize_runtime) as pool:
        for i,row in enumerate(coords):
            for a in roster:
                path = root/"native"/a/f"{i:04d}.json.gz"
                jobs[pool.submit(case,a,row,path,digest)] = a,i
        for k,job in enumerate(as_completed(jobs),1):
            a,i = jobs[job]
            records[a][i] = job.result()
            if k%200==0:
                print(root.name,k,len(jobs),round(time.perf_counter()-start,2),flush=True)
    freeze(root/"trials.json.gz",records)
    all_rows = [r for rows in records.values() for r in rows]
    freeze(root/"resources.json",dict(total=len(jobs),bytes=sum(r["size"] for r in all_rows),
           simulation_s=sum(r["seconds"] for r in all_rows),peak_worker_bytes=max(r["peak_rss"] for r in all_rows),
           execution_wall_sum_s=sum(r["elapsed"] for r in all_rows)))
    write_json(root/f"run_{time.time_ns()}.json",dict(workers=workers,wall_s=time.perf_counter()-start))
    return records


def run():
    design = preregister()
    trigger = read_json(ROOT/"activation.json")
    for path,digest in trigger["evidence"].items():
        if sha256_file(OUT/path)!=digest:
            raise ValueError(path)
    for scene in SCENES:
        level = "base"
        for tier in range(3):
            root = ROOT/scene/level
            coords = design["design"][scene][level]["coordinates"]
            freeze(root/"registration.json",dict(parent=sha256_file(ROOT/"registration.json"),
                   trigger=sha256_file(ROOT/"activation.json"),scene=scene,level=level))
            records = collect(root,coords,design["roster"],sha256_file(root/"registration.json"),10)
            gate = classify(records,MD_H,{a:a for a in records},False)
            freeze(root/"gate.json",dict(**gate,trials=sha256_file(root/"trials.json.gz")))
            print(scene,level,gate["history_union"],gate["core"],gate["reasons"],flush=True)
            if gate["passed"] or gate["physical_review"]:
                return
            level = gate["direction"]+("_more" if tier else "")


if __name__=="__main__":
    run()
