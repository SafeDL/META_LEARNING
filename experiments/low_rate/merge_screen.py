"""Blind additional HW-S2 tiers. Never read an algorithm receipt."""
import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import psutil

from controllers.highway.low_rate_planners import PLANNERS, create
from experiments.parallel import initialize_worker, prepare_processes
from experiments.rss import pair_margin, trajectory_margin
from experiments.storage import freeze, read_json, sha256_file, write_json

from .design import HW, HW_ALT, HW_H, OUT
from .highway import ENVIRONMENT_SEED, MergeWorld, load_highway_ads
from .highway_qualification import identity
from .merge_strata import NAMES, SCREEN, preregister
from .screen_gate import classify


def execute(ads, row):
    start = time.perf_counter()
    policy = create(ads) if ads in PLANNERS else load_highway_ads(ads)
    world = MergeWorld(HW, row)
    try:
        world.reset(seed=ENVIRONMENT_SEED)
        while not world.terminal:
            world.advance(policy.act(world.visible_world()))
        trace = world.trace
        if len(trace) != 4*world.decisions+1 or any(
                f["time_s"] != i/20 for i, f in enumerate(trace)):
            raise ValueError("Highway clock drift")
        first = next((f["time_s"] for f in trace if f["collision"]), None)
        collision = bool(world.ego.crashed)
        if collision != (first is not None) or (collision and world.collision_partner not in list(world.actors)[1:]):
            raise ValueError("Native event and role mismatch")
        contacts = {name: getattr(actor, "_crash_partner", None)
                    for name, actor in world.actors.items() if actor.crashed}
        merged = any(abs(f["actors"][2]["y"]-4.) < 2 for f in trace)
        margins = {name:min(pair_margin(f["actors"][0],f["actors"][j])["margin"] for f in trace)
                   for j,name in enumerate(world.actors) if j}
        return dict(coordinate=row,margins=margins, ads=ads, collision=collision, first_collision_s=first,
                    partner=world.collision_partner, contacts=contacts,
                    background_contact=any(a != "ego" and b != "ego" for a,b in contacts.items()),
                    noncollision_offroad="road_departure" in world.violations and not collision,
                    steps=world.decisions, seconds=world.tick/20,
                    constant_closure=row[2]/row[3] <= 10., merged=merged,
                    rss=trajectory_margin(trace)["minimum_margin"],
                    wall_s=time.perf_counter()-start, trace=trace)
    finally:
        world.close()


def case(ads,row,path,digest):
    warnings.filterwarnings("once",message="Values in x were outside bounds")
    if not path.exists():
        r = execute(ads,row)
        r.update(registration=digest,peak_rss=psutil.Process().memory_info().peak_wset)
        write_json(path,r)
    r = read_json(path)
    if (r["registration"]!=digest or r["coordinate"]!=row or r["ads"]!=ads
            or r["rss"]!=min(r["margins"].values()) or len(r["trace"])!=4*r["steps"]+1
            or r["trace"][-1]["collision"]!=r["collision"] or r["collision"]!=(r["first_collision_s"] is not None)):
        raise ValueError(path)
    r.pop("trace")
    return dict(**r,file_sha256=sha256_file(path),size=path.stat().st_size)


def collect(root,coords,actors,digest,workers):
    prepare_processes()
    start = time.perf_counter()
    records = {a:[None]*len(coords) for a in actors}
    with ProcessPoolExecutor(workers,initializer=initialize_worker) as pool:
        jobs = {pool.submit(case,a,c,root/"native"/a/f"{i:04d}.json.gz",digest):(a,i)
                for i,c in enumerate(coords) for a in actors}
        for count,job in enumerate(as_completed(jobs),1):
            a,i = jobs[job]
            records[a][i] = job.result()
            if count%200==0:
                print(count,len(jobs),round(time.perf_counter()-start,2),flush=True)
    freeze(root/"trials.json.gz",records)
    rr = [r for rows in records.values() for r in rows]
    freeze(root/"resources.json",dict(total=len(rr),bytes=sum(r["size"] for r in rr),
           peak_worker_bytes=max(r["peak_rss"] for r in rr),simulation_s=sum(r["seconds"] for r in rr),
           execution_wall_sum_s=sum(r["wall_s"] for r in rr)))
    write_json(root/f"run_{time.time_ns()}.json",dict(workers=workers,wall_s=time.perf_counter()-start))
    return records


def prior_runs():
    scene,level = HW,"base"
    gates = {}
    while True:
        folder = OUT/"screen"/scene/level
        path = folder/"gate.json"
        data = read_json(path)
        if (data["registration"]!=sha256_file(folder/"registration.json")
                or data["trials"]!=sha256_file(folder/"trials.json.gz")):
            raise ValueError(path)
        gates[str(path.relative_to(OUT))] = sha256_file(path)
        if data["passed"]:
            return None
        action = data["next_step"]
        if isinstance(action,list):
            scene,level = action
        elif scene==HW_ALT and action=="register replacement":
            break
        elif scene==HW_ALT and action=="diagnose":
            review = read_json(folder/"physical_review.json")
            if review["gate"]!=sha256_file(path) or review["decision"]!="exclude":
                raise ValueError("Unresolved alternate physical review")
            gates[str((folder/"physical_review.json").relative_to(OUT))] = sha256_file(folder/"physical_review.json")
            break
        else:
            raise ValueError("Prior physical review required")
    return gates


def run(workers,register_only):
    reg = preregister()
    if register_only:
        return
    gates = prior_runs()
    if gates is None:
        return
    freeze(SCREEN/"activation.json",dict(evidence=gates,design=sha256_file(SCREEN/"registration.json")))
    for a in reg["roster"]:
        if a not in PLANNERS and identity(a)!=read_json(OUT/"qualification/highway"/a/"qualification.json")["actor"]:
            raise ValueError("Driver identity drift")
    for name in NAMES:
        level = "base"
        for tier in range(3):
            root = SCREEN/name/level
            freeze(root/"registration.json",dict(design=sha256_file(SCREEN/"registration.json"),
                activation=sha256_file(SCREEN/"activation.json"),name=name,level=level))
            rows = collect(root,reg["design"][name][level]["coordinates"],reg["roster"],
                           sha256_file(root/"registration.json"),workers)
            gate = classify(rows,HW_H,{a:v["lineage"] for a,v in reg["drivers"].items()},True)
            freeze(root/"gate.json",dict(**gate,trials=sha256_file(root/"trials.json.gz")))
            print(name,level,gate["history_union"],gate["qualified"],gate["reasons"],flush=True)
            if gate["passed"] or gate["physical_review"]:
                return
            level = gate["direction"]+("_more" if tier else "")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=16)
    parser.add_argument("--register-only",action="store_true")
    run(**vars(parser.parse_args()))
