"""Use only the first eligible HW-S2 blind screen for a separate native pilot bank."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import time
import numpy as np

from experiments.parallel import initialize_worker, prepare_processes
from experiments.rss import pair_margin
from experiments.storage import read_json, sha256_file, freeze, write_json
from .design import OUT,ROOT,HW,HW_ALT,HW_H,LEVELS,HW_FIELDS,SEEDS,draw,domain,register,native_key
from .highway_screen import collect_one
from .highway_qualification import identity
from .merge_strata import SCREEN,NAMES,BOUNDS,exclude,sample,preregister,PLANNERS
from .merge_screen import case
from .screen_gate import classify

DEST = OUT/"pilot/highway_merge"
ROLES = ["lead","merge_competitor","overtake_rear"]


def review_background(root):
    gate = read_json(root/"gate.json")
    if root.parent.name!=HW_ALT or gate["next_step"]!="diagnose":
        raise ValueError("Review scope")
    if gate["trials"]!=sha256_file(root/"trials.json.gz"):
        raise ValueError(root)
    records = read_json(root/"trials.json.gz")
    pairs = Counter()
    evidence = []
    for a,cases in records.items():
        for i,row in enumerate(cases):
            if not row["background_contact"]:
                continue
            p = root/"native"/a/f"{i:04d}.json.gz"
            if sha256_file(p)!=row["file_sha256"]:
                raise ValueError(p)
            events = {tuple(sorted((r,s))) for r,s in row["contacts"].items()
                      if r in ROLES and s in ROLES}
            for event in events:
                pairs[" + ".join(event)] += 1
            if ("lead","merge_competitor") in events and not row["collision"]:
                trace = read_json(p)["trace"]
                front = [(f["actors"][1],f["actors"][2]) for f in trace]
                if any(l["actor_id"]!="lead" or m["actor_id"]!="merge_competitor" for l,m in front):
                    raise ValueError("Unknown roles")
                v,lead,closing,gap,delay,_,_ = row["coordinate"][1:]
                evidence.append(dict(actor=a,index=i,file=row["file_sha256"],v=v,
                    relative_speed=closing,brake_onset=delay+1,initial_gap=lead-gap-5,
                    min_center_distance=min(float(np.hypot(l["x"]-m["x"],l["y"]-m["y"])) for l,m in front)))
    if not evidence:
        raise ValueError("No confirmed leader-merger contact without ego impact. Review other flags separately.")
    # One confirmed conflict between non-reactive background vehicles violates the gate.
    return freeze(root/"physical_review.json",dict(gate=sha256_file(root/"gate.json"),code=sha256_file(Path(__file__)),
           pairs=dict(pairs),native_without_ego=evidence,decision="exclude",
           reason="Merger starts at ego speed above lead speed. Delayed braking can exhaust the lead gap. "
                  "Native contacts between two background vehicles without an ego crash invalidate this domain.",
           remedy="Supplement uses matched lead and merger longitudinal speeds with no delayed brake."))


def original():
    scene,level = HW,"base"
    previous = {}
    while True:
        root = OUT/"screen"/scene/level
        g = read_json(root/"gate.json")
        if (g["registration"]!=sha256_file(root/"registration.json")
                or g["trials"]!=sha256_file(root/"trials.json.gz")):
            raise ValueError(root)
        previous[str(root.relative_to(OUT))] = sha256_file(root/"gate.json")
        if g["passed"]:
            return (scene,level,root),previous
        action = g["next_step"]
        if isinstance(action,list):
            scene,level = action
        elif action=="diagnose":
            review_background(root)
            previous[str((root/"physical_review.json").relative_to(OUT))] = sha256_file(root/"physical_review.json")
            return None,previous
        elif action=="register replacement" and scene==HW_ALT:
            return None,previous
        else:
            raise ValueError(action)


def selection():
    accepted,previous = original()
    if accepted:
        return accepted,previous
    for scene in NAMES:
        level = "base"
        for step in range(3):
            root = SCREEN/scene/level
            g = read_json(root/"gate.json")
            previous[str(root.relative_to(OUT))] = sha256_file(root/"gate.json")
            if g["passed"]:
                return (scene,level,root),previous
            if g["physical_review"]:
                raise ValueError("Supplement requires physical review")
            level = g["direction"]+("_more" if step==0 else "")
    raise RuntimeError("No accepted HW-S2 design yet")


def register_bank():
    (scene,level,root),previous = selection()
    supplement = preregister()
    sealed = read_json(root/"registration.json")
    gate = read_json(root/"gate.json")
    if gate["trials"]!=sha256_file(root/"trials.json.gz"):
        raise ValueError(root)
    trials = read_json(root/"trials.json.gz")
    strata = scene in NAMES
    drivers = supplement["drivers"]
    actors = supplement["roster"] if strata else list(sealed["actors"])
    if list(trials)!=actors:
        raise ValueError("Roster mismatch")
    lineages = {a:drivers[a]["lineage"] for a in actors}
    decision = classify(trials,HW_H,lineages,True)
    if not decision["passed"] or any(v!=gate[k] for k,v in decision.items()):
        raise ValueError("Ineligible bank")
    coords = (supplement["design"] if strata else register()["banks"])[scene][level]["coordinates"]
    for a,rows in trials.items():
        if a not in PLANNERS and identity(a)!=read_json(OUT/"qualification/highway"/a/"qualification.json")["actor"]:
            raise ValueError("Driver drift")
        for i,(x,r) in enumerate(zip(coords,rows,strict=True)):
            if (r["coordinate"]!=x or r["ads"]!=a or r["registration"]!=sha256_file(root/"registration.json")
                    or sha256_file(root/"native"/a/f"{i:04d}.json.gz")!=r["file_sha256"]):
                raise ValueError((a,i))
    seen = exclude()
    for levels in supplement["design"].values():
        for tier in levels.values():
            seen.update(native_key(HW,row) for row in tier["coordinates"])
    excluded = len(seen)
    design = {}
    for split,n,seed in (("history",800,77101),("target",1200,77102)):
        if strata:
            design[split] = sample(scene,level,n,seed,seen)
        else:
            points,rejected = draw(scene,level,n,seed,seen)
            seen.update(native_key(scene,p) for p in points)
            design[split] = dict(seed=seed,coordinates=points,rejected=rejected)
    if len(seen)!=excluded+2000:
        raise ValueError("Screen-bank coordinate overlap")
    bounds = np.asarray(BOUNDS[scene] if strata else [domain(scene,level)])
    box = np.column_stack((bounds[:,:,0].min(0),bounds[:,:,1].max(0))).tolist()
    roster = dict(history=HW_H,target=gate["qualified"])
    files = ["testing_methods/history_transfer/joint_selection.py","testing_methods/history_transfer/joint_likelihood.py",
             "testing_methods/baselines/response_baselines/standardized_gp.py","experiments/query.py",
             "testing_methods/baselines/scenario_fuzz/pool.py"]
    folds = np.array_split(np.random.default_rng(77103).permutation(800),2)
    return freeze(DEST/"registration.json",dict(scope="HW-S2 pilot only",code=sha256_file(Path(__file__)),
        scene=scene,level=level,screen=sha256_file(root/"gate.json"),eligibility=previous,
        protocol=sha256_file(SCREEN/"registration.json"),roster=roster,weights={a:drivers[a] for a in actors},
        lineages=lineages,core=gate["core"],design=design,fields=HW_FIELDS,bounds=box,categories=["left","right"],
        roles=ROLES,feedback="20 Hz, 5 Hz, ego.crashed. Minimum normalized RSS over all roles and frames.",
        history_folds=[x.tolist() for x in folds],history_seed=77103,excluded=excluded,
        gate="Keep all. Supplement if fewer than three targets with 0<K<120 from two lineages.",
        primary="Pilot feasibility. Unified HRT-JF vs strict and GP50. Same settings and comparisons as MD-S1.",
        training=dict(seed=1301,steps=1500,initial=20,budget=180,lambda_r=.1,lambda_w=.1),
        comparisons=read_json(OUT/"pilot/ramp_arrival_strata/registration.json")["comparisons"],
        selector_sources={p:sha256_file(ROOT/p) for p in files},fixed=[5,10,20,40,50,60,100],seeds=SEEDS,
        order="numpy default_rng(seed).permutation(1200), shared 20 prefix. Random first 180."))


def record(scene,a,x,path,digest):
    r = case(a,x,path,digest) if scene in NAMES else collect_one(scene,a,x,path,digest)
    native = read_json(path)
    margins = {role:float("inf") for role in ROLES}
    for i,f in enumerate(native["trace"]):
        if f["time_s"]!=i/20 or [v["actor_id"] for v in f["actors"]]!=["ego",*ROLES]:
            raise ValueError("Time or actor drift")
        for other in f["actors"][1:]:
            k = other["actor_id"]
            margins[k] = min(margins[k],pair_margin(f["actors"][0],other)["margin"])
    error = abs(min(margins.values())-r["rss"])
    if (not error<1e-12 or r["collision"]!=(r["partner"] in ROLES)
            or r["background_contact"] or r["seconds"]!=r["steps"]/5):
        raise ValueError(("Invalid physical execution",path))
    return dict(**{k:v for k,v in r.items() if k!="margins"},margins=margins,error=error)


def collect(spec,split,workers):
    root = DEST/split
    digest = sha256_file(DEST/"registration.json")
    coords = spec["design"][split]["coordinates"]
    roster = spec["roster"][split]
    prepare_processes()
    started = time.perf_counter()
    rows = {a:[None]*len(coords) for a in roster}
    with ProcessPoolExecutor(workers,initializer=initialize_worker) as pool:
        jobs = {pool.submit(record,spec["scene"],a,x,root/"native"/a/f"{i:04d}.json.gz",digest):(a,i)
                for i,x in enumerate(coords) for a in roster}
        for count,job in enumerate(as_completed(jobs),1):
            a,i = jobs[job]
            rows[a][i] = job.result()
            if count%200==0:
                print(split,count,len(jobs),round(time.perf_counter()-started,1),flush=True)
    freeze(root/"trials.json.gz",rows)
    rr = [r for cases in rows.values() for r in cases]
    resources = freeze(root/"resources.json",dict(total=len(rr),bytes=sum(r["size"] for r in rr),
             simulation_s=sum(r["seconds"] for r in rr),peak_worker_bytes=max(r["peak_rss"] for r in rr),
             execution_wall_sum_s=sum(r["wall_s"] for r in rr)))
    write_json(root/f"run_{time.time_ns()}.json",dict(workers=workers,wall_s=time.perf_counter()-started))
    results = {}
    for a,cases in rows.items():
        hits = sum(r["collision"] for r in cases)
        results[a] = dict(k=hits,n=len(cases),low=0<hits<len(cases)*.1,
            early=sum(r["first_collision_s"] is not None and r["first_collision_s"]<=1 for r in cases),
            exits=sum(r["noncollision_offroad"] for r in cases),max_error=max(r["error"] for r in cases),
            partners=dict(Counter(r["partner"] for r in cases if r["collision"])))
    return freeze(root/"verification.json",dict(actors=results,registration=digest,
                  trials=sha256_file(root/"trials.json.gz"),resources=resources))


def run(workers):
    spec = register_bank()
    banks = {k:collect(spec,k,workers) for k in ("history","target")}
    low = [a for a,v in banks["target"]["actors"].items() if v["low"]]
    groups = {spec["lineages"][a] for a in low}
    freeze(DEST/"gate.json",dict(banks=banks,observed_low=low,additional_batch=len(low)<3 or len(groups)<2,
                                 method_results_disclosed=False))
