"""One joint physical registration before any of the six independent screens."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import time
import warnings

import psutil
from controllers.highway.low_rate_planners import PLANNERS
from experiments.parallel import prepare_processes,initialize_worker
from experiments.storage import freeze,read_json,sha256_file,write_json
from experiments.collection.metadrive.gate_zero import initialize_runtime,SEED
from .design import HW_H,HW_T,MD_H,MD_T,OUT,ROOT,LEVELS
from . import confirmation_design as cd
from .highway_conflicts import execute,ENVIRONMENT_SEED,ROLES as HW_ROLES
from .junction_conflicts import Junction,ROLES as MD_ROLES
from .blind_gate import assess,next_step
from .highway_qualification import identity
from .md_qualification import actor
from .md_cold import COLD
from .planner_checks import DEST as PLAN

DEST = OUT/"confirmation"
SCREEN = DEST/"screen"
PILOTS = ("highway_merge","ramp_arrival_strata")


def drivers():
    base = OUT/"qualification"
    planners = read_json(PLAN/"registration.json")
    meta = read_json(COLD.parent/"registration.json")
    for p in (planners,meta):
        if any(sha256_file(ROOT/k)!=v for k,v in p["code"].items()):
            raise ValueError("Qualification code changed")
    roster = {}
    for platform,names in (("highway",HW_H+HW_T),("metadrive",MD_H+MD_T)):
        ids = {}
        for name in names+list(PLANNERS):
            if name in PLANNERS:
                folder = PLAN/platform
                ident = dict(lineage=name,source=sha256_file(PLAN/"registration.json"),
                             license=planners["license"],hz=planners["hz"],view=planners["view"])
                reference = ident
            elif platform=="highway":
                folder = base/"highway"
                ident = identity(name)
                reference = read_json(folder/name/"qualification.json")["actor"]
            else:
                folder = COLD
                ident = actor(name)
                reference = meta["actors"][name]
            path = folder/name/"qualification.json"
            if ident!=reference:
                raise ValueError(("Changed controller",name))
            ids[name] = dict(qualified=read_json(path)["qualified"],actor=ident,qualification=sha256_file(path))
        roster[platform] = dict(history=HW_H if platform=="highway" else MD_H,
             identity=ids,roster=[k for k,r in ids.items() if r["qualified"]])
        if not set(roster[platform]["history"])<=set(roster[platform]["roster"]):
            raise ValueError("Historical qualification incomplete")
    return roster


def completed_pilots():
    hashes = {}
    for name in PILOTS:
        root = OUT/"pilot"/name
        evaluation = root/"evaluation"
        report = read_json(evaluation/"summary.json")
        coverage = read_json(root/"coverage.json")
        if (not report["complete"] or report["missing"] or not coverage["qualified"]
                or coverage["source"]!=sha256_file(root/"gate.json")
                or report["coverage"]!=sha256_file(root/"coverage.json")
                or set(report["groups"])!={"cpu","cuda","graph"}):
            raise ValueError("Incomplete pilot")
        for group,digest in report["groups"].items():
            if sha256_file(evaluation/group/"gate.json")!=digest:
                raise ValueError("Pilot group changed")
        hashes[name] = sha256_file(evaluation/"summary.json")
    return hashes


def protocol():
    files = ["experiments/low_rate/"+p+".py" for p in (
        "confirmation_design","confirmation_screen","blind_gate","highway_conflicts","junction_conflicts",
        "route_checks","planner_checks","metadrive","design")]
    files += ["experiments/collection/interactive/highway_scenes.py","driving_envs/highway/reactive_traffic.py",
              "experiments/rss.py","driving_envs/metadrive/scenario/adapters/intersection.py",
              "experiments/collection/metadrive/audit_feedback.py","controllers/highway/low_rate_planners.py"]
    domains = {}
    for name,kind in cd.KINDS.items():
        hw = kind in HW_ROLES
        domains[name] = dict(kind=kind,platform="highway" if hw else "metadrive",
            fields=["side",*cd.FIELDS[kind]] if hw else ["route",*cd.JUNCTION_FIELDS],
            bounds=cd.highway_bounds(name) if hw else cd.junction_bounds(name),quotas=cd.SHARES[kind],
            categories=["left","right"] if hw else list(range(3 if kind==cd.WEAVE else 1)),
            roles=(HW_ROLES if hw else MD_ROLES)[kind],horizon_s=10 if hw else 15,
            hz=[20,5] if hw else [50,10],seed=ENVIRONMENT_SEED if hw else SEED,
            map="3 lanes" if hw else cd.MAPS[kind])
    return dict(code={p:sha256_file(ROOT/p) for p in files},plan=sha256_file(ROOT/"docs/paper_revision_consensus.md"),
        geometry=sha256_file(OUT/"geometry/metadrive.json"),slots=cd.SLOTS,levels=LEVELS,
        drivers=drivers(),domains=domains,design=cd.draft(),
        sampling="PCG64 inclusive integer hundredths, cyclic categories within stratum, shuffle. "
                 "First two quotas per 200, remainder separated. Three tiers at most per design. "
                 "Across all tiers exclude physically equal initial states and schedules after unit conversion. "
                 "Each new topology or set of actor roles differs from all prior pilot tasks. "
                 "Held-out banks exclude all provisional tiers, including unused directions.",
        highway="Lanes 0/4/8 m. Ego x=100 m. Bumper gaps. Front and far initially ego speed minus closing. "
                "Rear ego speed plus gain <=38 m/s. Rear gap/gain>1.5, front gap/closing>max(1.6,delay+.8). "
                "Initial or next opposite cut-ins use 2 s quintic references. Guard stays clear until lane entry. "
                "Weave near then far after lag. Double far then near only after measured reactive handoff + lag. "
                "Handoff requires >=.2 s settling and lateral error<.2 m and abs heading<.05 rad. "
                "Cutout moves from center. Initially occluded braker starts delay+lag with .5 s ramp. "
                "Lag>=2.1. Guard in opposite lane. Exposure checks actual recorded events.",
        metadrive="Same route per category for all actors. Ego d before first conflict. Each traffic car starts "
                  "round(speed*((ego conflict station - ego start)/v + offset),2) before its own conflict. "
                  "At least 4 m from route start and 9 m before conflict. For merges require >=10 m main gap "
                  "and side approach >=33 m (ST) or >=17 m (SSrS). SX turn crossing separation >=2.25 s. "
                  "Constant-speed route tracking, cold world per execution. Check identity, order, overlap, "
                  "passage beyond final conflict and exit entry, native contact and signed RSS.",
        rules="200 shared points per ADS. Reject >9 noncollision departures, >3 first impacts <=1s, any "
              "background collision, missing role exposure or impossible passage. Stop for diagnosis. "
              "ST departure trigger moves to SSrS if no additional physical fault. CBF-QP only ultra target. "
              "Union 1..50, >=3 core at 6..19 from >=2 lineages, include all 20..32 and eligible 3..5. "
              "If too many (>50 union or more above than below core), open, else tight. Repeat using current "
              "direction with _more. After failure at tier 3 move to alternate. Stop at first eligible design. "
              "Retain all trials. No selectors in physical admission.",
        quota="Both pilots and all six slots >=48 eligible pairs and >=24 core, six slots >=18 core. "
              "If short, separately register additional designs for slots with fewest eligible pairs. "
              "Rank eligible alternatives by core count, core lineage count, partner count, registration order.",
        bank="Freeze all selected rosters before collection. Per slot 800 history and 1200 separate target. "
             "Retain all and add a separately registered blind batch if fewer than 3 observed nonzero "
             "low-rate targets from two lineages. No task replacement after freeze.")


def registration():
    pilots = completed_pilots()
    return freeze(DEST/"registration.json",dict(pilots=pilots,**protocol()))


def init_worker(hw):
    initialize_worker()
    if not hw:
        initialize_runtime()
    warnings.filterwarnings("once",message="Values in x were outside bounds")


def record(kind,a,x,path,digest):
    hw = kind in HW_ROLES
    if not path.exists():
        started = time.perf_counter()
        if hw:
            r = execute(kind,a,x)
        else:
            env = Junction(a,kind)
            try:
                r = env.run(x)
            finally:
                env.close()
        r.update(registration=digest,peak_rss=psutil.Process().memory_info().peak_wset,
                 elapsed=time.perf_counter()-started)
        write_json(path,r)
    r = read_json(path)
    trace = r.pop("trace")
    roles = (HW_ROLES if hw else MD_ROLES)[kind]
    if (r["registration"]!=digest or r["ads"]!=a or r["coordinate"]!=x
            or abs(r["rss"]-min(r["margins"].values()))>=1.e-12 or not 0<=r["error"]<1.e-12
            or set(r["margins"])!=set(roles) or r["seconds"]!=r["steps"]/(5 if hw else 10)
            or len(trace)!=r["steps"]*(4 if hw else 1)+1):
        raise ValueError(path)
    if hw:
        if any(f["time_s"]!=i/20 or [v["actor_id"] for v in f["actors"]]!=["ego",*roles]
               for i,f in enumerate(trace)):
            raise ValueError("Invalid HighwayEnv frames")
        first = next((f["time_s"] for f in trace if f["collision"]),None)
        if r["collision"]!=(r["partner"] in roles):
            raise ValueError("Missing HighwayEnv attribution")
    else:
        if any(list(f)!=["ego",*roles] for f in trace) or len(r.pop("actions"))!=r["steps"]:
            raise ValueError("Invalid MetaDrive frames")
        first = next((t/10 for t,p,_ in r["contacts"] if p),None)
        if first!=next((t/10 for t,events in r["events"] if "crash_vehicle" in events),None):
            raise ValueError("Missing MetaDrive attribution")
    if first!=r["first_collision_s"] or r["collision"]!=(first is not None):
        raise ValueError("Native label mismatch")
    return dict(**r,file_sha256=sha256_file(path),size=path.stat().st_size)


def collect(root,kind,roster,coords,digest,workers):
    prepare_processes()
    start = time.perf_counter()
    table = {a:[None]*len(coords) for a in roster}
    with ProcessPoolExecutor(workers,initializer=init_worker,initargs=(kind in HW_ROLES,)) as pool:
        jobs = {pool.submit(record,kind,a,x,root/"native"/a/f"{i:04d}.json.gz",digest):(a,i)
                for i,x in enumerate(coords) for a in roster}
        try:
            for count,job in enumerate(as_completed(jobs),1):
                a,i = jobs[job]
                table[a][i] = job.result()
                if count%200==0:
                    print(kind,root.name,count,len(jobs),round(time.perf_counter()-start,2),flush=True)
        except Exception:
            for job in jobs:
                job.cancel()
            raise
    freeze(root/"trials.json.gz",table)
    all_rows = [r for cases in table.values() for r in cases]
    freeze(root/"resources.json",dict(total=len(all_rows),bytes=sum(r["size"] for r in all_rows),
        simulation_s=sum(r["seconds"] for r in all_rows),peak_worker_bytes=max(r["peak_rss"] for r in all_rows),
        execution_wall_sum_s=sum(r["elapsed"] for r in all_rows)))
    write_json(root/f"run_{time.time_ns()}.json",dict(workers=workers,wall_s=time.perf_counter()-start))
    return table


def run(platform,workers):
    spec = registration()
    digest = sha256_file(DEST/"registration.json")
    drivers_spec = spec["drivers"][platform]
    roster = drivers_spec["roster"]
    families = {a:drivers_spec["identity"][a]["actor"]["lineage"] for a in roster}
    for slot,candidates in spec["slots"].items():
        if spec["domains"][slot]["platform"]!=platform:
            continue
        name,level,tier = slot,"base",0
        while True:
            root = SCREEN/name/level
            kind = spec["domains"][name]["kind"]
            freeze(root/"registration.json",dict(source=digest,slot=slot,name=name,level=level,tier=tier))
            coords = spec["design"][name][level]["coordinates"]
            current = sha256_file(root/"registration.json")
            if (root/"gate.json").exists():
                if read_json(root/"gate.json")["trials"]!=sha256_file(root/"trials.json.gz"):
                    raise ValueError("Changed trials")
                rows = read_json(root/"trials.json.gz")
            else:
                rows = collect(root,kind,roster,coords,current,workers)
            if any([r["coordinate"] for r in cases]!=coords or any(r["registration"]!=current for r in cases)
                   for cases in rows.values()):
                raise ValueError("Screen coordinate drift")
            gate = assess(kind,rows,drivers_spec["history"],families)
            action = next_step(gate,candidates,name,tier)
            freeze(root/"gate.json",dict(**gate,registration=current,trials=sha256_file(root/"trials.json.gz"),
                   resources=sha256_file(root/"resources.json"),next_step=action))
            print(name,level,gate["history_union"],gate["qualified"],gate["reasons"],action,flush=True)
            if isinstance(action,str):
                break
            name,level = action
            tier = 0 if level=="base" else tier+1


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("check","register","highway","metadrive"))
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    if args.mode in ("check","register"):
        config = protocol() if args.mode=="check" else registration()
        print(args.mode,len(config["slots"]),{p:len(v["roster"]) for p,v in config["drivers"].items()})
    else:
        run(args.mode,args.workers)
