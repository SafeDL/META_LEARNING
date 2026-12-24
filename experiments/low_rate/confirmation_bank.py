"""Freeze the entire six-scene roster before executing the independent native banks."""
from collections import Counter
import argparse
from pathlib import Path
import numpy as np

from experiments.domain import Domain
from experiments.schema import Scenario
from experiments.source_registration import verify_sources
from experiments.storage import freeze,read_json,sha256_file
from . import replacement_screen as blind
from . import reactive_storage
from .confirmation_screen import registration,DEST,PILOTS,collect
from .design import OUT,ROOT,SEEDS
from .selection import ARMS,FIXED

BANKS = DEST/"banks"


def bind_storage():
    # The stderr log is local diagnostic output. Its digest and the failure are archived in the addendum.
    receipt = read_json(reactive_storage.ADDENDUM)
    if (receipt["code"]!=sha256_file(Path(reactive_storage.__file__))
            or receipt["parent"]!=sha256_file(DEST/"registration.json")
            or receipt["tier"]!=sha256_file(reactive_storage.BASE/"registration.json")
            or receipt["completed_receipts"]!=0
            or (reactive_storage.LOG.exists() and receipt["stderr"]!=sha256_file(reactive_storage.LOG))):
        raise ValueError("Invalid reactive serialization registration")
    reactive_storage.screen.init_worker = reactive_storage.initialize
    return sha256_file(reactive_storage.ADDENDUM)


def public(spec,split):
    domain_spec = spec["domain"]
    field,*fields = domain_spec["fields"]
    limits = np.array(domain_spec["bounds"])
    box = np.column_stack((limits[:,:,0].min(0),limits[:,:,1].max(0))).tolist()
    bounds = dict(zip(fields,map(tuple,box),strict=True))
    categories = tuple(map(str,domain_spec["categories"]))
    domain = Domain(bounds,dict.fromkeys(bounds,.01),{field:categories})
    scene = spec["scene"]
    cases = [Scenario(f"{scene}/{split}/{i:04d}",scene,dict(zip(fields,x[1:],strict=True)),{field:str(x[0])})
             for i,x in enumerate(spec["design"][split]["coordinates"])]
    domain.features(cases)
    return domain,cases


def coverage(selected,pilots):
    if len(selected)!=6 or len(pilots)!=2:
        raise ValueError("Eight distinct slots required")
    rows = {k:dict(tasks=len(v["roster"]["target"]),core=len(v.get("screen_core",v.get("core",()))))
            for k,v in {**selected,**pilots}.items()}
    tasks,core = (sum(r[k] for r in rows.values()) for k in ("tasks","core"))
    independent = sum(rows[k]["core"] for k in selected)
    short = tasks<48 or core<24 or independent<18 or any(r["core"]<3 for r in rows.values())
    return dict(slots=rows,tasks=tasks,core=core,confirmation_core=independent,short=short,
                priority=sorted(selected,key=lambda k:rows[k]["tasks"]) if short else [])


def sample_bank(selected,domain,seed,seen,stations):
    level = selected["level"]
    design = {part:blind.sample(domain,level,n,seed+j,seen,stations)
              for j,(part,n) in enumerate((("history",800),("target",1200)))}
    bank = dict(**selected,domain=domain,design=design,history_seed=seed+2,
                history_folds=[v.tolist() for v in np.array_split(np.random.default_rng(seed+2).permutation(800),2)])
    coordinates = []
    for part in design:
        _,cases = public(bank,part)
        coordinates.extend(c.coordinate() for c in cases)
    if len(set(coordinates))!=2000:
        raise ValueError("Raw coordinate overlap")
    return bank


def register():
    spec = registration()
    seen,stations = blind.reservations(spec)
    extras = blind.extensions(spec,seen,stations)
    domains = {**spec["domains"],**{k:v["domain"] for k,v in extras.items()}}
    selected = {slot:blind.selected(blind.candidates(spec,slot,extras)) for slot in spec["slots"]}
    pilots = {k:read_json(OUT/"pilot"/k/"registration.json") for k in PILOTS}
    count = coverage(selected,pilots)
    if count["short"]:
        raise ValueError(("Register additional blind slots",count))
    excluded = len(seen)
    roster = {slot:sample_bank(v,domains[v["scene"]],88000+10*j,seen,stations)
              for j,(slot,v) in enumerate(selected.items())}
    if len(seen)!=excluded+12000:
        raise ValueError("Repeated physical state")
    files = ["experiments/low_rate/replacement_screen.py","testing_methods/baselines/joint_selection.py","testing_methods/history_transfer/joint_likelihood.py",
             "testing_methods/history_transfer/joint_learning.py","testing_methods/history_transfer/shared_private.py",
             "testing_methods/baselines/response_baselines/standardized_gp.py","testing_methods/baselines/rgpe.py",
             "testing_methods/baselines/scenario_fuzz/pool.py","testing_methods/baselines/scenario_fuzz/model.py",
             "experiments/query.py","experiments/low_rate/matrix.py","experiments/low_rate/selection.py",
             "experiments/low_rate/paired.py","experiments/low_rate/scoring.py","experiments/low_rate/historical.py",
             "experiments/low_rate/confirmation_models.py","experiments/low_rate/confirmation_evaluation.py",
             "experiments/low_rate/confirmation_graph.py","experiments/low_rate/merge_models.py",
             "experiments/low_rate/ramp_models.py","experiments/collection/metadrive/external_baselines.py",
             "testing_methods/baselines/scenario_fuzz/driving_quality.py"]
    plan = freeze(BANKS/"registration.json",dict(parent=sha256_file(DEST/"registration.json"),
         code=sha256_file(Path(__file__)),coverage=count,excluded=excluded,banks=roster,
         serialization=bind_storage(),
         replacements={k:sha256_file(blind.EXT/k/"registration.json") for k in extras},
         selector_sources={p:sha256_file(ROOT/p) for p in files},
         primary="HRT-JF fixed before independent screening. No use of selector scores in admission.",
         seeds=SEEDS,comparisons=ARMS,initial=20,budget=180,fixed=FIXED,
         training=pilots["ramp_arrival_strata"]["training"],
         order="numpy default_rng(seed).permutation(1200), common first 20, random first 180, "
               "fixed prefixes through 100 evaluated only on last 1100.",
         endpoints="AURC 21..180. Also mean cumulative hits, C180, R60/100/180, first and Q50 with censoring, "
                   "partner and exterior recall. NLL, Brier and top20 on identical prefixes.",
         primary_family="two platforms times strict and GP50, paired ADS sign flips, two-sided Holm",
         component_family="two platforms times offline/online/interaction AURC, separate paired two-sided Holm",
         estimator="equal means seeds, then scenes within ADS, then ADS. 10000 block bootstraps, seed 202.",
         disclosure="All six original banks remain in the table. Evaluate realized low-rate coverage before "
                    "disclosing any method. Supplement on <3 nonzero low-rate targets or <2 lineages in a scene."))
    digest = sha256_file(BANKS/"registration.json")
    for slot,v in roster.items():
        freeze(BANKS/slot/"registration.json",dict(**v,parent=digest,slot=slot,**{
            k:plan[k] for k in ("selector_sources","primary","seeds","comparisons","training","order","fixed")}))
    return plan


def verify(root,spec,split):
    data = read_json(root/split/"trials.json.gz")
    resources = read_json(root/split/"resources.json")
    digest = sha256_file(root/"registration.json")
    actors = {}
    if list(data)!=spec["roster"][split]:
        raise ValueError("Roster mismatch")
    for a,cases in data.items():
        for i,(x,r) in enumerate(zip(spec["design"][split]["coordinates"],cases,strict=True)):
            if (r["ads"]!=a or r["registration"]!=digest or r["coordinate"]!=x or r["background_contact"]
                    or r["collision"]!=(r["first_collision_s"] is not None) or not 0<=r["error"]<1.e-12
                    or r["file_sha256"]!=sha256_file(root/split/"native"/a/f"{i:04d}.json.gz")):
                raise ValueError((spec["scene"],split,a,i))
        hits = sum(r["collision"] for r in cases)
        actors[a] = dict(k=hits,n=len(cases),low=0<hits<.1*len(cases),max_error=max(r["error"] for r in cases),
            exits=sum(r["noncollision_offroad"] for r in cases),
            early=sum(r["first_collision_s"] is not None and r["first_collision_s"]<=1 for r in cases),
            partners=dict(Counter(k for r in cases if r["collision"] for k in
                ([r["partner"]] if "partner" in r else next(p for _,p,_ in r["contacts"] if p)))))
    return freeze(root/split/"verification.json",dict(actors=actors,registration=digest,resources=resources,
                  trials=sha256_file(root/split/"trials.json.gz")))


def run(platform,workers):
    spec = registration()
    plan = read_json(BANKS/"registration.json")
    if plan["serialization"]!=bind_storage():
        raise ValueError("Changed reactive serialization")
    if (sha256_file(DEST/"registration.json")!=plan["parent"] or not verify_sources({"experiments/low_rate/confirmation_bank.py": plan["code"]})
            or plan["coverage"]["short"] or set(plan["banks"])!=set(spec["slots"])
            or any(sha256_file(blind.EXT/k/"registration.json")!=h for k,h in plan["replacements"].items())
            or not verify_sources(plan["selector_sources"])):
        raise ValueError("Inconsistent confirmation registration")
    for slot,v in plan["banks"].items():
        if v["domain"]["platform"]!=platform:
            continue
        root = BANKS/slot
        data = read_json(root/"registration.json")
        if data["parent"]!=sha256_file(BANKS/"registration.json") or any(data[k]!=q for k,q in v.items()):
            raise ValueError("Unregistered bank")
        banks = {}
        for split in ("history","target"):
            if not (root/split/"verification.json").exists():
                collect(root/split,data["domain"]["kind"],data["roster"][split],
                        data["design"][split]["coordinates"],sha256_file(root/"registration.json"),workers)
            banks[split] = verify(root,data,split)
        low = [a for a,r in banks["target"]["actors"].items() if r["low"]]
        lineages = {data["lineages"][a] for a in low}
        freeze(root/"gate.json",dict(banks=banks,observed_low=low,
            additional_batch=len(low)<3 or len(lineages)<2,method_results_disclosed=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("register","highway","metadrive"))
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    if args.mode=="register":
        register()
    else:
        run(args.mode,args.workers)
