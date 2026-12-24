"""Check coverage across the locked cohort before any method-level confirmation scores."""
from collections import Counter
from pathlib import Path
import argparse
import time

import numpy as np
import psutil

from experiments.parallel import initialize_worker
from experiments.storage import freeze,read_json,sha256_file
from testing_methods.common.response import archive_fingerprints
from .confirmation_bank import BANKS,public
from .confirmation_models import archives,graph_inputs,read_bank
from .ramp_models import checked_split
from .matrix import build_models,run_group,GROUPS
from .design import SEEDS
from .selection import ARMS,FIXED,permutation,RSS
from .scoring import support


def coverage(root):
    spec = read_bank(root)
    gate = read_json(root/"gate.json")
    bank,x = {},{}
    for split,n in (("history",800),("target",1200)):
        if read_json(root/split/"verification.json")!=gate["banks"][split]:
            raise ValueError("Split verification changed")
        bank[split] = checked_split(root,split,spec)
        domain,cases = public(spec,split)
        if len(cases)!=n or any(len(rows)!=n for rows in bank[split].values()):
            raise ValueError("Wrong pool size")
        x[split] = domain.features(cases)
    if len(np.unique(np.vstack(list(x.values())),axis=0))!=2000:
        raise ValueError("Coordinate leakage")
    hx = x["history"][np.any([[r["collision"] for r in rows] for rows in bank["history"].values()],axis=0)]
    drivers = {}
    for a,rows in bank["target"].items():
        y = np.array([r["collision"] for r in rows],dtype=bool)
        k = int(y.sum())
        if k!=gate["banks"]["target"]["actors"][a]["k"]:
            raise ValueError("Changed target events")
        info,masks = support(hx,x["target"],y)
        partner,outer = Counter(),Counter()
        for i in np.flatnonzero(y):
            r = rows[i]
            names = [r["partner"]] if "partner" in r else next(p for _,p,_ in r["contacts"] if p)
            partner.update(names)
            if masks["1.0"][i]:
                outer.update(names)
        prefix = {str(s):int(y[permutation(len(rows),s)[:20]].sum()) for s in SEEDS}
        drivers[a] = dict(n=len(rows),k=k,observed_rate=k/len(rows),screen_core=a in spec["screen_core"],
            low=0<k<120,zero=k==0,all_positive=k==1200,lineage=spec["lineages"][a],prefix=prefix,
            support=info,partners=dict(partner),outside_partners=dict(outer),zero20=sum(q==0 for q in prefix.values()),
            ceilings={s:min(k,t+160) for s,t in prefix.items()})
    low = [a for a,v in drivers.items() if v["low"]]
    families = sorted({drivers[a]["lineage"] for a in low})
    adequate = len(low)>=3 and len(families)>=2
    if gate["observed_low"]!=low or gate["additional_batch"]==adequate:
        raise ValueError("Native coverage disagreement")
    shares = [v["support"]["share"] for v in drivers.values() if v["k"]]
    mixed = sum(v["support"]["mixed"] for v in drivers.values())
    return freeze(root/"coverage.json",dict(source=sha256_file(root/"gate.json"),
        script=sha256_file(Path(__file__)),qualified=adequate,drivers=drivers,
        observed_low=low,history_union=len(hx),lineages=families,mixed=mixed,
        mean_outside=float(np.mean(shares)) if shares else None,
        descriptive_coverage=bool(shares and np.mean(shares)>=.3 and mixed>=3)))


def cohort():
    plan = read_json(BANKS/"registration.json")
    if plan["coverage"]["short"] or len(plan["banks"])!=6:
        raise ValueError("Incomplete physical cohort")
    results = {slot:coverage(BANKS/slot) for slot in plan["banks"]}
    required = [k for k,v in results.items() if not v["qualified"]]
    return freeze(BANKS/"coverage.json",dict(registration=sha256_file(BANKS/"registration.json"),
        coverage={k:sha256_file(BANKS/k/"coverage.json") for k in results},supplement_required=required,
        scope="Independent original six scenes. Retain every task."))


def quality(r,platform):
    if platform=="highway":
        from testing_methods.baselines.scenario_fuzz.driving_quality import trajectory_score
        return None if r["collision"] or r["steps"]<4 else trajectory_score(r["trace"])[0]
    from experiments.collection.metadrive.external_baselines import quality as drive_quality
    ego = np.array([f["ego"] for f in r["trace"]])
    distance = min(float(np.linalg.norm(ego[:,:2]-np.array([f[k][:2] for f in r["trace"]]),axis=1).min())
                   for k in r["trace"][0] if k!="ego")
    return drive_quality(dict(crash_vehicle=r["collision"],steps=r["steps"],actions=r["actions"],
                         trajectory=ego[:,None,:],minimum_center_distance_m=distance))


def run(slot,group,workers):
    initialize_worker()
    if group=="coverage":
        print(cohort())
        return
    root = BANKS/slot
    spec = read_bank(root)
    cohort_gate = read_json(BANKS/"coverage.json")
    if (cohort_gate["registration"]!=spec["parent"] or cohort_gate["supplement_required"]
            or any(sha256_file(BANKS/k/"coverage.json")!=v for k,v in cohort_gate["coverage"].items())
            or coverage(root)!=read_json(root/"coverage.json")):
        raise ValueError("Coverage or supplemental batch pending")
    if spec["comparisons"]!=list(ARMS) or spec["fixed"]!=list(FIXED) or spec["seeds"]!=SEEDS:
        raise ValueError("Alternative method or budget")
    history = archives(root,spec)
    fingerprints = archive_fingerprints(history)
    directory = root/"evaluation"
    models_root = root/"models"
    for path in [models_root/"registration.json",models_root/"scenario_fuzz/registration.json"]:
        v = read_json(path)
        if v["history"]!=fingerprints or v["bank"]!=sha256_file(root/"registration.json"):
            raise ValueError("Different source data")
    freeze(directory/"registration.json",dict(bank=sha256_file(root/"registration.json"),
        models=sha256_file(models_root/"registration.json"),graph=sha256_file(models_root/"scenario_fuzz/registration.json"),
        cohort=sha256_file(BANKS/"coverage.json"),code=sha256_file(Path(__file__)),
        scope="Independent confirmation only",discovery=ARMS,prediction=[a for a in ARMS if a!="random"],
        rss=sorted(RSS),groups=GROUPS,seeds=SEEDS,fixed=FIXED,order=spec["order"],
        feedback="Isolated selector gets candidates and paid responses. ScenarioFuzz quality on safe runs only. "
                 "No labels, partner, support, prior-generation same-point responses or strata."))
    domain,cases = public(spec,"target")
    started = time.perf_counter()
    models = graph_inputs(root,spec,history) if group=="graph" else build_models(
             root,group,history,domain.features(cases))
    preparation = directory/group/"preparation.json"
    if not preparation.exists():
        freeze(preparation,dict(wall_s=time.perf_counter()-started,peak_bytes=psutil.Process().memory_info().peak_wset))
    targets = checked_split(root,"target",spec)
    for a,rows in targets.items():
        for i,r in enumerate(rows):
            path = root/"target/native"/a/f"{i:04d}.json.gz"
            if sha256_file(path)!=r["file_sha256"]:
                raise ValueError("Native case changed")
            if group=="graph":
                r["quality"] = quality(read_json(path),spec["domain"]["platform"])
    run_group(root,group,workers,domain,cases,history,targets,models)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group",choices=["coverage",*GROUPS])
    parser.add_argument("--slot")
    parser.add_argument("--workers",type=int,default=1)
    run(**vars(parser.parse_args()))
