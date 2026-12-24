"""Verify and aggregate a complete, independent confirmation cohort by platform."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.storage import freeze, read_json, sha256_file

from .design import SEEDS
from .paired import FACTORS, contrast, effect, holm, metric
from .pilot_results import GROUPS, checked
from .scoring import RADII
from .selection import ARMS, FIXED

PRIMARY = ("strict","gp50")
PLATFORMS = ("highway","metadrive")
ENDPOINTS = ("aurc","hits","auc","r60","r100","r180","outside100","outside180")
SCORE = ("nll","brier","top20")


def aggregate(rows,value):
    """Average seeds, then tasks within an ADS and finally ADS. Exclude undefined ratios."""
    by_task = defaultdict(list)
    for (scene,ads,_),row in rows.items():
        v = value(row)
        if v is not None:
            by_task[scene,ads].append(v)
    by_ads = defaultdict(list)
    for (_,ads),values in by_task.items():
        by_ads[ads].append(np.mean(values,axis=0))
    return np.mean([np.mean(v,axis=0) for v in by_ads.values()],axis=0).tolist() if by_ads else None


def recall(rows,measure):
    """Macro and ratio of sums with paired ADS-block resampling for absolute levels."""
    tasks = defaultdict(list)
    for (scene,ads,_),row in rows.items():
        num,den = measure(row)
        if den:
            tasks[scene,ads].append((num,den))
    blocks = defaultdict(list)
    for (_,ads),v in tasks.items():
        blocks[ads].append(np.mean(v,axis=0))
    return dict(n_tasks=len(tasks),macro=effect([(np.mean([a/b for a,b in v]),1.) for v in blocks.values()]),
                micro=effect([np.sum(v,axis=0) for v in blocks.values()]))


def summarize(rows,prediction):
    def survival(event):
        def indicator(r):
            if r["k"]:
                return np.arange(181)<(r[event] if r[event] is not None else 181)
        valid = [r[event] for r in rows.values() if r["k"]]
        return dict(n=len(valid),censored=sum(t is None for t in valid),
                    not_yet=aggregate(rows,indicator),
                    at_risk=[sum(t is None or t>b for t in valid) for b in range(181)])
    total = sum(r["k"] for r in rows.values())
    micro = (np.sum([r["curve"] for r in rows.values()],axis=0)/total).tolist() if total else None
    return dict(denominator_per_seed=total//len(SEEDS),
        macro_curve=aggregate(rows,lambda r:np.array(r["curve"])/r["k"] if r["k"] else None),
        micro_curve=micro,first=survival("first"),q50=survival("q50"),
        totals={str(s):sum(r["hits"] for (_,_,t),r in rows.items() if s==t) for s in SEEDS},
        cap=aggregate(rows,lambda r:r["prefix_cap"]),gap=aggregate(rows,lambda r:r["prefix_cap"]-r["hits"]),
        metrics={k:recall(rows,metric(k)) for k in ENDPOINTS},
        fixed={str(t):{k:aggregate(prediction,lambda r:r["scores"][str(t)][k]) for k in SCORE}
               for t in FIXED} if prediction else None)


def compare(cells,weights,names,*,test=False,zero=False):
    return {k:contrast(cells,weights,metric(k),inference=test and k=="aurc",zero_prefix=zero)
            for k in names}


def analyze(active,fixed,tasks):
    if set(active)!=set(fixed) or set(active)!={(s,a,i) for s,a in tasks for i in SEEDS}:
        raise ValueError("Missing tasks or seeds")
    arms = tuple(next(iter(active.values())))
    if any(set(v)!=set(arms) for v in active.values()) or any(set(v)!=set(arms)-{"random"} for v in fixed.values()):
        raise ValueError("Different arms in a paired cell")
    meta = []
    for (s,a),d in sorted(tasks.items()):
        meta.append(dict(scene=s,ads=a,lineage=d["lineage"],core=d["screen_core"],low=d["low"],
                       k=d["k"],n=d["n"],prefix=d["prefix"],outside=d["support"]["outside"],
                       partners=d["partners"],support=d["support"],ceiling=d["ceilings"]))
        for seed in SEEDS:
            for r in active[s,a,seed].values():
                if r["prefix_cap"]!=d["ceilings"][str(seed)] or r["k"]!=d["k"]:
                    raise ValueError("Endpoint denominator changed")
                r["role_k"] = d["partners"]
                r["radii_k"] = d["support"]["outside"]
    levels = {}
    for a in arms:
        rows = {k:r[a] for k,r in active.items()}
        levels[a] = summarize(rows,{k:r[a] for k,r in fixed.items()} if a!="random" else {})
    comparisons = {a:{"joint":1.,a:-1.} for a in arms if a!="joint"}
    comparisons.update({"rss_"+k:w for k,w in FACTORS.items()})
    contrasts = {}
    subgroups = defaultdict(dict)
    for key,v in active.items():
        s,a,_ = key
        d = tasks[s,a]
        for label in ("scene/"+s,"lineage/"+d["lineage"],"screen/"+("core" if d["screen_core"] else "other"),
                      "observed/"+("zero" if not d["k"] else "all" if d["k"]==d["n"] else
                                   "low" if d["low"] else "other")):
            subgroups[label][key] = v
    for label in list(subgroups):
        if label.startswith(("scene/","lineage/")):
            keep = {k:r for k,r in active.items() if k not in subgroups[label]}
            if keep:
                subgroups["omit/"+label] = keep
    for name,w in comparisons.items():
        rss = name.startswith("rss_")
        data = compare(active,w,ENDPOINTS,test=name in PRIMARY or rss)
        data["zero20"] = compare(active,w,("aurc","hits"),zero=True)
        if name!="random":
            data["fixed"] = compare(fixed,w,[f"fixed_{k}_{t}" for t in FIXED for k in SCORE])
            if rss or name in PRIMARY:
                data["zero20_fixed"] = compare(fixed,w,[f"fixed_{k}_{t}" for t in FIXED if t>=20 for k in SCORE],zero=True)
        if rss or name in PRIMARY:
            data["subgroups"] = {k:compare(v,w,("aurc","hits","outside180")) for k,v in subgroups.items()}
            low = subgroups.get("observed/low")
            if low:
                data["low_fixed"] = compare({k:fixed[k] for k in low},w,[f"fixed_{k}_{t}" for t in FIXED for k in SCORE])
        if name in PRIMARY:
            data["partners"] = {p:{str(b):contrast(active,w,lambda r:(
                 sum(t<=b for t in r["by_partner"].get(p,[])),r["role_k"].get(p,0)))
                 for b in (100,180)} for p in sorted({p for d in tasks.values() for p in d["partners"]})}
            data["radius"] = {z:{str(b):contrast(active,w,lambda r:(r["outside"][z][str(b)],r["radii_k"][z]))
                            for b in (100,180)} for z in map(str,RADII)}
        contrasts[name] = data
    return dict(tasks=meta,zero20=sum(not v["joint"]["prefix"] for v in active.values()),
                pairs=len(active),levels=levels,contrasts=contrasts)


def adjust(platforms):
    if set(platforms)!=set(PLATFORMS):
        raise ValueError("Both platforms required for Holm")
    families = {}
    for key,names in (("primary",PRIMARY),("rss",["rss_"+k for k in FACTORS])):
        raw = {p+"/"+k:data["contrasts"][k]["aurc"]["macro"].get("p")
               for p,data in platforms.items() for k in names}
        # Preserve the complete family even for a comparison with insufficient independent blocks.
        corrected = holm({k:1. if v is None else v for k,v in raw.items()})
        families[key] = {k:dict(raw=v,holm=corrected[k] if v is not None else None) for k,v in raw.items()}
    return families


def run():
    from .confirmation_bank import BANKS
    from .confirmation_models import read_bank
    plan = read_json(BANKS/"registration.json")
    cohort = read_json(BANKS/"coverage.json")
    if (len(plan["banks"])!=6 or cohort["registration"]!=sha256_file(BANKS/"registration.json")
            or cohort["supplement_required"] or plan["comparisons"]!=list(ARMS)):
        raise ValueError("Independent coverage or arms pending")
    platforms,files = {},{}
    for p in PLATFORMS:
        active,fixed,tasks = {},{},{}
        for slot,v in plan["banks"].items():
            if v["domain"]["platform"]!=p:
                continue
            root = BANKS/slot
            spec = read_bank(root)
            if (cohort["coverage"][slot]!=sha256_file(root/"coverage.json")
                    or read_json(root/"evaluation/registration.json")["cohort"]!=sha256_file(BANKS/"coverage.json")):
                raise ValueError("Changed cohort")
            matrix = checked(root,list(GROUPS))
            active.update(matrix["discovery"])
            fixed.update(matrix["prediction"])
            drivers = read_json(root/"coverage.json")["drivers"]
            tasks.update({(spec["scene"],a):d for a,d in drivers.items()})
            files[slot] = {g:sha256_file(root/"evaluation"/g/"gate.json") for g in GROUPS}
        if len({s for s,a in tasks})!=3 or set(next(iter(active.values())))!=set(ARMS):
            raise ValueError("Missing independent scene or comparison")
        platforms[p] = analyze(active,fixed,tasks)
    result = dict(registration=sha256_file(BANKS/"registration.json"),coverage=sha256_file(BANKS/"coverage.json"),
        script=sha256_file(Path(__file__)),groups=files,platforms=platforms,families=adjust(platforms))
    freeze(BANKS/"summary.json",result)


if __name__=="__main__":
    run()
