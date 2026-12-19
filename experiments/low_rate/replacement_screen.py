"""Append blind physical designs after exhausted tiers. Never open a selector result."""
from collections import Counter
from pathlib import Path
import argparse
import re

import numpy as np
from experiments.storage import freeze,read_json,sha256_file
from . import confirmation_design as cd
from .confirmation_screen import registration,DEST,SCREEN,collect
from .blind_gate import assess,next_step

EXT = DEST/"replacements"


def key(kind,row,stations):
    return cd.highway_key(kind,row) if kind in cd.FIELDS else cd.junction_key(kind,row,stations)


def reserve(domain,levels,seen,stations):
    for group in levels.values():
        for row in group["coordinates"]:
            k = key(domain["kind"],row,stations)
            if isinstance(k,str) or k in seen:
                raise ValueError("Invalid or overlapping blind design")
            seen.add(k)


def sample(domain,level,n,seed,seen,stations):
    if n<=0 or n%200:
        raise ValueError("Whole 200-case blocks required")
    kind = domain["kind"]
    first,second = domain["quotas"][cd.LEVELS.index(level)]
    if min(first,second,200-first-second)<1:
        raise ValueError("Empty stratum")
    rng = np.random.default_rng(seed)
    groups,rows,rejected = [],[],Counter()
    variants = domain["categories"]
    for h,size in enumerate((first,second,200-first-second)):
        bounds = np.rint(np.array(domain["bounds"][h])*100).astype(int)
        if bounds.shape!=(len(domain["fields"])-1,2):
            raise ValueError("Physical fields mismatch")
        for i in range(size*(n//200)):
            for _ in range(10000):
                x = [variants[i%len(variants)],*(rng.integers(bounds[:,0],bounds[:,1]+1)/100).tolist()]
                k = key(kind,x,stations)
                if isinstance(k,str) or k in seen:
                    rejected[k if isinstance(k,str) else "duplicate"] += 1
                    continue
                seen.add(k)
                rows.append(x)
                groups.append(h)
                break
            else:
                raise ValueError((kind,h,rejected))
    perm = rng.permutation(n)
    return dict(seed=seed,coordinates=[rows[i] for i in perm],strata=[groups[i] for i in perm],
                rejected=dict(rejected))


def reservations(spec):
    seen,stations = set(),cd.geometry()
    for name,levels in spec["design"].items():
        reserve(spec["domains"][name],levels,seen,stations)
    for j,name in enumerate(spec["domains"]):
        for k,n in enumerate((800,1200)):
            cd.sample(name,"base",n,999000+10*j+k,seen,stations)
    return seen,stations


def extensions(spec,seen,stations):
    result = {}
    for p in sorted(EXT.glob("*/registration.json")):
        v = read_json(p)
        if (v["parent"]!=sha256_file(DEST/"registration.json") or v["code"]!=sha256_file(Path(__file__))
                or v["name"]!=p.parent.name or v["slot"] not in spec["slots"]
                or v["domain"]["kind"] not in {spec["domains"][q]["kind"] for q in spec["slots"][v["slot"]]}):
            raise ValueError("Unverified extension")
        reserve(v["domain"],v["design"],seen,stations)
        result[v["name"]] = v
    return result


def outcome(spec,slot,extra=None,workers=0,full=True):
    """Replay all transitions and physical gates. Only new extensions may launch a collection."""
    if extra:
        name = extra["name"]
        pair = (None,name)
        source = EXT/name/"registration.json"
    else:
        name = slot
        pair = spec["slots"][slot]
        source = DEST/"registration.json"
    drivers = spec["drivers"][spec["domains"][slot]["platform"]]
    roster = drivers["roster"]
    families = {a:drivers["identity"][a]["actor"]["lineage"] for a in roster}
    evidence = {}
    tier,level = 0,"base"
    while True:
        root = SCREEN/name/level
        domain = extra["domain"] if extra else spec["domains"][name]
        kind = domain["kind"]
        coordinates = (extra["design"] if extra else spec["design"][name])[level]["coordinates"]
        config = dict(source=sha256_file(source),slot=slot,name=name,level=level,tier=tier)
        if workers and extra:
            freeze(root/"registration.json",config)
        if read_json(root/"registration.json")!=config:
            raise ValueError("Tier drift")
        digest = sha256_file(root/"registration.json")
        if not (root/"trials.json.gz").exists() and workers and extra:
            collect(root,kind,roster,coordinates,digest,workers)
        data = read_json(root/"trials.json.gz")
        if list(data)!=roster:
            raise ValueError("Different drivers")
        for a,cases in data.items():
            for i,(x,r) in enumerate(zip(coordinates,cases,strict=True)):
                if (r["coordinate"]!=x or r["registration"]!=digest or
                        (full and sha256_file(root/f"native/{a}/{i:04d}.json.gz")!=r["file_sha256"])):
                    raise ValueError((name,level,a,i))
        check = assess(kind,data,drivers["history"],families)
        action = next_step(check,pair,name,tier)
        expected = dict(**check,registration=digest,trials=sha256_file(root/"trials.json.gz"),
                        resources=sha256_file(root/"resources.json"),next_step=action)
        if workers and extra:
            freeze(root/"gate.json",expected)
            print(name,level,check["history_union"],check["qualified"],check["reasons"],action,flush=True)
        gate = read_json(root/"gate.json")
        if gate!=expected:
            raise ValueError("Eligibility decision drift")
        evidence[root.relative_to(DEST).as_posix()] = dict(gate=sha256_file(root/"gate.json"),
            reasons=gate["reasons"],physical=gate["physical_review"],resources=read_json(root/"resources.json"))
        if isinstance(action,str):
            return dict(scene=name,level=level,roster=dict(history=drivers["history"],target=gate["qualified"]),
                screen_core=gate["core"],lineages=families,weights=drivers["identity"],evidence=evidence,
                action=action,rank=[len(gate["core"]),len(gate["core_lineages"]),gate["role_count"]])
        name,level = action
        tier = 0 if level=="base" else tier+1


def candidates(spec,slot,extras,full=True):
    prior = [outcome(spec,slot,full=full)]
    for v in sorted((v for v in extras.values() if v["slot"]==slot),key=lambda v:v["ordinal"]):
        if v["previous"]!={k:r["gate"] for item in prior for k,r in item["evidence"].items()}:
            raise ValueError("Different prior physical review")
        prior.append(outcome(spec,slot,v,full=full))
    return prior


def selected(prior):
    eligible = [d for d in prior if d["action"]=="admit"]
    if not eligible:
        raise ValueError(("Additional blind review required",prior[-1]["scene"],prior[-1]["action"]))
    choice = max(eligible,key=lambda d:d["rank"])
    return dict(**{k:v for k,v in choice.items() if k not in ("action","rank","evidence")},
                evidence={k:r for item in prior for k,r in item["evidence"].items()})


def add(request):
    if (DEST/"banks/registration.json").exists():
        raise ValueError("Original roster already frozen")
    spec = registration()
    seen,stations = reservations(spec)
    extras = extensions(spec,seen,stations)
    slot,name,kind,seed = (request[k] for k in ("slot","name","kind","seed"))
    if (not re.fullmatch("[a-z_]+",name) or name in {*extras,*spec["domains"]}
            or kind not in {spec["domains"][q]["kind"] for q in spec["slots"][slot]}
            or kind==cd.TEE or len(request["quotas"])!=len(cd.LEVELS)
            or len(request["bounds"])!=3 or not request["review"].strip()):
        raise ValueError("Invalid replacement declaration")
    prior = candidates(spec,slot,extras)
    if prior[-1]["action"]=="admit":
        table = {k:selected(candidates(spec,k,extras,full=False)) for k in spec["slots"]}
        from .confirmation_bank import coverage,PILOTS,OUT
        status = coverage(table,{k:read_json(OUT/"pilot"/k/"registration.json") for k in PILOTS})
        if not status["short"] or len(table[slot]["roster"]["target"])!=min(len(v["roster"]["target"]) for v in table.values()):
            raise ValueError("No eligible quota shortfall for this slot")
    domain = dict(spec["domains"][kind],bounds=request["bounds"],quotas=request["quotas"])
    design = {level:sample(domain,level,200,seed+j,seen,stations) for j,level in enumerate(cd.LEVELS)}
    return freeze(EXT/name/"registration.json",dict(slot=slot,name=name,ordinal=len(prior),domain=domain,
          design=design,code=sha256_file(Path(__file__)),parent=sha256_file(DEST/"registration.json"),
          previous={k:r["gate"] for item in prior for k,r in item["evidence"].items()},review=request["review"],
          levels=cd.LEVELS,steps="Base, at most two registered adjustments. Same scripts and acceptance. "
               "Stop on pass or physical fault. On exhaustion retain every row for further blind review. "
               "If multiple qualified, rank by core count, core lineages, role coverage then registration order."))


def run(name,workers):
    spec = registration()
    seen,stations = reservations(spec)
    extras = extensions(spec,seen,stations)
    v = extras[name]
    if workers<1 or (DEST/"banks/registration.json").exists():
        raise ValueError("Not a blind collection")
    outcome(spec,v["slot"],v,workers=workers)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    run(**vars(args))
