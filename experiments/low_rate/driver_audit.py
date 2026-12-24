"""Paired driver diagnostics restricted to blind screens and training records."""
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.storage import read_json, sha256_file, freeze
from .design import ROOT, OUT, HW, HW_ALT, LEVELS
from .ramp_bank import DEST

CHECKPOINTS = ROOT/"controllers/highway/checkpoints/collision"
PAIRS = {"ppo":("independent_ppo","target_ppo"),"dqn":("independent_dqn","target_dqn")}


def training(actor):
    root = CHECKPOINTS/actor["training"]
    cfg = read_json(root/"training.json")
    history = read_json(root/"curve.json")
    digest = sha256_file(root/"best.zip")
    if digest!=actor["runtime"]["checkpoint_sha256"] or cfg["status"]!="qualified":
        raise ValueError("Training identity drift")
    step = max(x["steps"] for x in history if x["selected"])
    unique = {x["steps"] for x in history}
    qualified = {x["steps"] for x in history if x["qualified"]}
    env = next(v for k,v in cfg["source_contract"].items() if k.endswith("/training_env.py"))
    return dict(run=actor["training"],training_sha=sha256_file(root/"training.json"),
                curve_sha=sha256_file(root/"curve.json"),checkpoint=digest,
                seed=cfg["training_seed"],steps=cfg["actual_timesteps"],selected=step,
                checkpoints=len(unique),passed=len(qualified),passed_steps=sorted(qualified),
                initial=(cfg.get("initial_checkpoint") or {}).get("sha256"),
                environment_match=env==sha256_file(ROOT/"driving_envs/highway/training_env.py"))


def pair(a,b):
    a,b = map(lambda rows:np.array([r["collision"] for r in rows],bool),(a,b))
    return dict(n=len(a),both=int((a & b).sum()),neither=int((~a & ~b).sum()),
                removed=int((a & ~b).sum()),added=int((~a & b).sum()),
                delta=int(b.sum()-a.sum()),agreement=float((a==b).mean()))


def highway(root):
    gate = read_json(root/"gate.json")
    spec = read_json(root/"registration.json")
    trials = read_json(root/"trials.json.gz")
    evidence = {}
    for a,rows in trials.items():
        if (len(rows)!=200 or sum(r["collision"] for r in rows)!=gate["summary"][a]["collisions"]
                or any(r["coordinate"]!=ref["coordinate"] for r,ref in
                       zip(rows,trials["target_ppo"],strict=True))):
            raise ValueError("Unpaired screen")
        hits = [r for r in rows if r["collision"]]
        info = dict(hits=len(hits),partners=dict(Counter(r["partner"] for r in hits)),
                    lineage=spec["actors"][a]["actor"]["lineage"])
        if a in sum(PAIRS.values(),()):
            brakes = []
            lateral = []
            for i,r in enumerate(rows):
                path = root/"native"/a/f"{i:04d}.json.gz"
                if sha256_file(path)!=r["file_sha256"]:
                    raise ValueError(path)
                frames = [f for f in read_json(path)["trace"] if not f["collision"]]
                brakes.append(any(f["control"]["acceleration"]<=-1. for f in frames))
                lateral.append(any(abs(f["actors"][0]["y"]-4.)>=2. for f in frames))
            info.update(brake_before_end=sum(brakes),cross_lane_before_end=sum(lateral),
                        collision_without_brake=sum(r["collision"] and not b for r,b in zip(rows,brakes,strict=True)))
        evidence[a] = info
    weights = {a:training(spec["actors"][a]["actor"]) for a in sum(PAIRS.values(),())}
    for before,after in PAIRS.values():
        if weights[before]["checkpoint"]!=weights[after]["initial"]:
            raise ValueError("Unverified training chain")
    return dict(weights=weights,actors=evidence,trials=sha256_file(root/"trials.json.gz"),
                gate=sha256_file(root/"gate.json"),pairs={k:pair(trials[a],trials[b]) for k,(a,b) in PAIRS.items()},
                dqn_to_demonstration_student=pair(trials["target_dqn"],trials["decision_transformer"]))


def ramp():
    root = DEST/"history"
    manifest = read_json(root/"verification.json")
    if sha256_file(root/"trials.json.gz")!=manifest["trials"]:
        raise ValueError("History drift")
    rows = read_json(root/"trials.json.gz")
    sources = {}
    hits = {a:{i for i,r in enumerate(cases) if r["collision"]} for a,cases in rows.items()}
    for a,cases in rows.items():
        partner = Counter(p for r in cases if r["collision"] for p in next(p for _,p,_ in r["contacts"] if p))
        unique = hits[a]-set().union(*(s for b,s in hits.items() if a!=b))
        sources[a] = dict(n=len(cases),hits=len(hits[a]),unique=len(unique),first_partner=dict(partner),
                          shared={b:len(hits[a]&s) for b,s in hits.items() if b!=a})
    return dict(sources=sources,union=len(set().union(*hits.values())),trials=manifest["trials"])


def run():
    out = OUT/"audit/drivers"
    freeze(out/"registration.json",dict(code=sha256_file(Path(__file__)),scope="Completed blind screens and MD history only",
           policy="descriptive. Merge contacts attributed by native identity. First contact partners may be multiple.",
           control="precontact actual acceleration <= -1 m/s^2 at any frame. Lateral center shift >= 2 m.",
           pairs=PAIRS,unit="same physical coordinate, matched ancestor and child. No target selection or training."))
    md = freeze(out/"ramp_history.json",ramp())
    print("MD",md["union"],[(a,r["unique"]) for a,r in md["sources"].items()])
    for scene in [HW,HW_ALT]:
        for level in LEVELS:
            root = OUT/"screen"/scene/level
            if (root/"gate.json").exists():
                result = freeze(out/scene/f"{level}.json",highway(root))
                print(scene,level,result["pairs"],flush=True)


if __name__=="__main__":
    run()
