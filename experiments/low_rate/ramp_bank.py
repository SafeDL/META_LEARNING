"""Freeze the accepted ramp pilot, collect native banks and check coverage before scoring."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.storage import freeze, read_json, sha256_file
from experiments.atbd.interactive.metadrive_scenes import conflict_to_rollout
from testing_methods.history_transfer.joint_learning import contract
from .design import ROOT, OUT, MD, MD_H, SEEDS, native_key
from .screen_gate import classify
from .stratified_ramp import ROOT as SCREEN, SCENES, blocked_keys, preregister, sample, collect

SCENE = SCENES[0]
BASE = SCREEN/SCENE/"base"
DEST = OUT/"pilot"/SCENE


def exclusions(registered):
    blocked = blocked_keys()
    for levels in registered["design"].values():
        for tier in levels.values():
            blocked.update(native_key(MD,x) for x in tier["coordinates"])
    for course in ("brake","change"):
        for name in ("frenet_lattice","cbf_qp"):
            row = read_json(OUT/f"qualification/planners/metadrive/{name}/{course}.json.gz")
            blocked.add(native_key(MD,row["coordinate"]))
    prior = ROOT/"results/metadrive_transfer/scene_design"
    old = set()
    for key,coords in read_json(prior/"frozen_coordinates.json")["coordinates"]["ramp_merge"].items():
        old.update(map(tuple,coords))
    for p in prior.glob("*development_audit.json.gz"):
        old.update(map(tuple,read_json(p)["coordinates"]["ramp_merge"]))
    old.update(map(tuple,read_json(ROOT/"results/atbd/sparse_island/pilot_blacklist.json")[
        "phase_s_physical_keys"]["wide_ramp_merge"]))
    original = read_json(ROOT/"results/atbd/interactive/pilot/pilot_blacklist.json")
    old.update(conflict_to_rollout("ramp_merge_conflict",tuple(x)) for x in original["ramp_merge_conflict"])
    return blocked,old


def verify_admission(reg):
    gate = read_json(BASE/"gate.json")
    trials = read_json(BASE/"trials.json.gz")
    coords = reg["design"][SCENE]["base"]["coordinates"]
    check = classify(trials,MD_H,{a:a for a in trials},False)
    if (not check["passed"] or gate!=dict(**check,trials=sha256_file(BASE/"trials.json.gz"))
            or list(trials)!=reg["roster"]):
        raise ValueError("Incomplete native admission")
    digest = sha256_file(BASE/"registration.json")
    for a,rows in trials.items():
        for i,(x,r) in enumerate(zip(coords,rows,strict=True)):
            p = BASE/"native"/a/f"{i:04d}.json.gz"
            if (r["coordinate"]!=x or r["registration"]!=digest or r["file_sha256"]!=sha256_file(p)
                    or r["error"]>=1e-12 or max(r["deviations"].values())>=2):
                raise ValueError(p)
    return gate


def register_bank():
    reg = preregister()
    gate = verify_admission(reg)
    blocked,old = exclusions(reg)
    seen = set(blocked)
    design = {}
    for k,n,seed in (("history",800,75201),("target",1200,75202)):
        design[k] = sample(SCENE,"base",n,seed,seen)
        for x in design[k]["coordinates"]:
            key = native_key(MD,x)
            if key[:5] in old or key in blocked:
                raise ValueError("Proposal overlaps an inspected physical coordinate")
            blocked.add(key)
    if blocked!=seen:
        raise ValueError("Coordinate mismatch")
    roster = dict(history=MD_H,target=gate["qualified"])
    if len(set(roster["history"]+roster["target"]))!=sum(map(len,roster.values())):
        raise ValueError("Roster overlap")
    folds = np.array_split(np.random.default_rng(75203).permutation(800),2)
    files = ["testing_methods/history_transfer/joint_selection.py","testing_methods/history_transfer/joint_likelihood.py",
             "testing_methods/baselines/response_baselines/standardized_gp.py","experiments/query.py",
             "testing_methods/history_transfer/rank_prior.py","testing_methods/baselines/scenario_fuzz/pool.py"]
    return freeze(DEST/"registration.json",dict(scope="MD-S1 pilot only. Never merge with independent confirmation",
        scene=SCENE,roster=roster,design=design,code=sha256_file(Path(__file__)),
        source=sha256_file(SCREEN/"registration.json"),eligibility=sha256_file(BASE/"gate.json"),
        previous_attempts=sha256_file(SCREEN/"activation.json"),stage="native acquisition",
        weights=reg["drivers"],screen_core=gate["core"],history_folds=[f.tolist() for f in folds],
        excluded_new=len(blocked)-2000,excluded_legacy=len(old),history_seed=75203,seeds=SEEDS,
        coverage="Keep all. If fewer than 3 nonzero rates below 10 percent from at least 2 lineages, "
                 "add independent screened batch under the same rule before method disclosure. "
                 "Each batch 200 physical checks per ADS then 800/1200 accepted-coordinate split.",
        feedback="crash_vehicle at 10 Hz action resolution, frame minimum across both roles. Full episode.",
        primary="HRT-JF Risk-UCB vs strict no history and GP50. No pilot efficacy claim.",
        comparisons=["strict raw physical target", "GP50", "standardized pooled", "RGPE-Mean","static prior",
                     "ScenarioFuzz","random","collision-only","offline RSS only","online RSS only",
                     "joint RSS","frozen weights","joint greedy"],
        training=dict(training_contract=contract(),seed=1301,steps=1500,learning_rate=.001,
                      context=64,initial=20,budget=180,lambda_r=.1,lambda_w=.1,
                      calibration="frozen original HRT-JF historical settings. No pilot target calibration"),
        online="float64 CPU single thread, 10 steps. GP50 raw 50 steps lr 0.01. Pooled serial CUDA.",
        selector_sources={p:sha256_file(ROOT/p) for p in files},fixed=[5,10,20,40,50,60,100],
        order="numpy default_rng(seed).permutation(1200), shared 20 prefix. Random first 180."))


def run(workers):
    spec = register_bank()
    digest = sha256_file(DEST/"registration.json")
    output = {}
    for split in ("history","target"):
        root = DEST/split
        roster = spec["roster"][split]
        coords = spec["design"][split]["coordinates"]
        rows = collect(root,coords,roster,digest,workers)
        result = {}
        for a,rr in rows.items():
            hits = sum(r["collision"] for r in rr)
            result[a] = dict(k=hits,n=len(rr),low=0<hits<len(rr)*.1,
                             early=sum(r["first_collision_s"] is not None and r["first_collision_s"]<=1 for r in rr),
                             exits=sum(r["noncollision_offroad"] for r in rr),
                             backgrounds=sum(r["background_contact"] for r in rr),
                             max_error=max(r["error"] for r in rr),
                             partners=dict(Counter(p for r in rr for _,partners,_ in r["contacts"] for p in partners)))
        output[split] = freeze(root/"verification.json",dict(actors=result,registration=digest,
            trials=sha256_file(root/"trials.json.gz"),resources=read_json(root/"resources.json")))
        print(split,"verified",flush=True)
    eligible = [a for a,r in output["target"]["actors"].items() if r["low"]]
    freeze(DEST/"gate.json",dict(banks=output,observed_low=eligible,additional_batch=len(eligible)<3,
                                 method_results_disclosed=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=10)
    run(**vars(parser.parse_args()))
