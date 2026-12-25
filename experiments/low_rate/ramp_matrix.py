"""MD-S1 pilot evaluation driver. Group jobs use disjoint, resumable receipts."""
import argparse
from pathlib import Path
import time
import numpy as np
import psutil

from experiments.parallel import initialize_worker
from experiments.source_registration import verify_sources
from experiments.storage import freeze, read_json, sha256_file
from testing_methods.common.response import archive_fingerprints
from .ramp_models import DEST, MODELS, archives, checked_split, public, ROLES
from .matrix import GROUPS, register, build_models, run_group

FUZZ = MODELS/"scenario_fuzz"


def graph_model():
    from testing_methods.baselines.scenario_fuzz import model
    from .ramp_graph import graph
    spec = read_json(FUZZ/"registration.json")
    definition = spec["graph_definition"]
    if (sha256_file(FUZZ/"risk.pt")!=read_json(FUZZ/"receipt.json")["model"]
            or sha256_file(FUZZ/"routes.json.gz")!=definition["routes"]
            or not verify_sources({"experiments/low_rate/ramp_graph.py": definition["graph"]})
            or sha256_file(Path(model.__file__))!=spec["model"]):
        raise ValueError("Graph contract drift")
    classifier,ckpt = model.load(FUZZ/"risk.pt")
    if ckpt["history_fingerprints"]!=spec["history"] or ckpt["graph_definition"]!=definition:
        raise ValueError("Unexpected trained graph inputs")
    return dict(scenario_fuzz=dict(classifier=classifier,routes=read_json(FUZZ/"routes.json.gz"),
                                   graph_fn=graph,definition=definition))


def quality_score(r):
    from experiments.collection.metadrive.external_baselines import quality
    ego = np.asarray([f["ego"] for f in r["trace"]])
    dist = min(float(np.linalg.norm(ego[:,:2]-np.asarray([f[k][:2] for f in r["trace"]]),axis=1).min())
               for k in ROLES)
    return quality(dict(crash_vehicle=r["collision"],steps=r["steps"],actions=r["actions"],
                        trajectory=ego[:,None,:],minimum_center_distance_m=dist))


def target_bank(spec,group):
    gate = read_json(DEST/"gate.json")
    for split in ("history","target"):
        if read_json(DEST/split/"verification.json")!=gate["banks"][split]:
            raise ValueError("Gate provenance mismatch")
    targets = checked_split(DEST,"target",spec)
    low = []
    for name,rows in targets.items():
        if len(rows)!=1200:
            raise ValueError("Incomplete pool")
        if 0<sum(r["collision"] for r in rows)<120:
            low.append(name)
        for i,row in enumerate(rows):
            path = DEST/"target/native"/name/f"{i:04d}.json.gz"
            if sha256_file(path)!=row["file_sha256"]:
                raise ValueError(path)
            if group=="graph":
                row["quality"] = quality_score(read_json(path))
    if low!=gate["observed_low"] or gate["additional_batch"]!=(len(low)<3):
        raise ValueError("Coverage mismatch")
    if len(low)<3:
        print("Supplement required before disclosure",flush=True)
    return targets


def wait_for(path,pid,module):
    while not path.exists():
        if not pid or module not in psutil.Process(pid).cmdline():
            raise RuntimeError(f"Unfinished prerequisite {path}")
        time.sleep(10)


def main(group,workers,collector,trainer):
    initialize_worker()
    register(DEST,"ramp_matrix")
    if group=="register":
        return
    spec = read_json(DEST/"registration.json")
    domain,cases = public(spec,"target")
    x = domain.features(cases)
    if group=="graph":
        wait_for(FUZZ/"receipt.json",trainer,"experiments.low_rate.ramp_controls")
    history = archives(spec)
    if archive_fingerprints(history)!=read_json(MODELS/"registration.json")["history"]:
        raise ValueError("Changed historical responses")
    started = time.perf_counter()
    models = graph_model() if group=="graph" else build_models(DEST,group,history,x)
    resource = DEST/"evaluation"/group/"preparation.json"
    if not resource.exists():
        freeze(resource,dict(wall_s=time.perf_counter()-started,
               peak_bytes=psutil.Process().memory_info().peak_wset))
    wait_for(DEST/"gate.json",collector,"experiments.low_rate.ramp_bank")
    targets = target_bank(spec,group)
    run_group(DEST,group,workers,domain,cases,history,targets,models)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group",choices=["register",*GROUPS])
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--collector",type=int)
    parser.add_argument("--trainer",type=int)
    main(**vars(parser.parse_args()))
