"""HW-S2 quantitative features, native history checks and history-only construction."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
import math
import time
import numpy as np
import psutil

from experiments.domain import Domain
from experiments.parallel import initialize_worker
from experiments.rss import measurement_contract
from experiments.schema import Scenario
from experiments.storage import read_json,sha256_file,freeze
from driving_envs.highway.collision_env import collision_ttc
from driving_envs.highway.observation import VehicleState
from testing_methods.common.response import ResponseArchive
from .merge_bank import DEST
from .design import HW_FIELDS,HW_H
from .ramp_models import checked_split

MODELS = DEST/"models"


def public(spec,split):
    if spec["fields"]!=HW_FIELDS:
        raise ValueError("Feature order changed")
    bounds = dict(zip(HW_FIELDS,map(tuple,spec["bounds"]),strict=True))
    domain = Domain(bounds,dict.fromkeys(bounds,.01),{"side":tuple(spec["categories"])})
    cases = [Scenario(f"{spec['scene']}/{split}/{i:04d}",spec["scene"],
                      dict(zip(HW_FIELDS,x[1:],strict=True)),{"side":x[0]})
             for i,x in enumerate(spec["design"][split]["coordinates"])]
    if len({s.coordinate() for s in cases})!=len(cases):
        raise ValueError("Repeated coordinate")
    domain.features(cases)
    return domain,cases


def distances(job):
    path,digest = job
    if sha256_file(path)!=digest:
        raise ValueError(path)
    clearance = ttc = math.inf
    for frame in read_json(path)["trace"]:
        ego,*others = [VehicleState(**v) for v in frame["actors"]]
        shape = ego.polygon()
        for v in others:
            clearance = min(clearance,shape.distance(v.polygon()))
            ttc = min(ttc,collision_ttc(ego,v))
    return [clearance,ttc if math.isfinite(ttc) else None]


def archives(spec,workers=0):
    if spec["roster"]["history"]!=HW_H:
        raise ValueError("Source identity")
    domain,cases = public(spec,"history")
    history = checked_split(DEST,"history",spec)
    path = MODELS/"safety.json.gz"
    if not path.exists():
        if not workers:
            raise ValueError("Extract sealed history safety columns first")
        jobs = [(DEST/"history/native"/a/f"{i:04d}.json.gz",row["file_sha256"])
                for a,rows in history.items() for i,row in enumerate(rows)]
        with ProcessPoolExecutor(workers,initializer=initialize_worker) as pool:
            values = list(pool.map(distances,jobs,chunksize=10))
        freeze(path,dict(bank=sha256_file(DEST/"history/trials.json.gz"),values=values,
                         code=sha256_file(Path(__file__))))
    data = read_json(path)
    if (data["bank"]!=sha256_file(DEST/"history/trials.json.gz") or data["code"]!=sha256_file(Path(__file__))
            or len(data["values"])!=len(cases)*len(history)):
        raise ValueError("Historical safety drift")
    sources = []
    for j,(a,rows) in enumerate(history.items()):
        safety = [[d,t if t is not None else math.inf] for d,t in data["values"][j*800:(j+1)*800]]
        sources.append(ResponseArchive(a,a,spec["lineages"][a],"history",cases,
            np.array([r["collision"] for r in rows]),np.array(safety),
            provenance=dict(contract=dict(bank=sha256_file(DEST/"registration.json"),
                            driver=spec["weights"][a],clock="HighwayEnv 20/5 Hz"),
                            record_ids=[r["file_sha256"] for r in rows]),
            domain=domain,rss_margin=np.array([r["rss"] for r in rows]),rss_contract=measurement_contract()))
    return sources


def run(workers,collector):
    from .historical import build
    initialize_worker()
    while not (DEST/"history/verification.json").exists():
        if not collector or "experiments.low_rate.merge_follow" not in psutil.Process(collector).cmdline():
            raise RuntimeError("No active native acquisition")
        time.sleep(15)
    spec = read_json(DEST/"registration.json")
    history = archives(spec,workers)
    domain,pool = public(spec,"target")
    build(DEST,spec,history,pool,Path(__file__))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--collector",type=int)
    run(**vars(parser.parse_args()))
