"""Prepare HRT-JF offline arms using only the 800-point historical split."""

import argparse
from dataclasses import asdict, replace
import math
from pathlib import Path
import time

import numpy as np
import psutil
import torch

from experiments.domain import Domain
from experiments.collection.metadrive.feedback import minimum_envelope_clearance
from experiments.rss import measurement_contract
from experiments.schema import Scenario
from experiments.storage import read_json, sha256_file, freeze
from testing_methods.common.response import ResponseArchive, archive_fingerprints
from testing_methods.history_transfer.joint_learning import train_target, contract
from testing_methods.history_transfer.joint_likelihood import build_sources
from testing_methods.history_transfer.training import DEFAULT

from .design import MD_FIELDS, MD_H, ROOT
from .metadrive import ROLES
from .ramp_bank import DEST, SCENE
from .stratified_ramp import BOUNDS

MODELS = DEST/"models"


def public(spec,split):
    limits = np.asarray(BOUNDS[SCENE])
    box = np.column_stack((limits[:,:,0].min(0),limits[:,:,1].max(0))).tolist()
    bounds = dict(zip(MD_FIELDS,map(tuple,box),strict=True))
    domain = Domain(bounds,dict.fromkeys(bounds,.01),{"route":("0","1","2")})
    cases = [Scenario(f"{SCENE}/{split}/{i:04d}",SCENE,dict(zip(MD_FIELDS,x[1:],strict=True)),
                      {"route":str(x[0])}) for i,x in enumerate(spec["design"][split]["coordinates"])]
    if len({s.coordinate() for s in cases})!=len(cases):
        raise ValueError("Repeated coordinate")
    domain.features(cases)
    return domain,cases


def checked_split(root,split,spec):
    ver = read_json(root/split/"verification.json")
    if (ver["registration"]!=sha256_file(root/"registration.json")
            or ver["trials"]!=sha256_file(root/split/"trials.json.gz")):
        raise ValueError("Unverified native split")
    native = read_json(root/split/"trials.json.gz")
    if list(native)!=spec["roster"][split]:
        raise ValueError("Roster mismatch")
    for a,rows in native.items():
        for r,x in zip(rows,spec["design"][split]["coordinates"],strict=True):
            if (r["ads"]!=a or r["coordinate"]!=x or r["registration"]!=ver["registration"]
                    or r["error"]>=1e-12 or min(r["margins"].values())!=r["rss"]):
                raise ValueError("Physical feedback drift")
    return native


def archives(spec):
    if spec["roster"]["history"]!=MD_H:
        raise ValueError("Changed source composition")
    native = checked_split(DEST,"history",spec)
    domain,cases = public(spec,"history")
    sources = []
    for a,rows in native.items():
        safety = []
        for i,r in enumerate(rows):
            path = DEST/"history/native"/a/f"{i:04d}.json.gz"
            if sha256_file(path)!=r["file_sha256"]:
                raise ValueError(path)
            trace = read_json(path)["trace"]
            minimum = min(minimum_envelope_clearance([[f["ego"],f[role]] for f in trace]) for role in ROLES)
            safety.append([minimum,math.inf])
        sources.append(ResponseArchive(a,a,a,"history",cases,np.array([r["collision"] for r in rows]),
            np.array(safety),provenance={"contract":{"design":sha256_file(DEST/"registration.json"),
                        "geometry":"MetaDrive dual vehicle ego-route Frenet 10 Hz",
                        "actor":spec["weights"][a]},"record_ids":[r["file_sha256"] for r in rows]},
            domain=domain,rss_margin=np.array([r["rss"] for r in rows]),rss_contract=measurement_contract()))
    return sources


def run():
    torch.set_num_threads(1)
    spec = read_json(DEST/"registration.json")
    if (spec["training"]["training_contract"]!=contract()
            or any(sha256_file(ROOT/p)!=v for p,v in spec["selector_sources"].items())):
        raise ValueError("Code changed since native registration")
    cfg = replace(DEFAULT,budget=180)
    _,pool = public(spec,"target")
    history = archives(spec)
    freeze(MODELS/"registration.json",dict(bank=sha256_file(DEST/"registration.json"),
        script=sha256_file(Path(__file__)),history=archive_fingerprints(history),config=asdict(cfg),
        branches=["joint","collision"],lambda_r=.1,lambda_w=.1,
        binary="No margins enter the collision evidence or source conditioning. Archive fingerprints retain provenance.",
        strict="Raw target-only GP from fresh physical kernel. Fixed zero mean and unit scale for RSS, "
               "no source, no trained representation, 10 steps, greedy.",
        online_only="Load collision-trained common parameters into standardized kernel. "
                    "No historical RSS statistics. Unit RSS scale, zero center. "
                    "Source blocks held at collision-only values."))
    for branch in ("joint","collision"):
        path = MODELS/branch
        model_path = path/"target_kernel.pt"
        started = time.perf_counter()
        model,scale = train_target(history,model_path,lambda_r=.1,joint=branch=="joint",config=cfg)
        training_s = time.perf_counter()-started
        start = time.perf_counter()
        sources = build_sources(model,history,pool,scale)
        prior_s = time.perf_counter()-start
        if not np.isfinite(sources["means"]).all() or np.linalg.eigvalsh(sources["blocks"]).min() < -1e-10:
            raise ValueError("Invalid source blocks")
        values = {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in sources.items()}
        freeze(path/"prior.json.gz",values)
        receipt = path/"receipt.json"
        if not receipt.exists():
            freeze(receipt,dict(model=sha256_file(model_path),prior=sha256_file(path/"prior.json.gz"),
                   training_s=training_s,prior_s=prior_s,worker_peak=psutil.Process().memory_info().peak_wset,
                   margin_scale=asdict(scale) if scale else None))
        saved = read_json(receipt)
        if saved["model"]!=sha256_file(model_path) or saved["prior"]!=sha256_file(path/"prior.json.gz"):
            raise ValueError("Model or prior mismatch")
        print(branch,saved,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collector",type=int)
    args = parser.parse_args()
    if args.collector:
        while not (DEST/"history/verification.json").exists():
            proc = psutil.Process(args.collector)
            if "experiments.low_rate.ramp_bank" not in proc.cmdline():
                raise RuntimeError("Check failed collector")
            time.sleep(10)
    run()
