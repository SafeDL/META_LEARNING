"""Common offline arms for prospective low-rate banks."""
from dataclasses import replace,asdict
from pathlib import Path
import time
import numpy as np
import psutil

from experiments.storage import freeze,read_json,sha256_file
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer.joint_learning import train_target,contract
from testing_methods.history_transfer.joint_likelihood import build_sources
from testing_methods.history_transfer.training import DEFAULT
from .design import ROOT


def build(root,spec,history,pool,adapter):
    MODELS = root/"models"
    cfg = replace(DEFAULT,budget=180)
    if (cfg.steps!=spec["training"]["steps"] or cfg.seed!=spec["training"]["seed"]
            or any(sha256_file(ROOT/p)!=v for p,v in spec["selector_sources"].items())):
        raise ValueError("Changed method configuration")
    freeze(MODELS/"registration.json",dict(bank=sha256_file(root/"registration.json"),
        script=sha256_file(Path(__file__)),adapter=sha256_file(adapter),contract=contract(),history=archive_fingerprints(history),config=asdict(cfg),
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
