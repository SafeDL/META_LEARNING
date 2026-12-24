"""Pre-query graph geometry and independent historical control training."""
import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path
import time

import numpy as np
import psutil
import torch

from experiments.collection.metadrive.gate_zero import initialize_runtime
from experiments.storage import freeze, read_json, sha256_file
from testing_methods.baselines.scenario_fuzz import model, pool
from testing_methods.common.response import archive_fingerprints
from .design import ROOT, MD_H
from .metadrive import Ramp
from .ramp_models import DEST, MODELS, archives, public
from .ramp_graph import graph

FUZZ = MODELS/"scenario_fuzz"


def geometry():
    initialize_runtime()
    env = Ramp(MD_H[0])
    try:
        env.setup()
        def path(line,conflict):
            return dict(xy_m=line.points.tolist(),arc_m=line.arc_lengths_m.tolist(),conflict_m=conflict)
        return {str(i):[path(r.ego,r.ego_conflict_m),path(r.traffic,r.traffic_conflict_m),
                        path(env.adj,r.ego_conflict_m)] for i,r in env.routes.items()}
    finally:
        env.close()


def run(collector):
    torch.set_num_threads(1)
    spec = read_json(DEST/"registration.json")
    routes = freeze(FUZZ/"routes.json.gz",geometry())
    graph_fn = partial(graph,routes=routes)
    definition = dict(routes=sha256_file(FUZZ/"routes.json.gz"),
                      graph=sha256_file(Path(__file__).with_name("ramp_graph.py")),
                      actors=["ego","ramp_merger","adj_passer"],spacing_m=10,interval_s=3,
                      road_edge_radius_m=4,inputs="public SrS routes and constant speed scheduled paths")
    domain,cases = public(spec,"target")
    for s in cases[:6]:
        g = graph_fn(s)
        if not torch.isfinite(g.x).all() or g.x.shape[1]!=8:
            raise ValueError("Invalid public graph")
    while not (DEST/"history/verification.json").exists():
        if not collector or "experiments.low_rate.ramp_bank" not in psutil.Process(collector).cmdline():
            raise RuntimeError("History incomplete")
        time.sleep(10)
    history = archives(spec)
    freeze(FUZZ/"registration.json",dict(bank=sha256_file(DEST/"registration.json"),
        code=sha256_file(Path(__file__)),graph_definition=definition,history=archive_fingerprints(history),
        model=sha256_file(Path(model.__file__)),pool=sha256_file(Path(pool.__file__)),
        config=asdict(model.DEFAULT),selection=asdict(pool.DEFAULT),device=model.TRAINING_DEVICE,
        feedback="paid collision and existing interpolated MetaDrive driving quality on safe episodes",
        quality=sha256_file(ROOT/"experiments/collection/metadrive/external_baselines.py")))
    path = FUZZ/"risk.pt"
    if not path.exists():
        model.train(history,path,graph_fn=graph_fn,graph_definition=definition)
    classifier,ckpt = model.load(path)
    if (classifier.graph_specification!={"graph_definition":definition,"parameter_definition":domain.to_dict()}
            or ckpt["history_fingerprints"]!=archive_fingerprints(history)
            or ckpt["config"]!=asdict(model.DEFAULT)):
        raise ValueError("Mismatched graph model")
    p = pool.probabilities(classifier,cases,graph_fn=graph_fn)
    if p.shape!=(1200,) or not np.isfinite(p).all():
        raise ValueError("Invalid graph predictions")
    receipt = FUZZ/"receipt.json"
    if not receipt.exists():
        freeze(receipt,dict(model=sha256_file(path),training_s=ckpt["training_s"],
               peak_bytes=psutil.Process().memory_info().peak_wset,training_rows=ckpt["training_rows"],
               validation_rows=ckpt["validation_rows"]))
    if read_json(receipt)["model"]!=sha256_file(path):
        raise ValueError("Changed classifier")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collector",type=int)
    run(**vars(parser.parse_args()))
