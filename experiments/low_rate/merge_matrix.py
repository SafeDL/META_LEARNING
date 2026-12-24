"""HW-S2 pilot evaluation with separate CPU, serial CUDA and ScenarioFuzz groups."""
import argparse
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import psutil

from experiments.parallel import initialize_worker
from experiments.storage import freeze, read_json, sha256_file
from testing_methods.common.response import archive_fingerprints

from .design import OUT, ROOT
from .matrix import build_models, register, run_group
from .merge_models import DEST, MODELS, archives, checked_split, public
from .pilot_coverage import summarize

FUZZ = MODELS/"scenario_fuzz"


def graph_spec(spec,history):
    from testing_methods.baselines.scenario_fuzz import model, pool
    routes = dict(scene=spec["scene"],lane_centers_m=[-4,0,4],stations_m=[-100,0,100,200,400])
    definition = dict(graph=sha256_file(Path(__file__).with_name("merge_graph.py")),
                      inputs="public waypoints, speeds and scheduled motion only",routes=routes,
                      actors=["ego",*spec["roles"]],horizon_s=10)
    return freeze(FUZZ/"registration.json",dict(code=sha256_file(Path(__file__)),
        bank=sha256_file(DEST/"registration.json"),graph_definition=definition,
        history=archive_fingerprints(history),config=asdict(model.DEFAULT),selection=asdict(pool.DEFAULT),
        model=sha256_file(Path(model.__file__)),pool=sha256_file(Path(pool.__file__)),device=model.TRAINING_DEVICE,
        quality=sha256_file(ROOT/"testing_methods/baselines/scenario_fuzz/driving_quality.py")))


def train_graph(spec,history):
    from testing_methods.baselines.scenario_fuzz import model

    from .merge_graph import graph
    registration = graph_spec(spec,history)
    path = FUZZ/"risk.pt"
    definition = registration["graph_definition"]
    if not path.exists():
        model.train(history,path,graph_fn=partial(graph,routes=definition["routes"]),graph_definition=definition)
    classifier,ckpt = model.load(path)
    if (ckpt["history_fingerprints"]!=registration["history"] or ckpt["config"]!=registration["config"]
            or ckpt["graph_definition"]!=definition):
        raise ValueError("Changed classification inputs")
    receipt = FUZZ/"receipt.json"
    if not receipt.exists():
        freeze(receipt,dict(model=sha256_file(path),training_s=ckpt["training_s"],
               peak_bytes=psutil.Process().memory_info().peak_wset,training_rows=ckpt["training_rows"],
               validation_rows=ckpt["validation_rows"]))
    if read_json(receipt)["model"]!=sha256_file(path):
        raise ValueError("Changed graph model")
    return dict(scenario_fuzz=dict(classifier=classifier,routes=definition["routes"],graph_fn=graph,
                                   definition=definition))


def targets(spec,group):
    rows = checked_split(DEST,"target",spec)
    for name,cases in rows.items():
        for i,r in enumerate(cases):
            path = DEST/"target/native"/name/f"{i:04d}.json.gz"
            if sha256_file(path)!=r["file_sha256"]:
                raise ValueError(path)
            if group=="graph":
                from testing_methods.baselines.scenario_fuzz.driving_quality import trajectory_score
                r["quality"] = None if r["collision"] or r["steps"]<4 else trajectory_score(read_json(path)["trace"])[0]
    return rows


def require(path,pid,module):
    while not path.exists():
        if not pid or module not in psutil.Process(pid).cmdline():
            raise RuntimeError(f"Unfinished prerequisite {path}")
        time.sleep(15)


def run(group,workers,collector,trainer,cuda):
    initialize_worker()
    require(MODELS/"registration.json",trainer,"experiments.low_rate.merge_models")
    spec = read_json(DEST/"registration.json")
    history = archives(spec)
    if archive_fingerprints(history)!=read_json(MODELS/"registration.json")["history"]:
        raise ValueError("Unverified training sources")
    domain,cases = public(spec,"target")
    if group=="graph":
        graph_spec(spec,history)
        register(DEST,"merge_matrix")
        models = train_graph(spec,history)
    else:
        require(MODELS/"collision/receipt.json",trainer,"experiments.low_rate.merge_models")
        if not (FUZZ/"registration.json").exists():
            raise RuntimeError("Register ScenarioFuzz first")
        register(DEST,"merge_matrix")
        if group=="cuda":
            require(OUT/"pilot/ramp_arrival_strata/evaluation/cuda/gate.json",cuda,
                    "experiments.low_rate.ramp_matrix")
        start = time.perf_counter()
        models = build_models(DEST,group,history,domain.features(cases))
        path = DEST/"evaluation"/group/"preparation.json"
        if not path.exists():
            freeze(path,dict(wall_s=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset))
    require(DEST/"gate.json",collector,"experiments.low_rate.merge_follow")
    if group=="cpu":
        summarize(DEST,public)
    run_group(DEST,group,workers,domain,cases,history,targets(spec,group),models)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group",choices=["cpu","cuda","graph"])
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--collector",type=int)
    parser.add_argument("--trainer",type=int)
    parser.add_argument("--cuda",type=int)
    run(**vars(parser.parse_args()))
