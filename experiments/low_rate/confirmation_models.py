"""Build historical models per confirmation scene without access to any target feedback."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
import argparse
import math
import time
import numpy as np
import psutil

from experiments.collection.metadrive.feedback import minimum_envelope_clearance
from experiments.parallel import initialize_worker
from experiments.rss import measurement_contract
from experiments.source_registration import verify_sources
from experiments.storage import freeze,read_json,sha256_file
from testing_methods.common.response import ResponseArchive,archive_fingerprints
from . import confirmation_graph,historical
from .confirmation_bank import BANKS,public
from .merge_models import distances
from .ramp_models import checked_split


def read_bank(root):
    plan = read_json(BANKS/"registration.json")
    spec = read_json(root/"registration.json")
    if (spec["parent"]!=sha256_file(BANKS/"registration.json") or plan["coverage"]["short"]
            or spec["slot"]!=root.name or spec["selector_sources"]!=plan["selector_sources"]
            or any(spec[k]!=v for k,v in plan["banks"][root.name].items())
            or not verify_sources(spec["selector_sources"])):
        raise ValueError("Different bank protocol")
    return spec


def clearance(job):
    path,digest = job
    if sha256_file(path)!=digest:
        raise ValueError(path)
    trace = read_json(path)["trace"]
    roles = [k for k in trace[0] if k!="ego"]
    if len(roles)!=2:
        raise ValueError("Two traffic roles required")
    return [min(minimum_envelope_clearance([[f["ego"],f[k]] for f in trace]) for k in roles),None]


def archives(root,spec,workers=0):
    records = checked_split(root,"history",spec)
    domain,cases = public(spec,"history")
    if len(cases)!=800 or len(records)!=4:
        raise ValueError("Incomplete historical split")
    safety = root/"models/safety.json.gz"
    source = sha256_file(root/"history/trials.json.gz")
    if not safety.exists():
        if workers<1:
            raise ValueError("Historical safety columns absent")
        jobs = [(root/"history/native"/a/f"{i:04d}.json.gz",r["file_sha256"])
                for a,rows in records.items() for i,r in enumerate(rows)]
        fn = distances if spec["domain"]["platform"]=="highway" else clearance
        start = time.perf_counter()
        with ProcessPoolExecutor(workers,initializer=initialize_worker) as pool:
            values = list(pool.map(fn,jobs,chunksize=10))
        freeze(safety,dict(history=source,code=sha256_file(Path(__file__)),values=values,
            workers=workers,wall_s=time.perf_counter()-start))
    saved = read_json(safety)
    if (saved["history"] != source or len(saved["values"]) != 3200
            or not verify_sources({"experiments/low_rate/confirmation_models.py": saved["code"]})):
        raise ValueError("Safety data drift")
    history = []
    for j,(a,rows) in enumerate(records.items()):
        column = [[d,t if t is not None else math.inf] for d,t in saved["values"][800*j:800*(j+1)]]
        history.append(ResponseArchive(a,a,spec["lineages"][a],"history",cases,
            np.array([r["collision"] for r in rows]),np.array(column),domain=domain,
            provenance=dict(contract=dict(bank=sha256_file(root/"registration.json"),actor=spec["weights"][a],
                geometry=spec["domain"]["map"]),record_ids=[r["file_sha256"] for r in rows]),
            rss_margin=np.array([r["rss"] for r in rows]),rss_contract=measurement_contract()))
    return history


def graph_inputs(root,spec,history,train=False):
    from testing_methods.baselines.scenario_fuzz import model,pool
    directory = root/"models/scenario_fuzz"
    path = directory/"routes.json.gz"
    if not path.exists():
        if not train:
            raise ValueError("No graph definition")
        freeze(path,confirmation_graph.geometry(spec["domain"]["kind"]))
    routes = read_json(path)
    definition = dict(graph=sha256_file(Path(confirmation_graph.__file__)),routes=sha256_file(path),
        roles=["ego",*spec["domain"]["roles"]],inputs="Public map and nominal planned motions. "
        "Use earliest possible reactive handoff for HW-S4. No actual trajectories or events.")
    cfg = dict(bank=sha256_file(root/"registration.json"),graph_definition=definition,
        history=archive_fingerprints(history),config=asdict(model.DEFAULT),selection=asdict(pool.DEFAULT),
        model=sha256_file(Path(model.__file__)),pool=sha256_file(Path(pool.__file__)),
        script=sha256_file(Path(__file__)),device=model.TRAINING_DEVICE)
    destination = directory/"risk.pt"
    if train:
        freeze(directory/"registration.json",cfg)
        if not destination.exists():
            model.train(history,destination,graph_fn=partial(confirmation_graph.graph,routes=routes),
                        graph_definition=definition)
    saved = read_json(directory/"registration.json")
    sources = {
        "experiments/low_rate/confirmation_models.py": saved["script"],
        "experiments/low_rate/confirmation_graph.py": saved["graph_definition"]["graph"],
    }
    recorded = dict(definition, graph=saved["graph_definition"]["graph"])
    if not verify_sources(sources) or saved != dict(cfg, script=saved["script"], graph_definition=recorded):
        raise ValueError("Changed graph registration")
    definition = recorded
    classifier,state = model.load(destination)
    if (state["history_fingerprints"]!=cfg["history"] or state["config"]!=cfg["config"]
            or state["graph_definition"]!=definition):
        raise ValueError("Unverified graph checkpoint")
    receipt = directory/"receipt.json"
    if train and not receipt.exists():
        freeze(receipt,dict(model=sha256_file(destination),training_s=state["training_s"],
             peak_bytes=psutil.Process().memory_info().peak_wset,training_rows=state["training_rows"],
             validation_rows=state["validation_rows"]))
    if sha256_file(destination)!=read_json(receipt)["model"]:
        raise ValueError("Graph checkpoint changed")
    return dict(scenario_fuzz=dict(classifier=classifier,routes=routes,graph_fn=confirmation_graph.graph,
                                   definition=definition))


def run(slot,mode,workers):
    initialize_worker()
    root = BANKS/slot
    spec = read_bank(root)
    history = archives(root,spec,workers if mode=="prepare" else 0)
    if mode=="prepare":
        return
    if mode=="graph":
        graph_inputs(root,spec,history,True)
    else:
        _,cases = public(spec,"target")
        historical.build(root,spec,history,cases,Path(__file__))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("slot")
    parser.add_argument("mode",choices=("prepare","graph","models"))
    parser.add_argument("--workers",type=int,default=4)
    run(**vars(parser.parse_args()))
