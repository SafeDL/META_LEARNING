"""Blind SrS screening with one independently initialized environment per case."""

import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import psutil

from experiments.parallel import prepare_processes
from experiments.storage import read_json, write_json, freeze, sha256_file
from experiments.collection.metadrive.gate_zero import initialize_runtime
from .design import OUT, MD_H, MD_T, MD, MD_ALT, LEVELS, register
from .md_cold import protocol, isolated, COLD


def collect_one(name, row, path, registration):
    warnings.filterwarnings("once", message="Values in x were outside bounds")
    if not path.exists():
        result = isolated(name,row)
        result.update(registration=registration,peak_rss=psutil.Process().memory_info().peak_wset)
        write_json(path,result)
    r = read_json(path)
    if (r["registration"] != registration or r["coordinate"] != row or r["ads"] != name
            or r["error"] >= 1e-12 or len(r["trace"]) != r["steps"]+1
            or r["collision"] != any(partners for _,partners,_ in r["contacts"])):
        raise ValueError(path)
    for key in ("trace","actions","lateral_m"):
        del r[key]
    return dict(**r,file_sha256=sha256_file(path),size=path.stat().st_size)


def run(scene, level, workers):
    protocol()
    spec = register()["banks"][scene][level]
    root = OUT/"screen"/scene/level
    paths = {a:COLD/a/"qualification.json" for a in MD_H+MD_T}
    roster = [a for a,p in paths.items() if read_json(p)["qualified"]]
    if not set(MD_H) <= set(roster):
        raise ValueError("Historical actor unavailable")
    registration = root/"registration.json"
    freeze(registration,dict(parent=sha256_file(COLD/"registration.json"), scene=scene,
        level=level, roster=roster, driver=sha256_file(Path(__file__)), precision_s=.1,
        qualification={a:sha256_file(p) for a,p in paths.items()}, pending=["Frenet","CBF-QP"]))
    digest = sha256_file(registration)
    prepare_processes()
    coords = spec["coordinates"]
    records = {a:[None]*len(coords) for a in roster}
    jobs = {}
    start = time.perf_counter()
    with ProcessPoolExecutor(workers,initializer=initialize_runtime) as pool:
        for i,row in enumerate(coords):
            for a in roster:
                path = root/"native"/a/f"{i:04d}.json.gz"
                jobs[pool.submit(collect_one,a,row,path,digest)] = a,i
        for k,job in enumerate(as_completed(jobs),1):
            a,i = jobs[job]
            records[a][i] = job.result()
            if k%100 == 0:
                print(k,len(jobs),round(time.perf_counter()-start,2),flush=True)
    freeze(root/"trials.json.gz",records)
    freeze(root/"resources.json",dict(total=len(jobs),
        bytes=sum(r["size"] for rows in records.values() for r in rows),
        peak_worker_bytes=max(r["peak_rss"] for rows in records.values() for r in rows),
        simulation_s=sum(r["seconds"] for rows in records.values() for r in rows),
        execution_wall_sum_s=sum(r["elapsed"] for rows in records.values() for r in rows)))
    write_json(root/f"run_{time.time_ns()}.json",dict(workers=workers,wall_s=time.perf_counter()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene",choices=[MD,MD_ALT],default=MD)
    parser.add_argument("--level",choices=LEVELS,default="base")
    parser.add_argument("--workers",type=int,default=8)
    run(**vars(parser.parse_args()))
