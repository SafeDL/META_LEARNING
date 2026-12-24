"""Collect blind native observations with immutable actor and coordinate contracts."""

import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import psutil
from experiments.parallel import initialize_worker, prepare_processes
from experiments.storage import freeze, read_json, sha256_file, write_json
from .design import ROOT, OUT, HW, HW_ALT, HW_H, HW_T, LEVELS, register
from .highway import execute
from .highway_qualification import DIRECTORY, identity


def collect_one(scene, ads, coordinate, path, digest):
    warnings.filterwarnings("once", message="Values in x were outside bounds")
    if not path.exists():
        row = execute(scene, ads, coordinate)
        row.update(registration=digest, peak_rss=psutil.Process().memory_info().peak_wset)
        write_json(path, row)
    else:
        row = read_json(path)
    if (row["coordinate"] != coordinate or row["ads"] != ads or row["registration"] != digest
            or len(row["trace"]) != row["steps"]*4+1
            or row["collision"] != row["trace"][-1]["collision"]):
        raise ValueError(path)
    row.pop("trace")
    return dict(**row, file_sha256=sha256_file(path), size=path.stat().st_size)


def run(scene, level, workers):
    study = register()
    root = OUT/"screen"/scene/level
    actors = {}
    for name in HW_H+HW_T:
        path = DIRECTORY/name/"qualification.json"
        report = read_json(path)
        if report["actor"] != identity(name) or not report["qualified"]:
            raise ValueError(name)
        actors[name] = dict(actor=report["actor"], qualification_sha256=sha256_file(path))
    paths = ["experiments/low_rate/highway.py", "experiments/collection/interactive/highway_scenes.py",
             "experiments/rss.py", "experiments/low_rate/highway_screen.py", "controllers/highway/catalog.py"]
    freeze(root/"registration.json", dict(study=sha256_file(OUT/"registration.json"),
           scene=scene, level=level, actors=actors, code={p:sha256_file(ROOT/p) for p in paths},
           roles=["lead", "merge_competitor", "overtake_rear"], held_out=["Frenet", "CBF-QP"]))
    digest = sha256_file(root/"registration.json")
    coords = study["banks"][scene][level]["coordinates"]
    jobs = {}
    prepare_processes()
    start = time.perf_counter()
    records = {a:[None]*len(coords) for a in actors}
    with ProcessPoolExecutor(workers, initializer=initialize_worker) as pool:
        for i, coord in enumerate(coords):
            for a in actors:
                path = root/"native"/a/f"{i:04d}.json.gz"
                jobs[pool.submit(collect_one, scene, a, coord, path, digest)] = (a, i)
        for k, job in enumerate(as_completed(jobs), 1):
            a, i = jobs[job]
            records[a][i] = job.result()
            if k%100 == 0:
                print(k, len(jobs), round(time.perf_counter()-start, 2), flush=True)
    freeze(root/"trials.json.gz", records)
    freeze(root/"resources.json", dict(total=len(jobs), bytes=sum(
        r["size"] for rows in records.values() for r in rows),
        peak_worker_bytes=max(r["peak_rss"] for rows in records.values() for r in rows),
        simulation_s=sum(r["seconds"] for rows in records.values() for r in rows),
        execution_wall_sum_s=sum(r["wall_s"] for rows in records.values() for r in rows)))
    write_json(root/f"run_{time.time_ns()}.json", dict(workers=workers,wall_s=time.perf_counter()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=[HW, HW_ALT], default=HW)
    parser.add_argument("--level", choices=LEVELS, default="base")
    parser.add_argument("--workers", type=int, default=16)
    run(**vars(parser.parse_args()))
