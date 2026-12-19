"""Diagnose the failed leading-passer domain with paired presence checks."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.metadrive_transfer.gate_zero import initialize_runtime
from experiments.storage import freeze, read_json, sha256_file, write_json
from .design import OUT, MD_ALT
from .metadrive import Ramp, ROLES

SOURCE = OUT/"screen"/MD_ALT/"base"
ROOT = SOURCE/"diagnosis"
ADS = "md_sac_hist"
CONDITIONS = {"empty":(), "merger":ROLES[:1], "passer":ROLES[1:], "both":ROLES}


def review(job):
    index, coord, condition = job
    path = ROOT/condition/f"{index:04d}.json.gz"
    if not path.exists():
        env = Ramp(ADS)
        try:
            row = env.run(coord,CONDITIONS[condition])
            ego = env.env.agent
            row["termination_flags"] = {key:bool(getattr(ego,key)) for key in
                ("on_lane","out_of_route","on_yellow_continuous_line","on_white_continuous_line",
                 "crash_sidewalk","on_broken_line")}
            row["enabled"] = {k:bool(env.env.config[k]) for k in
                              ("out_of_route_done","on_continuous_line_done","on_broken_line_done")}
            write_json(path,row)
        finally:
            env.close()
    r = read_json(path)
    if condition=="both":
        ref = read_json(SOURCE/"native"/ADS/f"{index:04d}.json.gz")
        if any(ref[k]!=r[k] for k in ("coordinate","events","actions","contacts","trace")):
            raise ValueError(f"Reproduction drift at {index}")
    return dict(index=index, condition=condition, flags=r["termination_flags"],
                offroad=r["noncollision_offroad"], collision=r["collision"], elapsed=r["wall_s"],
                first_steering=r["actions"][0][0], visibility=r["first_visible"], enabled=r["enabled"])


if __name__=="__main__":
    rows = read_json(SOURCE/"trials.json.gz")[ADS]
    indices = [i for i,r in enumerate(rows) if r["noncollision_offroad"]]
    freeze(ROOT/"registration.json",dict(indices=indices, conditions=CONDITIONS, ads=ADS,
           scope="all noncollision exits. diagnosis conditional on exit only",
           gate=sha256_file(SOURCE/"gate.json"), code=sha256_file(Path(__file__))))
    jobs = [(i,rows[i]["coordinate"],condition) for i in indices for condition in CONDITIONS]
    with ProcessPoolExecutor(8,initializer=initialize_runtime) as pool:
        result = list(pool.map(review,jobs))
    freeze(ROOT/"trials.json.gz",result)
    summary = {}
    for c in CONDITIONS:
        group = [r for r in result if r["condition"]==c]
        summary[c] = dict(n=len(group), offroad=sum(r["offroad"] for r in group),
                          collisions=sum(r["collision"] for r in group),
                          flags=dict(Counter(k for r in group for k,b in r["flags"].items() if b)),
                          wall_s=sum(r["elapsed"] for r in group))
    print(freeze(ROOT/"review.json",summary))
