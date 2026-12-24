"""Independent Bullet world per episode, paired order and action checks."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import numpy as np

from experiments.collection.metadrive.audit_feedback import recompute
from experiments.collection.metadrive.gate_zero import initialize_runtime
from experiments.parallel import prepare_processes
from experiments.storage import read_json, write_json, freeze, sha256_file
from .design import MD, MD_ALT, MD_H, MD_T, draw, native_key, register
from .md_qualification import DIRECTORY, registration
from .metadrive import ADAPTED, ROLES, Ramp

COLD = DIRECTORY/"isolated"


def protocol():
    base = registration()
    pilots = register()["banks"]
    seen = {native_key(s,x) for s in (MD,MD_ALT) for tier in pilots[s].values() for x in tier["coordinates"]}
    seen.update(native_key(MD,x) for x in base["rows"])
    rows, _ = draw(MD, "base", 9, 71302, seen)
    spec = dict(parent=sha256_file(DIRECTORY/"registration.json"), rows=rows, seed=71302,
        code=sha256_file(Path(__file__)), reset="cold Bullet per episode, role-ordered spawns",
        prior_failure="reused Bullet states drift after identical initial frames. See lifecycle/.",
        criteria=base["criteria"], lane="ego lane 2 to lane 1 at positive lateral 3.5 m, "
        "at least 10 consecutive frames within 1 m of center without crash or departure",
        brake="longitudinal action below -0.05 and paired reduction >0.1 at same tick",
        replay="identical actions, states, native flags and partner sets, swapped argument order")
    return freeze(COLD/"registration.json",spec)


def isolated(name, row, roles=ROLES):
    start = time.perf_counter()
    env = Ramp(name)
    try:
        result = env.run(row, roles)
        route = env.routes[row[0]].ego
        error = 0.
        for role in roles:
            trajectory = [[f["ego"],f[role]] for f in result["trace"]]
            error = max(error, abs(result["margins"][role]-recompute(trajectory,route)))
        result["error"] = error
        result["lateral_m"] = [float(route.projection(f["ego"][:2], f["ego"][4]).lateral_m)
                               for f in result["trace"]]
    finally:
        env.close()
    result["elapsed"] = time.perf_counter()-start
    return result


def case(name, i, row, label, roles):
    path = COLD/name/f"{i}_{label}.json.gz"
    if not path.exists():
        write_json(path,isolated(name,row,roles))
    result = read_json(path)
    if result["coordinate"] != row or result["ads"] != name or set(result["trace"][0]) != {"ego",*roles}:
        raise ValueError(path)
    return result


def summarize(name, cases):
    crossings = early = interactions = 0
    brake = lane = False
    for i in range(9):
        empty, dual = cases[i,"empty"], cases[i,"dual"]
        d = empty["coordinate"][1]
        crossings += empty["progress_m"] >= d+5
        early += empty["noncollision_offroad"] and empty["progress_m"] < d+5
        n = min(empty["steps"],dual["steps"])
        longitudinal = np.array(dual["actions"][:n])[:,1]
        delta = np.array(empty["actions"][:n])[:,1]-longitudinal
        visible = any(t is not None for t in dual["first_visible"].values())
        interactions += int(visible and max(dual["deviations"].values()) <= 2 and (
            dual["collision"] or dual["progress_m"] >= d or abs(delta).max() > .1))
        brake |= bool(np.any((longitudinal < -.05) & (delta > .1)))
        centered = np.abs(np.array(dual["lateral_m"])-3.5) <= 1
        lane |= bool(not dual["noncollision_offroad"] and not dual["collision"]
                     and np.max(np.convolve(centered, np.ones(10))) >= 10)
    pair = cases[0,"dual"], cases[0,"reverse"]
    stable = all(pair[0][key] == pair[1][key] for key in ("actions","trace","contacts","events"))
    error = max(r["error"] for r in cases.values())
    passed = crossings >= 5 and early == 0 and interactions >= 5 and stable and error < 1e-12
    result = dict(name=name, crossings=crossings, early=early, interactions=interactions,
                  replay_identical=stable, error=error, brake=brake, lane=lane,
                  qualified=bool(passed and (name not in ADAPTED or (brake and lane))),
                  executions=len(cases), wall_sum_s=sum(r["elapsed"] for r in cases.values()))
    freeze(COLD/name/"qualification.json",result)
    return result


if __name__ == "__main__":
    prepare_processes()
    spec = protocol()
    jobs, records = {}, {a:{} for a in MD_H+MD_T}
    with ProcessPoolExecutor(8,initializer=initialize_runtime) as pool:
        for i,row in enumerate(spec["rows"]):
            options = {"empty":(), "dual":ROLES}
            if i == 0:
                options.update(reverse=ROLES[::-1], ramp_merger=ROLES[:1], adj_passer=ROLES[1:])
            for a in records:
                for label, roles in options.items():
                    jobs[pool.submit(case,a,i,row,label,roles)] = (a,i,label)
        for job in as_completed(jobs):
            a,i,label = jobs[job]
            records[a][i,label] = job.result()
            if len(records[a]) == 21:
                print(summarize(a,records[a]),flush=True)
