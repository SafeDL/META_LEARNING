"""Disjoint ramp capability and native multi-actor interface checks."""

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from controllers.metadrive.macro_dqn import WEIGHT, SOURCE
from controllers.metadrive.published import MANIFEST, CACHE, checked_file
from experiments.collection.metadrive.gate_zero import initialize_runtime
from experiments.collection.metadrive.audit_feedback import recompute
from experiments.storage import read_json, write_json, freeze, sha256_file
from experiments.parallel import prepare_processes
from .design import OUT, ROOT, MD, MD_H, MD_T, register, draw, native_key
from .metadrive import ADAPTED, COPO, PLANNER_ID, ROLES, Ramp, actor_path

DIRECTORY = OUT/"qualification/metadrive"


def actor(name):
    manifest = read_json(MANIFEST)
    if name == PLANNER_ID:
        return dict(lineage="linear_mpc", view="two visible lidar slots", frequency=5,
                    source="local RouteMPC", license="in-project implementation")
    if name == "di_drive_macro_dqn":
        return dict(lineage=name, view="native BEV", frequency="10 Hz, macro held 6 ticks",
                    source=SOURCE, sha256=sha256_file(checked_file(WEIGHT)), license="upstream DI-drive")
    if name in ADAPTED:
        sources = ["decisionforce_CoPO"]
        path = actor_path(name)
    else:
        item = (manifest["profiles"] | manifest["candidates"])[name]
        sources = item["sources"]
        path = checked_file(item["checkpoint"])
    licenses = {}
    for s in sources:
        licenses[s] = [str(p.relative_to(ROOT)) for p in (CACHE/s).glob("LICENSE*")] or ["unverified"]
    return dict(lineage=name, view=275 if name=="md_ppo_expert" else 259, frequency=10,
                source=[manifest["repositories"][s] for s in sources], license=licenses,
                sha256=sha256_file(path), weight=str(path.relative_to(ROOT)))


def registration():
    protocol = register()
    seen = {native_key(MD,x) for tier in protocol["banks"][MD].values() for x in tier["coordinates"]}
    rows, _ = draw(MD, "base", 9, 71301, seen)
    freeze(DIRECTORY/"development.json", rows)
    paths = [Path(__file__).resolve(), Path(__file__).with_name("metadrive.py").resolve(),
             COPO/"eval/get_policy_function.py", MANIFEST]
    paths += [ROOT/name for name in ("controllers/metadrive/planner_transfer.py",
              "controllers/metadrive/published.py", "controllers/metadrive/macro_dqn.py",
              "experiments/collection/metadrive/feedback.py", "experiments/collection/metadrive/scenes.py",
              "experiments/collection/metadrive/gate_zero.py", "experiments/collection/metadrive/rollout.py",
              "experiments/collection/metadrive/audit_feedback.py", "driving_envs/metadrive/scenario/route_geometry.py")]
    actors = {a:actor(a) for a in MD_H+MD_T}
    weights = [a["sha256"] for a in actors.values() if "sha256" in a]
    if len(weights) != len(set(weights)):
        raise ValueError("Duplicate actor weights")
    return freeze(DIRECTORY/"registration.json", dict(study=sha256_file(OUT/"registration.json"),
        actors=actors, seed=71301, rows=rows,
        code={str(p.relative_to(ROOT)):sha256_file(p) for p in paths},
        criteria="9 empty and dual pairs. >=5 empty crossings 5 m past conflict, zero early empty exits, "
                 ">=5 interactions visible with crash, passage or longitudinal delta>0.1. "
                 "RSS error <1e-12. role-order replay first point, unduplicated missing slots. "
                 "IPPO/CL additionally require braking and lane change development evidence."))


def run(name, rows):
    runtime = initialize_runtime()
    root = DIRECTORY/name
    final = root/"qualification.json"
    if final.exists():
        return read_json(final)
    start = time.perf_counter()
    env = Ramp(name)
    def case(index, label, roles):
        path = root/f"{index}_{label}.json.gz"
        if not path.exists():
            write_json(path, env.run(rows[index],roles))
        result = read_json(path)
        if result["coordinate"] != rows[index] or result["ads"] != name:
            raise ValueError(path)
        return result

    passed = early = interaction = 0
    max_error = 0.
    reversed_delta = 0.
    brake, lane = False, False
    try:
        env.setup()
        for i, row in enumerate(rows):
            empty = case(i, "empty", ())
            both = case(i, "dual", ROLES)
            passed += empty["progress_m"] >= row[1]+5
            early += empty["noncollision_offroad"] and empty["progress_m"] < row[1]+5
            n = min(empty["steps"],both["steps"])
            delta = np.asarray(empty["actions"][:n])-np.asarray(both["actions"][:n])
            visible = any(t is not None for t in both["first_visible"].values())
            interaction += int(visible and max(both["deviations"].values()) <= 2 and (
                both["collision"] or both["progress_m"] >= row[1] or abs(delta[:,1]).max() > 0.1))
            route = env.routes[row[0]].ego
            brake |= bool(np.min(np.asarray(both["actions"])[:,1]) < -0.05 and np.max(delta[:,1]) > 0.1)
            lat = [route.projection(f["ego"][:2],f["ego"][4]).lateral_m for f in both["trace"]]
            lane |= bool(not both["noncollision_offroad"] and not both["collision"] and min(lat) < -3
                         and max(lat) < 2)
            for role in ROLES:
                trajectory = [[f["ego"],f[role]] for f in both["trace"]]
                max_error = max(max_error,abs(both["margins"][role]-recompute(trajectory,route)))
            if i == 0:
                reverse = case(i, "reverse", ROLES[::-1])
                reversed_delta = float(np.max(abs(np.array(reverse["actions"])-np.array(both["actions"]))))
                for role in ROLES:
                    single = case(i, role, (role,))
                    if single["rss"] != single["margins"][role]:
                        raise ValueError("Missing vehicle contaminated RSS")
    finally:
        env.close()
    result = dict(ads=name, versions=runtime, crossings=passed, early=early, interactions=interaction,
                  error=max_error, order_error=reversed_delta, braking=brake, lane=lane,
                  interface_passed=bool(passed>=5 and not early and interaction>=5 and max_error<1e-12
                                        and reversed_delta<1e-12),
                  wall_s=time.perf_counter()-start)
    write_json(final,result)
    return result


if __name__ == "__main__":
    prepare_processes()
    spec = registration()
    with ProcessPoolExecutor(5) as pool:
        jobs = [pool.submit(run,name,spec["rows"]) for name in MD_H+MD_T]
        for future in as_completed(jobs):
            print(future.result(),flush=True)
