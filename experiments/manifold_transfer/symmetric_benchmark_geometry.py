"""Reject initial overlaps on the native curved road before executing a policy.

Keep all accepted rows in their original slots. Extend the same PRNG stream for
the same split, stratum and route as each rejected row. No policy is loaded.
"""
import atexit
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

from experiments.parallel import prepare_processes
from experiments.storage import freeze, read_json, sha256_file

from .standard_benchmark_collect import start_worker
from .symmetric_benchmark import REG, ROOT, B, first, identity, old_keys

GEOMETRY = ROOT / "spawn_clearance.json.gz"
SCENE = B[-1]


def initialize():
    global env, routes
    start_worker("B")
    from metadrive import MetaDriveEnv

    from experiments.collection.metadrive.gate_zero import SEED, road_config
    from experiments.collection.metadrive.scenes import HORIZON, conflict_routes
    config = road_config("O", HORIZON)
    config["random_spawn_lane_index"] = False
    env = MetaDriveEnv(config)
    env.reset(seed=SEED)
    atexit.register(env.close)
    routes = [conflict_routes(env, "roundabout_yield", k) for k in range(2)]


def clearance(row):
    from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle

    from experiments.collection.metadrive.feedback import minimum_envelope_clearance
    from experiments.collection.metadrive.gate_zero import SEED
    from experiments.collection.metadrive.rollout import vehicle_state
    from experiments.collection.metadrive.scenes import spawn_on_route
    variant, d, v, u, dt, w, lag = row
    pair = routes[variant]
    ego = spawn_on_route(env, pair.ego, pair.ego_conflict_m-d, v)
    env.config["agent_configs"]["default_agent"].update(ego)
    env.reset(seed=SEED)
    cars = [env.agent]
    for speed, offset in ((u, dt), (w, lag)):
        distance = round(speed*(d/v+offset), 2)
        cfg = spawn_on_route(env, pair.traffic, pair.traffic_conflict_m-distance, speed)
        cfg.update(navigation_module=None)
        cars.append(env.engine.spawn_object(TrafficDefaultVehicle, vehicle_config=cfg))
    states = list(map(vehicle_state, cars))
    gaps = [minimum_envelope_clearance([[a, b]]) for a, b in combinations(states, 2)]
    env.engine.clear_objects([car.id for car in cars[1:]])
    return gaps


def continuation(plan, stage, seed):
    """Reproduce the exact rejection draws and the final shuffle in first.draw."""
    rows = plan[stage]
    rng = np.random.default_rng(seed)
    shuffled = []
    for j in range(len(rows)):
        group = int(j < round(len(rows)*plan["pressure"]))
        lo, hi = np.array(plan["strata"][group]).T
        while True:
            row = [j % 2, *rng.uniform(lo, hi).round(5).tolist()]
            if identity(SCENE, row) is not None:
                shuffled.append((row, group))
                break
    rng.shuffle(shuffled)
    assert [row for row, _ in shuffled] == rows
    return rng, [g for _, g in shuffled]


def audit():
    reg = read_json(REG)
    levels = reg["designs"][SCENE]["levels"]
    stages = ("screen", "history", "evaluation")
    seen = {key[:5] for key in old_keys(SCENE, read_json(first.REG))}
    seen.update(identity(SCENE, r)[:5] for plan in levels.values() for stage in stages for r in plan[stage])
    prepare_processes()
    receipt = dict(registration=sha256_file(REG), pairs=["ego/first", "ego/second", "first/second"],
                   protocol="Native time-zero orientation and envelope, all gaps strictly positive. "
                            "Continue each split's original generator after shuffle, same stratum and route.",
                   changes=[], gaps={})
    with ProcessPoolExecutor(12, initializer=initialize) as pool:
        for level, plan in levels.items():
            receipt["gaps"][level] = {}
            for k, stage in enumerate(stages):
                rows = plan[stage]
                rng, groups = continuation(plan, stage, plan["seed"]+k)
                gaps = list(pool.map(clearance, rows, chunksize=4))
                receipt["gaps"][level][stage] = gaps
                for i, values in enumerate(gaps):
                    if min(values) > 0:
                        continue
                    group = groups[i]
                    lo, hi = np.array(plan["strata"][group]).T
                    rejected = [dict(row=rows[i], gaps=values)]
                    while True:
                        row = [rows[i][0], *rng.uniform(lo, hi).round(5).tolist()]
                        key = identity(SCENE, row)
                        if key is None or key[:5] in seen:
                            continue
                        seen.add(key[:5])
                        new = pool.submit(clearance, row).result()
                        if min(new) > 0:
                            break
                        rejected.append(dict(row=row, gaps=new))
                    gaps[i] = new
                    receipt["changes"].append(dict(level=level, stage=stage, index=i,
                                                   stratum=group, rejected=rejected, replacement=row))
                    print("reject", level, stage, i, values, flush=True)
                print(level, stage, len(rows), np.min(gaps), flush=True)
    freeze(GEOMETRY, receipt)


if __name__ == "__main__":
    audit()
