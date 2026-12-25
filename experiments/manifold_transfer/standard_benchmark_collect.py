"""Isolated native executions for the pre-registered blind admission panel."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from time import perf_counter

import numpy as np

from experiments.parallel import initialize_worker
from experiments.storage import read_json, sha256_file, write_json

from .standard_benchmark import (
    AUDIT,
    CANDIDATES,
    EMPTY,
    FIELDS,
    HISTORY,
    KINDS,
    LEVELS,
    REG,
    ROOT,
    A,
    B,
    admit,
    margins_error,
)

EXTRA = {
    "route_nl_mpc": dict(desired_speed_mps=15., headway_s=1.4, horizon_s=2, effort_weight=.12),
    "route_uct": dict(desired_speed_mps=15., horizon_steps=5, iterations=96, exploration=1.15),
}


def start_worker(lib):
    initialize_worker()
    if lib == "B":
        from . import platform_b_expand as platform
        platform.paths()
        platform.runtime()


def highway(scene, profile, row, empty, bounds):
    from highway_env.envs.common.abstract import AbstractEnv

    from driving_envs.highway.collision_env import CollisionWorld, default_lane_centers
    from experiments.collection.interactive.highway_scenes import load_highway_ads
    from experiments.protocol import episode_duration
    from experiments.rss import frame_margin, trajectory_margin
    from experiments.schema import Scenario

    class World(CollisionWorld):
        # Validate against this independent domain, leaving the sealed global bounds unchanged.
        def __init__(self, scenario):
            self.scenario = scenario
            self.environment_seed = 81001
            self.duration_s = episode_duration(scenario.kind)
            self.lane_centers = default_lane_centers(scenario.kind)
            AbstractEnv.__init__(self, config=None, render_mode=None)

        def _create_traffic(self):
            if not empty:
                super()._create_traffic()

    assert all(lo <= x <= hi for x, (lo, hi) in zip(row[1:], bounds, strict=True))
    scenario = Scenario(scene, KINDS[scene], dict(zip(FIELDS[scene], row[1:], strict=True)),
                        {"side": row[0]} if scene == "Cut-In" else {})
    policy = load_highway_ads(profile)
    world = World(scenario)
    try:
        world.reset(seed=81001)
        while not world.terminal:
            world.advance(policy.act(world.visible_world()))
        trace = world.trace
        assert len(trace) == world.decisions*4+1
        collision = bool(world.ego.crashed)
        assert collision == any(f["collision"] for f in trace)
        contacts = {k: getattr(a, "_crash_partner", None) for k, a in world.actors.items() if a.crashed}
        bg = any(k != "ego" and v != "ego" for k, v in contacts.items())
        rss, error = None, 0.
        if not empty:
            rss = trajectory_margin(trace)["minimum_margin"]
            error = margins_error(rss, min(frame_margin(f)["margin"] for f in trace))
        return dict(ads=profile, collision=collision, background_contact=bg, contacts=contacts,
                    offroad="road_departure" in world.violations, seconds=world.tick/20,
                    rss=rss, error=error, trace=trace)
    finally:
        world.close()


def drive(scene, profile, row, empty, single):
    from metadrive import MetaDriveEnv

    from experiments.collection.metadrive.gate_zero import road_config
    from experiments.collection.metadrive.scenes import HORIZON
    from experiments.low_rate.junction_conflicts import Junction
    from experiments.low_rate.metadrive import PLANNER_ID, ROLES, NeighborsMPC, Ramp
    from experiments.low_rate.planner_checks import RoutePlanner
    from experiments.low_rate.route_checks import CROSS, LEFT
    from experiments.low_rate.route_checks import ROLES as JUNCTION_ROLES

    from . import platform_b_expand as platform

    class NewRouteDriver(platform.RouteDriver):
        def __init__(self, env):
            from controllers.highway.decision_interface import DecisionInterface
            from controllers.highway.optimization import OptimizationController
            from controllers.highway.search import SearchController

            NeighborsMPC.__init__(self, env)
            if profile == "route_uct":
                algorithm = SearchController("uct", EXTRA[profile])
            else:
                algorithm = OptimizationController("nonlinear_trajectory", EXTRA[profile])
            self.driver = DecisionInterface(algorithm)
            self.lanes = (0., 3.5, 7.) if scene == B[0] else (-7., -3.5, 0.)

    class Native(Junction):
        def __init__(self):
            self.kind = dict(zip(B, (None, CROSS, LEFT, "roundabout_yield")))[scene]
            self.profile = profile
            self.vehicles, self.routes, self.pairs = {}, {}, set()
            config = road_config(dict(zip(B, ("SrS", "SX", "SX", "O")))[scene], HORIZON,
                                 profile == "md_ppo_expert")
            config["random_spawn_lane_index"] = False
            if profile in (PLANNER_ID, *platform.ROUTE, *EXTRA, "cbf_qp", "frenet_lattice"):
                config["vehicle_config"]["lidar"]["num_others"] = 2
            self.env = MetaDriveEnv(config)

        def setup(self):
            return Ramp.setup(self) if scene == B[0] else super().setup()

        def make_policy(self):
            if profile in EXTRA:
                driver = NewRouteDriver(self.env)
            elif profile in platform.ROUTE:
                driver = platform.RouteDriver(self.env, profile, self.kind)
            elif profile in ("cbf_qp", "frenet_lattice"):
                lanes = (0., 3.5, 7.) if scene == B[0] else (-7., -3.5, 0.)
                driver = RoutePlanner(self.env, profile, lanes)
            else:
                return super().make_policy()
            return lambda obs, tick: driver.act(self.env.agent, tick, obs), driver

    sim = Native()
    try:
        if scene == B[-1]:
            roles = ("circulating",) if single else ("circulating", "following")
            result, route = roundabout(sim, row, () if empty else roles)
        elif scene == B[0]:
            roles = ROLES
            result = Ramp.run(sim, row, () if empty else roles)
            route = sim.routes[row[0]].ego
        else:
            roles = JUNCTION_ROLES[sim.kind]
            result = sim.run(row, () if empty else roles)
            route = sim.routes[row[0]][0]
        assert not empty or not result["collision"]
        error = 0.
        if empty:
            result.update(rss=None, margins={})
        else:
            for k in roles:
                recovered = platform.recompute([[f["ego"], f[k]] for f in result["trace"]], route)
                error = max(error, margins_error(result["margins"][k], recovered))
            assert result["rss"] == min(result["margins"].values())
        result.update(error=error, offroad=result["noncollision_offroad"] and result["progress_m"] < row[1]+5)
        return result
    finally:
        sim.close()


def roundabout(sim, row, roles):
    from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle

    from experiments.collection.metadrive.feedback import minimum_envelope_clearance, rss_margin
    from experiments.collection.metadrive.gate_zero import SEED
    from experiments.collection.metadrive.rollout import EVENTS, traffic_action, vehicle_state
    from experiments.collection.metadrive.scenes import HORIZON, conflict_routes, spawn_on_route
    from experiments.low_rate.junction_conflicts import classify

    sim.setup()
    env = sim.env
    variant, d, v, *traffic = row
    pair = conflict_routes(env, "roundabout_yield", variant)
    start = pair.ego_conflict_m - d
    spawn = spawn_on_route(env, pair.ego, start, v)
    env.config["agent_configs"]["default_agent"].update(spawn)
    env.reset(seed=SEED)
    ego = env.agent
    assert tuple(ego.config["spawn_lane_index"]) == spawn["spawn_lane_index"]
    speeds = {}
    for j, role in enumerate(roles):
        speed, lag = traffic[2*j:2*j+2]
        distance = round(speed * (d/v+lag), 2)
        cfg = spawn_on_route(env, pair.traffic, pair.traffic_conflict_m-distance, speed)
        cfg.update(navigation_module=None)
        sim.vehicles[role] = env.engine.spawn_object(TrafficDefaultVehicle, vehicle_config=cfg)
        speeds[role] = speed
    cars = {"ego": ego, **sim.vehicles}
    sim.nodes = {car.chassis.node(): k for k, car in cars.items()}
    sensor = env.observations["default_agent"]
    obs = sensor.observe(ego)
    policy, detail = sim.make_policy()

    def frame():
        return {role: np.asarray(vehicle_state(car), float).tolist() for role, car in cars.items()}

    trace, actions, contacts, events = [frame()], [], [], []
    for i, a in enumerate(cars):
        for b in list(cars)[i+1:]:
            assert minimum_envelope_clearance([[trace[0][a], trace[0][b]]]) > 0
    physics = env.engine.physics_world.dynamic_world
    for tick in range(HORIZON):
        sim.pairs.clear()
        action = np.clip(np.asarray(policy(obs, tick), float), -1, 1)
        assert action.shape == (2,) and np.isfinite(action).all()
        for k, car in sim.vehicles.items():
            car.before_step(traffic_action(car, pair.traffic, speeds[k]))
        obs, _, done, limit, info = env.step(action)
        for car in sim.vehicles.values():
            car.after_step()
        for node in sim.nodes:
            for entry in physics.contactTest(node, True).getContacts():
                a, b = entry.getNode0(), entry.getNode1()
                if a in sim.nodes and b in sim.nodes:
                    sim.pairs.add(tuple(sorted((sim.nodes[a], sim.nodes[b]))))
        hits, background = classify(sim.pairs, roles)
        assert bool(hits) == bool(info["crash_vehicle"])
        if sim.pairs:
            contacts.append([tick+1, hits, background])
        flags = [k for k in EVENTS if info.get(k, False)]
        if flags:
            events.append([tick+1, flags])
        trace.append(frame())
        actions.append(action.tolist())
        if done or limit:
            break
    margins = {k: rss_margin([(f["ego"], f[k]) for f in trace], pair.ego) for k in roles}
    collision = any(hits for _, hits, _ in contacts)
    offroad = any("out_of_road" in flags for _, flags in events)
    return dict(ads=sim.profile, collision=collision, contacts=contacts, events=events,
                background_contact=any(bg for _, _, bg in contacts),
                noncollision_offroad=offroad and not collision,
                progress_m=float(pair.ego.projection(ego.position, ego.heading_theta).s_m-start),
                rss=min(margins.values(), default=None), margins=margins, actions=actions,
                seconds=len(actions)/10, trace=trace), pair.ego


def execute(job, *, root):
    """Read or collect a single native trial under the requesting panel's root."""
    token, scene, level, profile, stage, i, row, bounds, single = job
    mode = "single" if single else "native"
    path = root / mode / stage / scene / level / profile / f"{i:06d}.json.gz"
    if not path.exists():
        start = perf_counter()
        empty = stage == "empty"
        if scene in A:
            record = highway(scene, profile, row, empty, bounds)
        else:
            record = drive(scene, profile, row, empty, single)
        record.update(wall_s=perf_counter() - start, row=row, registration=token)
        write_json(path, record)
    record = read_json(path)
    assert record["registration"] == token and record["row"] == row and record["ads"] == profile
    assert 0 <= record["error"] < 1e-12 and record["wall_s"] > 0
    if stage != "empty":
        assert np.isfinite(record["rss"])
    fields = ("collision", "background_contact", "offroad", "wall_s", "seconds", "error", "rss")
    summary = {key: record[key] for key in fields}
    if stage == "evaluation":
        from experiments.low_rate.confirmation_evaluation import quality

        record["steps"] = len(record["trace"]) - 1
        summary["quality"] = quality(record, "highway" if scene in A else "metadrive")
    return dict(summary, sha256=sha256_file(path))


def panel(pool, registration, token, scene, prior=None, single=False):
    lib = "A" if scene in A else "B"
    names = list(dict.fromkeys(a for group in (HISTORY, CANDIDATES) for ids in group[lib].values() for a in ids))
    stage = "empty" if prior is None else "screen"
    table = {k: {} for k in LEVELS}
    tasks = []
    mode = "single" if single else "native"
    for level in LEVELS:
        plan = registration["designs"][scene]["levels"][level]
        for name in names:
            if prior and not prior[level][name]["empty_ok"]:
                table[level][name] = prior[level][name]
                continue
            rows = plan["screen"][:EMPTY if prior is None else None]
            for i, row in enumerate(rows):
                tasks.append((token, scene, level, name, stage, i, row[:5] if single else row,
                              plan["bounds"], single))
    records = {}
    results = pool.map(partial(execute, root=ROOT), tasks)
    for n, (spec, value) in enumerate(zip(tasks, results, strict=True), 1):
        level, name = spec[2:4]
        records.setdefault((level, name), []).append(value)
        if n % 100 == 0:
            print(stage, scene, n, len(tasks), flush=True)
    for (level, name), group in records.items():
        early = sum(int(r["offroad"]) for r in group) if prior is None else prior[level][name]["early"]
        table[level][name] = dict(early=early, empty_ok=early == 0, n=len(group), stage=stage,
                                  hits=sum(int(r["collision"]) for r in group),
                                  background=sum(int(r["background_contact"]) for r in group),
                                  error=max(r["error"] for r in group), seconds=sum(r["wall_s"] for r in group))
    write_json(ROOT / mode / stage / scene / "panel.json.gz",
               {k: {a: r for (level, a), r in records.items() if level == k} for k in LEVELS})
    print(scene, stage, "complete", flush=True)
    return table


def screen():
    registration = read_json(REG)
    token = sha256_file(REG)
    result = dict(registration=token, empty={}, screen={}, selected={}, stages=[], stopped=False,
                  new_physical_calls=0, max_error=0., background_contacts=0, method_scores_read=0)

    def commit(scene, table, stage):
        lib = "A" if scene in A else "B"
        if stage == "single":
            result["dual_roundabout"] = result["screen"][scene]
            stage = "screen"
        result[stage][scene] = table
        rows = [r for rows in table.values() for r in rows.values() if r["stage"] == stage]
        calls = sum(r["n"] for r in rows)
        result["new_physical_calls"] += calls
        result["max_error"] = max([result["max_error"], *(r["error"] for r in rows)])
        result["background_contacts"] += sum(r["background"] for r in rows)
        active = {s: result["screen"].get(s, v) for s, v in result["empty"].items()
                  if (s in A) == (lib == "A")}
        # Empty-only cells constrain eligibility but carry no inferred traffic counts.
        status = admit(lib, active, stage == "empty")
        result["stages"].append(dict(scene=scene, stage=stage, calls=calls, feasible=status is not None))
        if status is None:
            if (scene == B[-1] and stage == "screen" and "dual_roundabout" not in result):
                return "retry"
            result.update(stopped=True, reason=f"{lib} {scene} {stage}: no common symmetric roster")
        elif stage == "screen" and all(s in result["screen"] for s in active):
            result["selected"][lib] = status
        write_json(AUDIT, result)
        return "stop" if result["stopped"] else "continue"

    for stage in ("empty", "screen"):
        for lib, scenes in (("A", A), ("B", B)):
            with ProcessPoolExecutor(registration["workers"][lib], initializer=start_worker,
                                     initargs=(lib,)) as pool:
                for scene in scenes:
                    prior = result["empty"].get(scene)
                    table = panel(pool, registration, token, scene, prior)
                    action = commit(scene, table, stage)
                    if action == "retry":
                        action = commit(scene, panel(pool, registration, token, scene, prior, True), "single")
                    if action == "stop":
                        print(result["reason"], flush=True)
                        return result
    return result

