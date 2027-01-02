"""Public P3-3 designs. No simulator, controller or response archive is opened."""
from itertools import combinations
import math

import numpy as np
from scipy.stats import qmc

from . import COUNTS, digest

SCENES = {"H1": "coupled_highway_3v", "H2": "coupled_intersection_3v"}
HISTORY = ("target_linear_mpc", "md_ppo_expert", "copo_inter", "md_sac_hist")
TARGETS = ("ccppo_round", "cl_inter", "md_ppo_hist", "di_drive_macro_dqn",
           "coptidice", "frenet_lattice", "cbf_qp", "md_idm_policy")
NAMES = dict(zip(HISTORY + TARGETS, (
    "Route-MPC (Hist)", "PPO-Expert (Hist)", "CoPO (Hist)", "SAC-MD (Hist)",
    "CCPPO", "CL-PPO", "PPO-MD", "Macro-DQN", "COptiDICE", "Frenet-Lattice", "CBF-QP", "IDM-MD")))
FIELDS = {
    "H1": ("side ego_speed_mps lead_gap_m lead_speed_mps lead_brake_delay_s cutin_gap_m "
           "cutin_speed_mps cutin_delay_s cutin_duration_s flank_behind_m flank_speed_mps "
           "flank_brake_phase_s").split(),
    "H2": ["route_variant", "ego_distance_m", "ego_speed_mps",
           *(f"v{i}_{field}" for i in (1, 2, 3) for field in ("speed_mps", "offset_s", "accel_phase_s"))],
}
BOUNDS = {
    "H1": [(0, 1), (10, 18), (14, 32), (7, 15), (1, 4.5), (10, 34), (7, 16),
           (.5, 4), (1.5, 3.5), (6, 26), (10, 19), (1.5, 5.5)],
    "H2": [(0, 1), (18, 40), (6, 12), (5, 11), (-2.2, 2.2), (.5, 4),
           (5, 11), (-2.2, 2.2), (.5, 4), (5, 10), (-2.5, 2.5), (.5, 4)],
}
BOUNDS_BY_LEVEL = {
    "base": BOUNDS,
    "tight": {
        "H1": [(0, 1), (10, 18), (23, 49), (8, 16), (2, 5.7), (19, 49), (8, 17),
               (1, 4.8), (1.5, 3.5), (10, 32), (10, 19), (1.5, 5.5)],
        # Keep a near-synchronous first crosser possible. Slower approaches
        # leave room upstream for the two later arrivals on the finite SX map.
        "H2": [(0, 1), (22, 46), (6, 12), (4, 8), (-.5, 7.5), (.5, 4),
               (4, 8), (1.7, 7.5), (.5, 4), (4, 8), (1.7, 7.5), (.5, 4)],
    },
}
SEED_OFFSET = {"base": 0, "tight": 1000}
SEEDS = {"H1": 93001, "H2": 93002}
# Seed 19, SX, 101 samples/lane. (ego, actor) stations in fixed insertion order.
STATIONS = (
    ((91.2606430053711, 55.5), (94.7606430053711, 52.), (90.14573311424303, 59.86923366405157)),
    ((94.30598374104356, 46.45558913043918), (90.67770857191222, 62.66631417426372),
     (86.41629591341506, 61.04441086956081)),
)


def design_key(scene, row, *, level=None):
    # Native rollouts identify physical coordinates independently of the pool.
    # Pool producers and readers additionally require the selected box.
    boxes = BOUNDS_BY_LEVEL.values() if level is None else (BOUNDS_BY_LEVEL[level],)
    if len(row) != 12 or row[0] not in (0, 1) or not any(
            all(lo <= x <= hi for x, (lo, hi) in zip(row, box[scene])) for box in boxes):
        raise ValueError("Invalid P3-3 parameters")
    return digest([scene, *[round(float(x) * 10000) for x in row]])


def placements(scene, row):
    if scene == "H1":
        return [(35., row[1]), (35 + row[2], row[3]), (35 + row[5], row[6]), (35 - row[9], row[10])]
    stations = STATIONS[row[0]]
    start = min(s for s, _ in stations) - row[1]
    return [(start, row[2]), *((t - row[i] * ((s - start) / row[2] + row[i + 1]), row[i])
                              for (s, t), i in zip(stations, (3, 6, 9)))]


def _sx_xy(variant, s):
    # Metres relative to the west approach, with the turning actor in lane 2.
    left, right, opposite = s
    theta = np.clip((s[2 - variant] - 35) / 27.5, 0, np.pi / 2)
    turn_x = 27.5 * np.sin(theta)
    turn_y = 27.5 * (1 - np.cos(theta)) + np.maximum(0, s[2 - variant] - 35 - 27.5*np.pi/2)
    approach = np.maximum(0, 35 - s[2 - variant])
    return np.array([
        [np.full_like(left, 17), 62.5 - left],
        [27.5 - turn_y, -10 + turn_x - approach] if variant else [np.full_like(right, 20.5), right - 45],
        [72.5 - opposite, np.full_like(opposite, 10.5)] if variant else
        [37.5 - turn_x + approach, 17.5 - turn_y],
    ])


def feasible(scene, row):
    """Conservative traffic-only filter. Native frame zero and all contacts are checked separately."""
    if scene == "H1":
        # Three parallel lanes (3.5 m pitch, width 1.852 m), ego/lead gap >=14 m.
        # Reserve room for the merge even under the lead's full braking profile.
        t = row[7] + np.linspace(.15, 1, 12) * row[8]
        z = np.clip((t - row[4]) / 2, 0, 1)
        loss = .65 * row[3] * (2*z**3 - z**4 + np.maximum(0, t - row[4] - 2))
        gap = row[2] - row[5] + (row[3] - row[6])*t - loss
        return bool(gap.min() > 10 or gap.max() < -10)

    v = row[0]
    starts = np.array(placements(scene, row)[1:])
    station, speed = starts.T
    if (station < 0).any() or station[2-v] > 35 or (station > np.array(STATIONS[v])[:, 1]-6).any():
        return False
    # Reject intersecting background sweeps before looking at any ADS. The 6.5 m
    # exclusion exceeds the 4.88 m combined circumradii plus tracking slack.
    t = np.arange(151)/10
    phase = np.clip(t - np.array(row[5::3])[:, None], 0, 2)
    travel = speed[:, None]*t - .6*(phase - np.sin(np.pi*phase)/np.pi)
    xy = _sx_xy(v, station[:, None] + travel)
    # The two straight crossers have opposite, parallel lanes at 3.5 m pitch.
    separation = xy - np.roll(xy, 1, axis=0)
    if np.min(np.sum(separation[[0, 2] if not v else [0, 1, 2]]**2, axis=1)) <= 6.5**2:
        return False
    ego = [placements(scene, row)[0][0]-74.2606430053711, 7]
    return bool(np.min(np.linalg.norm(xy[:, :, 0] - ego, axis=1)) > 6)


def sample(scene, count, seed, excluded=(), *, level="base"):
    """Scrambled Sobol, preserving prefix order even on rejection."""
    if any(not isinstance(x, (int, np.integer)) or x < 0 for x in (seed, count)):
        raise ValueError("Expected a nonnegative integer seed and count")
    engine = qmc.Sobol(d=12, scramble=True, seed=int(seed))
    seen, rows = set(excluded), []
    low, high = np.array(BOUNDS_BY_LEVEL[level][scene]).T
    while len(rows) < count:
        if engine.num_generated > max(65536, 1000*count):
            raise ValueError("Insufficient feasible designs")
        batch = engine.random_base2(9 if not engine.num_generated else engine.num_generated.bit_length()-1)
        for point in low + (high-low)*batch:
            row = [int(point[0] >= .5), *np.round(point[1:], 4).tolist()]
            if feasible(scene, row):
                key = design_key(scene, row, level=level)
                if key not in seen:
                    seen.add(key)
                    rows.append(row)
                    if len(rows) == count:
                        break
    return rows


def initial_clearance(scene, rows):
    """Batch SAT check on straight spawn segments with the pinned default vehicle dimensions."""
    from experiments.collection.metadrive.feedback import minimum_envelope_clearance
    states = np.zeros((len(rows), 4, 7))
    states[:, :, 5:] = (4.515, 1.852)
    for i, row in enumerate(rows):
        station = np.array([s for s, _ in placements(scene, row)])
        if scene == "H1":
            side = 3.5 if row[0] == 0 else -3.5
            states[i, :, 0] = station
            states[i, :, 1] = (0, 0, side, -side)
        else:
            states[i, 0, :2] = (station[0]-74.2606430053711, 7)
            states[i, 1:, :2] = _sx_xy(row[0], station[1:])
            states[i, 1:, 4] = (-math.pi/2, math.pi/2, math.pi)
    return min(minimum_envelope_clearance(states[:, [a, b]]) for a, b in combinations(range(4), 2))


def verify_disjoint_pools(scene, screen, history, target, *, level="base"):
    seen, report = set(), {}
    for name, rows in zip(COUNTS, (screen, history, target)):
        keys = [design_key(scene, row, level=level) for row in rows]
        if len(set(keys)) != len(keys) or seen.intersection(keys):
            raise ValueError(f"Duplicate or overlapping {name} design")
        seen.update(keys)
        clearance = initial_clearance(scene, rows) if len(rows) else None
        if clearance is not None and not clearance > .6:
            raise ValueError("Insufficient frame-zero clearance")
        report[name] = dict(count=len(rows), sha256=digest(rows), min_clearance0_m=clearance)
    identity = [scene, screen, history, target]
    if level == "base":
        return dict(pools=report, sha256=digest(identity))
    return dict(level=level, pools=report, sha256=digest([level, *identity]))


def generate_pools(scene, screen=COUNTS["screen"], history=COUNTS["history"],
                   target=COUNTS["target"], *, level="base"):
    pools, used = {}, set()
    for i, (name, count) in enumerate(zip(COUNTS, (screen, history, target))):
        pools[name] = sample(scene, count, SEEDS[scene]+SEED_OFFSET[level]+100*i, used, level=level)
        used.update(design_key(scene, r) for r in pools[name])
    verify_disjoint_pools(scene, **pools, level=level)
    return pools
