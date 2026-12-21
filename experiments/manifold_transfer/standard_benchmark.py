"""Natural domain registration and blind feasibility checks for native rectangular banks."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from experiments.storage import freeze, read_json, sha256_file, write_json

ROOT = Path("results/manifold_transfer/p2_standard_benchmark")
REG = ROOT / "registration.json"
AUDIT = ROOT / "admission_audit.json"
A = ("LVD", "Cut-In", "Cut-Out")
B = ("Merging", "SCP", "LTAP-OD", "Roundabout")
LEVELS = ("wide", "middle", "tight")
N = 150
EMPTY = 9
KINDS = dict(zip(A, ("car_following_braking_onset", "cut_in_onset", "cut_out_rear_gap")))
FIELDS = {
    A[0]: ["ego_speed_mps", "closing_speed_mps", "gap_m", "deceleration_mps2"],
    A[1]: ["ego_speed_mps", "closing_speed_mps", "gap_m", "lateral_duration_s"],
    A[2]: ["ego_speed_mps", "rear_gap_m", "obstacle_distance_m", "lateral_duration_s"],
    B[0]: ["ego_distance_m", "ego_speed_mps", "merge_speed_mps", "arrival_delta_s",
           "passer_behind_m", "passer_gain_mps"],
    **{s: ["ego_distance_m", "ego_speed_mps", "first_speed_mps", "first_offset_s",
           "second_speed_mps", "second_offset_s"] for s in B[1:]},
}
STANDARDS = {
    "LVD": "GB/T 41798—2022 前车制动追尾 / NHTSA Lead Vehicle Decelerating",
    "Cut-In": "GB/T 41798—2022 邻道切入 / NHTSA Lane Change Cut-In",
    "Cut-Out": "GB/T 41798—2022 前车切出露障 / NHTSA Cut-Out Lead Vehicle",
    "Merging": "GB/T 41798 匝道合流 / NHTSA Merging",
    "SCP": "GB/T 41798 无信号交叉口 / NHTSA Straight Crossing Paths",
    "LTAP-OD": "GB/T 41798 无保护左转 / NHTSA Left Turn Across Path / Opposite Direction",
    "Roundabout": "ISO 34502 / NHTSA Roundabout Yielding",
}
HISTORY = {
    "A": dict(rule=["history_idm_mobil", "history_fvdm_lane"],
              optimization=["history_linear_mpc", "history_nonlinear_trajectory"],
              search=["history_uct", "history_beam"], learning=["history_ppo", "history_dqn_native"]),
    "B": dict(planning=["target_linear_mpc", "route_idm_mobil", "route_fvdm_lane", "route_beam"],
              learning=["md_ppo_expert", "copo_inter", "md_sac_hist", "ippo_inter"]),
}
CANDIDATES = {
    "A": dict(rule=["target_idm_mobil", "target_fvdm_lane"],
              optimization=["target_linear_mpc", "target_nonlinear_trajectory"],
              search=["target_uct", "target_beam"],
              learning=["target_ppo", "target_dqn", "continuous_sac", "online_mc_ppo", "social_attention_ddqn"]),
    "B": dict(planning=["cbf_qp", "frenet_lattice", "md_idm_policy", "route_beam", "route_nl_mpc", "route_uct"],
              learning=["ccppo_round", "cl_inter", "md_ppo_hist", "coptidice", "di_drive_macro_dqn"]),
}
SIZES = {"A": 1200, "B": 1000}
DATASETS = dict(zip(A+B, ("highD", "highD", "highD", "exiD", "inD", "inD", "rounD")))


def natural_samples():
    """Use only prepared arrays and metric track tables. Never read a testing outcome."""
    from .naturalistic_exposure import highd, traffic, check_split

    folder = ROOT / "natural"
    path = folder / "observations.npz"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        data, recordings = highd()
        arrays = {s: x for s, x in zip(A, data[:3], strict=True)}
        splits = {"highD": recordings}
        with ThreadPoolExecutor(12) as pool:
            for name, n, keys in (("exiD", 93, ("Merging", "passer")),
                                  ("inD", 33, ("SCP", "LTAP-OD")),
                                  ("rounD", 24, ("Roundabout",))):
                files = sorted((Path("natural_dataset") / name / "data").glob("*_tracks.csv"))
                assert [int(p.name.split("_")[0]) for p in files] == list(range(n))
                series = list(pool.map(traffic, [(name, i) for i in range(n)]))
                for j, key in enumerate(keys):
                    arrays[key] = np.vstack([pair[j] for pair in series])
                ids = np.arange(n)
                splits[name] = check_split(ids, np.choose(np.minimum(ids % 5, 2), [2, 1, 0]))
                print(name, [arrays[k].shape for k in keys], flush=True)
        write_json(folder / "recordings.json", splits)
        np.savez_compressed(path, **arrays)
    with np.load(path) as archive:
        return {k: archive[k] for k in archive}, read_json(folder / "recordings.json")


def factors(scene, arrays):
    if scene == "Cut-Out":
        return [(arrays[scene], [0, 1, 3])]
    parts = [(arrays[scene], [0, 1, 2, 3])]
    if scene in B:
        side = {"Merging": "passer", "LTAP-OD": "SCP"}.get(scene, scene)
        parts.append((arrays[side][:, [0, 1, -2, -1]], [4, 5]))
    return parts


def exposure(scene, pool, bounds, arrays):
    from .naturalistic_exposure import factor, ess
    logs = np.zeros(len(pool))
    overlap = np.ones(len(pool), bool)
    fits = []
    for data, cols in factors(scene, arrays):
        ll, ok, fit = factor(data, bounds[cols], pool[:, cols])
        fits.append(dict(columns=cols, **fit))
        logs += ll
        overlap &= ok
    uniform = None
    if scene == "Cut-Out":
        uniform = 1 / float(np.ptp(bounds[2]))
        logs += np.log(uniform)
    weights = .95 * np.exp(logs - logsumexp(logs)) + .05 / len(pool)
    assert abs(weights.sum()-1) < 1e-12
    return weights, dict(factors=fits, uniform_obstacle_density=uniform,
                         overlap=float(overlap.mean()), ess=ess(weights), fraction=ess(weights)/len(pool),
                         quantiles=np.quantile(weights, [.05, .5, .95, .99]).tolist(),
                         max_share=float(weights.max()), test_ll=sum(f["test_ll"] for f in fits))


def density_audit():
    """Fit on natural recordings alone, for every registered public evaluation design."""
    from experiments.parallel import initialize_worker
    initialize_worker()
    reg = read_json(REG)
    arrays, splits = natural_samples()
    assert splits == reg["recordings"]
    assert sha256_file(ROOT / "natural/observations.npz") == reg["observations"]
    for scene in (*A, B[3], B[1], B[2], B[0]):
        path = ROOT / "natural" / (scene + ".json.gz")
        if path.exists():
            assert read_json(path)["registration"] == sha256_file(REG)
            continue
        audits = {}
        for level, plan in reg["designs"][scene]["levels"].items():
            pool = np.array([row[1:] for row in plan["evaluation"]])
            weights, stats = exposure(scene, pool, np.asarray(plan["bounds"]), arrays)
            audits[level] = dict(stats, weights=weights.tolist())
            print(scene, level, stats["overlap"], stats["ess"], stats["test_ll"], flush=True)
        write_json(path, dict(registration=sha256_file(REG), levels=audits))


def margins_error(recorded, recovered):
    if not np.isfinite([recorded, recovered]).all() or abs(recorded-recovered) >= 1e-12:
        raise ValueError("Invalid native RSS evidence")
    return float(abs(recorded-recovered))


def disjoint(*groups):
    seen = set()
    for group in groups:
        for case in group:
            if case in seen:
                raise ValueError("Repeated physical test case")
            seen.add(case)
    return len(seen)


def rectangle(lib, sources, targets, cells):
    size, scenes = (2, A) if lib == "A" else (3, B)
    for roster in (sources, targets):
        if roster.keys() != HISTORY[lib].keys() or any(len(v) != size for v in roster.values()):
            raise ValueError("Asymmetric source or evaluation roster")
    h, t = (sum(roster.values(), []) for roster in (sources, targets))
    disjoint(h, t)
    if len(cells) != 24 or set(cells) != set(product(t, scenes)):
        raise ValueError("Incomplete rectangle")
    return len(cells)


def rosters(lib, allowed, source):
    size = 2 if lib == "A" else 3
    groups = (HISTORY if source else CANDIDATES)[lib]
    choices = [list(combinations([a for a in ids if a in allowed], size)) for ids in groups.values()]
    for selection in product(*choices):
        yield dict(zip(groups, map(list, selection), strict=True))


def options(lib, results, empty):
    """A common roster must survive every selected domain. A reserve cannot serve both roles."""
    for levels in product(LEVELS, repeat=len(results)):
        selected = {s: results[s][k] for s, k in zip(results, levels, strict=True)}
        h, t = (set(sum(groups[lib].values(), [])) for groups in (HISTORY, CANDIDATES))
        for table in selected.values():
            h &= {a for a, row in table.items() if row["empty_ok"] and
                  (row["stage"] == "empty" or (row["background"] == 0 and 0 < row["hits"] < N))}
            t &= {a for a, row in table.items() if row["empty_ok"] and
                  (row["stage"] == "empty" or (row["background"] == 0 and .015 <= row["hits"]/N <= .22))}
        for sources in rosters(lib, h, True):
            for targets in rosters(lib, t - set(sum(sources.values(), [])), False):
                ids = sum(targets.values(), [])
                rates = [] if empty else [table[a]["hits"]/N for table in selected.values()
                                          for a in ids if table[a]["stage"] != "empty"]
                yield dict(levels=dict(zip(results, levels)), sources=sources, targets=targets,
                           estimated_median=float(np.median(rates)*SIZES[lib]) if rates else None,
                           peak=max(rates, default=0.))


def admit(lib, results, empty):
    def rank(row):
        median = row["estimated_median"] or 0.
        reserve = sum(a in ("route_beam", "ippo_inter") for a in sum(row["sources"].values(), []))
        return (median >= 180, reserve, row["peak"], abs(median-90))
    return min(options(lib, results, empty), key=rank, default=None)

def intervals(scene, arrays, level):
    """Training-recording quantiles inside each route's physical speed and distance envelope."""
    i = LEVELS.index(level)
    train = [x[x[:, 1] == 0, 2:] for x, _ in factors(scene, arrays)]

    def span(j, lo, hi, a, b, part=0):
        x = train[part][:, j]
        x = x[(x >= lo) & (x <= hi)]
        if len(x) < 8:
            raise ValueError((scene, j, part, lo, hi, len(x)))
        return np.quantile(x, [a, b]).round(5).tolist()

    if scene in A:
        speed = span(0, 19, 37, .04+i*.08, .94)
        if scene == A[2]:
            rear = span(1, 10, 85, .03, .95-i*.08)
            duration = span(2, 1.1, 4., .03, .90)
            ordinary = [speed, rear, [155-12*i, 240-15*i], duration]
            pressure = [speed, rear, [82-4*i, 120-5*i], duration]
        else:
            braking = scene == A[0]
            closing = span(1, -4, 13, .02+i*.08, .91+i*.03)
            gap = span(2, 9, 95, .10-.03*i, .96-i*.10)
            event = (span(3, .25, 8., .60+.12*i, .997) if braking
                     else span(3, 1.1, 4.5, .05, .94))
            ordinary = [speed, closing, gap, event]
            pressure = [speed, span(1, 0, 14, .98, .9999), span(2, 3, 40, .001, .09),
                        span(3, .25, 8, .955, .9999) if braking else event]
        return [ordinary, pressure]
    if scene == B[0]:
        common = [span(0, 18, 48, .08, .92), span(1, 6, 18, .03, .75),
                  span(2, 6, 18, .03, .75)]
        passing = [span(0, 12, 32, .04, .94, 1), span(1, 1, 6, .05, .95, 1)]
        return [[*common, span(3, 1.0-.3*i, 5, .05, .95), *passing],
                [*common, span(3, -1, 1, .05, .95), *passing]]
    if scene == B[-1]:
        common = [span(0, 12, 28, .02, .94), span(1, 4, 10, .08, .9),
                  span(2, 4, 10, .15, .96)]
        follower = [span(0, 3, 9, .06, .85, 1), span(1, 1.2, 5.8, .06, .97, 1)]
        return [[*common, span(3, -2.6, -.75+.2*i, .04, .97), *follower],
                [*common, span(3, -.8, .8, .02, .98), *follower]]
    turn = scene == B[2]
    common = [span(0, 19 if turn else 26, 32 if turn else 41, .05, .95),
              span(1, 6 if turn else 8, 10 if turn else 13, .05, .95), span(2, 5, 10, .05, .95)]
    early = span(3, -3., -1.25+.15*i, .05, .95)
    late = span(1, 1.65-.15*i, 3.6, .05, .95, 1)
    second = span(0, 4.5, 8., .05, .95, 1)
    return [[*common, early, second, late],
            [*common, span(3, -.6, .6, .06, .96), second, late],
            [*common, early, second, span(1, -.55, .55, .04, .94, 1)]]


def identity(scene, row):
    if scene in A:
        return tuple(row) if scene == "Cut-In" else tuple(row[1:])
    variant, d, v, u, dt, w, lag = row
    if scene == B[0]:
        from experiments.low_rate.design import MD, native_key, feasible
        return native_key(MD, row) if feasible(MD, row) else None
    if scene == B[3]:
        first, second = round(u*(d/v+dt), 2), round(w*(d/v+lag), 2)
        if 9 <= first and first + 10 <= second <= 36 and u >= w:
            return variant, d, v, first, u, second, w
        return None
    from experiments.low_rate.confirmation_design import junction_key
    kind = ("two_vehicle_unsignalized_intersection" if scene == "SCP"
            else "two_vehicle_unprotected_left_turn")
    key = junction_key(kind, row, stations())
    return None if isinstance(key, str) else key


@lru_cache(None)
def stations():
    from experiments.low_rate.confirmation_design import geometry
    return geometry()


def old_bank(scene):
    cases = set()
    for split in ("history", "target"):
        path = Path("results/k_shot_adaptation/candidates") / split / KINDS[scene] / "manifest.json"
        for rec in read_json(path)["records"]:
            old = rec["scenario"]
            row = [old["categories"].get("side"), *(old["parameters"][k] for k in FIELDS[scene])]
            cases.add(identity(scene, row))
    return cases


def draw(scene, strata, pressure, seed, n, seen):
    rng = np.random.default_rng(seed)
    rows = []
    for j in range(n):
        group = 0 if j >= round(n*pressure) else 1 + j % (len(strata)-1)
        lo, hi = np.asarray(strata[group]).T
        variant = (("left", "right")[j % 2] if scene == A[1] else
                   j % {B[0]: 3, B[3]: 2}.get(scene, 1))
        for _ in range(5000):
            row = [variant, *rng.uniform(lo, hi).round(5).tolist()]
            key = identity(scene, row)
            if key is not None and key not in seen:
                seen.add(key)
                rows.append(row)
                break
        else:
            raise ValueError((scene, group, strata[group], "no feasible route"))
    rng.shuffle(rows)
    return rows


def registration():
    from . import platform_b_expand as platform
    from .standard_benchmark_collect import EXTRA
    from experiments.parallel import initialize_worker

    initialize_worker()
    platform.paths()
    versions = platform.runtime()
    arrays, splits = natural_samples()
    designs = {}
    for index, scene in enumerate(A+B):
        seen = old_bank(scene) if scene in A else set()
        n_old = len(seen)
        n = SIZES["A" if scene in A else "B"]
        plans = {}
        for j, level in enumerate(LEVELS):
            strata = intervals(scene, arrays, level)
            pressure = (.07, .13, .20)[j]
            seed = 35000 + index*100 + j*10
            limits = np.asarray(strata)
            bounds = np.column_stack((limits[:, :, 0].min(0), limits[:, :, 1].max(0)))
            pools = {stage: draw(scene, strata, pressure, seed+k, count, seen)
                     for k, (stage, count) in enumerate((("screen", N), ("history", 600), ("evaluation", n)))}
            plans[level] = dict(strata=strata, bounds=bounds.tolist(), pressure=pressure, seed=seed, **pools)
        assert len(seen) == n_old + 3*(N+600+n)
        designs[scene] = dict(fields=FIELDS[scene], data=DATASETS[scene], reference=STANDARDS[scene],
                              levels=plans, old_count=n_old, overlap=0)
        print("designed", scene, n_old, flush=True)
    return freeze(REG, dict(
        versions=versions, history=HISTORY, candidates=CANDIDATES, routes={**platform.ROUTE, **EXTRA},
        designs=designs, recordings=splits, observations=sha256_file(ROOT / "natural/observations.npz"),
        standards_scope="functional analogues, no homologation claim", workers=dict(A=14, B=12),
        seeds=[11, 23, 37, 53, 71], budget=180, prefix=[20, 5], beta=.5,
        mapping="highD onset, exiD converging rays and adjacent passer, inD crossing rays and opposing "
                "midpoint, rounD transverse rays for entering and circulating vehicles. Kinematic proxies. "
                "Cut-Out obstacle distance independent uniform over registered bounds in exposure.",
        population="uniform in train-quantile boxes, reject invalid native geometry and duplicates, "
                   "pressure fraction by tier, split pressure equally across two crossing roles",
        screening=dict(
            n=N, empty_first=EMPTY, allowed=[.015, .22], order=["empty A", "empty B", *A, *B],
            empty_rule="zero off-road exits before first conflict plus 5 m on B, zero departures on A",
            evidence="only native trajectories and counts, never method scores; no background impacts, "
                     "each selected source must have 1..149 collisions; at least 3 and at most 33 for targets",
            selection="joint enumeration over levels and rosters; prefer median projected count <180, "
                      "then fewest reserve sources, smallest peak rate, median nearest 90, registration order. "
                      "Stop if no common rectangle. Recheck observed median before replay.",
            roundabout="two circulating cars on a common route. Single leading car only on failure "
                       "of background contact or event rate gate; same ego and first car, drop final pair.",
            maps=["SrS", "SX", "SX", "O"], new_physical_calls_in_selection=0)))


if __name__ == "__main__":
    import sys
    from .standard_benchmark_collect import screen

    {"register": registration, "screen": screen, "density": density_audit}[sys.argv[1]]()

