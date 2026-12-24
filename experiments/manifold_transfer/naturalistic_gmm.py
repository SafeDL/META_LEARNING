"""Recording-isolated joint models and naturalistic MetaDrive pilot.

Run fit and report with the data interpreter, empty, register and pilot with
the pinned MetaDrive interpreter. All stages use the repository root.
"""
import gzip
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from experiments.source_registration import source_contract_matches
from experiments.storage import freeze, read_json, sha256_file, write_json

BASE = Path("results/manifold_transfer")
NATURAL = BASE / "standard_benchmark/natural"
OUT = BASE / "naturalistic_gmm"
MODELS = OUT / "gmm_models.json.gz"
AUDIT = OUT / "empty_road_audit.json"
REG = OUT / "pilot_registration.json"
SUMMARY = OUT / "pilot_summary.json"
REPORT = OUT / "pilot_report.md"
DATA = Path("natural_dataset")
SCENES = ("highD_LVD", "highD_CutIn", "exiD_Merging", "inD_SCP", "inD_LTAP", "rounD_Roundabout")
LVD, CUT, MERGE, SCP, LEFT, ROUND = SCENES
SPLITS = ("train", "val", "test")
RECORDINGS = {"highD": (60, 9), "exiD": (93, 19), "inD": (33, 7), "rounD": (24, 5)}
COMPONENTS = (1, 2, 4, 8, 12)
REG_COVAR = .05 ** 2
N = 150
WORKERS = 12
ADS = {
    "target_linear_mpc": "Route-MPC (Hist)", "route_idm_mobil": "Route-IDM-MOBIL (Hist)",
    "route_fvdm_lane": "Route-FVDM (Hist)", "md_ppo_expert": "PPO-Expert (Hist)",
    "copo_inter": "CoPO (Hist)", "ippo_inter": "IPPO (Hist)",
    "cbf_qp": "CBF-QP", "frenet_lattice": "Frenet-Lattice", "md_idm_policy": "IDM-MD",
    "coptidice": "COptiDICE", "di_drive_macro_dqn": "Macro-DQN", "ccppo_round": "CCPPO",
    "cl_inter": "CL-PPO", "md_ppo_hist": "PPO-MD",
}
FIELDS = {
    LVD: ("u_speed", "THW_lead", "rel_closing_lead", "decel_mps2", "THW_adj_signed", "rel_dv_adj"),
    CUT: ("u_speed", "THW_cutin", "rel_closing_cutin", "lateral_duration_s", "THW_opp_signed", "rel_dv_opp"),
    MERGE: ("ego_distance_m", "ego_speed_mps", "merge_speed_mps", "arrival_delta_s",
            "passer_behind_m", "passer_gain_mps"),
    **{s: ("ego_distance_m", "ego_speed_mps", "first_speed_mps", "first_offset_s",
           "second_speed_mps", "second_offset_s") for s in (SCP, LEFT)},
    ROUND: ("ego_distance_m", "ego_speed_mps", "circulating_speed", "circulating_offset_s",
            "following_speed", "following_offset_s"),
}
BOUNDS = {
    MERGE: [(19, 44), (7.5, 14.2), (7.2, 14.2), (-2.5, 4.2), (12.5, 34), (.5, 5.8)],
    SCP: [(18, 41), (5.5, 11.8), (4.5, 11.5), (-4.5, 6.), (4.5, 11.5), (-4.5, 6.)],
    LEFT: [(16.5, 34), (5.8, 9.6), (4.5, 11.), (-4.5, 6.), (4.5, 11.), (-4.5, 6.)],
    ROUND: [(12.5, 26), (5.3, 8.5), (4.2, 8.6), (-3.5, 5.), (3.4, 8.), (2.2, 7.)],
}


def recording_split(groups, domain, ids):
    n, held_out = RECORDINGS[domain]
    start = int(domain == "highD")
    expected = list(range(start, start + n))
    if len(groups) != 3 or len(groups[2]) != held_out or sorted(sum(groups, [])) != expected:
        raise ValueError(f"Invalid whole-recording partition for {domain}")
    ids = np.asarray(ids)
    if not np.isin(ids, expected).all():
        raise ValueError("Unknown recording")
    index = np.empty(n + start, int)
    for label, group in enumerate(groups):
        index[group] = label
    return index[ids.astype(int)]


def check_rows(groups, domain, data):
    labels = recording_split(groups, domain, data[:, 0])
    if not np.array_equal(labels, data[:, 1]) or not np.isfinite(data).all():
        raise ValueError(f"Recording leakage or invalid observations in {domain}")
    return labels


def highd(groups):
    root = DATA / "highD/prepared"
    seq = root / "sequence_cache"
    with np.load(root / "scenario_conditions/dataset.npz") as a:
        rec, split = a["recording_id"], a["split_index"]
        np.testing.assert_array_equal(recording_split(groups, "highD", rec), split)
        np.testing.assert_array_equal(a["segment_id"], np.load(seq / "sequence_id.npy"))
        np.testing.assert_array_equal(split, np.load(seq / "split_index.npy"))
        features = a["features"].astype(float)
        sizes = a["vehicle_dimensions"][:, :, 0].astype(float)
    states = np.load(seq / "agent_states.npy", mmap_mode="r")[:, 24:]
    valid = np.load(seq / "agent_valid.npy", mmap_mode="r")[:, 24:]
    np.testing.assert_allclose(states[:, 0, 0, 2], features[:, 0], atol=1e-4)
    v = features[:, 0]
    speed = np.where(v > 0, v, np.inf)
    dx, dy, dv = (features[:, i::4] for i in (2, 3, 4))
    thw = (dx - .5 * (sizes[:, :1] + sizes[:, 1:])) / speed[:, None]
    decel = -states[:, :, 1, 4].min(1).astype(float)
    front = valid[:, :, 1].all(1) & (thw[:, 0] > 0) & (v > 0)
    mild = decel[front & (decel > .25) & (split != 2)]
    levels = [.005, .05, .25, .5, .75, .95, .995]
    audit = dict(split="train+val", n=len(mild), probabilities=levels,
                 decel_mps2=np.quantile(mild, levels).tolist())

    def pair(mask, j, event, neighbors):
        # Select the nearest actually observed adjacent vehicle at the anchor.
        available = valid[:, 0, np.array(neighbors) + 1]
        dist = np.where(available, abs(dx[:, neighbors]), np.inf)
        i = np.flatnonzero(mask & available.any(1))
        other = np.array(neighbors)[dist[i].argmin(1)]
        return np.column_stack((rec[i], split[i], v[i], thw[i, j], -dv[i, j] / v[i], event[i],
                                dx[i, other] / v[i], dv[i, other] / v[i]))

    active = front & (decel >= 1) & (thw[:, 0] >= .35) & (thw[:, 0] <= 3)
    lead = pair(active, 0, decel, [2, 3, 4, 5])
    cuts = []
    for j, opposite in ((2, [4, 5]), (4, [2, 3])):
        y = states[:, :, j + 1, 1]
        progress = (y[:, :1] - y) * np.sign(dy[:, j, None])
        duration = ((progress >= 3.15).argmax(1) - (progress >= .35).argmax(1)) / 25
        mask = valid[:, :, j + 1].all(1) & (duration > .3) & (thw[:, j] >= .15) & (thw[:, j] <= 3.5)
        cuts.append(pair(mask, j, duration, opposite))
    return {LVD: lead, CUT: np.vstack(cuts)}, audit


def simultaneous(domain, recording, groups, cached=None):
    """Join distinct actors on an ego track sample, keeping every recording independent."""
    import pandas as pd
    from scipy.spatial import cKDTree

    split = recording_split(groups, domain, [recording])[0]
    prefix = DATA / domain / "data" / f"{recording:02d}"
    meta = pd.read_csv(f"{prefix}_recordingMeta.csv").iloc[0]
    if meta.recordingId != recording:
        raise ValueError(prefix)
    tracks = pd.read_csv(f"{prefix}_tracksMeta.csv")
    cars = tracks.loc[tracks["class"].isin(["car", "van", "truck_bus", "truck", "bus"]), "trackId"]
    cols = ["frame", "trackId", "xCenter", "yCenter", "xVelocity", "yVelocity"]
    rows = pd.read_csv(f"{prefix}_tracks.csv", usecols=cols)
    data = rows.loc[(rows.frame % int(meta.frameRate) == 0) & rows.trackId.isin(cars), cols].to_numpy(float)
    speed = np.linalg.norm(data[:, 4:], axis=1)
    data = data[(speed >= 2) & (speed <= 45)]
    if domain == "exiD":
        # Preserve the cache's directed pair order and spatial cutoff exactly.
        tree = cKDTree(data[:, [0, 2, 3]] * [150, 1, 1])
        i, j = tree.query_pairs(110, output_type="ndarray").T
    else:
        # Two valid urban approaches can be more than 110 m apart.
        i, j = cKDTree(data[:, :1]).query_pairs(0, output_type="ndarray").T
    i, j = np.r_[i, j], np.r_[j, i]
    speed = np.linalg.norm(data[:, 4:], axis=1)
    unit = data[:, 4:] / speed[:, None]
    e, b = unit[i], unit[j]
    dx = data[j, 2:4] - data[i, 2:4]

    def cross(x, y):
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    cosine, sine = (e * b).sum(1), cross(e, b)
    div = np.where(abs(sine) > 1e-6, sine, 1.)
    d, other = cross(dx, b) / div, cross(dx, e) / div
    delta = other / speed[j] - d / speed[i]
    longitudinal, lateral = (dx * e).sum(1), abs(cross(dx, e))

    def pairs_for(mask, *values, key=None):
        x = np.column_stack([v[mask] for v in values])
        if key is not None:
            np.testing.assert_allclose(cached[key][:, 2:], x, rtol=1e-12, atol=1e-12)
            x = cached[key][:, 2:]
        # Each ego row identifies a single (frame, trackId). The last two
        # features of the second role complete the six-dimensional observation.
        roles = pd.DataFrame(dict(ego=i[mask], actor=data[j[mask], 1], sign=np.sign(sine[mask]),
                                  row=np.arange(len(x))))
        return roles, x

    def join(first, a, second, b, order=False):
        pairs = first.merge(second, on="ego", suffixes=("_a", "_b"))
        pairs = pairs.loc[pairs.actor_a != pairs.actor_b]
        x = np.column_stack((np.full(len(pairs), recording), np.full(len(pairs), split),
                             a[pairs.row_a.to_numpy()], b[pairs.row_b.to_numpy(), -2:]))
        return x[x[:, 5] < x[:, 7]] if order else x

    if domain == "exiD":
        main = ((d > 5) & (d < 85) & (other > 0) & (other < 105) & (abs(delta) <= 6)
                & (cosine > .7) & (abs(sine) > .02))
        merger = pairs_for(main, d, speed[i], speed[j], delta, key="Merging")
        rear = ((cosine > .96) & (lateral > 2) & (lateral < 8)
                & (longitudinal < -5) & (longitudinal > -80))
        passer = pairs_for(rear, -longitudinal, speed[j] - speed[i], key="passer")
        return {MERGE: join(*merger, *passer)}, None

    main = ((abs(cosine) < .65) & (d > 5) & (d < 75) & (other > 0) & (other < 95)
            & (abs(delta) <= 9.))
    first, crossing = pairs_for(main, d, speed[i], speed[j], delta)
    if domain == "rounD":
        return {ROUND: join(first, crossing, first, crossing, order=True)}, None

    p_cross = data[i[main], 2:4] + d[main, None] * e[main]
    if len(p_cross) < 20:
        raise ValueError(f"Too few inD intersections in recording {recording}: {len(p_cross)}")
    center_xy = np.median(p_cross, axis=0)
    d_e = ((center_xy - data[i, 2:4]) * e).sum(1)
    d_o = ((center_xy - data[j, 2:4]) * b).sum(1)
    lag = d_o / speed[j] - d_e / speed[i]
    opposite = ((cosine < -.85) & (lateral < 14) & (d_e > 5) & (d_e < 70)
                & (d_o > 5) & (d_o < 85) & (abs(lag) <= 9.))
    oncoming = pairs_for(opposite, d_e, speed[i], speed[j], lag)
    return {SCP: join(first[first.sign < 0], crossing, first[first.sign > 0], crossing),
            LEFT: join(*oncoming, first, crossing)}, dict(center_xy=center_xy.tolist(), n_cross=len(p_cross))


def observations(groups):
    data, mild = highd(groups["highD"])
    centers = {}
    with np.load(NATURAL / "observations.npz") as archive, ThreadPoolExecutor(10) as pool:
        for domain in ("exiD", "inD", "rounD"):
            count = RECORDINGS[domain][0]
            by_id = [{} for _ in range(count)]
            for field in (("Merging", "passer") if domain == "exiD" else ()):
                a = archive[field]
                check_rows(groups[domain], domain, a)
                if np.any(np.diff(a[:, 0]) < 0):
                    raise ValueError("Cache recording order changed")
                bounds = np.searchsorted(a[:, 0], np.arange(count + 1))
                for item, lo, hi in zip(by_id, bounds[:-1], bounds[1:], strict=True):
                    item[field] = a[lo:hi]
            results = pool.map(lambda i: simultaneous(domain, i, groups[domain], by_id[i]), range(count))
            records, metadata = zip(*results)
            if domain == "inD":
                centers = {f"{i:02d}": info for i, info in enumerate(metadata)}
            for scene in records[0]:
                data[scene] = np.vstack([part[scene] for part in records])
            print("Matched", domain, flush=True)
    return data, mild, centers


def log_components(z, weights, means, covariances):
    values = np.empty((len(z), len(weights)))
    for j, (w, mu, cov) in enumerate(zip(weights, means, covariances, strict=True)):
        chol = np.linalg.cholesky(cov)
        white = (z - mu) @ np.linalg.inv(chol).T
        values[:, j] = (np.log(w) - np.log(chol.diagonal()).sum()
                        - .5 * (z.shape[1] * np.log(2 * np.pi) + np.einsum("ij,ij->i", white, white)))
    return values


def fit_em(z, count):
    """Full-covariance EM with k-means++ seeding in Train units."""
    rng = np.random.Generator(np.random.PCG64(202))
    centers = [z[rng.integers(len(z))]]
    dist = np.full(len(z), np.inf)
    for _ in range(1, count):
        dist = np.minimum(dist, np.square(z - centers[-1]).sum(1))
        centers.append(z[rng.choice(len(z), p=dist / dist.sum())])
    centers = np.array(centers)
    for _ in range(8):
        labels = (centers @ z.T * 2 - np.square(centers).sum(1)[:, None]).argmax(0)
        resp = np.eye(count)[labels]
        centers = (resp.T @ z) / resp.sum(0)[:, None]
    previous = -np.inf
    ridge = REG_COVAR * np.eye(z.shape[1])
    for step in range(1, 151):
        mass = resp.sum(0)
        if np.any(mass <= 0):
            raise ValueError("Empty component")
        weights = mass / mass.sum()
        means = resp.T @ z / mass[:, None]
        covs = []
        for mu, r, n in zip(means, resp.T, mass, strict=True):
            residual = z - mu
            cov = (residual.T * r) @ residual / n
            covs.append(.5 * (cov + cov.T) + ridge)
        scores = log_components(z, weights, means, covs)
        density = logsumexp(scores, axis=1)
        ll = density.mean()
        if abs(ll - previous) <= 1e-6:
            break
        resp = np.exp(scores - density[:, None])
        previous = ll
    return dict(weights=weights.tolist(), means=means.tolist(), covariances=np.asarray(covs).tolist(),
                iterations=step)


def likelihood(x, model):
    """Mean log density in the six recorded feature units, including the scale Jacobian."""
    z = (x - model["center"]) / model["scale"]
    score = log_components(z, model["weights"], model["means"], model["covariances"])
    return float(logsumexp(score, axis=1).mean() - np.log(model["scale"]).sum())


def fit_scene(scene, train, val):
    # The held-out array is intentionally absent from the fit interface.
    speed_range = None
    train, val = train.copy(), val.copy()
    if scene in (LVD, CUT):
        lo, hi = np.quantile(train[:, 0], [.005, .995])
        speed_range = [lo, hi]
        for x in (train, val):
            x[:, 0] = (x[:, 0] - lo) / (hi - lo)
    center, scale = train.mean(0), train.std(0)
    if np.any(scale <= 0):
        raise ValueError("Degenerate Train feature")
    scaler = dict(center=center.tolist(), scale=scale.tolist())
    candidates = []
    for c in COMPONENTS:
        fit = fit_em((train - center) / scale, c) | scaler
        candidates.append(dict(components=c, train_ll=likelihood(train, fit), val_ll=likelihood(val, fit),
                               iterations=fit["iterations"]))
    best = max(candidates, key=lambda x: x["val_ll"])
    both = np.vstack((train, val))
    final = fit_em((both - center) / scale, best["components"]) | scaler
    final.update(fields=FIELDS[scene], speed_range=speed_range, components=best["components"],
                 candidates=candidates, train_ll=best["train_ll"], val_ll=best["val_ll"],
                 support=np.quantile(both, [.005, .995], axis=0).tolist(),
                 refit_train_ll=likelihood(train, final), refit_val_ll=likelihood(val, final))
    return final


def fit_models():
    import psutil

    if MODELS.exists():
        raise FileExistsError(MODELS)
    start = perf_counter()
    groups = read_json(NATURAL / "recordings.json")
    arrays, mild, centers = observations(groups)
    models = {}
    for scene in SCENES:
        domain = scene.split("_")[0]
        a = arrays[scene]
        split = check_rows(groups[domain], domain, a)
        model = fit_scene(scene, a[split == 0, 2:], a[split == 1, 2:])
        model["samples"] = np.bincount(split).tolist()
        model["observed_recordings"] = [np.unique(a[split == i, 0]).astype(int).tolist() for i in range(3)]
        models[scene] = model
        print(scene, model["samples"], model["components"], model["val_ll"], flush=True)
    # Score untruncated Test only after all six generator distributions are fixed.
    for scene, model in models.items():
        a = arrays[scene]
        test = a[a[:, 1] == 2, 2:].copy()
        if model["speed_range"] is not None:
            lo, hi = model["speed_range"]
            test[:, 0] = (test[:, 0] - lo) / (hi - lo)
        model["test_ll"] = likelihood(test, model)
        jacobian = float(np.log(model["scale"]).sum())
        model["standardized_ll"] = [model[k + "_ll"] + jacobian for k in SPLITS]
        print(scene, "test", model["test_ll"], flush=True)
    sources = [NATURAL / "observations.npz", NATURAL / "recordings.json",
               DATA / "highD/prepared/scenario_conditions/dataset.npz"]
    sources.extend(DATA / "highD/prepared/sequence_cache" / f"{name}.npy"
                   for name in ("sequence_id", "split_index", "agent_states", "agent_valid"))
    sources.extend(DATA / domain / "data" / f"{i:02d}_{name}.csv"
                   for domain in ("exiD", "inD", "rounD") for i in range(RECORDINGS[domain][0])
                   for name in ("recordingMeta", "tracksMeta", "tracks"))
    inputs = {}
    for path in sources:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        inputs[path.as_posix()] = digest.hexdigest()
    freeze(MODELS, dict(recordings=groups, models=models, mild_braking=mild, inD_centers=centers,
                        reg_covar=REG_COVAR, inputs=inputs,
                        seed=202, fit_s=perf_counter() - start, peak_bytes=psutil.Process().memory_info().peak_wset))


def initialize():
    from experiments.parallel import initialize_worker
    from .platform_b_expand import runtime

    initialize_worker()
    return runtime()


def empty_cases():
    """One stratified speed draw per ninth of each public ego speed interval."""
    from .naturalistic_gmm_scenes import VARIANTS

    rng = np.random.default_rng(202)
    plans = {}
    for topology, choices in (("SSSS", (LVD, CUT)), ("SrS", (MERGE,)), ("SX", (SCP, LEFT)), ("O", (ROUND,))):
        rows = []
        for i in range(9):
            scene = choices[i % len(choices)]
            variant = i % VARIANTS[scene]
            fraction = (i + rng.random()) / 9
            if scene in (LVD, CUT):
                v = 10 + 5.5 * fraction if scene == LVD else 10.5 + 5.3 * fraction
                # Only the ego station and speed are used in the empty world.
                row = [variant, round(v, 5), 20., 10., 2., 10., 10.]
            else:
                bounds = BOUNDS[scene]
                lo, hi = bounds[1]
                row = [variant, round(rng.uniform(*bounds[0]), 5), round(lo + fraction * (hi - lo), 5),
                       *[np.mean(pair) for pair in bounds[2:]]]
            rows.append((scene, row))
        plans[topology] = rows
    return plans


def empty_audit():
    from experiments.parallel import prepare_processes
    from .naturalistic_gmm_scenes import execute

    if AUDIT.exists():
        return read_json(AUDIT)
    prepare_processes()
    versions = initialize()
    plans = empty_cases()
    start = perf_counter()
    audit = dict(versions=versions, workers=WORKERS, seed=202, cases=plans, records={})
    with ProcessPoolExecutor(WORKERS, initializer=initialize) as pool:
        for topology, plan in plans.items():
            records = {name: [] for name in ADS}
            jobs = [(scene, name, row, True) for scene, row in plan for name in ADS]
            for record in pool.map(execute, jobs):
                json.dumps(record, allow_nan=False)
                del record["trace"], record["actions"]
                records[record["ads"]].append(record)
            audit["records"][topology] = records
            print(topology, [(a, r["row"][:3], r["events"], round(r["progress_m"], 1))
                             for a, cases in records.items() for r in cases
                             if r["offroad"] or r["collision"] or r["progress_m"] <= 0], flush=True)
    rows = [r for data in audit["records"].values() for group in data.values() for r in group]
    audit.update(n=len(rows), wall_s=perf_counter() - start, crashes=0,
                 offroad=sum(r["offroad"] for r in rows), collisions=sum(r["collision"] for r in rows),
                 min_progress_m=min(r["progress_m"] for r in rows))
    print(len(rows), audit["wall_s"], audit["offroad"], audit["min_progress_m"], flush=True)
    return freeze(AUDIT, audit)


def physical(scene, x):
    """Map highD invariants to executable units, rejecting outside geometric support."""
    if scene in BOUNDS:
        return x.tolist() if all(lo <= a <= hi for a, (lo, hi) in zip(x, BOUNDS[scene], strict=True)) else None
    a, thw, closing, event, signed, gain = x
    if not 0 <= a <= 1:
        return None
    if scene == LVD:
        v = 10 + 5.5 * a
        if not (.35 <= thw <= 3 and thw * v >= 5.5 and 1 <= event <= 6.5 and abs(signed * v) <= 38):
            return None
        low = 4.5
    else:
        v = 10.5 + 5.3 * a
        if not (.15 <= thw <= 3.5 and 2.5 <= thw * v <= 42 and 1 <= event <= 4 and abs(signed * v) <= 35):
            return None
        low = 5.5
    return [v, thw * v, np.clip(v * (1 - closing), low, 17.5), event, signed * v,
            np.clip(v * (1 + gain), 6.5, 18)]


def physical_key(scene, row, stations):
    from .naturalistic_gmm_scenes import placements

    # Conservative centi-unit key, including the native rounded arrival distances.
    if scene in (LVD, CUT):
        values = row
    else:
        values = [row[0], *(u for pair in placements(scene, row, stations) for u in pair)]
    return tuple(round(float(value), 2) for value in values)


def existing_cases():
    """Read public designs only, including replaced roundabout spawns and earlier screens."""
    from .standard_benchmark import old_bank

    names = dict(zip(("LVD", "Cut-In", "Merging", "SCP", "LTAP-OD", "Roundabout"), SCENES))
    archives = {s: [] for s in SCENES}
    for name in ("standard_benchmark", "symmetric_benchmark"):
        designs = read_json(BASE / name / "registration.json")["designs"]
        for label, scene in names.items():
            for plan in designs[label]["levels"].values():
                for stage in ("screen", "history", "evaluation"):
                    archives[scene].extend(plan[stage])
    changes = read_json(BASE / "symmetric_benchmark/spawn_clearance.json.gz")["changes"]
    for change in changes:
        archives[ROUND].append(change["replacement"])
        archives[ROUND].extend(r["row"] for r in change["rejected"])
    for name, scene in (("LVD", LVD), ("Cut-In", CUT)):
        for key in old_bank(name):
            archives[scene].append([0, *key] if scene == LVD else list(key))
    root = Path("results/low_rate")
    banks = {MERGE: "pilot/ramp_arrival_strata", SCP: "confirmation/banks/two_vehicle_unsignalized_intersection",
             LEFT: "confirmation/banks/two_vehicle_unprotected_left_turn"}
    for scene, folder in banks.items():
        for part in read_json(root / folder / "registration.json")["design"].values():
            archives[scene].extend(part["coordinates"])
    for resource, field in (("registration.json", "banks"), ("screen/stratified_ramp/registration.json", "design"),
                            ("confirmation/registration.json", "design")):
        for name, plans in read_json(root / resource)[field].items():
            if "ramp" in name:
                scene = MERGE
            elif "unsignalized_intersection" in name:
                scene = SCP
            elif "unprotected_left_turn" in name:
                scene = LEFT
            else:
                continue
            for plan in plans.values():
                archives[scene].extend(plan["coordinates"])
    for folder in ("metadrive", "metadrive/isolated", "planners"):
        archives[MERGE].extend(read_json(root / "qualification" / folder / "registration.json")["rows"])
    archives[MERGE].extend(read_json(root / "qualification/metadrive/development.json"))
    return archives


def exclusion_key(scene, row, design, legacy=False):
    if scene in (LVD, CUT):
        if legacy:
            side, v, closing, gap, event = row
            variant = int(side == "right")
        else:
            variant, v, gap, u, event = row[:5]
            closing = v - u
        return (variant if scene == CUT else 0, *(round(float(a), 2) for a in (v, closing, gap, event)))
    key = physical_key(scene, row, design.stations)
    return key[:5] if scene == ROUND else key


def sample_scene(scene, model, old, env, n=N):
    from .naturalistic_gmm_scenes import VARIANTS, geometry, gate

    designs = [geometry(env, scene, i) for i in range(VARIANTS[scene])]
    excluded = {exclusion_key(scene, r, designs[0] if scene in (LVD, CUT) else designs[r[0]], True) for r in old}
    seed = 52020 + SCENES.index(scene)
    rng = np.random.Generator(np.random.PCG64(seed))
    lo, hi = np.array(model["support"])
    means = np.array(model["means"])
    chol = np.linalg.cholesky(model["covariances"])
    cases, seen, rejected = [], set(), Counter()
    attempts = 0
    while len(cases) < n:
        labels = rng.choice(len(means), size=4096, p=model["weights"])
        z = means[labels] + np.einsum("ijk,ik->ij", chol[labels], rng.standard_normal((len(labels), 6)))
        variants = rng.integers(len(designs), size=len(labels))
        for variant, x in zip(variants.tolist(), z * model["scale"] + model["center"], strict=True):
            attempts += 1
            if not ((x >= lo) & (x <= hi)).all():
                rejected["support"] += 1
                continue
            values = physical(scene, x)
            if values is None:
                rejected["domain"] += 1
                continue
            row = [variant, *map(float, values)]
            design = designs[variant]
            key = exclusion_key(scene, row, design)
            if key in excluded or key in seen:
                rejected["duplicate"] += 1
                continue
            gaps = gate(env, design, scene, row)
            if isinstance(gaps, str):
                rejected[gaps] += 1
                continue
            seen.add(key)
            cases.append(dict(row=row, features=x.tolist(), physical_key=physical_key(scene, row, design.stations),
                              clearance=gaps))
            if len(cases) == n:
                break
    return dict(cases=cases, seed=seed, attempts=attempts, rejected=dict(rejected), accepted=len(cases),
                acceptance_rate=len(cases) / attempts, old_rows=len(old), old_unique=len(excluded),
                overlap=len(excluded & seen))


def register():
    from .naturalistic_gmm_scenes import MAPS, ROLES
    from experiments.collection.metadrive.gate_zero import road_config, SEED

    if REG.exists():
        if read_json(REG)["models_sha256"] != sha256_file(MODELS):
            raise ValueError("Changed fitted models")
        return read_json(REG)
    versions = initialize()
    from metadrive import MetaDriveEnv

    start = perf_counter()
    audit = read_json(AUDIT)
    if audit["n"] != 504 or audit["crashes"] or audit["min_progress_m"] <= 0:
        raise ValueError("Incomplete empty-road evidence")
    bundle = read_json(MODELS)
    archives = existing_cases()
    plans = {}
    for topology in audit["cases"]:
        cfg = road_config(topology, 150)
        cfg["random_spawn_lane_index"] = False
        env = MetaDriveEnv(cfg)
        try:
            env.reset(seed=SEED)
            for scene in SCENES:
                if MAPS[scene] != topology:
                    continue
                model = bundle["models"][scene]
                plan = sample_scene(scene, model, archives[scene], env)
                model["sampling"] = {k: v for k, v in plan.items() if k != "cases"}
                print(scene, model["sampling"], flush=True)
                plans[scene] = plan
        finally:
            env.close()
    # Attach proposal counts only. Fitted parameters and likelihoods are unchanged.
    write_json(MODELS, bundle)
    return freeze(REG, dict(models_sha256=sha256_file(MODELS), audit_sha256=sha256_file(AUDIT),
                            versions=versions, workers=WORKERS, seed=SEED, maps=MAPS, roles=ROLES,
                            history=list(ADS)[:6], targets=list(ADS)[6:], physics_hz=50, control_hz=10,
                            horizon=150, n_per_scene=N, registration_s=perf_counter() - start,
                            adapter_sha256=sha256_file(Path(__file__).with_name("naturalistic_gmm_scenes.py")),
                            sample_unit="one triplet, repeated across the fixed roster only in this pilot",
                            plans=plans))


def native_path(scene, name, index):
    return OUT / "native" / scene / name / f"{index:04d}.json.gz"


def validate_events(record):
    from .naturalistic_gmm_scenes import CLEARANCE_M, CLEARANCE_SCENES

    steps, events = record["steps"], record["events"]
    flags = {flag for _, group in events for flag in group}
    if record["offroad"] != ("out_of_road" in flags):
        raise ValueError("Off-road flag mismatch")
    if "conflict_cleared" in flags:
        if (record["scene"] not in CLEARANCE_SCENES or record["collision"] or record["offroad"]
                or not record["progress_m"] >= record["row"][1] + CLEARANCE_M
                or events[-1] != [steps, ["conflict_cleared"]]
                or any(t >= steps or "conflict_cleared" in group for t, group in events[:-1])
                or flags.intersection({"arrive_dest", "max_step", "crash_vehicle"})):
            raise ValueError("Invalid conflict_cleared termination")
    elif steps < 150 and not any(t == steps for t, _ in events):
        raise ValueError("Missing termination event")


def validate(record, token, scene, name, row):
    from .naturalistic_gmm_scenes import ROLES, PLANNERS

    expected = set(ROLES[scene])
    steps = record["steps"]
    trace = record["trace"]
    dim = 267 if name in PLANNERS else (275 if name == "md_ppo_expert" else 259)
    hits = [i for i, partners, _ in record["contacts"] if partners]
    validate_events(record)
    if not (record["registration"] == token and record["row"] == row and record["scene"] == scene
            and record["ads"] == name and record["observation_dim"] == dim
            and len(trace) == steps + 1 and len(record["actions"]) == steps and 0 < steps <= 150
            and steps / 10 == record["seconds"] and record["wall_s"] > 0
            and np.isfinite([record["progress_m"], record["rss"], record["wall_s"],
                            record["steering_flip_rate"], *record["margins"].values()]).all()
            and all(set(f) == {"ego", *expected} for f in trace)
            and record["collision"] == bool(hits)
            and hits == [i for i, flags in record["events"] if "crash_vehicle" in flags]
            and not record["background_contact"] and not record["nonfinite"]
            and all(not bg and set(partners) <= expected for _, partners, bg in record["contacts"])
            and min(record["spawn_gaps"]) > .6 and 0 <= record["error"] < 1e-12
            and set(record["margins"]) == expected and record["rss"] == min(record["margins"].values())):
        raise ValueError(("Invalid native evidence", scene, name, row))


def pilot_case(job):
    import time
    from .naturalistic_gmm_scenes import execute

    token, scene, index, row, name = job
    path = native_path(scene, name, index)
    if path.exists():
        record = read_json(path)
    else:
        started = time.time()
        record = execute((scene, name, row, False))
        record.update(registration=token, started=started, ended=time.time())
        # Refuse NaN and infinity recursively, including unused trace components.
        json.dumps(record, allow_nan=False)
        record["nonfinite"] = 0
        write_json(path, record)
    validate(record, token, scene, name, row)
    return record["error"]


def protocol():
    registration = read_json(REG)
    adapter = Path(__file__).with_name("naturalistic_gmm_scenes.py")
    key = adapter.relative_to(Path.cwd()).as_posix()
    if (not source_contract_matches({key: registration["adapter_sha256"]}, {key: sha256_file(adapter)})
            or registration["models_sha256"] != sha256_file(MODELS)
            or registration["audit_sha256"] != sha256_file(AUDIT)
            or registration["history"] + registration["targets"] != list(ADS)):
        raise ValueError("Frozen pilot inputs changed")
    return registration


def pilot():
    from experiments.parallel import prepare_processes

    prepare_processes()
    reg = protocol()
    token = sha256_file(REG)
    start = perf_counter()
    count = 0
    error = 0.
    with ProcessPoolExecutor(WORKERS, initializer=initialize) as pool:
        for scene in SCENES:
            jobs = [(token, scene, i, case["row"], name)
                    for i, case in enumerate(reg["plans"][scene]["cases"]) for name in ADS]
            for result in pool.map(pilot_case, jobs):
                error = max(error, result)
                count += 1
                if count % 210 == 0:
                    print(scene, count, round(perf_counter() - start, 2), error, flush=True)
    print("Completed", count, perf_counter() - start, flush=True)


QUANTILES = (.05, .25, .50, .75, .95)
TITLES = dict(zip(SCENES, ("highD LVD", "highD Cut-In", "exiD Merging", "inD SCP",
                           "inD LTAP-OD", "rounD Roundabout")))


def statistics(rows):
    n = len(rows)
    collisions = sum(r["collision"] for r in rows)
    result = dict(n=n, collisions=collisions, collision_rate=collisions / n,
                  background_contact=sum(r["background_contact"] for r in rows),
                  nonfinite=sum(r.get("nonfinite", 0) for r in rows),
                  offroad=sum(r["offroad"] for r in rows),
                  conflict_cleared=sum(any("conflict_cleared" in flags for _, flags in r["events"]) for r in rows),
                  arrivals=sum(any("arrive_dest" in flags for _, flags in r["events"]) for r in rows),
                  horizon=sum(r["steps"] == 150 for r in rows),
                  min_progress_m=min(r["progress_m"] for r in rows),
                  steering_flip_rate=float(np.mean([r["steering_flip_rate"] for r in rows])),
                  simulation_s=sum(r["steps"] for r in rows) / 10,
                  worker_s=sum(r["wall_s"] for r in rows), peak_worker_bytes=max(r["peak_bytes"] for r in rows),
                  max_error=max(r["error"] for r in rows))
    result["mean_wall_s"] = result["worker_s"] / n
    if rows[0]["rss"] is not None:
        result["rss_quantiles"] = np.quantile([r["rss"] for r in rows], QUANTILES).tolist()
        result["min_native_spawn_m"] = min(min(r["spawn_gaps"]) for r in rows)
        result["min_native_background_m"] = min(r["native_background_m"] for r in rows)
    return result


def empty_summary(audit):
    grouped = {}
    records = []
    for topo, panel in audit["records"].items():
        cells = {}
        for name in ADS:
            rows = panel[name]
            if len(rows) != 9 or [[r["scene"], r["row"]] for r in rows] != audit["cases"][topo]:
                raise ValueError("Empty-road panel missing or reordered")
            for r in rows:
                validate_events(r)
                if r["ads"] != name or r["contacts"]:
                    raise ValueError("Inconsistent native empty-road flags")
            cells[name] = statistics(rows)
            records.extend(rows)
        grouped[topo] = dict(ads=cells, **statistics(sum(panel.values(), [])))
    result = statistics(records)
    if result["n"] != 504 or any(result[key] != audit[key] for key in
                                 ("n", "offroad", "collisions", "min_progress_m")):
        raise ValueError("Inconsistent empty-road count")
    early = [r for r in records if r["offroad"] and r["scene"] in (SCP, LEFT, ROUND)]
    result.update(topologies=grouped, crashes=audit["crashes"], wall_s=audit["wall_s"],
                  passed=not (result["offroad"] or result["collisions"] or audit["crashes"]
                              or result["min_progress_m"] <= 0),
                  early_events=[dict(ads=r["ads"], scene=r["scene"], at_s=r["seconds"],
                                     past_conflict_m=r["progress_m"] - r["row"][1]) for r in early])
    return result


def read_cell(scene, name, plan, token):
    """Check the full native record before discarding its trace from the in-memory summary."""
    from experiments.collection.metadrive.feedback import minimum_envelope_clearance
    from .naturalistic_gmm_scenes import ROLES, flip_rate

    digest = hashlib.sha256()
    records = []
    for i, case in enumerate(plan["cases"]):
        raw = native_path(scene, name, i).read_bytes()
        digest.update(raw)
        record = json.loads(gzip.decompress(raw))
        validate(record, token, scene, name, case["row"])
        trace, actions = record.pop("trace"), record.pop("actions")
        if not (np.isfinite(actions).all() and np.isfinite([v for f in trace for v in f.values()]).all()
                and flip_rate(trace, record["collision"]) == record["steering_flip_rate"]):
            raise ValueError(("Invalid trajectory", scene, name, i))
        a, b = ROLES[scene]
        record["native_background_m"] = minimum_envelope_clearance([(f[a], f[b]) for f in trace])
        records.append(record)
    if len(records) != N:
        raise ValueError("Incomplete pilot cell")
    return records, digest.hexdigest()


def distribution(cells, mask):
    counts = np.array([c["collisions"] for c in cells])
    return dict(n=int(mask.size), collisions=int(counts.sum()), rate=float(mask.mean()),
                per_ads_range=[int(counts.min()), int(counts.max())],
                zero_ads=int((counts == 0).sum()), distinct_cases=int(mask.any(0).sum()),
                multiplicity=np.bincount(mask.sum(0), minlength=len(cells) + 1).tolist())


def scene_summary(scene, reg, token):
    plan = reg["plans"][scene]
    records, table, masks = [], {}, []
    for name in ADS:
        cell, digest = read_cell(scene, name, plan, token)
        table[name] = dict(**statistics(cell), native_sha256=digest)
        records.extend(cell)
        masks.append([r["collision"] for r in cell])
    history = np.asarray(masks[:6])
    targets = np.asarray(masks[6:])
    both = int((history.any(0) & targets.any(0)).sum())
    gaps = [case["clearance"] for case in plan["cases"]]
    return dict(ads=table, **statistics(records),
                history=distribution(list(table.values())[:6], history),
                targets=distribution(list(table.values())[6:], targets), shared_cases=both,
                min_spawn_m=min(min(g["spawn_m"]) for g in gaps),
                min_background_lower_bound_m=min(g["background_m"] - g["between_samples_bound_m"] for g in gaps),
                started=min(r["started"] for r in records), ended=max(r["ended"] for r in records))


def summarize(scenes, reg, token, pool_wall_s=None):
    bundle = read_json(MODELS)
    empty = empty_summary(read_json(AUDIT))
    models = {s: {k: v for k, v in m.items() if k not in ("weights", "means", "covariances")}
              for s, m in bundle["models"].items()}
    total = {k: sum(r[k] for r in scenes.values()) for k in
             ("n", "collisions", "worker_s", "simulation_s", "offroad", "conflict_cleared", "nonfinite",
              "background_contact")}
    total["mean_wall_s"] = total["worker_s"] / total["n"]
    total["span_s"] = max(r["ended"] for r in scenes.values()) - min(r["started"] for r in scenes.values())
    total["pool_wall_s"] = pool_wall_s
    total["max_error"] = max(r["max_error"] for r in scenes.values())
    total["peak_worker_bytes"] = max(r["peak_worker_bytes"] for r in scenes.values())
    if total["n"] != 12600 or total["nonfinite"] or total["background_contact"] or total["max_error"] >= 1e-12:
        raise ValueError("Pilot totals failed validation")
    return dict(registration_sha256=token, versions=reg["versions"], workers=WORKERS, ads=ADS,
                rss_probabilities=QUANTILES, fit_s=bundle["fit_s"], fit_peak_bytes=bundle["peak_bytes"],
                registration_s=reg["registration_s"], models=models, mild_braking=bundle["mild_braking"],
                inD_centers=bundle["inD_centers"], empty=empty, pilot=total, scenes=scenes)


def markdown(summary):
    empty, total = summary["empty"], summary["pilot"]
    models, scenes = summary["models"], summary["scenes"]
    verdict = "通过" if empty["passed"] else "未通过"
    sparse = min(scenes, key=lambda s: scenes[s]["collisions"])
    dense = max(scenes, key=lambda s: scenes[s]["collisions"])
    departures = max(scenes, key=lambda s: scenes[s]["offroad"])
    lines = [
        "# RQ5-S1b 四域自然驾驶闭环摸底",
        "",
        f"**空路零出界验收{verdict}。** {empty['n']} 次单车执行中有 {empty['offroad']} 次出界，"
        f"{empty['crashes']} 次程序崩溃，{empty['collisions']} 次车辆碰撞，最短行程 {empty['min_progress_m']:.2f} m。"
        "下文保留全部原生事件，14 套 ADS 均参加描述性摸底。",
        "",
        f"六类功能场景各有 {N} 个具体场景（测试用例）。每个逻辑场景含一个离散变体和六个连续参数。"
        f"固定的 6 套历史 ADS 与 8 套目标 ADS 共执行 {total['n']:,} 次，"
        f"背景车互撞 {total['background_contact']} 次，非有限值 {total['nonfinite']} 次，"
        f"自车与两辆背景车的 RSS 裕度独立复算最大绝对误差为 {total['max_error']:.3g}。"
        "本次不设碰撞率门限，不据此筛选系统或调整分布。",
        "",
        f"**碰撞稀疏程度因功能场景而异。** 共记录 {total['collisions']:,} 次自车碰撞。"
        f"{TITLES[sparse]} 的碰撞比例最低（{scenes[sparse]['collision_rate']:.2%}），"
        f"{TITLES[dense]} 最高（{scenes[dense]['collision_rate']:.2%}）。"
        f"共记录 {total['offroad']} 次出界，其中 {scenes[departures]['offroad']} 次发生在 "
        f"{TITLES[departures]}。出界会提前结束行程，解读低碰撞数时应同时核对该系统的出界次数。",
        "",
    ]

    def table(header, rows):
        lines.append("|" + "|".join(header) + "|")
        lines.append("|---|" + "---:|" * (len(header) - 1))
        for row in rows:
            lines.append("|" + "|".join(map(str, row)) + "|")
        lines.append("")

    lines.extend([
        "## 录像划分和联合密度",
        "",
        "highD、exiD、inD、rounD 分别按整段录像划分，训练 / 验证 / 留出段数为 "
        "42 / 9 / 9、55 / 19 / 19、19 / 7 / 7、14 / 5 / 5。三车样本数取决于录像中是否存在同帧匹配。"
        "仅用 Train 的均值和标准差缩放。每个分量数均用 PCG64(202) 的 k-means++ 初始化，"
        "执行 8 轮中心更新，再用全协方差 EM 拟合，每次加 0.05² I。"
        "平均对数似然变化量不超过 10⁻⁶ 或迭代到 150 轮时停止。",
        "",
        "下表为截断前每条六维观测的平均自然对数密度，已扣除标准化的对数雅可比。"
        "Train 和 Val 来自仅用 Train 拟合的最优模型，按 Val 在 1、2、4、8、12 中选分量数。"
        "Test 只在六个 Train + Val 重拟合模型全部固定后评分。最后一列为通过全部门禁的用例数除以提议数。"
        "不同功能场景的特征单位有差异，似然仅作场景内比较。",
        "",
    ])
    table(["功能场景", "样本数 训 / 验 / 测", "分量", "Train", "Val", "Test", "重拟合轮数", "提议数", "接受率"],
          ([TITLES[s], " / ".join(map(str, m["samples"])), m["components"],
            *[f"{m[k + '_ll']:.5f}" for k in SPLITS], m["iterations"], f"{m['sampling']['attempts']:,}",
            f"{m['sampling']['acceptance_rate']:.4%}"] for s, m in models.items()))
    mild = summary["mild_braking"]
    quantiles = "、".join(f"{x:.4f}" for x in mild["decel_mps2"])
    lines.extend([
        "### 观测和物理映射",
        "",
        "highD 从第 24 帧起取 150 帧，前方净距扣除双方半车长之和。"
        "跟车要求前车全程有效、峰值减速度至少 1 m/s²、时距 0.35–3 s。切入要求邻道前车可见，"
        "切向本车道的横移从 0.35 m 到 3.15 m，历时大于 0.3 s，初始净时距 0.15–3.5 s。"
        "制动配同帧最近邻道车辆，切入配对侧最近车辆。邻车纵向偏移取带符号的车心间距。"
        "自车速度按各场景 Train 的 0.5% 和 99.5% 分位线性归一，映射到 10–15.5、10.5–15.8 m/s。"
        "前车自 0.5 s 起以 0.3 s 平滑斜坡进入制动，有效制动时长上限为 2.0 s，"
        "随后维持减速后的目标速度，下限为 2.5 m/s。切入自 0.4 s 起跟踪五次多项式横移。"
        "背景车在生成时和每个控制步结束时按位置刷新当前车道，供 IDM-MD 识别跨路段和切入车辆。",
        "",
        f"**缓刹参照。** 为隔离 Test，取 Train + Val 全量可见、正净距且峰值减速度大于 0.25 m/s² 的"
        f" {mild['n']:,} 条原始跟车窗口，未施加活跃制动、时距或邻车约束。"
        f"P0.5、P5、P25、P50、P75、P95、P99.5 依次为 {quantiles} m/s²。",
        "",
        "其余三域均用同一录像、同一帧、同一自车匹配两个不同的背景角色。"
        "exiD 逐行核对缓存与原始轨迹，合流车配相邻后车。inD 和 rounD 直接从原始轨迹按秒取样。"
        "横穿轨迹的方向余弦绝对值小于 0.65，自车及对方距交点分别为 (5, 75) m、(0, 95) m，"
        "到达时差绝对值不超过 9 s。直行横穿取相反方向来车，环岛按相对到达时差排序。",
        "",
        f"inD 的 {len(summary['inD_centers'])} 段录像各自用横穿交点的逐轴中位数确定固定路口中心，"
        f"每段至少有 {min(c['n_cross'] for c in summary['inD_centers'].values())} 个交点。"
        "左转场景要求对向车与自车的方向余弦小于 −0.85，横向间距小于 14 m。"
        "两车沿各自航向至固定中心的距离分别限于自车 (5, 70) m、对向车 (5, 85) m，"
        "各自除以速度后取到达时差，保留绝对值不超过 9 s 的事件，再匹配横穿车。"
        "交点用于估计到达时间，未推断真实转向意图。各段中心、交点数和原始输入摘要见 gmm_models.json.gz。",
        "",
        "连续提议须落在 Train + Val 的逐维 0.5%–99.5% 支撑盒和规定的物理域。"
        "离散变体在各自允许集合中均匀提议。匝道车沿用原生进场条件，距参考点至少 17 m。"
        "先核对出生站位、初始两两包络净距大于 0.6 m，再以 50 Hz 推演全 15 s 的背景车标称轨迹，"
        "扣除相邻采样间运动上界，要求净距大于 0.8 m。按 0.01 物理单位排重，并核对既有登记和替换用例。"
        "采样仅用公开几何、运动学和录像模型，不调用 ADS。以下净距均以 m 计。",
        "",
    ])
    table(["功能场景", "既有登记行", "重复入选", "标称初始最小净距", "原生首帧最小净距",
           "标称背景净距下限", "原生背景帧最小净距"],
          ([TITLES[s], models[s]["sampling"]["old_rows"], models[s]["sampling"]["overlap"],
            f"{r['min_spawn_m']:.4f}", f"{r['min_native_spawn_m']:.4f}",
            f"{r['min_background_lower_bound_m']:.4f}", f"{r['min_native_background_m']:.4f}"]
           for s, r in scenes.items()))
    lines.extend([
        "原生背景帧净距取实际闭环中 10 Hz 记录帧的最小值。控制跟踪误差可使实测净距偏离标称值，"
        "互撞依据物理子步接触回调和控制步末接触检查判定。",
        "",
        "## 空路验收",
        "",
        "每个拓扑按自车速度分九层，每层抽一例，14 套 ADS 共用起点。SX 覆盖直行和左转。"
        "SSSS 长 305.16 m，原生车道 0、1、2 对中间车道的横向投影为 +3.5、0、−3.5 m，"
        "规划接口按 −3.5、0、+3.5 m 排列。SrS 主线采用 0、+3.5、+7 m，SX 和 O 只允许沿指定参考车道规划。"
        "前 3 套历史 ADS、CBF-QP 和 Frenet-Lattice 使用 267 维观测，"
        "PPO-Expert (Hist) 使用 275 维观测，其余系统的原生环境提供 259 维观测。"
        "原生终止、碰撞和 150 步上限优先。SX 和 O 在自车沿参考路径驶过首个冲突点 22 m 后，"
        "保留当步动作与轨迹帧，记录 `conflict_cleared` 后正常结束。该规则同时用于空路和三车闭环。"
        "转向反号率沿用回放定义，取相邻航向角增量乘积小于 −10⁻⁵ 的比例，碰撞帧剔除，先逐例再平均。",
        "",
    ])
    topologies = empty["topologies"]
    table(["拓扑", "次数", "出界", "碰撞", "驶离冲突区", "最短行程 m", "转向反号率", "平均每次 s"],
          ([topo, r["n"], r["offroad"], r["collisions"], r["conflict_cleared"], f"{r['min_progress_m']:.2f}",
            f"{r['steering_flip_rate']:.2%}", f"{r['mean_wall_s']:.3f}"] for topo, r in topologies.items()))
    lines.extend(["下表每格为 9 次中的出界次数 / 平均转向反号率。", ""])
    table(["ADS", *topologies],
          ([label, *[f"{r['ads'][name]['offroad']} / {r['ads'][name]['steering_flip_rate']:.2%}"
                      for r in topologies.values()]] for name, label in ADS.items()))
    for event in empty["early_events"]:
        lines.extend([f"{ADS[event['ads']]} 在 {TITLES[event['scene']]} 空路中于 "
                      f"{event['at_s']:.1f} s 出界，距首个冲突点的有向行程为 "
                      f"{event['past_conflict_m']:+.2f} m（正值表示已通过）。", ""])
    lines.extend([
        "## 碰撞数",
        "",
        "每格分母为 150。前六列为历史 ADS，后八列为锁定目标 ADS。"
        "碰撞以原生自车与车辆接触为准。出界按原生出界事件独立计数。零碰撞保留绝对计数，零分母召回率未定义。",
        "",
    ])
    table(["功能场景", *ADS.values()],
          ([TITLES[s], *[r["ads"][a]["collisions"] for a in ADS]] for s, r in scenes.items()))
    table(["功能场景", "执行次数", "碰撞", "碰撞率", "出界", "驶离冲突区", "背景车互撞", "RSS 最大误差"],
          ([TITLES[s], r["n"], r["collisions"], f"{r['collision_rate']:.2%}", r["offroad"],
            r["conflict_cleared"], r["background_contact"], f"{r['max_error']:.3g}"] for s, r in scenes.items()))
    lines.extend([
        "### 历史与目标分布",
        "",
        "组内总数的分母分别为 900 和 1,200。范围为单套 ADS 碰撞次数的最小值至最大值。"
        "组内覆盖为至少一套 ADS 碰撞的不同用例数，两组交集按同一具体场景计一次。",
        "",
    ])
    rows = []
    for scene, record in scenes.items():
        row = [TITLES[scene]]
        for group in ("history", "targets"):
            stats = record[group]
            low, high = stats["per_ads_range"]
            row.extend([f"{stats['collisions']} ({stats['rate']:.2%})", f"{low}–{high}",
                        stats["zero_ads"], stats["distinct_cases"]])
        rows.append(row + [record["shared_cases"]])
    table(["功能场景", "历史总数", "历史范围", "历史零碰 ADS", "历史覆盖", "目标总数",
           "目标范围", "目标零碰 ADS", "目标覆盖", "两组交集"], rows)
    lines.extend([
        "## 分系统闭环结果",
        "",
        "RSS 先取每个用例中自车对两辆背景车的全程最小裕度，再跨用例取分位数。"
        "独立复算先在世界参考系中求垂足，投影落在两段公共顶点时采用路径中的前一段切线。"
        "将速度和航向转入各自的切向与法向后，按同一 RSS 公式核对。"
        "平均耗时含原生环境创建、策略和仿真执行、RSS 复算及环境关闭。出界可能缩短暴露时长，"
        "碰撞比例仅描述本次经物理门禁的条件分布，不能外推到真实道路事故率或独立软件缺陷数。",
        "",
    ])
    for scene, record in scenes.items():
        lines.extend([f"### {TITLES[scene]}", ""])
        table(["ADS", "碰撞数", "碰撞率", "出界", "RSS P5", "P25", "P50", "P75", "P95",
               "转向反号率", "平均每次 s"],
              ([ADS[name], cell["collisions"], f"{cell['collision_rate']:.2%}", cell["offroad"],
                *[f"{x:.4f}" for x in cell["rss_quantiles"]], f"{cell['steering_flip_rate']:.2%}",
                f"{cell['mean_wall_s']:.3f}"] for name, cell in record["ads"].items()))
    lines.extend([
        "## 执行成本与范围",
        "",
        "MetaDrive 0.4.3、Panda3D 1.10.13、NumPy 2.2.6，物理 50 Hz，控制 10 Hz，"
        "规划器按原接口保持动作。每例新建物理世界，CPU 并行 12 个进程，每进程 PyTorch 单线程，未用 GPU 推理。",
        "",
        f"录像解析与拟合 {summary['fit_s']:.2f} s，登记 {summary['registration_s']:.2f} s。"
        f"空路墙钟 {empty['wall_s']:.2f} s，等效仿真 {empty['simulation_s']:,.1f} s。"
        f"摸底首例启动到末例结束 {total['span_s']:,.2f} s，等效仿真 {total['simulation_s']:,.1f} s，"
        f"单次平均耗时 {total['mean_wall_s']:.3f} s，进程执行时间合计 {total['worker_s']:,.2f} s。"
        f"拟合进程和摸底单进程峰值工作集分别为 {summary['fit_peak_bytes'] / 2**20:.1f}、"
        f"{total['peak_worker_bytes'] / 2**20:.1f} MiB。各进程时间有重叠。",
        "",
        "本阶段不读取方法分数，不调整目标名单。后续可在同一池上比较全部六源与 "
        "Route-MPC (Hist)、PPO-Expert (Hist)、CoPO (Hist)、IPPO (Hist) 四源子集，"
        "并单列剔除 IDM-MD 后的七目标结果。本次未执行正式建库和迁移评测。",
        "",
    ])
    if total["pool_wall_s"] is not None:
        lines.insert(-2, f"含进程池启动、记录写入和关闭的摸底墙钟为 {total['pool_wall_s']:,.2f} s。\n")
    if summary.get("interrupted"):
        prior = summary["interrupted"]
        lines.insert(-2, f"此前一批在环岛公共顶点选取了不同的投影切线，RSS 核验中止。"
                     f"该批墙钟 {prior['wall_s']:,.2f} s，已写入的 {prior['records']:,} 条轨迹经独立复核，"
                     f"最大绝对误差为 {prior['reaudit_max_error']:.3g}。"
                     "修正复算的顶点判定后，按相同登记场景完整重跑。上述汇总仅计入完整批次。\n")
    return "\n".join(lines)


def report(pool_wall_s=None, interrupted=None):
    reg = protocol()
    token = sha256_file(REG)
    if SUMMARY.exists():
        previous = read_json(SUMMARY)
        if previous["registration_sha256"] == token:
            if pool_wall_s is None:
                pool_wall_s = previous["pilot"]["pool_wall_s"]
            if interrupted is None:
                interrupted = previous.get("interrupted")
    scenes = {}
    for scene in SCENES:
        scenes[scene] = scene_summary(scene, reg, token)
        print(scene, [v["collisions"] for v in scenes[scene]["ads"].values()], flush=True)
    data = summarize(scenes, reg, token, pool_wall_s)
    if interrupted is not None:
        data["interrupted"] = interrupted
    text = markdown(data)
    if any(term in text for term in ("HRT-JF", "Risk-UCB", "target_", "md_", "_hist", "_round", "_inter", "坐标")):
        raise ValueError("Noncanonical report terminology")
    write_json(SUMMARY, data)
    REPORT.write_text(text, encoding="utf-8")
    print(data["pilot"], flush=True)


if __name__ == "__main__":
    stages = {"fit": fit_models, "empty": empty_audit, "register": register, "pilot": pilot, "report": report}
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        raise SystemExit("Choose fit, empty, register, pilot or report")
    stages[sys.argv[1]]()
