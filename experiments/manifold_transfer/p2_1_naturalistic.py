"""Held-out joint diagnostics, equal-record histories and frozen extrapolation."""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

from testing_methods.history_transfer.joint_learning import source_subset, train_target
from testing_methods.history_transfer.joint_likelihood import prior_moments
from testing_methods.history_transfer.training import DEFAULT
from . import naturalistic_gmm as gmm
from . import stage_r_u1v2 as stage
from .phase2b_inputs import BANKS, G, SEEDS, check, read, refs, runner, sha256_file

ARMS = (stage.OURS, stage.U1, "embed_only", "CM-SPGP")
PAIRS = {gmm.MERGE: (0, 28), gmm.SCP: (1, 0), gmm.LEFT: (3, 0)}
STRESS = dict(label="跨支撑强外推压力测试", extrapolation_stress_test=True)
# stratified_ramp.BOUNDS[0], copied as constants because the collection module imports a simulator.
RAMP = [[(25, 42), (7.5, 11), (7, 11), (-1, .12), (12, 23), (2.5, 5)],
        [(25, 42), (9, 11), (8, 12), (.8, 2.8), (12, 18), (4, 5.5)],
        [(23, 38), (7, 10), (8, 11), (1.6, 4), (23, 31), (1, 2.7)]]
M4 = ("target_linear_mpc", "md_ppo_expert", "copo_inter", "ippo_inter")


def exid(recording):
    """Recompute both directed pair tables from the Test CSVs, avoiding a training cache dependency."""
    import pandas as pd
    from scipy.spatial import cKDTree
    p = gmm.DATA / "exiD/data" / f"{recording:02d}"
    rate = int(pd.read_csv(f"{p}_recordingMeta.csv").iloc[0].frameRate)
    tracks = pd.read_csv(f"{p}_tracksMeta.csv")
    cars = tracks.loc[tracks["class"].isin(["car", "van", "truck_bus", "truck", "bus"]), "trackId"]
    cols = ["frame", "trackId", "xCenter", "yCenter", "xVelocity", "yVelocity"]
    rows = pd.read_csv(f"{p}_tracks.csv", usecols=cols)
    a = rows.loc[(rows.frame % rate == 0) & rows.trackId.isin(cars), cols].to_numpy(float)
    speed = np.linalg.norm(a[:, 4:], axis=1)
    a = a[(speed >= 2) & (speed <= 45)]
    speed = np.linalg.norm(a[:, 4:], axis=1)
    i, j = cKDTree(a[:, [0, 2, 3]] * [150, 1, 1]).query_pairs(110, output_type="ndarray").T
    i, j = np.r_[i, j], np.r_[j, i]
    unit = a[:, 4:] / speed[:, None]
    e, b, dx = unit[i], unit[j], a[j, 2:4]-a[i, 2:4]

    def cross(x, y):
        return x[:, 0]*y[:, 1]-x[:, 1]*y[:, 0]

    sine, cos = cross(e, b), (e*b).sum(1)
    div = np.where(abs(sine) > 1e-6, sine, 1.)
    d, other = cross(dx, b)/div, cross(dx, e)/div
    delta = other/speed[j]-d/speed[i]
    l, w = (dx*e).sum(1), abs(cross(dx, e))
    merge = ((d > 5) & (d < 85) & (other > 0) & (other < 105) & (abs(delta) <= 6)
             & (cos > .7) & (abs(sine) > .02))
    rear = (cos > .96) & (w > 2) & (w < 8) & (l < -5) & (l > -80)
    return dict(Merging=np.column_stack((i, j, d, speed[i], speed[j], delta))[merge],
                passer=np.column_stack((i, j, -l, speed[j]-speed[i]))[rear])


def observations(scene, stored):
    domain = scene.split("_")[0]
    groups = stored["recordings"][domain]
    train, val, test = map(set, groups)
    check(not (train & val or train & test or val & test), "Recording overlap")
    if domain == "highD":
        a = gmm.highd(groups)[0][scene]
    else:
        a = np.vstack([gmm.simultaneous(domain, i, groups, exid(i) if domain == "exiD" else None)[0][scene]
                       for i in sorted(test)])
    x = a[gmm.check_rows(groups, domain, a) == 2]
    model = stored["models"][scene]
    check(len(x) == model["samples"][2] and sorted(set(x[:, 0])) == model["observed_recordings"][2],
          "Test sample drift")
    x = x[:, 2:].copy()
    if model["speed_range"]:
        lo, hi = model["speed_range"]
        x[:, 0] = (x[:, 0]-lo)/(hi-lo)
    return x


def draws(model, n, seed, variants=None):
    rng = np.random.Generator(np.random.PCG64(seed))
    blocks = []
    for _ in range((n+4095)//4096):
        k = rng.choice(model["components"], size=4096, p=model["weights"])
        z = np.asarray(model["means"])[k] + np.einsum(
            "ijk,ik->ij", np.linalg.cholesky(model["covariances"])[k], rng.standard_normal((4096, 6)))
        if variants:
            rng.integers(variants, size=len(z))
        blocks.append(z*model["scale"]+model["center"])
    return np.vstack(blocks)[:n]


def divergence(left, right):
    a, b, c = cdist(left, left), cdist(right, right), cdist(left, right)
    energy = float(2*c.mean()-a.mean()-b.mean())
    mmd2 = {}
    for h in (.5, 1., 2., 4.):
        aa, bb, ab = (np.exp(-np.square(x)/(2*h*h)).mean() for x in (a, b, c))
        mmd2[str(h)] = float(max(0., aa+bb-2*ab))
    return dict(energy=energy, energy_distance=float(np.sqrt(max(0., energy))),
                rbf_mmd2=mmd2, multi_rbf_mmd=float(np.sqrt(np.mean(list(mmd2.values())))))


def diagnostics(scene):
    stored = read(G / "gmm_models.json.gz")
    model = stored["models"][scene]
    plan = stage.registration()["plans"][scene]
    bank = plan["target"]
    test = observations(scene, stored)
    pre = draws(model, bank["attempts"], bank["seed"], len(plan["routes"]["variants"]))
    accepted = np.asarray([c["features"] for c in bank["cases"]])
    # The recorded bank binds both the proposal sequence and all physical rejection gates.
    # A sparse set of passing rows can be spread across over a million exiD proposals.
    from scipy.spatial import cKDTree
    distance, ids = cKDTree(pre).query(accepted, workers=1)
    check(np.all(np.diff(ids) > 0) and np.isfinite(distance).all() and
          np.allclose(pre[ids], accepted, rtol=1e-10, atol=1e-10), "Proposal sequence drift")
    check(ids[-1]+1 == len(pre), "Rejection count")
    post = np.asarray([c["row"][1:] for c in bank["cases"]])
    if scene in (gmm.LVD, gmm.CUT):
        v, gap, lead, event, offset, other = post.T
        u = (v-10)/5.5 if scene == gmm.LVD else (v-10.5)/5.3
        post = np.column_stack((u, gap/v, 1-lead/v, event, offset/v, other/v-1))
    center, scale = np.asarray(model["center"]), np.asarray(model["scale"])

    def logp(values):
        terms = gmm.log_components((values-center)/scale, model["weights"], model["means"], model["covariances"])
        return logsumexp(terms, axis=1)-np.log(scale).sum()

    mass = logp(draws(model, 65536, 202))
    scores = logp(test)
    before_scores = np.concatenate([logp(pre[i:i+32768]) for i in range(0, len(pre), 32768)])
    after_scores = logp(post)
    ll = float(scores.mean())
    err = stage.u1.discrepancy(ll, gmm.likelihood(test, model))
    check(np.isclose(ll, model["test_ll"], atol=1e-10, rtol=1e-10), "Test likelihood drift")
    levels = (.50, .80, .90)
    hdr = {}
    for p in levels:
        threshold = float(np.quantile(mass, 1-p, method="linear"))
        empirical = float(np.quantile(scores, 1-p, method="linear"))
        hdr[str(p)] = dict(log_threshold=threshold, reference_mass=float(np.mean(mass >= threshold)),
                            test_coverage=float(np.mean(scores >= threshold)), empirical_test_threshold=empirical,
                            empirical_test_mass=float(np.mean(scores >= empirical)),
                            pre=float(np.mean(before_scores >= threshold)), post=float(np.mean(after_scores >= threshold)))
    quantiles = [.005, .025, .05, .25, .5, .75, .95, .975, .995]
    rng = np.random.default_rng(202)
    arrays = dict(test=test, before=pre, after=post)
    samples, boxes = {}, {}
    for key, values in arrays.items():
        ids = rng.choice(len(values), min(1200, len(values)), replace=False)
        samples[key] = (values[ids]-center)/scale
        q = np.quantile(values, quantiles, axis=0)
        boxes[key] = dict(n=len(values), mean=values.mean(0).tolist(), quantiles=q.tolist(),
                          test_box_coverage={str(p): float(((test >= q[j]) & (test <= q[-j-1])).all(1).mean())
                                             for j, p in enumerate((.99, .95, .90))})
    jac = np.log(np.diff(model["speed_range"])[0]) if model["speed_range"] else 0.
    return dict(fields=model["fields"], test_recordings=stored["recordings"][scene.split("_")[0]][2],
                test_ll=ll, test_ll_observed_speed=float(ll-jac), hdr=hdr, max_error=err,
                threshold="linear quantile 1-p of frozen Train+Val log density, 65536 PCG64(202) draws, >=. "
                          "Test quantile is diagnostic only",
                divergence_protocol="Train z units, Euclidean V statistic, RBF exp(-d²/2h²), equal weights, "
                                    "PCG64(202), without replacement up to 1200 in Test/before/after order",
                divergence={k: divergence(samples["test"], samples[k]) for k in ("before", "after")},
                proposal_seed=bank["seed"], rejected=bank["rejected"], boxes=boxes, quantiles=quantiles,
                box_definition="componentwise equal-tailed quantiles. Test coverage requires all six features",
                proposal_definition="all draws up to the last accepted bank case. Post uses executed speeds",
                speed_range=model["speed_range"],
                mean_shift=(post.mean(0)-pre.mean(0)).tolist(), median_shift=(
                    np.median(post, axis=0)-np.median(pre, axis=0)).tolist(), channel=stage.BINARY), {}


def balanced(history, count):
    check(len(history) == 6 and count in (4, 6), "Diversity design")
    ids = np.random.default_rng(1301).permutation(600)
    if count == 4:
        chosen = [a for a in history if a.source_id in M4]
    else:
        # Six cyclic 100-case blocks. Every case occurs in four archives under either design.
        chosen = [source_subset(a, np.sort(np.roll(ids, 100*i)[:400])) for i, a in enumerate(history)]
    from collections import Counter
    multiplicity = Counter(s.coordinate() for a in chosen for s in a.scenarios)
    check(len(multiplicity) == 600 and set(multiplicity.values()) == {4}, "Unequal coverage")
    return chosen, dict(records=sum(multiplicity.values()), sources=count, unique_cases=len(multiplicity),
                        per_case=4, per_source=2400//count, seed=1301,
                        shared_cases_sha256=runner.digest(sorted(multiplicity)),
                        assignments={a.source_id: runner.digest([s.scenario_id for s in a.scenarios])
                                     for a in chosen})


@lru_cache(2)
def trained(scene, count):
    _, history, pool = stage.natural(scene)
    chosen, info = balanced(history, count)
    with TemporaryDirectory() as tmp:
        base, scale = train_target(chosen, Path(tmp)/"joint.pt", lambda_r=.1,
                                   config=replace(DEFAULT, device="cpu", steps=1500, budget=180))
    check([layer.out_features for layer in base.embedding if isinstance(layer, torch.nn.Linear)] == [32]*4
          and sum(isinstance(layer, torch.nn.ReLU) for layer in base.embedding) == 3, "Capacity")
    info.update(steps=1500, optimizer="Adam", lambda_r=.1, kernel=type(base).__name__,
                state_sha256=hashlib.sha256(b"".join(v.numpy().tobytes() for v in base.state_dict().values())).hexdigest())
    return stage.model_inputs(base, scale, chosen, pool), info


def envelope(scene, rows):
    j, expected = PAIRS[scene]
    spec = read(BANKS[j]/"registration.json")
    bounds = np.asarray(RAMP if j == 0 else spec["domain"]["bounds"])
    mask = ((rows[:, None] >= bounds[:, :, 0]) & (rows[:, None] <= bounds[:, :, 1])).all(2).any(1)
    check(len(mask) == 1200 and int(mask.sum()) == expected, "D3 support drift")
    return dict(inside=int(mask.sum()), fraction=float(mask.mean()), total=len(mask), strata=bounds.tolist(),
                wide_scene=BANKS[j].name, slot=f"MD-S{j+1}", **STRESS)


@lru_cache(3)
@torch.no_grad()
def transfer(scene):
    path, history, _ = stage.wide(BANKS[PAIRS[scene][0]].name)
    base, scale, _ = stage.frozen(path)
    plan = stage.registration()["plans"][scene]["target"]["cases"]
    physical = np.asarray([c["row"] for c in plan])
    values = physical[:, 1:]
    info = envelope(scene, values)
    domain = history[0].domain
    limits = np.array(list(domain.bounds.values()))
    routes, = domain.categories.values()
    check(set(map(str, physical[:, 0].astype(int))) <= set(routes), "Route mismatch")
    check(not {tuple(c["row"]) for c in plan}.intersection(
        map(tuple, read(BANKS[PAIRS[scene][0]]/"registration.json")["design"]["history"]["coordinates"])),
        "D3 history overlap")
    # Do not use Domain.validate here. Extrapolated features must remain outside the training box.
    x = np.column_stack(((values-limits[:, 0])/np.diff(limits).ravel(),
                         physical[:, :1] == np.array(routes, int)[None, :]))
    encoded = base.features(x)
    moments = [prior_moments(base, a, encoded, scale) for a in history]
    means, blocks = [torch.stack(v).numpy() for v in zip(*moments)]
    src = dict(names=[a.source_id for a in history], means=means, blocks=blocks,
               weights=np.full(len(history), 1/len(history)))
    info.update(model=sha256_file(path), min_encoded=float(x.min()), max_encoded=float(x.max()))
    return dict(base=base, x=x, sources=stage.source_metadata(base, history, src)), info


def units():
    for scene in gmm.SCENES:
        yield dict(cohort="HDR", scene=scene)
    for scene, ads, _ in sorted(refs("gmm")):
        for count in ([4, 6, 0] if scene in PAIRS else [4, 6]):
            yield dict(cohort="D3" if not count else f"m{count}", scene=scene, ads=ads, count=count)


def run(job, smoke=False):
    scene = job["scene"]
    if job["cohort"] == "HDR":
        return diagnostics(scene)
    count, ads = job["count"], job["ads"]
    public, info = trained(scene, count) if count else transfer(scene)
    _, history, pool = stage.natural(scene)
    y = stage.truth(scene, ads)
    groups, outside = stage.masks(history, history[0].domain.features(pool), y)
    ledger, rows = {}, []
    for seed in SEEDS[:1] if smoke else SEEDS:
        initial = stage.initial_indices(len(y), 20, seed)
        check(initial == refs("gmm")[scene, ads, ""][seed]["initial"], "Unmatched GMM prefix")
        arms = {}
        for arm in ARMS[:1] if smoke else ARMS:
            entry = stage.metered(pool, y, initial, 180, lambda c: stage.binary(
                c, **public, arm=arm, initial=initial, budget=180))
            ledger[f"{seed}/{arm}"] = entry
            arms[arm] = stage.discovery(entry, y, groups, outside, seed, 100)
        rows.append(dict(seed=seed, arms=arms))
    return dict(**info, rows=rows, channel=stage.BINARY), ledger
