"""P3-2 retrospective design. Scene choice uses no selector scores.

Support means the weakest historical source's number of native collisions in
800 cases. The sealed history verification files give minima 1, 40, 3, 52
for S1..S4. S1 is the sparse source stress test. S4 is the balanced nominal
case (52..80 per source, all eight targets admitted). S2 is the specified
leverage case. Slot names are NOT the registered physical variants: S2 uses
reverse order and S4 uses sequential conflicts. Use the bank public encoders
and their registered three boxes, categories and .01 resolution unchanged.
"""
from collections import defaultdict
from functools import lru_cache
from math import fsum, sqrt
from pathlib import Path

import numpy as np

from experiments.storage import read_json, sha256_file

from . import require
from .coupled_traffic_design import HISTORY, NAMES, TARGETS

LOW = Path("results/low_rate")
EXPANSION = Path("results/manifold_transfer/platform_b_expansion")
BANKS = {
    "MD-S1": LOW / "pilot/ramp_arrival_strata",
    "MD-S2": LOW / "confirmation/banks/two_vehicle_unsignalized_intersection",
    "MD-S3": LOW / "confirmation/banks/two_vehicle_t_junction_merge",
    "MD-S4": LOW / "confirmation/banks/two_vehicle_unprotected_left_turn",
}
SCENES = ("MD-S1", "MD-S2", "MD-S4")
LAYERS = ("init", "hist", "target", "joint")
UNARCHIVED = {(s, a) for s in ("MD-S1", "MD-S3") for a in ("cl_inter", "frenet_lattice")}
FIXED_SEED = 1301


def check_disjoint(history, target):
    h, t = set(map(tuple, history)), set(map(tuple, target))
    require(len(h) == len(history) and len(t) == len(target), "Duplicate case")
    require(h.isdisjoint(t), "History/target overlap")


@lru_cache(None)
def registration(scene):
    spec = read_json(BANKS[scene] / "registration.json")
    require(tuple(spec["roster"]["history"]) == HISTORY, "Changed source roster")
    h, t = (spec["design"][s]["coordinates"] for s in ("history", "target"))
    require(len(h) == 800 and len(t) == 1200, "Incomplete bank")
    check_disjoint(h, t)
    return spec


def admission_matrix():
    path = EXPANSION / "admission_audit.json"
    audit = read_json(path)
    require(audit["admitted"] == ["coptidice", "md_idm_policy"] and
            audit["registration"] == sha256_file(EXPANSION / "registration_round2.json"),
            "Unexpected expansion protocol")
    rows = []
    for scene, root in BANKS.items():
        spec = registration(scene)
        meta = audit["protocol"]["screens"][root.name]
        ref = sha256_file(root / "registration.json")
        require(ref == meta["bank"] and meta["scene"] == spec["scene"], "Stale admission")
        original = spec["roster"]["target"]
        require(set(original) == {a for a in TARGETS if a not in audit["admitted"]
                                  and (scene, a) not in UNARCHIVED}, "Changed primary roster")
        for ads in TARGETS:
            admitted = ads in original
            row = dict(scene=scene, variant=spec["scene"], ads=NAMES[ads], ads_id=ads,
                       registration=ref, source=(root / "registration.json").as_posix(),
                       reasons=[], status="registered")
            if ads in audit["admitted"]:
                candidate = audit["candidates"][ads]
                gate = candidate["screens"][root.name]
                admitted = gate["passed"]
                require(candidate["admitted"] and admitted == (root.name in candidate["passed_scenes"])
                        and gate["executions"] == 200, "Expansion screen mismatch")
                row.update(source=path.as_posix(), status="archived", reasons=gate["reasons"],
                           screen_n=gate["executions"], screen_collisions=gate["collisions"],
                           background=gate["background"], noncollision_offroad=gate["noncollision_offroad"])
            elif not admitted:
                row.update(status="unarchived", reasons=["Absent from the registered target roster"])
            rows.append(dict(row, admitted=admitted, cohort="primary" if admitted else "external_validity"))
    require(len(rows) == 32 and sum(r["admitted"] for r in rows) == 26, "Changed admission matrix")
    return rows


def seeds(scene, layer, repeat):
    """Pair like perturbations with joint. Independent streams within each repeat."""
    require(layer in LAYERS and repeat >= 0, "Invalid design cell")
    start = 320000 + 12 * repeat + 3 * SCENES.index(scene)
    return dict(init=start if layer in ("init", "joint") else FIXED_SEED,
                hist=start+1 if layer in ("hist", "joint") else None,
                target=start+2 if layer in ("target", "joint") else None)


def stratified_indices(coordinates, strata, seed, collisions=None):
    """Sample 4/5 without replacement. Largest remainders first within each
    collision class, so each class total is rounded only once. Preserve public
    bank order, never expose strata or labels to the selector.
    """
    check_disjoint(coordinates, [])
    n = len(coordinates)
    labels = [False]*n if collisions is None else collisions
    groups = defaultdict(list)
    for i, (y, h) in enumerate(zip(labels, strata, strict=True)):
        groups[bool(y), h].append(i)
    require(len(labels) == n and n % 5 == 0, "Expected complete blocks")
    rng = np.random.default_rng(seed)
    selected = []
    for y in (False, True):
        keys = [k for k in sorted(groups) if k[0] == y]
        counts = {k: 4*len(groups[k])//5 for k in keys}
        extra = round(.8*sum(len(groups[k]) for k in keys)) - sum(counts.values())
        for k in sorted(keys, key=lambda k: -(4*len(groups[k]) % 5))[:extra]:
            counts[k] += 1
        for k in keys:
            selected.extend(rng.choice(groups[k], counts[k], replace=False).tolist())
    require(len(set(selected)) == len(selected) == 4*n//5, "Invalid sample")
    return sorted(selected)


def public(scene, split, design=None):
    from experiments.low_rate import confirmation_bank, ramp_models
    spec = registration(scene)
    if design is not None:
        spec = dict(spec, design={split: design})
    return (ramp_models if scene == "MD-S1" else confirmation_bank).public(spec, split)


@lru_cache(16)
def fresh_design(scene, repeat):
    """Generate both pools against one exclusion set of rounded native states."""
    from experiments.low_rate import confirmation_design, replacement_screen, stratified_ramp
    from experiments.low_rate.design import MD, native_key
    spec = registration(scene)
    if scene == "MD-S1":
        def key(row):
            return native_key(MD, row)

        def sample(n, seed, seen):
            return stratified_ramp.sample(spec["scene"], "base", n, seed, seen)
    else:
        stations = confirmation_design.geometry()

        def key(row):
            return replacement_screen.key(spec["domain"]["kind"], row, stations)

        def sample(n, seed, seen):
            return replacement_screen.sample(spec["domain"], spec["level"], n, seed, seen, stations)

    seen = {key(x) for part in spec["design"].values() for x in part["coordinates"]}
    require(len(seen) == 2000 and not any(isinstance(k, str) for k in seen), "Native overlap")
    # Earlier repeats are also reserved, independently of shard execution order.
    for i in range(repeat+1):
        seed = seeds(scene, "joint", i)
        h = sample(800, seed["hist"], seen)
        t = sample(1200, seed["target"], seen)
    check_disjoint(h["coordinates"], t["coordinates"])
    return dict(history=h, target=t)


def decompose(values):
    """One-factor sample variances divided by joint sample variance.

    Signed residual retains interactions and sampling error. Negative residuals
    are possible. With zero joint variance the shares are undefined.
    """
    require(set(values) == set(LAYERS), "Expected four layers")
    x = np.asarray([values[k] for k in LAYERS], dtype=float)
    require(x.ndim == 2 and x.shape[1] >= 2 and np.isfinite(x).all(), "Invalid repeats")
    stats, errors = {}, []
    for layer, a in zip(LAYERS, x):
        mean = float(a[0]) if np.ptp(a) == 0 else fsum(a)/len(a)
        variance = fsum((v-mean)**2 for v in a)/(len(a)-1)
        q1, q3 = np.quantile(a, [.25, .75])
        stats[layer] = dict(mean=mean, variance=variance, sd=sqrt(variance),
                            iqr=float(q3-q1), min=float(a.min()), max=float(a.max()),
                            repeats=a.tolist())
        errors.extend([abs(np.var(a, ddof=1)-variance), abs(np.std(a, ddof=1)-sqrt(variance))])
    total = stats["joint"]["variance"]
    components = {k: stats[k]["variance"] for k in LAYERS[:-1]}
    components["residual"] = total - fsum(components.values())
    error = float(max(errors))
    require(error < 1e-12, "Variance audit failed")
    return dict(layers=stats, components=components, nonfinite=0, max_error=error,
                shares={k: v/total if total else None for k, v in components.items()})
