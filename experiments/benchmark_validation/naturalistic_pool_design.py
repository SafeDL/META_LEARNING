"""Prospective P3-1 design. Only public coordinates and frozen GMM parameters."""
from collections import Counter
from functools import lru_cache
from itertools import product
from math import fsum
from types import SimpleNamespace

import numpy as np

from experiments.manifold_transfer import naturalistic_gmm as gmm
from experiments.storage import read_json, sha256_file

from . import COUNTS, GATE, digest, require

SCENES = gmm.SCENES
HISTORY, EXISTING_TARGETS = tuple(gmm.ADS)[:6], tuple(gmm.ADS)[6:]
NEW_NONLEARNING = ("route_beam", "route_nonlinear_mpc", "route_uct")
NEW_LEARNING_CANDIDATES = ("bcql", "md_cdt", "md_cpq_hist", "bearl", "ts2c_bc_teacher", "md_td3_fresh")
DEFAULT_NEW_TARGETS = (*NEW_NONLEARNING, "bcql")
SEEDS = dict(screen=63020, history=64020, target=65020)
BANK = gmm.OUT / "bank_registration.json"


@lru_cache(None)
def _public():
    bank, pilot = read_json(BANK), read_json(gmm.REG)
    require(bank["models_sha256"] == pilot["models_sha256"] == sha256_file(gmm.MODELS)
            and bank["pilot_sha256"] == sha256_file(gmm.REG)
            and tuple(bank["history"]) == HISTORY and tuple(bank["targets"]) == EXISTING_TARGETS,
            "Frozen GMM chain changed")
    return bank["plans"], pilot["plans"], gmm.existing_cases(), read_json(gmm.MODELS)["models"]


def designs(scene):
    variants = _public()[0][scene]["routes"]["variants"]
    return [SimpleNamespace(stations=variants[str(i)]["stations"]) for i in range(len(variants))]


def keys(scene, row, geometry):
    design = geometry[row[0]]
    return gmm.exclusion_key(scene, row, design), gmm.physical_key(scene, row, design.stations)


@lru_cache(None)
def _reserved(scene):
    bank, pilot, old, _ = _public()
    geom = designs(scene)
    legacy = {gmm.exclusion_key(scene, r, geom[0 if scene in (gmm.LVD, gmm.CUT) else r[0]], True)
              for r in old[scene]}
    require(len(legacy) == bank[scene]["excluded"]["existing"] > 0, "Incomplete legacy bank")
    seen, physical = legacy.copy(), set()
    counts = dict(legacy=len(legacy))
    for split, n in (("pilot", 150), ("history", 600), ("target", 1200)):
        cases = (pilot[scene] if split == "pilot" else bank[scene][split])["cases"]
        require(len(cases) == n, "Incomplete " + split)
        for c in cases:
            k, p = keys(scene, c["row"], geom)
            require(k not in seen and p not in physical and p == tuple(c["physical_key"]),
                    "Changed old pool")
            seen.add(k)
            physical.add(p)
        counts[split] = n
    return frozenset(seen), frozenset(physical), counts


def load_existing_exclusions(scene):
    return _reserved(scene)[0]


@lru_cache(None)
def _physical():
    bank, pilot, *_ = _public()
    return frozenset(tuple(c["physical_key"]) for s in SCENES
                     for part in (pilot[s], bank[s]["history"], bank[s]["target"]) for c in part["cases"])


def generate_pool_specs(scene, counts=None, *, gate=None):
    """The callback accepts one row. Ungated proposals are for offline tests only."""
    counts = COUNTS if counts is None else counts
    require(set(counts) == set(COUNTS) and all(type(n) is int and n > 0 for n in counts.values()),
            "Expected three positive sample sizes")
    model, geom = _public()[3][scene], designs(scene)
    lo, hi = np.asarray(model["support"])
    means, chol = np.asarray(model["means"]), np.linalg.cholesky(model["covariances"])
    seen, physical = set(load_existing_exclusions(scene)), set(_physical())
    plan = {}
    for split in COUNTS:
        seed = SEEDS[split] + SCENES.index(scene)
        rng = np.random.Generator(np.random.PCG64(seed))
        cases, rejected = [], Counter()
        while len(cases) < counts[split]:
            labels = rng.choice(len(means), size=4096, p=model["weights"])
            z = means[labels] + np.einsum("ijk,ik->ij", chol[labels], rng.standard_normal((4096, 6)))
            variants = rng.integers(len(geom), size=len(labels))
            for variant, x in zip(variants.tolist(), z * model["scale"] + model["center"], strict=True):
                if not ((x >= lo) & (x <= hi)).all():
                    rejected["support"] += 1
                    continue
                values = gmm.physical(scene, x)
                if values is None:
                    rejected["domain"] += 1
                    continue
                row = [variant, *map(float, values)]
                k, p = keys(scene, row, geom)
                if k in seen or p in physical:
                    rejected["duplicate"] += 1
                    continue
                gaps = gate(row) if gate else None
                if isinstance(gaps, str):
                    rejected[gaps] += 1
                    continue
                seen.add(k)
                physical.add(p)
                cases.append(dict(row=row, features=x.tolist(), clearance=gaps,
                                  physical_key=list(p), exclusion_key=list(k)))
                if len(cases) == counts[split]:
                    break
        plan[split] = dict(seed=seed, accepted=len(cases), rejected=dict(rejected),
                           attempts=len(cases)+sum(rejected.values()), cases=cases)
    plan["audit"] = verify_disjoint_pools(scene, plan, counts, gated=gate is not None)
    return plan


def verify_disjoint_pools(scene, plan, counts=None, *, gated=False, shared=None):
    geom, model = designs(scene), _public()[3][scene]
    lo, hi = np.asarray(model["support"])
    reserved, _, sizes = _reserved(scene)
    physical = set(_physical()) if shared is None else shared
    seen = set(reserved)
    hashes = {}
    for split in COUNTS:
        part = plan[split]
        n = part["accepted"]
        require(n == len(part["cases"]) > 0 and (counts is None or counts[split] == n)
                and part["attempts"] == n + sum(part["rejected"].values())
                and part["seed"] == SEEDS[split]+SCENES.index(scene), "Invalid split")
        for c in part["cases"]:
            row, x = c["row"], np.array(c["features"])
            k, p = keys(scene, row, geom)
            require(row[0] in range(len(geom)) and ((x >= lo) & (x <= hi)).all()
                    and gmm.physical(scene, x) == row[1:] and k == tuple(c["exclusion_key"])
                    and p == tuple(c["physical_key"]) and k not in seen
                    and p not in physical and p not in _physical(), "Overlapping or changed case")
            if gated:
                gaps = c["clearance"]
                require(gaps and min(gaps["spawn_m"]) > .6
                        and gaps["background_m"] - gaps["between_samples_bound_m"] > .8, "Geometry")
            seen.add(k)
            physical.add(p)
        hashes[split] = digest(part)
    return dict(excluded=sizes, excluded_sha256=digest(sorted(reserved)), overlap=0,
                split_sha256=hashes, gated=gated)


def assess(rows, empty):
    reasons = []
    hits = sum(r["collision"] for r in rows)
    off = sum(r["offroad"] and not r["collision"] for r in rows)
    bg = sum(r["background_contact"] for r in rows)
    if not empty or any(r["collision"] or r["offroad"] or not r["progress_m"] > 0 for r in empty):
        reasons.append("empty_road")
    if len(rows) != COUNTS["screen"]:
        reasons.append("incomplete_screen")
    if not GATE["min_hits"] <= hits <= GATE["max_hits"]:
        reasons.append("hits")
    if off > GATE["max_noncollision_offroad"]:
        reasons.append("noncollision_offroad")
    if bg > GATE["max_background"]:
        reasons.append("background")
    return dict(passed=not reasons, reasons=reasons, hits=hits, noncollision_offroad=off,
                background=bg, n=len(rows))


def paired_block_stats(deltas):
    """Exact two-sided randomization including ties, percentile paired-block bootstrap."""
    x = np.asarray(list(deltas), dtype=float)
    b = len(x)
    require(x.shape == (b,) and 1 <= b <= 12 and np.isfinite(x).all(), "Invalid ADS blocks")
    # Common power-of-two denominator avoids tolerance-dependent permutation ties.
    ratios = [v.as_integer_ratio() for v in x]
    den = max(d for _, d in ratios)
    scaled = [n*(den//d) for n, d in ratios]
    threshold = abs(sum(scaled))
    extreme = sum(abs(sum(a*s for a, s in zip(scaled, signs))) >= threshold
                  for signs in product((-1, 1), repeat=b))
    estimate = float(x.mean())
    error = abs(estimate - fsum(x)/b)
    require(error < 1e-12, "Block sum drift")
    means = np.random.default_rng(63019).choice(x, (10000, b)).mean(axis=1)
    return dict(B=b, estimate=estimate, interval=np.quantile(means, [.025, .975]).tolist(),
                p=extreme/2**b, p_min=2.**(1-b), max_error=error)
