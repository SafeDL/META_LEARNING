"""Symmetric, independent platform admission. Only physical observations enter the gates."""

from pathlib import Path

import numpy as np

from experiments.parallel import initialize_worker
from experiments.storage import freeze, read_json, sha256_file, write_json

from . import standard_benchmark as first
from .standard_benchmark import EMPTY, LEVELS, A, B, N, disjoint, exposure, identity

ROOT = Path("results/manifold_transfer/symmetric_benchmark")
REG = ROOT / "registration.json"
AUDIT = ROOT / "admission_audit.json"
OBS = first.ROOT / "natural/observations.npz"
SCENES = {"B": B, "A": A}
HISTORY = dict(A=first.HISTORY["A"], B=dict(
    planning=["target_linear_mpc", "route_idm_mobil", "route_fvdm_lane", "route_beam"],
    learning=["md_ppo_expert", "copo_inter", "ippo_inter"]))
CANDIDATES = dict(
    A=dict(first.CANDIDATES["A"], learning=["target_ppo", "online_mc_ppo", "target_dqn",
                                           "continuous_sac", "social_attention_ddqn"]),
    B=dict(first.CANDIDATES["B"], learning=["md_ppo_hist", "coptidice", "di_drive_macro_dqn",
                                           "ccppo_round", "cl_inter"]))
SIZES = {"B": [(3, 3), (3, 2), (2, 2)], "A": [(8, 8), (6, 6)]}
SEEDS = [11, 23, 37, 53, 71]
FROZEN = "05755dd67dbec6cf14c5da093aed877fb79da63dc682ed6b4da9f2f27057001a"


def strata(scene, i):
    speed = [20, 34]
    if scene == "LVD":
        return [[speed, [0, (8, 10, 11)[i]], [12, (65, 55, 48)[i]],
                 [[1.5, 5.5], [2, 6.2], [2.5, 7]][i]]]
    if scene == "Cut-In":
        return [[speed, [0, (9, 10, 12)[i]], [[8, 48], [6, 42], [5, 36]][i],
                 [1, (3, 2.6, 2.2)[i]]]]
    if scene == "Cut-Out":
        return [[speed, [12, 65], [95-10*i, 215-20*i], [1, 2.4]]]

    scale = (1.30, 1., .72)[i]

    def window(center, half):
        return [round(center + sign * scale * half, 5) for sign in (-1, 1)]

    if scene == "Merging":
        common = [window(32, 10), [7.8, 13.5], [7.7, 13.5]]
        return [[*common, t, [13, 30], [1.25, 5.5]]
                for t in (window(2.8-.42*i, 1.12), window(0, .85))]
    if scene == "Roundabout":
        common = [window(19, 5.7), [5.2, 8.45], [4.9, 8.4]]
        return [[*common, t, [3.4, 7.5], window(4.4-.35*i, 1.16)]
                for t in (window(1.84-.42*i, .76), window(0, .74))]
    common = ([window(33.5, 5.7), [8.3, 12.3], [5.4, 9.4]] if scene == "SCP" else
              [window(25.5, 4.65), [6.4, 9.6], [5.4, 9.4]])
    early = window(-2.26+.29*i, .59)
    late = window(2.65-.32*i, .73)
    focus = window(0, .56)
    return [[*common, t, [4.7, 7.8], lag] for t, lag in
            ((early, late), (focus, late), (early, focus))]


def old_keys(scene, prior):
    keys = first.old_bank(scene) if scene in A else set()
    if scene in B[:3]:
        from .platform_b_expand import BANKS, ISO
        bank = read_json(BANKS[(0, 1, 3)[B.index(scene)]] / "registration.json")
        for part in bank["design"].values():
            keys.update(identity(scene, row) for row in part["coordinates"])
        if scene == B[0]:
            keys.update(identity(scene, row) for row in read_json(ISO)["rows"])
    for plan in prior["designs"][scene]["levels"].values():
        for stage in ("screen", "history", "evaluation"):
            keys.update(identity(scene, row) for row in plan[stage])
    assert None not in keys
    return keys


def registration():
    from . import platform_b_expand as platform
    from .evaluate import frozen
    from .standard_benchmark_collect import EXTRA
    initialize_worker()
    assert frozen()[0] == FROZEN
    platform.paths()
    versions = platform.runtime()
    prior = read_json(first.REG)
    assert sha256_file(OBS) == prior["observations"]
    designs = {}
    for j, scene in enumerate(B+A):
        seen = old_keys(scene, prior)
        old = len(seen)
        levels = {}
        for i, level in enumerate(LEVELS):
            boxes = strata(scene, i)
            pressure = (.075, .155, .27)[i] if scene in B else 0.
            seed = 46100 + j*100 + i*10
            limits = np.asarray(boxes)
            bounds = np.column_stack((limits[:, :, 0].min(0), limits[:, :, 1].max(0)))
            pools = {stage: first.draw(scene, boxes, pressure, seed+k, n, seen)
                     for k, (stage, n) in enumerate((("screen", N), ("history", 600), ("evaluation", 1000)))}
            if scene == "Cut-In":
                assert all(r[2] > 0 for rows in pools.values() for r in rows)
            levels[level] = dict(strata=boxes, pressure=pressure, seed=seed, bounds=bounds.tolist(), **pools)
        assert len(seen) == old + 5250
        if scene == B[-1]:
            disjoint([k[:5] for k in seen])
        designs[scene] = dict(fields=first.FIELDS[scene], data=first.DATASETS[scene],
                              reference=first.STANDARDS[scene], levels=levels, old_count=old, overlap=0)
        print(scene, old, flush=True)
    return freeze(REG, dict(
        designs=designs, recordings=prior["recordings"], observations=prior["observations"],
        observation_file=OBS.as_posix(), mapping=prior["mapping"], versions=versions,
        history=HISTORY, candidates=CANDIDATES, routes={**platform.ROUTE, **EXTRA}, frozen=FROZEN,
        original_stop=sha256_file(first.AUDIT), original_protocol=sha256_file(first.REG),
        workers=dict(B=12, A=14), seeds=SEEDS, budget=180, prefix=[20, 5], beta=.5,
        bootstrap=dict(unit="whole ADS", seed=202, draws=10000),
        standards_scope=prior["standards_scope"], selection_physical_calls=0,
        sampling="Uniform A. B ordinary plus pressure at 7.5/15.5/27 percent, half-width scales "
                 "1.30/1/.72, split pressure by conflict role. Reject invalid native geometry and duplicates.",
        screening=dict(
            order=["B empty, traffic, admission, collection", "A empty, traffic, admission, collection"],
            n=N, empty_first=EMPTY, empty_rule=prior["screening"]["empty_rule"],
            source_hits=[1, 149], goal_hits=[3, 33], background_contacts=0, method_scores=0,
            diversity="B distinct hit masks within each selected family in every scene. "
                      "A LVD at least two different masks across all eight and across selected sources.",
            priority="Enumerate all level combinations per size, ordered rosters then lowest peak "
                     "target rate and median nearest 9 percent. B 3+3 each, then 3+3 vs 2+2, then "
                     "2+2 each. Route-Beam replaces FVDM or is a target, never both. "
                     "A eight each then six each only by dropping search. No missing cells.",
            roundabout="Two cars first. Only if background or non-saturation blocks the common "
                       "roster, retry with same first car, deleting second speed and offset. "
                       "Test full size before fallback size. No retry for failed empty tests or "
                       "merely identical source masks. Record activation in admission audit.",
            maps=["SrS", "SX", "SX", "O"])))


def effective_registration():
    """Apply the frozen native spawn rejection list without rewriting the initial draw."""
    from .symmetric_benchmark_geometry import GEOMETRY
    reg = read_json(REG)
    receipt = read_json(GEOMETRY)
    assert receipt["registration"] == sha256_file(REG)
    levels = reg["designs"][B[-1]]["levels"]
    for entry in receipt["changes"]:
        stage, i = entry["stage"], entry["index"]
        assert stage != "screen" or i >= EMPTY
        rows = levels[entry["level"]][stage]
        assert rows[i] == entry["rejected"][0]["row"]
        assert all(min(r["gaps"]) <= 0 for r in entry["rejected"])
        rows[i] = entry["replacement"]
    for level, parts in receipt["gaps"].items():
        for stage, gaps in parts.items():
            assert len(gaps) == len(levels[level][stage]) and np.min(gaps) > 0
    reg["geometry"] = sha256_file(GEOMETRY)
    return reg


def density_audit():
    initialize_worker()
    reg = effective_registration()
    assert sha256_file(OBS) == reg["observations"]
    token = sha256_file(REG)
    with np.load(OBS) as archive:
        arrays = {k: archive[k] for k in archive}
    for scene, spec in reg["designs"].items():
        path = ROOT / "natural" / (scene + ".json.gz")
        geometry = reg["geometry"] if scene == B[-1] else None
        if path.exists() and read_json(path).get("geometry") == geometry:
            assert read_json(path)["registration"] == token
            continue
        audits = {}
        for level, plan in spec["levels"].items():
            pool = np.array([row[1:] for row in plan["evaluation"]])
            weights, stats = exposure(scene, pool, np.asarray(plan["bounds"]), arrays)
            audits[level] = dict(stats, weights=weights.tolist())
            print(scene, level, stats["overlap"], stats["ess"], stats["test_ll"], flush=True)
        write_json(path, dict(registration=token, geometry=geometry, levels=audits))


if __name__ == "__main__":
    import sys
    {"register": registration, "density": density_audit}[sys.argv[1]]()
