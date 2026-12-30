"""Rebuild the Fig. 11 joint counts and Fig. 12 cumulative hits from frozen data."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from experiments.manifold_transfer import naturalistic_gmm as gmm
from experiments.plotting.manuscript import AUDITS_DIR
from experiments.resume import paid_feedback_hash
from experiments.storage import read_json, write_json


def distributions():
    groups = read_json(gmm.NATURAL / "recordings.json")
    models = read_json(gmm.MODELS)["models"]
    plans = read_json(gmm.OUT / "bank_registration.json")["plans"]
    hd = gmm.highd(groups["highD"])[0][gmm.CUT]
    # Reconstruct simultaneous triplets, not the larger pool of pairs.
    with np.load(gmm.NATURAL / "observations.npz") as archive:
        cache = {k: archive[k] for k in ("Merging", "passer")}

    def observe(i):
        by_id = {k: a[a[:, 0] == i] for k, a in cache.items()}
        return gmm.simultaneous("exiD", i, groups["exiD"], by_id)[0][gmm.MERGE]

    with ThreadPoolExecutor(5) as pool:
        ex = np.vstack(list(pool.map(observe, sorted(sum(groups["exiD"][:2], [])))))
    wide = read_json(gmm.BASE / "standard_benchmark/registration.json")["designs"]["Cut-In"]
    highway = np.asarray([row[1:] for row in wide["levels"]["wide"]["evaluation"]])
    ramp = read_json(gmm.BASE.parent / "low_rate/pilot/ramp_arrival_strata/registration.json")
    merging = np.asarray(ramp["design"]["target"]["coordinates"])
    out = {}
    for scene, observed in ((gmm.CUT, hd), (gmm.MERGE, ex)):
        domain = scene.split("_")[0]
        split = gmm.check_rows(groups[domain], domain, observed)
        model = models[scene]
        np.testing.assert_array_equal(np.bincount(split)[:2], model["samples"][:2])
        x = observed[split < 2, 2:]
        p = np.array([c["row"][1:] for c in plans[scene]["target"]["cases"]])
        if scene == gmm.CUT:
            # Undo the highD speed map in the same units as the held-out evaluator.
            lo, hi = model["speed_range"]
            speed = lo + (p[:, 0] - 10.5) * (hi - lo) / 5.3
            pairs = [x[:, 1:3]*x[:, :1], highway[:, [2, 1]],
                     np.c_[p[:, 1]/p[:, 0], 1-p[:, 2]/p[:, 0]]*speed[:, None]]
            step = np.array([1., .4])
        else:
            pairs = [x[:, [0, 3]], merging[:, [1, 4]], p[:, [0, 3]]]
            step = np.array([1., .16])
        all_xy = np.vstack(pairs)
        start = np.floor(all_xy.min(axis=0)/step)-2
        end = np.ceil(all_xy.max(axis=0)/step)+3
        edges = [np.arange(a, b)*s for a, b, s in zip(start, end, step, strict=True)]
        counts = []
        for points in pairs:
            h = np.histogram2d(*points.T, bins=edges)[0].astype(int)
            if h.sum() != len(points):
                raise ValueError("Dropped observations")
            counts.append(h.T.tolist())
        out[scene] = dict(sizes=list(map(len, pairs)), x=edges[0].tolist(), y=edges[1].tolist(),
                          counts=counts, split="Train + validation", speed_range=model["speed_range"])
    return out


def cold_curves():
    rows = read_json(gmm.BASE / "naturalistic_gmm_benchmark.json.gz")["rows"]["cold_start"]
    ids = {v: k for k, v in gmm.ADS.items()}
    keys, zero = set(), 0
    series = {"manifold": {}, "hyperbo": {}}
    for r in rows:
        if not 0 < r["total_collisions"] < 180:
            continue
        scene, ads, seed = r["scene"], ids[r["ads"]], str(r["seed"])
        keys.add((scene, ads, seed))
        zero += r["prefix_hits"] == 0
        ledgers = read_json(gmm.OUT / "paid" / scene / ads / seed / "search.json.gz")["ledgers"]
        for arm in series:
            record, = (x for x in ledgers if x["specification"]["mode"] == "cold_start"
                       and x["specification"]["arm"] == arm)
            ledger = record["query_ledger"]
            idx = [q["index"] for q in ledger]
            if (len(idx) != 180 or len(set(idx)) != 180 or idx[:5] != r["initial"]
                    or idx != record["result"]["selected_indices"]
                    or not paid_feedback_hash(ledger) == record["paid_feedback_hash"] == r["paid_feedback_hash"][arm]):
                raise ValueError(f"Invalid cold-start ledger {scene} {ads} {seed} {arm}")
            hits = np.r_[0, np.cumsum([q["feedback"]["collision"] for q in ledger])]
            assert hits[5] == r["prefix_hits"] and all(hits[t] == r["methods"][arm][f"hits{t}"]
                                                       for t in (10, 20, 50, 100, 180))
            series[arm].setdefault(ads, {}).setdefault(scene, []).append(hits)
    assert len(keys) == 100 and len({k[:2] for k in keys}) == 20 and zero == 72
    def mean(blocks):
        assert len(blocks) == 7
        assert all(len(traces) == 5 for cells in blocks.values() for traces in cells.values())
        return np.mean([np.mean(list(cells.values()), axis=(0, 1))
                        for cells in blocks.values()], axis=0).tolist()

    return dict(n=len(keys), zero=zero, hits={a: mean(v) for a, v in series.items()})


if __name__ == "__main__":
    write_json(AUDITS_DIR / "naturalistic_counts.json", distributions())
    write_json(AUDITS_DIR / "naturalistic_cold_curves.json", cold_curves())
