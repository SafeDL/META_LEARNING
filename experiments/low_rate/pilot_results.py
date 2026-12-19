"""Group-complete feasibility tables. Confirmation data never enter pilot contrasts."""
from collections import defaultdict
from pathlib import Path
import argparse
import numpy as np

from experiments.storage import read_json,freeze,sha256_file,write_json
from experiments.resume import paid_feedback_hash
from .design import SEEDS,OUT
from .matrix import GROUPS
from .selection import ARMS,FIXED,permutation
from .paired import contrast,metric,FACTORS


def read_group(root,group):
    dest = root/"evaluation"
    directory = dest/group
    reg = read_json(directory/"registration.json")
    gate = read_json(directory/"gate.json")
    trials = directory/"trials.json.gz"
    if (reg["registration"]!=sha256_file(dest/"registration.json") or reg["native"]!=sha256_file(root/"gate.json")
            or not gate["max_error"]<1e-12 or gate["trials"]!=sha256_file(trials)
            or any(sha256_file(root/"models"/k/"receipt.json")!=v for k,v in reg["models"].items())):
        raise ValueError(directory)
    return read_json(trials)


def checked(root,groups):
    dest = root/"evaluation"
    coverage = read_json(root/"coverage.json")
    if coverage["source"]!=sha256_file(root/"gate.json") or not coverage["qualified"]:
        raise ValueError("Supplementary cohort required before disclosure")
    spec = read_json(root/"registration.json")
    if read_json(dest/"registration.json")["bank"]!=sha256_file(root/"registration.json"):
        raise ValueError("Different physical bank")
    drivers = coverage["drivers"]
    scene = spec["scene"]
    results = {"discovery":defaultdict(dict),"prediction":defaultdict(dict)}
    snapshots = {}
    for group in groups:
        rows = read_group(root,group)
        registration = sha256_file(dest/group/"registration.json")
        for r in rows:
            a,seed,arm,mode = (r[k] for k in ("target","seed","arm","mode"))
            cell = results[mode][scene,a,seed]
            if (arm in cell or r["registration"]!=registration or arm not in GROUPS[group]
                    or r["prefix"]!=drivers[a]["prefix"][str(seed)] or r["k"]!=drivers[a]["k"]):
                raise ValueError("Incomplete or duplicate cell")
            path = dest/"paid"/a/f"s{seed}"/mode/(arm+".json.gz")
            if sha256_file(path)!=r["receipt"]:
                raise ValueError(path)
            saved = read_json(path)
            paid = saved["query_ledger"]
            order = saved["result"]["selected_indices"]
            n = 180 if mode=="discovery" else 100
            forced = n if arm=="random" or mode=="prediction" else 20
            if (len(order)!=n or len(set(order))!=n or order[:forced]!=permutation(1200,seed)[:forced]
                    or [p["index"] for p in paid]!=order or paid_feedback_hash(paid)!=saved["paid_feedback_hash"]):
                raise ValueError("Paid order changed")
            y = np.array([p["feedback"]["collision"] for p in paid])
            if mode=="discovery" and y.cumsum().tolist()!=r["curve"]:
                raise ValueError("Hit curve drift")
            if mode=="prediction" and arm in ("joint","greedy"):
                p = np.array([s["probabilities"] for s in saved["result"]["prediction_snapshots"]])
                old = snapshots.setdefault((a,seed),p)
                if not np.abs(p-old).max()<1e-12:
                    raise ValueError("Acquisition affected a fixed forecast")
            cell[arm] = dict(r,outside_k=drivers[a]["support"]["outside"]["1.0"])
    for mode,cells in results.items():
        expected = {arm for group in groups for arm in GROUPS[group] if mode=="discovery" or arm!="random"}
        if set(cells)!={(scene,a,seed) for seed in SEEDS for a in drivers} or any(set(c)!=expected for c in cells.values()):
            raise ValueError("Incomplete paired comparison")
    return results


def avg(values):
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def summarize_active(rows):
    def survival(name):
        valid = [r[name] for r in rows if r["k"]]
        return dict(denominator=len(valid),censored=sum(t is None for t in valid),
                    not_yet=[sum(t is None or t>b for t in valid) for b in range(181)])
    defined = [np.asarray(r["curve"])/r["k"] for r in rows if r["k"]]
    total = sum(r["k"] for r in rows)
    return dict(n=len(rows),k=total,n_nonzero=len(defined),mean_hits=avg(r["hits"] for r in rows),
        aurc=avg(r["aurc"] for r in rows),auc=avg(r["auc"] for r in rows),
        recall_macro=np.mean(defined,axis=0).tolist() if defined else None,
        recall_micro=(np.sum([r["curve"] for r in rows],axis=0)/total).tolist() if total else None,
        hits_by_seed={str(s):sum(r["hits"] for r in rows if r["seed"]==s) for s in SEEDS},
        prefix_cap=avg(r["prefix_cap"] for r in rows),gap=avg(r["prefix_cap"]-r["hits"] for r in rows),
        zero_prefix=sum(not r["prefix"] for r in rows),first=survival("first"),q50=survival("q50"),
        resources=dict(**{name:avg(r[name] for r in rows) for name in
           ("wall_s","adaptation_s","selection_s","execution_s","simulation_s","inference_s")},
           **{name:max(r["resources"][name] for r in rows)
              for name in ("sampled_peak_cpu_bytes","peak_cuda_allocated_bytes")}))


def run(root,groups):
    matrix = checked(root,groups)
    discovery,prediction = matrix["discovery"],matrix["prediction"]
    arms = [a for a in ARMS if a in next(iter(discovery.values()))]
    if "joint" not in arms:
        raise ValueError("Joint arm required")
    summaries = {a:summarize_active([r[a] for r in discovery.values()]) for a in arms}
    comparisons = {a:{"joint":1.,a:-1.} for a in arms if a!="joint"}
    contrasts = {}
    for name,w in list(comparisons.items())+[(f"rss_{k}",w) for k,w in FACTORS.items()]:
        scores = {k:contrast(discovery,w,metric(k)) for k in
                  ("aurc","hits","auc","r60","r100","r180","outside100","outside180")}
        scores["zero20_aurc"] = contrast(discovery,w,metric("aurc"),zero_prefix=True)
        if name!="random":
            scores["prediction"] = {str(t):{k:contrast(prediction,w,metric(f"fixed_{k}_{t}"))
                                     for k in ("nll","brier","top20")} for t in FIXED}
        contrasts[name] = scores
    output = root/"evaluation"
    complete = set(groups)==set(GROUPS)
    results = dict(code=sha256_file(Path(__file__)),statistics=sha256_file(Path(__file__).with_name("paired.py")),
        coverage=sha256_file(root/"coverage.json"),groups={g:sha256_file(output/g/"gate.json") for g in groups},
        complete=complete,missing=sorted(set(ARMS)-set(arms)),scope="descriptive pilot only",
        active=summaries,contrasts=contrasts)
    if complete:
        freeze(output/"summary.json",results)
    else:
        write_json(output/"cpu/paired.json",results)
    print("pilot",len(discovery),"pairs per contrast",len(arms),"arms",complete)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("platform",choices=("highway","metadrive"))
    parser.add_argument("--cpu-only",action="store_true")
    args = parser.parse_args()
    run(OUT/"pilot"/("highway_merge" if args.platform=="highway" else "ramp_arrival_strata"),
        ["cpu"] if args.cpu_only else list(GROUPS))
