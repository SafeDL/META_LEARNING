"""Paired development summaries. Real W1 targets and historical pseudo-targets stay separate."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import argparse
import numpy as np

from experiments.resume import paid_feedback_hash
from experiments.storage import read_json,write_json,sha256_file
from .design import OUT,SEEDS
from .paired import contrast,metric,FACTORS
from .selection import FIXED,permutation

ROOT = OUT/"development"
ACTIVE = ("aurc","auc","hits")
FIXED_METRICS = ("top20","auroc","nll","brier")


def mean(values):
    xs = [v for v in values if v is not None]
    return float(np.mean(xs)) if xs else None


def verified(root,n):
    checkpoint = read_json(root/"gate.json")
    digest = sha256_file(root/"registration.json")
    path = root/"trials.json.gz"
    if (digest!=checkpoint["registration"] or checkpoint["trials"]!=sha256_file(path)
            or checkpoint["n"]!=n or not checkpoint.get("max_error",checkpoint.get("error"))<1.e-12):
        raise ValueError("Invalid development matrix")
    rows = read_json(path)
    if len(rows)!=n or any(r["registration"]!=digest for r in rows):
        raise ValueError("Incomplete receipts")
    return read_json(root/"registration.json"),rows


def check_paid(path,r):
    if r["receipt"]!=sha256_file(path):
        raise ValueError(path)
    data = read_json(path)
    if paid_feedback_hash(data["query_ledger"])!=data["paid_feedback_hash"]:
        raise ValueError("Changed paid data")
    indices = data["result"]["selected_indices"]
    if indices!=[z["index"] for z in data["query_ledger"]] or len(set(indices))!=len(indices):
        raise ValueError("Order drift")
    return indices,data["query_ledger"]


def w1():
    root = ROOT/"w1_joint"
    spec,rows = verified(root,120)
    cells = defaultdict(dict)
    for r in rows:
        a,s,k = r["target"],r["seed"],r["method"]
        indices,ledger = check_paid(root/"paid"/a/str(s)/(k+".json.gz"),r)
        if (indices[:20]!=permutation(1200,s)[:20] or len(indices)!=180 or k in cells["W1",a,s]
                or r["curve"]!=np.cumsum([v["feedback"]["collision"] for v in ledger]).tolist()):
            raise ValueError("W1 comparison drift")
        cells["W1",a,s][k] = r
    if len(cells)!=30 or any(set(v)!=set(spec["methods"]) for v in cells.values()):
        raise ValueError("W1 incomplete")
    diffs = {a:{m:contrast(cells,{"joint":1.,a:-1.},metric(m)) for m in ACTIVE} for a in spec["methods"]
             if a!="joint"}
    means = {a:{m:mean(v[a][m] for v in cells.values()) for m in ACTIVE} for a in spec["methods"]}
    write_json(root/"summary.json",dict(script=sha256_file(Path(__file__)),source=sha256_file(root/"gate.json"),
        purpose="Development only. No changes to the historical W1 stop.",mean=means,contrasts=diffs))
    print("W1",means)


def describe(active,fixed,arms):
    quantities = {}
    for arm in arms:
        obs = [v[arm] for v in active.values()]
        scores = {}
        for t in map(str,FIXED):
            scores[t] = {}
            for name in FIXED_METRICS:
                if name in ("nll","brier") and arm=="mean_rank":
                    continue
                x = [v[arm][t][name] for v in fixed.values()]
                scores[t][name] = dict(mean=mean(x),n=sum(q is not None for q in x))
        quantities[arm] = dict(active={m:mean(r[m] for r in obs) for m in ACTIVE},fixed=scores)
    return quantities


def source_macro(active,arms):
    held = sorted({key[1] for key in active})
    stats = {}
    for arm in arms:
        by_source = {a:{m:mean(row[arm][m] for key,row in active.items() if key[1]==a)
                        for m in ACTIVE} for a in held}
        stats[arm] = dict(by_source=by_source,
            macro={m:mean(v[m] for v in by_source.values()) for m in ACTIVE},
            omit={a:{m:mean(v[m] for b,v in by_source.items() if b!=a) for m in ACTIVE} for a in held})
    return stats


def factorial():
    root = ROOT/"history_factorial"
    spec,rows = verified(root,1280)
    old = ROOT/"history_discovery"
    if spec["prior_pure"]!=sha256_file(old/"trials.json.gz"):
        raise ValueError("Legacy development changed")
    legacy = {(r["held"],r["fold"],r["seed"],r["arm"]):r for r in read_json(old/"trials.json.gz")}
    arms = spec["arms"]
    active,fixed,prefix = defaultdict(dict),defaultdict(dict),{}
    aligned = 0
    for r in rows:
        p,a,f,s = (r[k] for k in ("platform","held","fold","seed"))
        key = (p,a,f,s)
        joint = r["arms"][0] in ("online","both")
        name = r["arms"][0] if r["mode"]=="active" else (
            "fixed_joint" if joint else "fixed_strict" if r["arms"]==["strict"] else "fixed_binary")
        path = root/"paid"/p/a/str(f)/str(s)/(name+".json.gz")
        order,ledger = check_paid(path,r)
        for v in ledger:
            fb = v["feedback"]
            if (fb["safety"].get("rss_margin") is not None)!=joint:
                raise ValueError("RSS disclosure drift")
        observed = tuple((k,v["feedback"]["collision"]) for k,v in zip(order[:20],ledger[:20],strict=True))
        if (prefix.setdefault(key,observed)!=observed or order[:20]!=permutation(400,s)[:20]
                or (not any(y for _,y in observed))!=r["zero20"]):
            raise ValueError("Unpaired cold start")
        if r["mode"]=="active":
            if name in active[key] or len(order)!=180:
                raise ValueError("Duplicate or incomplete arm")
            y = [v["feedback"]["collision"] for v in ledger]
            curve = np.cumsum(y)
            aurc = float(curve[20:].mean()/r["k"]) if r["k"] else None
            if r["hits"]!=int(curve[-1]) or r["auc"]!=float(curve.mean()) or aurc!=r["aurc"]:
                raise ValueError("Different endpoints")
            active[key][name] = dict(r,curve=curve.tolist(),prefix=sum(y[:20]))
            if p=="highway" and (a,f,s,name) in legacy:
                legacy_path = old/"paid"/a/f"fold_{f}"/f"seed_{s}"/(name+".json.gz")
                prev = legacy[a,f,s,name]
                if check_paid(legacy_path,prev)[0]!=order or prev["curve"]!=curve.tolist():
                    raise ValueError("W1 order changed after enforcing binary disclosure")
                aligned += 1
        else:
            if order!=permutation(400,s)[:100]:
                raise ValueError("Fixed ordering changed")
            for arm in r["arms"]:
                if arm in fixed[key]:
                    raise ValueError("Duplicate fixed arm")
                fixed[key][arm] = {str(t):r["scores"][str(t)][arm] for t in FIXED}
    if aligned!=240 or set(active)!=set(fixed) or any(
            set(c)!=set(arms) for v in (active,fixed) for c in v.values()):
        raise ValueError("Incomplete factorial")
    results = {}
    for p,drivers in spec["lineages"].items():
        keys = list(product([p],drivers,range(2),SEEDS))
        subset = {k:active[k] for k in keys}
        scores = {k:fixed[k] for k in keys}
        zeros = {k:v for k,v in subset.items() if v["strict"]["zero20"]}
        pairs = {(str(f),a,s):v for (_,a,f,s),v in subset.items()}
        effects = {a:{"separate":1.,a:-1.} for a in arms if a not in ("separate","offline","online","both")}
        for name,weights in FACTORS.items():
            effects["rss_"+name] = {{"binary":"separate","joint":"both"}.get(k,k):v for k,v in weights.items()}
        contrasts = {k:{m:contrast(pairs,w,metric(m)) for m in ACTIVE} for k,w in effects.items()}
        results[p] = dict(n=len(keys),zero20=len(zeros),n_nonzero=sum(v["strict"]["k"]>0 for v in subset.values()),
            counts={a:[subset[p,a,f,SEEDS[0]]["strict"]["k"] for f in range(2)] for a in drivers},
            mean=describe(subset,scores,arms),zero=describe(zeros,{k:scores[k] for k in zeros},arms),
            source_balanced=source_macro(subset,arms),
            contrasts=contrasts)
        print(p,{a:results[p]["mean"][a]["active"] for a in ("strict","fixed","separate","both")})
    retain = {}
    for a in ("fixed","common","equal","probability","mean_rank"):
        values = [results[p]["contrasts"][a] for p in results]
        auc = [v["auc"]["macro"]["estimate"] for v in values]
        hits = [v["hits"]["macro"]["estimate"] for v in values]
        retain[a] = dict(auc=auc,hits=hits,meets_joint_rule=min(*auc,*hits)>=0 and max(auc)>0)
    write_json(root/"summary.json",dict(script=sha256_file(Path(__file__)),source=sha256_file(root/"gate.json"),
         disclosure_check=aligned,platforms=results,separate_vs_simpler=retain,
         scope="History only. Two disjoint coordinate folds per held-out source. Separate variance minus control. "
               "Single-source positions are in remaining roster order. Rank-only scores omit probability losses. "
               "No claim of independent superiority."))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix",choices=("w1","factorial"))
    args = parser.parse_args()
    (w1 if args.matrix=="w1" else factorial)()
