"""Paired ADS-block estimators for the new 180-query budget only."""
from collections import defaultdict
from itertools import product
import numpy as np

from .design import SEEDS

FACTORS = {
    "offline":dict(offline=.5,joint=.5,binary=-.5,online=-.5),
    "online":dict(online=.5,joint=.5,binary=-.5,offline=-.5),
    "interaction":dict(joint=1.,binary=1.,offline=-1.,online=-1.)}


def holm(raw):
    if not raw or any(not 0<=v<=1 for v in raw.values()):
        raise ValueError("A complete finite comparison family is required")
    adjusted = {}
    high = 0.
    for i,k in enumerate(sorted(raw,key=raw.get)):
        high = max(high,min(1.,raw[k]*(len(raw)-i)))
        adjusted[k] = high
    return adjusted


def effect(blocks,*,inference=False):
    """One numerator, denominator pair per ADS. Resample paired blocks, including denominators."""
    z = np.asarray(blocks,dtype=float)
    if not len(z):
        return dict(n_ads=0,estimate=None,interval=None)
    if z.shape!=(len(z),2) or not np.isfinite(z).all() or z[:,1].min()<=0:
        raise ValueError("Invalid ADS blocks")
    n = len(z)
    estimate = float(z[:,0].sum()/z[:,1].sum())
    rng = np.random.default_rng(202)
    indices = rng.integers(0,n,size=(10000,n))
    bootstrap = z[indices].sum(axis=1)
    interval = np.quantile(bootstrap[:,0]/bootstrap[:,1],[.025,.975]).tolist()
    out = dict(n_ads=n,estimate=estimate,interval=interval if n>1 else None)
    if inference:
        if n>18:
            raise ValueError("Exhaustive ADS sign flips require at most 18 distinct drivers")
        if n<2:
            out["p"] = None
        else:
            null = np.asarray(list(product((-1,1),repeat=n)))@z[:,0]/z[:,1].sum()
            out["p"] = float(np.mean(np.abs(null)>=abs(estimate)-1e-14))
    return out


def contrast(cells,weights,metric,*,inference=False,zero_prefix=False):
    """cells map (scene, ADS, seed) to a dict of arms. metric returns a common denominator."""
    tasks = defaultdict(list)
    missing = []
    if not cells or abs(sum(weights.values()))>1e-12:
        raise ValueError("An explicit paired contrast is required")
    for (scene,target,seed),arms in sorted(cells.items()):
        values = [arms[k] for k in weights]
        if len({(r["prefix"],r["k"]) for r in values})!=1:
            raise ValueError("Different population or paid prefix")
        if zero_prefix and values[0]["prefix"]:
            continue
        observed = [metric(r) for r in values]
        denom = {n for _,n in observed}
        if len(denom)!=1:
            raise ValueError("Different paired denominators")
        n = denom.pop()
        if not n:
            missing.append([scene,target,seed])
            continue
        numerator = sum(w*v for w,(v,_) in zip(weights.values(),observed,strict=True))
        tasks[scene,target].append((seed,numerator,n))
    by_ads = defaultdict(list)
    effects = []
    for (scene,target),values in tasks.items():
        if not zero_prefix and sorted(v[0] for v in values)!=SEEDS:
            raise ValueError("Missing paired seed")
        num,den = np.mean([v[1:] for v in values],axis=0)
        by_ads[target].append((num,den))
        effects.append(dict(scene=scene,target=target,delta=float(num/den),n_seeds=len(values)))
    macro = [(np.mean([a/b for a,b in pairs]),1.) for pairs in by_ads.values()]
    micro = [np.sum(pairs,axis=0) for pairs in by_ads.values()]
    deltas = np.array([r["delta"] for r in effects])
    return dict(macro=effect(macro,inference=inference),pooled=effect(micro),n_tasks=len(tasks),
                n_pairs=sum(map(len,tasks.values())),undefined=missing,by_task=effects,
                wins=int((deltas>0).sum()),ties=int((deltas==0).sum()),losses=int((deltas<0).sum()),
                gain=float(np.maximum(0,deltas).mean()) if len(deltas) else None,
                loss=float(np.maximum(0,-deltas).mean()) if len(deltas) else None,
                worst=min(effects,key=lambda r:r["delta"]) if effects else None)


def metric(name):
    if name=="aurc":
        return lambda r:(sum(r["curve"][20:])/160,r["k"])
    if name in ("hits","auc"):
        return lambda r:(r[name],1)
    if name.startswith("outside"):
        b = name.removeprefix("outside")
        return lambda r:(r["outside"]["1.0"][b],r["outside_k"])
    if name.startswith("r"):
        return lambda r:(r["curve"][int(name[1:])-1],r["k"])
    if name.startswith("fixed_"):
        key,t = name[6:].split("_")
        return lambda r:(r["scores"][t][key],1)
    raise ValueError(name)
