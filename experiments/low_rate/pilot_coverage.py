"""Independent pilot denominators, overlap and native resource costs before method comparison."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from experiments.storage import freeze, read_json, sha256_file
from .design import SEEDS
from .scoring import support
from .selection import permutation


def summarize(root,public):
    spec = read_json(root/"registration.json")
    gate = read_json(root/"gate.json")
    banks,x,costs = {},{},{}
    for split,n in (("history",800),("target",1200)):
        verified = read_json(root/split/"verification.json")
        path = root/split/"trials.json.gz"
        if (verified!=gate["banks"][split] or verified["trials"]!=sha256_file(path)
                or verified["registration"]!=sha256_file(root/"registration.json")):
            raise ValueError(path)
        banks[split] = read_json(path)
        domain,cases = public(spec,split)
        x[split] = domain.features(cases)
        if (len(cases)!=n or list(banks[split])!=spec["roster"][split]
                or any(len(rows)!=n for rows in banks[split].values())):
            raise ValueError("Incomplete split")
        coordinates = spec["design"][split]["coordinates"]
        for a,rows in banks[split].items():
            if any(r["coordinate"]!=coord or r["ads"]!=a for r,coord in zip(rows,coordinates,strict=True)):
                raise ValueError("Changed order")
        r = verified["resources"]
        launches = [read_json(p) for p in (root/split).glob("run_*.json")]
        costs[split] = dict(**r,bytes_per_trace=r["bytes"]/r["total"],launches=launches,
                            collected_per_second=r["total"]/sum(l["wall_s"] for l in launches))
    if len(np.unique(np.vstack(list(x.values())),axis=0))!=2000:
        raise ValueError("Overlapping native coordinates")
    h = np.asarray([[r["collision"] for r in rows] for rows in banks["history"].values()])
    hx = x["history"][h.any(axis=0)]
    targets = {}
    for a,rows in banks["target"].items():
        y = np.array([r["collision"] for r in rows])
        info,masks = support(hx,x["target"],y)
        k = int(y.sum())
        if k!=gate["banks"]["target"]["actors"][a]["k"]:
            raise ValueError("Native count drift")
        prefix = {str(seed):int(y[permutation(len(y),seed)[:20]].sum()) for seed in SEEDS}
        roles = Counter()
        out = Counter()
        for i in np.flatnonzero(y):
            r = rows[i]
            involved = [r["partner"]] if "partner" in r else next(p for _,p,_ in r["contacts"] if p)
            roles.update(involved)
            if masks["1.0"][i]:
                out.update(involved)
        targets[a] = dict(k=k,n=len(y),observed_rate=k/len(y),low=0<k<120,screen_core=a in spec.get(
            "screen_core",spec.get("core",[])),support=info,partners=dict(roles),outside_partners=dict(out),
            prefix=prefix,zero20=sum(not v for v in prefix.values()),ceilings={s:min(k,t+160) for s,t in prefix.items()})
    low = [a for a,row in targets.items() if row["low"]]
    lineages = spec.get("lineages",{a:a for a in targets})
    independent = sorted({lineages[a] for a in low})
    mixed = sum(t["support"]["mixed"] for t in targets.values())
    shares = [t["support"]["share"] for t in targets.values() if t["k"]]
    mean = float(np.mean(shares)) if shares else None
    if low!=gate["observed_low"] or gate["additional_batch"]!=(len(low)<3 or len(independent)<2):
        raise ValueError("Incorrect gate")
    return freeze(root/"coverage.json",dict(code=sha256_file(Path(__file__)),
        source=sha256_file(root/"gate.json"),observed_low=low,lineages=independent,
        drivers=targets,history_union=len(hx),mean_outside=mean,mixed=mixed,
        descriptive_coverage=mean is not None and mean>=.3 and mixed>=3,
        qualified=not gate["additional_batch"],costs=costs,scope="pilot only. No method-based exclusion."))


def run(platform):
    if platform=="metadrive":
        from .ramp_models import DEST,public
    else:
        from .merge_models import DEST,public
    r = summarize(DEST,public)
    print(platform,r["observed_low"],r["mean_outside"],r["mixed"],r["history_union"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("platform",choices=["highway","metadrive"])
    run(**vars(parser.parse_args()))
