"""Read-only post hoc assessment of historical weights, rankings and selected sets."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from experiments.storage import read_json,write_json,sha256_file
from .design import OUT,SEEDS
from .selection import FIXED,permutation


def summary(items):
    x = np.asarray(items)
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),
                low=float(x.min()),high=float(x.max()))


def load(path,row):
    if sha256_file(path)!=row["receipt"]:
        raise ValueError("Different ledger")
    return read_json(path)["result"]


def mass(result):
    if len(result["component_names"])!=6:
        raise ValueError("Expected four sources and two targets")
    q = np.array([r["prequery_component_weights"] for r in result["queries"]])
    if q.shape!=(180,6) or np.max(np.abs(q.sum(1)-1.))>=1.e-12:
        raise ValueError("Invalid weights")
    return q[:,:4].sum(1)


def rank_pair(joint,targets,test):
    a,b = (np.asarray(s["probabilities"]) for s in (joint,targets))
    if a.shape!=b.shape or len(test)!=1100 or joint["observed_indices"]!=targets["observed_indices"]:
        raise ValueError("Not paired")
    u,v = (set(test[np.lexsort((test,-p[test]))[:20]]) for p in (a,b))
    rho = float(spearmanr(a[test],b[test]).statistic)
    return dict(rho=rho if np.isfinite(rho) else None,shared_top20=len(u&v),
                mean_abs_probability=float(np.abs(a[test]-b[test]).mean()),
                source_mass=sum(joint["component_weights"][:-2]))


def compare(root,w1):
    primary = root if w1 else root/"evaluation/cpu"
    reduced = primary if w1 else root/"evaluation/source_ablation"
    ids = {}
    def trials(folder,arm):
        path = folder/"trials.json.gz"
        ids[arm] = sha256_file(path)
        if read_json(folder/"gate.json")["trials"]!=ids[arm]:
            raise ValueError(folder)
        return {(r["target"],r["seed"],r["mode"]):r for r in read_json(path)
                if r.get("method",r["arm"])==arm}
    joint,reduced_rows = trials(primary,"joint"),trials(reduced,"representation")
    if set(joint)!=set(reduced_rows):
        raise ValueError("Unmatched arms")
    results,weights,active,fixed = {},[],[],[]
    for a,s,mode in sorted(joint):
        key = a,s,mode
        if w1:
            base = root/"paid"/a/str(s)
            p,q = base/"joint.json.gz",base/"representation.json.gz"
        else:
            p = root/f"evaluation/paid/{a}/s{s}/{mode}/joint.json.gz"
            q = reduced/f"paid/{a}/s{s}/{mode}.json.gz"
        full = load(p,joint[key])
        other = load(q,reduced_rows[key])
        if full["component_names"][-2:]!=other["component_names"] or len(other["component_names"])!=2:
            raise ValueError("Branch specification drift")
        x,y = full["selected_indices"],other["selected_indices"]
        order = permutation(1200,s)
        if x[:20]!=order[:20] or y[:20]!=x[:20]:
            raise ValueError("Unmatched prefix")
        if mode=="discovery":
            w = mass(full)
            weights.append(w)
            overlap = {str(t):len(set(x[20:t])&set(y[20:t])) for t in (40,60,100,180)}
            active.append(overlap)
            cell = dict(prequery_source_mass=w.tolist(),shared_after_prefix=overlap,
                        same_query21=x[20]==y[20],hits_difference=joint[key]["hits"]-reduced_rows[key]["hits"])
        else:
            if x!=y or x!=order[:100]:
                raise ValueError("Different fixed sequence")
            cell = {}
            for n,u,v in zip(FIXED,full["prediction_snapshots"],other["prediction_snapshots"],strict=True):
                if u["paid_queries"]!=n or v["paid_queries"]!=n:
                    raise ValueError("Different budget")
                cell[str(n)] = rank_pair(u,v,np.array(order[100:]))
            fixed.append(cell)
        results.setdefault(a,{}).setdefault(str(s),{})[mode] = cell
    if any(set(cells)!=set(map(str,SEEDS)) for cells in results.values()):
        raise ValueError("Incomplete seeds")
    w = np.stack(weights)
    curves = {str(t):dict(**summary(w[:,t]),below_one_percent=int((w[:,t]<.01).sum()))
              for t in (0,5,10,20,40,50,100,179)}
    shared = {t:summary([d[t] for d in active]) for t in active[0]}
    ranks = {t:{k:summary([d[t][k] for d in fixed if d[t][k] is not None]) for k in fixed[0][t]}
             for t in fixed[0]} if fixed else {}
    write_json(reduced/"branch_review.json",dict(script=sha256_file(Path(__file__)),trials=ids,results=results,
        weights_after_paid=curves,overlap_excluding_prefix=shared,ranking=ranks,
        scope="Post hoc. Weight is total historical mass immediately before the next query. "
              "Ranks use 1100 common held-out points. Discovery sets exclude the forced prefix."))
    print(root.name,"source mass at 20",curves["20"],"overlap",shared["180"],"ranking",ranks.get("20"))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("platform",choices=("w1","highway","metadrive"))
    name = parser.parse_args().platform
    compare(OUT/{"w1":"development/w1_joint","highway":"pilot/highway_merge",
                 "metadrive":"pilot/ramp_arrival_strata"}[name],name=="w1")
