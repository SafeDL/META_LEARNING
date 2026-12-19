"""Evaluation-side checks and paired endpoints. Never imported by a selector."""
from math import fsum, log, ceil
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components

from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback
from .selection import FIXED, permutation

RADII = (.75,1.,1.25)


def support(hx,x,labels):
    h = np.unique(hx,axis=0)
    radius = None
    if len(h)>1:
        d = cdist(h,h)
        np.fill_diagonal(d,np.inf)
        radius = float(np.median(d.min(axis=1)))
    elif len(h):
        radius = 0.
    nearest = cdist(x,h).min(axis=1) if len(h) else np.full(len(x),np.inf)
    pos = np.flatnonzero(labels)
    components = None
    if radius is not None:
        adjacency = cdist(x[pos],x[pos]) <= 1.5*radius
        _,group = connected_components(adjacency,directed=False)
        components = [int(n) for n in np.bincount(group) if n>=3]
    masks = {str(k):nearest>k*(radius or 0.) for k in RADII}
    outside = {k:int(mask[pos].sum()) for k,mask in masks.items()}
    ratio = outside["1.0"]/len(pos) if len(pos) else None
    return dict(unique_history=len(h),radius=radius,components=components,outside=outside,
                share=ratio,mixed=ratio is not None and .25<=ratio<=.8 and len(components or [])>=2),masks


def compare(a,b):
    error = abs(a-b)
    if not error<1e-12:
        raise ValueError(("Independent score mismatch",a,b))
    return float(error)


def prediction(result,order,permuted,y):
    test = np.asarray(permuted[100:])
    if len(test)!=1100:
        raise ValueError("Wrong prediction denominator")
    scores = {}
    err = 0.
    for count,snapshot in zip(FIXED,result["prediction_snapshots"],strict=True):
        p = np.asarray(snapshot["probabilities"])
        if (snapshot["observed_indices"]!=order[:count] or snapshot["paid_queries"]!=count
                or p.shape!=y.shape or not np.isfinite(p).all() or p.min()<0 or p.max()>1):
            raise ValueError("Invalid forecast prefix or predictions")
        a = np.clip(p[test],1e-15,1-1e-15)
        obs = y[test]
        nll = -float(np.mean(np.where(obs,np.log(a),np.log1p(-a))))
        brier = float(np.square(p[test]-obs).mean())
        ranked = test[np.lexsort((test,-p[test]))[:20]]
        independent = sorted(test.tolist(),key=lambda i:(-p[i],i))[:20]
        if independent!=ranked.tolist():
            raise ValueError("Forecast ranking drift")
        err = max(err,compare(nll,-fsum(log(v if label else 1-v)
                                      for v,label in zip(a,obs,strict=True))/len(test)),
                  compare(brier,fsum((p[i]-int(y[i]))**2 for i in test)/len(test)))
        scores[str(count)] = dict(nll=nll,brier=brier,top20=int(y[ranked].sum()),k=int(obs.sum()),
                                  prefix_hits=int(y[order[:count]].sum()),n=len(test))
    return dict(scores=scores,max_error=err)


def discovery(order,y,masks,rows):
    k = int(y.sum())
    curve = np.cumsum(y[order])
    events = [t for t,i in enumerate(order,1) if y[i]]
    if len(curve)!=180 or curve.tolist()!=[sum(t<=b for t in events) for b in range(1,181)]:
        raise ValueError("Discovery curve drift")
    auc = float(curve.mean())
    err = compare(auc,sum(181-t for t in events)/180)
    aurc = float(curve[20:].mean()/k) if k else None
    if k:
        err = max(err,compare(aurc,sum(181-max(t,21) for t in events)/(160*k)))
    outside = {key:{str(b):int((y & mask)[order[:b]].sum()) for b in (100,180)}
               for key,mask in masks.items()}
    partners = {}
    for t in events:
        r = rows[order[t-1]]
        names = [r["partner"]] if "partner" in r else next(p for _,p,_ in r["contacts"] if p)
        for role in names:
            partners.setdefault(role,[]).append(t)
    return dict(hits=len(events),auc=auc,aurc=aurc,curve=curve.tolist(),outside=outside,
                by_partner=partners,first=events[0] if events else None,
                q50=events[ceil(k/2)-1] if k and len(events)>=ceil(k/2) else None,
                cap=min(k,180),prefix_cap=int(curve[19])+min(k-int(curve[19]),160),
                recall={str(b):float(curve[b-1]/k) if k else None for b in (60,100,180)},max_error=err)


def audit(receipt,spec,cases,rows,reveal,masks):
    result = receipt["result"]
    order = result["selected_indices"]
    records = receipt["query_ledger"]
    fixed = spec["mode"]=="prediction"
    budget = 100 if fixed else 180
    expected = permutation(len(cases),spec["seed"])
    n = budget if fixed or spec["arm"]=="random" else 20
    if (receipt["specification"]!=spec or len(order)!=budget or len(set(order))!=budget
            or len(rows)!=len(cases) or len(cases)!=1200 or order[:n]!=expected[:n]
            or paid_feedback_hash(records)!=receipt["paid_feedback_hash"]):
        raise ValueError("Changed prefix, registration, budget or ledger")
    for t,(i,record,q) in enumerate(zip(order,records,result["queries"],strict=True),1):
        if type(i)!=int or not 0<=i<len(cases):
            raise ValueError(i)
        truth = compact_feedback([dict(feedback=reveal(cases[i]).feedback.to_dict())])[0]["feedback"]
        if (record["call"]!=t or record["index"]!=i or record["scenario_id"]!=cases[i].scenario_id
                or record["purpose"]!=("initial" if t<=20 else "target") or record["status"]!="complete"
                or q["index"]!=i or q["query"]!=t or q["feedback"]!=truth or record["feedback"]!=truth):
            raise ValueError(("Feedback drift",t))
    y = np.array([r["collision"] for r in rows],dtype=bool)
    endpoints = prediction(result,order,expected,y) if fixed else discovery(order,y,masks,rows)
    timing = {key:fsum(q[key] for q in result["queries"]) for key in ("adaptation_s","selection_s")}
    return dict(**spec,**endpoints,k=int(y.sum()),prefix=int(y[order[:20]].sum()),**timing,
                resources=result["resources"],wall_s=receipt["wall_s"],
                inference_s=result.get("model_inference_s",0.),
                simulation_s=fsum(rows[i]["seconds"] for i in order),
                execution_s=fsum(rows[i]["wall_s"] for i in order))
