"""Registered two-platform history-only development, source and RSS ablations."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import argparse
import time
import numpy as np
import torch

from experiments.costs import measure_resources
from experiments.parallel import initialize_worker
from experiments.query import QueryLedger,run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback,freeze,read_json,sha256_file,write_json
from testing_methods.history_transfer import rank_prior as rg
from .design import SEEDS,OUT,HW_H,MD_H
from .matrix import paid
from .selection import FIXED,permutation
from .rank_development import PARAMS,PRIORS,metrics,DEV
from .scoring import compare

DEST = OUT/"development/history_factorial"
RAMP = OUT/"pilot/ramp_arrival_strata"
PURE = ("strict",*PRIORS)
EXTRA = ("offline","online","both","mean_rank","source0","source1","source2")
LOADING = -.5


def history(platform):
    if platform=="metadrive":
        from .ramp_models import public,checked_split
        from .md_cold import COLD
        reg = read_json(RAMP/"registration.json")
        bank = checked_split(RAMP,"history",reg)
        domain,cases = public(reg,"history")
        folds = reg["history_folds"]
        ids = {a:sha256_file(COLD/a/"qualification.json") for a in MD_H}
        if any(ids[a]!=reg["weights"][a] for a in ids):
            raise ValueError("Unverified history identity")
        return domain,cases,bank,folds,dict(bank=sha256_file(RAMP/"history/trials.json.gz"),drivers=ids)
    from experiments.atbd.interactive.sparse_benchmark import W1,OUTPUT,bank_file,public_candidates,check_rows
    reg = read_json(DEV/"registration.json")
    coords = read_json(OUTPUT/"confirmation_design.json")["scenes"][W1]["history"]
    domain,cases = public_candidates(W1,coords,"history")
    bank = {}
    for a in HW_H:
        path = bank_file(W1,"history",a)
        if reg["data"][a]!=sha256_file(path):
            raise ValueError(path)
        rows = read_json(path)
        check_rows(coords,rows)
        bank[a] = [dict(r,rss=r["rss_margin"]) for r in rows]
    return domain,cases,bank,reg["folds"],reg["data"]


def register():
    inputs = {p:history(p) for p in ("highway","metadrive")}
    files = [Path(__file__),Path(rg.__file__),*(Path(__file__).with_name(f+".py")
             for f in ("rank_development","rank_active","matrix","scoring","selection"))]
    old = OUT/"development/history_discovery"
    if read_json(old/"gate.json")["trials"]!=sha256_file(old/"trials.json.gz"):
        raise ValueError("History-only discovery changed")
    freeze(DEST/"registration.json",dict(code={p.name:sha256_file(p) for p in files},
        source={k:v[-1] for k,v in inputs.items()},folds={k:v[3] for k,v in inputs.items()},
        lineages={p:{a:a for a in v[2]} for p,v in inputs.items()},
        inputs="four separate source policies per platform. Each source held out once per direction. "
               "400 training and 400 disjoint evaluation coordinates. No actual target bank feedback.",
        historical="per source physical GP, pure or jointly conditioned at fixed RSS loading",
        seed=SEEDS,params=PARAMS,priors=PRIORS,order="default_rng(seed).permutation(400), common first 20",
        fixed=FIXED,unseen=300,active=180,arms=[*PURE,*EXTRA],prior_pure=sha256_file(old/"trials.json.gz"),
        reuse="Repeat W1 pure arms with collision-only disclosure. Compare sequences after running.",
        factorial=[["separate","online"],["offline","both"]],loading=LOADING,noise=.3,
        standardization="fixed physical margin, center 0, unit scale. Auxiliary response shares only physical GP.",
        sources="source0..2 are separate fixed rank means in the remaining roster order. "
                "mean_rank has no target update and is used only to evaluate ordering.",
        endpoints="fixed top20, AUROC, Brier and NLL for probabilistic arms. "
                  "Active C180, AUC and AURC21:180. No inferential claims or tuning."))
    return inputs


def model(arm,x,p):
    if arm=="strict":
        if p is not None:
            raise ValueError("Historical features in strict arm")
        return rg.RankGP(x,**PARAMS)
    if arm=="mean_rank":
        return (rg.basis(p)[1]+1.)/2.
    prior = "fixed" if arm.startswith("source") else "separate" if arm in EXTRA else arm
    return rg.RankGP(x,prior=rg.Prior(*PRIORS[prior]),probabilities=p,**PARAMS,
                     rss_loading=LOADING if arm in ("online","both") else 0.)


def forecast(g,idx,y,m):
    if isinstance(g,np.ndarray):
        return g.copy()
    return g.predict(idx,y,rss=m if g.rss_loading else None)


@measure_resources
def selector(oracle,candidates,x,predictions,arms,order,fixed):
    torch.set_num_threads(1)
    predictors = {a:model(a,x,predictions[a]) for a in arms}
    selected,y,m,queries,snapshots = [],[],[],[],{}
    if not fixed and len(arms)!=1:
        raise ValueError("An active ledger belongs to exactly one arm")
    for step in range(100 if fixed else 180):
        start = time.perf_counter()
        if fixed:
            i = order[step]
            probability = None
        else:
            p = forecast(predictors[arms[0]],selected,y,m)
            p[selected] = -1.
            i = order[step] if step<20 else int(p.argmax())
            probability = float(p[i])
        elapsed = time.perf_counter()-start
        response = oracle.query(i,purpose="initial" if step<20 else "target")
        if response.scenario_id!=candidates[i].scenario_id:
            raise ValueError("Wrong case")
        selected.append(i)
        y.append(int(response.collision))
        m.append(response.safety.rss_margin)
        queries.append(dict(index=i,query=step+1,feedback=response.to_dict(),probability=probability,
                            adaptation_and_selection_s=elapsed))
        if fixed and step+1 in FIXED:
            snapshots[str(step+1)] = {a:forecast(g,selected,y,m).tolist() for a,g in predictors.items()}
    return dict(selected_indices=selected,queries=queries,snapshots=snapshots)


def trial(job):
    platform,a,fold,seed,mode,arms,cases,x,predictions,rows,sources,digest = job
    fixed = mode=="fixed"
    combined = arms[0] in ("online","both")
    if any((k in ("online","both"))!=combined for k in arms):
        raise ValueError("Cannot share a fixed ledger across disclosure rules")
    index = {c.scenario_id:i for i,c in enumerate(cases)}
    def reveal(c):
        return paid(c,rows[index[c.scenario_id]],"joint" if combined else "binary")
    order = permutation(len(cases),seed)
    budget = 100 if fixed else 180
    label = ("fixed_strict" if arms==["strict"] else "fixed_joint" if combined else "fixed_binary") if fixed else arms[0]
    path = DEST/"paid"/platform/a/str(fold)/str(seed)/(label+".json.gz")
    spec = dict(platform=platform,held=a,fold=fold,seed=seed,mode=mode,arms=arms,sources=sources,registration=digest)
    inputs = {k:predictions[k] for k in arms}
    if not path.exists():
        ledger = QueryLedger(cases,budget,reveal,allow_registration=False)
        public = dict(candidates=cases,x=x,predictions=inputs,arms=arms,order=order[:100 if fixed else 20],fixed=fixed)
        result = run_isolated(selector,public,ledger)
        records = compact_feedback(ledger.records)
        result["queries"] = compact_feedback(result["queries"])
        write_json(path,dict(specification=spec,result=result,query_ledger=records,
                             paid_feedback_hash=paid_feedback_hash(records)))
    receipt = read_json(path)
    result = receipt["result"]
    records = receipt["query_ledger"]
    sequence = result["selected_indices"]
    if (receipt["specification"]!=spec or receipt["paid_feedback_hash"]!=paid_feedback_hash(records)
            or len(sequence)!=budget or len(set(sequence))!=budget or sequence[:20]!=order[:20]):
        raise ValueError(path)
    truth = np.array([r["collision"] for r in rows],dtype=bool)
    fitted = {k:model(k,x,inputs[k]) for k in arms}
    y,m,scores = [],[],{}
    err = 0.
    for step,(i,q,rec) in enumerate(zip(sequence,result["queries"],records,strict=True)):
        if fixed:
            expected = order[step]
        else:
            p = forecast(fitted[arms[0]],sequence[:step],y,m)
            p[sequence[:step]] = -1.
            expected = order[step] if step<20 else int(p.argmax())
            err = max(err,compare(q["probability"],p[expected]))
        f = reveal(cases[expected]).feedback
        value = compact_feedback([dict(feedback=f.to_dict())])[0]["feedback"]
        if (i!=expected or i!=q["index"] or i!=rec["index"] or rec["call"]!=step+1 or q["query"]!=step+1
                or rec["status"]!="complete" or rec["purpose"]!=("initial" if step<20 else "target")
                or rec["feedback"]!=value or q["feedback"]!=value):
            raise ValueError((path,step))
        y.append(int(f.collision))
        m.append(f.safety.rss_margin)
        if fixed and step+1 in FIXED:
            key = str(step+1)
            scores[key] = {}
            for k,g in fitted.items():
                vals = forecast(g,sequence[:step+1],y,m)
                err = max(err,compare(0.,np.max(np.abs(vals-result["snapshots"][key][k]))))
                measures = metrics(vals,truth,np.asarray(order[100:]))
                if k=="mean_rank":
                    measures.pop("brier")
                    measures.pop("nll")
                scores[key][k] = measures
    curve = np.cumsum(y)
    total = int(truth.sum())
    return dict(**spec,scores=scores,k=total,zero20=not any(y[:20]),receipt=sha256_file(path),
                hits=int(curve[-1]) if not fixed else None,auc=float(curve.mean()) if not fixed else None,
                aurc=float(curve[20:].mean()/total) if total and not fixed else None,
                error=err,resources=result["resources"])


def run(workers):
    initialize_worker()
    inputs = register()
    digest = sha256_file(DEST/"registration.json")
    jobs = []
    for platform,(domain,cases,bank,folds,_) in inputs.items():
        x = domain.features(cases)
        for a in bank:
            for fold in range(2):
                sources,i,j = rg.history_split({k:k for k in bank},a,[c.coordinate() for c in cases],
                                                folds[fold],folds[1-fold])
                pool = [cases[z] for z in j]
                truth = [bank[a][z] for z in j]
                p = {}
                for joint in (False,True):
                    g = rg.RankGP(x,**PARAMS,rss_loading=LOADING if joint else 0.)
                    p[joint] = np.column_stack([g.predict(i,[bank[b][z]["collision"] for z in i],
                        rss=[bank[b][z]["rss"] for z in i] if joint else None)[j] for b in sources])
                priors = {k:p[k in ("offline","both")] for k in (*PURE,*EXTRA)}
                priors["strict"] = None
                for n in range(3):
                    priors[f"source{n}"] = p[False][:,[n]]
                active = (*PURE,*EXTRA)
                for seed in SEEDS:
                    for mode,arms in [("fixed",[k for k in priors if k not in ("online","both","strict")]),
                                      ("fixed",["online","both"]),("fixed",["strict"]),
                                      *(("active",[k]) for k in active)]:
                        jobs.append((platform,a,fold,seed,mode,arms,pool,x[j],priors,truth,sources,digest))
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(trial,j):i for i,j in enumerate(jobs)}
        results = [None]*len(jobs)
        try:
            for n,f in enumerate(as_completed(futures),1):
                results[futures[f]] = f.result()
                if n%20==0 or n==1:
                    print(n,len(jobs),flush=True)
        except Exception:
            for f in futures:
                f.cancel()
            raise
    freeze(DEST/"trials.json.gz",results)
    freeze(DEST/"gate.json",dict(n=len(results),max_error=max(r["error"] for r in results),
          trials=sha256_file(DEST/"trials.json.gz"),registration=digest,scope="development only"))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    run(**vars(parser.parse_args()))
