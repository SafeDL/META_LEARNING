"""Historical-source pseudo-target validation. Never open a W1 target response."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from experiments.atbd.interactive.sparse_benchmark import (
    W1, OUTPUT, bank_file, check_rows, public_candidates, safety,
)
from experiments.query import PaidExecution, QueryLedger, run_isolated
from experiments.resume import paid_feedback_hash
from experiments.rss import measurement_contract
from experiments.schema import QueryFeedback
from experiments.storage import compact_feedback, read_json, freeze, write_json, sha256_file
from experiments.parallel import prepare_processes
from testing_methods.history_transfer import rank_prior as rg
from .design import OUT, HW_H, SEEDS, ROOT

DEV = OUT/"development"/"history_order"
PREFIXES = (5,10,20,40,50,60,100)
PARAMS = dict(length=.35,amplitude=1.5,bias=-3.,bias_sd=1.)
PRIORS = dict(fixed=(1.,0.,0.), common=(1.,1.,0.), equal=(1.,1.,1.),
              separate=(1.,1.,.5), probability=(1.,1.,.5,"probability"))


def forecasts(x,p,paid,y):
    scores = {"strict":rg.RankGP(x,**PARAMS).predict(paid,y)}
    for name,args in PRIORS.items():
        model = rg.RankGP(x,prior=rg.Prior(*args),probabilities=p,**PARAMS)
        scores[name] = model.predict(paid,y)
    return scores


def fixed_selector(oracle,candidates,x,order,p):
    torch.set_num_threads(1)
    labels, queries, snapshots = [], [], {}
    for k,i in enumerate(order,1):
        q = oracle.query(i,purpose="initial" if k<=20 else "target")
        labels.append(int(q.collision))
        queries.append(dict(query=k,index=i,feedback=q.to_dict()))
        if k in PREFIXES:
            snapshots[str(k)] = {a:v.tolist() for a,v in forecasts(x,p,order[:k],labels).items()}
    return dict(selected_indices=order,queries=queries,snapshots=snapshots)


def metrics(p,y,idx):
    score = np.asarray(p)[idx]
    truth = y[idx]
    prob = np.clip(score,1e-15,1-1e-15)
    order = np.lexsort((idx,-score))
    return dict(positives=int(sum(truth)),top20=int(truth[order[:20]].sum()),
        nll=float(-np.mean(truth*np.log(prob)+(1-truth)*np.log1p(-prob))),
        brier=float(np.mean((score-truth)**2)),
        auroc=float(roc_auc_score(truth,score)) if len(np.unique(truth))==2 else None)


def trial(job):
    held,fold,seed,coords,truth,p,source_names,digest = job
    path = DEV/"paid"/held/f"fold_{fold}"/f"seed_{seed}.json.gz"
    domain,cases = public_candidates(W1,coords,"pseudo_target")
    x = domain.features(cases)
    order = np.random.default_rng(seed).permutation(len(cases)).tolist()
    idx = np.array(order[100:])
    spec = dict(held=held,fold=fold,seed=seed,registration=digest,sources=source_names)
    def reveal(case):
        r = truth[int(case.scenario_id.split("_")[-1])]
        return PaidExecution(QueryFeedback(case.scenario_id,r["collision"],safety(r),r["wall_s"],
                                           measurement_contract()),[])
    if not path.exists():
        ledger = QueryLedger(cases,100,reveal,allow_registration=False)
        start = time.perf_counter()
        result = run_isolated(fixed_selector,dict(candidates=cases,x=x,order=order[:100],p=p),ledger)
        paid = compact_feedback(ledger.records)
        result["queries"] = compact_feedback(result["queries"])
        write_json(path,dict(specification=spec,result=result,query_ledger=paid,
                  paid_feedback_hash=paid_feedback_hash(paid),elapsed_s=time.perf_counter()-start))
    r = read_json(path)
    result = r["result"]
    paid = r["query_ledger"]
    if (r["specification"]!=spec or result["selected_indices"]!=order[:100]
            or paid_feedback_hash(paid)!=r["paid_feedback_hash"]):
        raise ValueError(path)
    for k,(record,q,i) in enumerate(zip(paid,result["queries"],order[:100],strict=True),1):
        expected = compact_feedback([dict(feedback=reveal(cases[i]).feedback.to_dict())])[0]["feedback"]
        if (record["status"]!="complete" or record["index"]!=i or q["index"]!=i
                or record["call"]!=k or record["feedback"]!=expected or q["feedback"]!=expected):
            raise ValueError(path)
    y = np.array([int(t["collision"]) for t in truth])
    raw = {name:metrics(p[:,j],y,idx) for j,name in enumerate(source_names)}
    raw["average_rank"] = metrics((rg.basis(p)[1]+1)/2,y,idx)
    by_prefix = {}
    error = 0.
    for k in PREFIXES:
        predictions = result["snapshots"][str(k)]
        expected = forecasts(x,p,order[:k],y[order[:k]])
        for a,values in expected.items():
            error = max(error,float(np.max(np.abs(values-predictions[a]))))
        by_prefix[str(k)] = {a:metrics(predictions[a],y,idx) for a in expected}
    if not error < 1e-12:
        raise ValueError((path,error))
    return dict(**spec,raw=raw,by_prefix=by_prefix,zero_at_20=not y[order[:20]].any(),
                receipt=sha256_file(path),max_error=error,elapsed_s=r["elapsed_s"])


def main():
    torch.set_num_threads(1)
    prepare_processes()
    coords = read_json(OUTPUT/"confirmation_design.json")["scenes"][W1]["history"]
    domain,cases = public_candidates(W1,coords,"history")
    x = domain.features(cases)
    folds = [f.tolist() for f in np.split(np.random.default_rng(731).permutation(len(x)),2)]
    files = {name:bank_file(W1,"history",name) for name in HW_H}
    lineages = {name:name for name in files}
    freeze(DEV/"registration.json",dict(algorithm=sha256_file(Path(rg.__file__)),runner=sha256_file(Path(__file__)),
        data={a:sha256_file(p) for a,p in files.items()},lineages=lineages,folds=folds,prefixes=PREFIXES,
        scope="W1 histories only, 400 training coordinates and 400 disjoint pseudo-target coordinates. "
              "Fixed 100 observations, 300 evaluation cases. No method selection on formal targets.",
        priors=PRIORS,params=PARAMS,seeds=SEEDS,ties="ascending public index",
        source="independent pure collision physical GP per source, identical hyperparameters",
        metric="top20 hits and AUROC primary for sorting. static rank pseudo-probability is uncalibrated"))
    digest = sha256_file(DEV/"registration.json")
    banks = {a:read_json(path) for a,path in files.items()}
    for rows in banks.values():
        check_rows(coords,rows)
    jobs = []
    for fold in range(2):
        for held in files:
            train,i,j = rg.history_split(lineages,held,coords,folds[fold],folds[1-fold])
            model = rg.RankGP(x,**PARAMS)
            p = np.column_stack([model.predict(i,[banks[a][t]["collision"] for t in i])[j] for a in train])
            for seed in SEEDS:
                jobs.append((held,fold,seed,[coords[t] for t in j],[banks[held][t] for t in j],p,train,digest))
    with ThreadPoolExecutor(4) as executor:
        rows = []
        for r in executor.map(trial,jobs):
            rows.append(r)
            print(len(rows),r["held"],r["seed"],r["max_error"],flush=True)
    freeze(DEV/"trials.json.gz",rows)
    summary = {}
    for k in PREFIXES:
        summary[str(k)] = {a:float(np.mean([r["by_prefix"][str(k)][a]["top20"] for r in rows]))
                           for a in ["strict",*PRIORS]}
    print(freeze(DEV/"gate.json",dict(n=len(rows),top20=summary,max_error=max(r["max_error"] for r in rows),
          status="development only",trials=sha256_file(DEV/"trials.json.gz"))))


if __name__=="__main__":
    main()
