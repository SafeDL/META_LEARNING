"""History-only paired trajectories for the finite-pool rank baselines."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from experiments.atbd.interactive.sparse_benchmark import W1, OUTPUT, bank_file, check_rows, public_candidates, safety
from experiments.parallel import prepare_processes
from experiments.query import PaidExecution, QueryLedger, run_isolated
from experiments.rss import measurement_contract
from experiments.schema import QueryFeedback
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback, freeze, read_json, sha256_file, write_json
from testing_methods.history_transfer import rank_prior as rg
from .design import OUT
from .rank_development import DEV, PARAMS, PRIORS

DEST = OUT/"development"/"history_discovery"
ARMS = ["strict",*PRIORS]
BUDGET = 180


def predictor(arm,x,p):
    if arm=="strict":
        if p is not None:
            raise ValueError("History leaked into target-only arm")
        return rg.RankGP(x,**PARAMS)
    return rg.RankGP(x,prior=rg.Prior(*PRIORS[arm]),probabilities=p,**PARAMS)


def active_selector(oracle,candidates,x,p,arm,initial):
    torch.set_num_threads(1)
    model = predictor(arm,x,p)
    selected,labels,queries = [],[],[]
    for k in range(BUDGET):
        start = time.perf_counter()
        probabilities = model.predict(selected,labels)
        fit = time.perf_counter()-start
        start = time.perf_counter()
        probabilities[selected] = -1.
        i = initial[k] if k<len(initial) else int(probabilities.argmax())
        selection = time.perf_counter()-start
        feedback = oracle.query(i,purpose="initial" if k<len(initial) else "target")
        queries.append(dict(query=k+1,index=i,feedback=feedback.to_dict(),probability=float(probabilities[i]),
                            adaptation_s=fit,selection_s=selection))
        selected.append(i)
        labels.append(int(feedback.collision))
    return dict(queries=queries,selected_indices=selected)


def run_trial(job):
    held,fold,seed,arm,cases,x,p,truth,digest = job
    path = DEST/"paid"/held/f"fold_{fold}"/f"seed_{seed}"/f"{arm}.json.gz"
    init = np.random.default_rng(seed).permutation(len(x))[:20].tolist()
    indices = {c.scenario_id:i for i,c in enumerate(cases)}
    def reveal(c):
        r = truth[indices[c.scenario_id]]
        return PaidExecution(QueryFeedback(c.scenario_id,r["collision"],safety(r),r["wall_s"],
                                           measurement_contract()),[])
    spec = dict(held=held,fold=fold,seed=seed,arm=arm,registration=digest)
    if not path.exists():
        ledger = QueryLedger(cases,BUDGET,reveal,allow_registration=False)
        task = dict(candidates=cases,x=x,p=p,arm=arm,initial=init)
        start = time.perf_counter()
        result = run_isolated(active_selector,task,ledger)
        result["queries"] = compact_feedback(result["queries"])
        records = compact_feedback(ledger.records)
        write_json(path,dict(specification=spec,result=result,query_ledger=records,
                   paid_feedback_hash=paid_feedback_hash(records),wall_s=time.perf_counter()-start))
    r = read_json(path)
    order = r["result"]["selected_indices"]
    records = r["query_ledger"]
    if (r["specification"]!=spec or len(order)!=BUDGET or len(set(order))!=BUDGET or order[:20]!=init
            or r["paid_feedback_hash"]!=paid_feedback_hash(records)):
        raise ValueError(path)
    labels = []
    error = 0.
    model = predictor(arm,x,p)
    for k,(i,q,rec) in enumerate(zip(order,r["result"]["queries"],records,strict=True)):
        prob = model.predict(order[:k],labels)
        prob[order[:k]] = -1.
        expected = init[k] if k<20 else int(prob.argmax())
        response = compact_feedback([dict(feedback=reveal(cases[expected]).feedback.to_dict())])[0]["feedback"]
        if (i!=expected or rec["index"]!=i or q["index"]!=i or rec["call"]!=k+1 or q["query"]!=k+1
                or rec["status"]!="complete" or rec["purpose"]!=("initial" if k<20 else "target")
                or q["feedback"]!=response or rec["feedback"]!=response):
            raise ValueError((path,k))
        error = max(error,abs(q["probability"]-prob[i]))
        labels.append(int(response["collision"]))
    if not error<1e-12:
        raise ValueError((path,error))
    total = sum(row["collision"] for row in truth)
    curve = np.cumsum(labels)
    return dict(**spec,k=total,hits=int(curve[-1]),auc=float(curve.mean()),curve=curve.tolist(),
                aurc=float(curve[20:].mean()/total) if total else None,max_error=float(error),
                wall_s=r["wall_s"],receipt=sha256_file(path))


def main():
    torch.set_num_threads(1)
    prepare_processes()
    registration = read_json(DEV/"registration.json")
    if (registration["algorithm"]!=sha256_file(Path(rg.__file__))
            or read_json(DEV/"gate.json")["trials"]!=sha256_file(DEV/"trials.json.gz")):
        raise ValueError("Changed development inputs")
    freeze(DEST/"registration.json",dict(parent=sha256_file(DEV/"registration.json"),
        runner=sha256_file(Path(__file__)),arms=ARMS,params=PARAMS,priors=PRIORS,budget=BUDGET,
        tie="lowest public index",selector="greedy",prefix=20,source="W1 history only",
        endpoints=["C(180)","discovery AUC","AURC 21..180"],scope="development, no confirmatory test"))
    digest = sha256_file(DEST/"registration.json")
    coords = read_json(OUTPUT/"confirmation_design.json")["scenes"][W1]["history"]
    domain,cases = public_candidates(W1,coords,"history")
    x = domain.features(cases)
    banks = {}
    for a,sha in registration["data"].items():
        path = bank_file(W1,"history",a)
        if sha256_file(path)!=sha:
            raise ValueError(path)
        banks[a] = read_json(path)
        check_rows(coords,banks[a])
    folds = registration["folds"]
    jobs = []
    for fold in range(2):
        for held in banks:
            train,i,j = rg.history_split(registration["lineages"],held,coords,folds[fold],folds[1-fold])
            model = rg.RankGP(x,**PARAMS)
            p = np.column_stack([model.predict(i,[banks[a][t]["collision"] for t in i])[j] for a in train])
            _,pool = public_candidates(W1,[coords[z] for z in j],"pseudo_target")
            truth = [banks[held][z] for z in j]
            for seed in registration["seeds"]:
                for arm in ARMS:
                    jobs.append((held,fold,seed,arm,pool,x[j],None if arm=="strict" else p,truth,digest))
    with ThreadPoolExecutor(4) as executor:
        rows = []
        for r in executor.map(run_trial,jobs):
            rows.append(r)
            if len(rows)%6==0:
                print(len(rows),len(jobs),r["held"],r["seed"],flush=True)
    freeze(DEST/"trials.json.gz",rows)
    summary = {a:{k:mean(r[k] for r in rows if r["arm"]==a and r[k] is not None)
                  for k in ("hits","auc","aurc")} for a in ARMS}
    print(freeze(DEST/"gate.json",dict(trials=sha256_file(DEST/"trials.json.gz"),n=len(rows),
          max_error=max(r["max_error"] for r in rows),mean=summary)))


if __name__=="__main__":
    main()
