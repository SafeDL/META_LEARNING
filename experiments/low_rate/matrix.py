"""Paired fixed-order prediction and active discovery against a frozen physical bank."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time

import numpy as np
import torch

from experiments.parallel import initialize_worker
from experiments.query import PaidExecution, QueryLedger, run_isolated
from experiments.resume import paid_feedback_hash
from experiments.rss import measurement_contract
from experiments.schema import QueryFeedback, SafetyMeasurements
from experiments.source_registration import verify_sources
from experiments.storage import compact_feedback, freeze, read_json, sha256_file, write_json
from testing_methods.baselines import rgpe
from testing_methods.history_transfer.joint_learning import load
from testing_methods.history_transfer.joint_likelihood import MarginScale
from .design import ROOT, SEEDS
from .scoring import support, audit
from .selection import ARMS, FIXED, RSS, arm_inputs, select, static_prior

GROUPS = {"cpu":[a for a in ARMS if a not in ("pooled","scenario_fuzz")],
          "cuda":["pooled"],"graph":["scenario_fuzz"]}


def register(root,adapter):
    bank = read_json(root/"registration.json")
    if bank["seeds"]!=SEEDS or bank["fixed"]!=list(FIXED):
        raise ValueError("Protocol mismatch")
    code = ["experiments/low_rate/"+s+".py" for s in ("matrix","selection","scoring",adapter)]
    code.extend(["experiments/query.py","experiments/resume.py","experiments/schema.py","experiments/costs.py",
                 "testing_methods/selection.py","testing_methods/baselines/static_prior.py",
                 "testing_methods/baselines/rgpe.py",
                 "testing_methods/baselines/response_baselines/grouped_gp.py",
                 "testing_methods/history_transfer/inference.py","testing_methods/history_transfer/shared_private.py"])
    if not verify_sources(bank["selector_sources"]):
        raise ValueError("Selector contract changed")
    return freeze(root/"evaluation/registration.json",dict(bank=sha256_file(root/"registration.json"),
        code={p:sha256_file(ROOT/p) for p in code},models=sha256_file(root/"models/registration.json"),
        fuzz=sha256_file(root/"models/scenario_fuzz/registration.json"),
        feedback="per paid point collision and elapsed time. RSS only in designated arms. "
                 "ScenarioFuzz may use safe paid driving quality. No partner, role, support or trace.",
        scope="pilot feasibility only",discovery=ARMS,prediction=[a for a in ARMS if a!="random"],
        groups=GROUPS,rss=sorted(RSS),fixed=FIXED,seeds=SEEDS,initial=20,budget=180,
        order=bank["order"],test_n=1100,top20="descending probability then ascending public index",
        strict="fresh raw 10 steps unit scale",gp50="identical raw initialization, historical scale, Adam .01",
        pooled="10 steps, serial CUDA",static="frozen joint prior at zero paid",random="order only",
        joint="Risk-UCB, lambda_r=lambda_w=0.1. Greedy shares joint fixed forecasts.",
        factorial=[["binary","online"],["offline","joint"]],
        support="unique normalized historical collision points, median nearest neighbor. "
                "0.75, 1, 1.25 times radius. Components >=3 at 1.5 times radius",
        endpoints=["AURC 21:180","C180","mean cumulative hits 1:180","R60","R100","R180",
                   "first and Q50 right censored at 180","outside R100 and R180","NLL","Brier","top20"],
        inference="Pilot descriptive only. Separate confirmation family of four platform by reference "
                  "AURC contrasts, and separate six platform by offline/online/interaction AURC effects. "
                  "Two-sided paired ADS block tests with Holm within family. 10000 bootstraps seed 202."))


def branch(root,name):
    path = root/"models"/name
    record = read_json(path/"receipt.json")
    if (sha256_file(path/"target_kernel.pt")!=record["model"]
            or sha256_file(path/"prior.json.gz")!=record["prior"]):
        raise ValueError(path)
    base,spec = load(path/"target_kernel.pt")
    if record["margin_scale"]!=spec["margin_scale"] or spec["lambda_r"]!=.1:
        raise ValueError("Scale or weight changed")
    prior = read_json(path/"prior.json.gz")
    sources = {k:v if k=="names" else np.array(v) for k,v in prior.items()}
    scale = MarginScale(**record["margin_scale"]) if name=="joint" else None
    return dict(pretrained=base,sources=sources,margin_scale=scale)


def build_models(root,group,history,x):
    models = {"joint":branch(root,"joint")}
    if group=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for pooled control")
        models["pooled"] = (np.concatenate([a.x for a in history]),np.concatenate([a.collision for a in history]),
                            models["joint"]["margin_scale"].transform(np.concatenate(
                                [a.continuous_margin for a in history])))
    elif group=="cpu":
        models["binary"] = branch(root,"collision")
        models["static"] = dict(probabilities=static_prior(models["joint"]["pretrained"],
                                                        models["joint"]["sources"],x))
        models["rgpe_mean"] = dict(fitted_history=rgpe.fit_history(history))
    return models


def paid(case,row,arm):
    # QueryFeedback requires scalar measurement fields. Do not disclose geometry.
    use_rss = arm in RSS
    safety = SafetyMeasurements(float("inf"),float("inf"),rss_margin=row["rss"] if use_rss else None,
        driving_quality_score=row["quality"] if arm=="scenario_fuzz" else None)
    feedback = QueryFeedback(case.scenario_id,row["collision"],safety,row["wall_s"],
                             measurement_contract() if use_rss else None)
    return PaidExecution(feedback,[])


def trial(path,spec,domain,cases,rows,inputs,masks):
    index = {c.scenario_id:i for i,c in enumerate(cases)}
    arm,mode = spec["arm"],spec["mode"]
    def reveal(c):
        return paid(c,rows[index[c.scenario_id]],arm)
    new = not path.exists()
    if new:
        ledger = QueryLedger(cases,100 if mode=="prediction" else 180,reveal,allow_registration=False)
        task = dict(candidates=cases,domain=domain,arm=arm,mode=mode,seed=spec["seed"],inputs=inputs)
        start = time.perf_counter()
        result = run_isolated(select,task,ledger)
        result["queries"] = compact_feedback(result["queries"])
        records = compact_feedback(ledger.records)
        data = dict(specification=spec,result=result,query_ledger=records,
                    paid_feedback_hash=paid_feedback_hash(records),wall_s=time.perf_counter()-start)
    else:
        data = read_json(path)
    record = audit(data,spec,cases,rows,reveal,masks)
    if new:
        write_json(path,data)
    return dict(**record,receipt=sha256_file(path))


def run_group(root,group,workers,domain,cases,history,targets,models):
    initialize_worker()
    if group=="cuda" and workers!=1:
        raise ValueError("Pooled CUDA is serial")
    dest = root/"evaluation"
    x = domain.features(cases)
    hx = np.concatenate([a.x[np.asarray(a.collision,dtype=bool)] for a in history])
    summary,masks = {},{}
    for name,rows in targets.items():
        summary[name],masks[name] = support(hx,x,np.asarray([r["collision"] for r in rows]))
    versions = {"graph":["scenario_fuzz"],"cpu":["joint","collision"],"cuda":["joint"]}[group]
    directory = dest/group
    freeze(directory/"registration.json",dict(registration=sha256_file(dest/"registration.json"),
           native=sha256_file(root/"gate.json"),models={k:sha256_file(root/"models"/k/"receipt.json")
           for k in versions},group=group,arms=GROUPS[group]))
    digest = sha256_file(directory/"registration.json")
    inputs = {arm:arm_inputs(arm,x.shape[1],models) for arm in GROUPS[group]}
    start = time.perf_counter()
    jobs = {}
    records = {}
    with ThreadPoolExecutor(workers) as pool:
        for seed in SEEDS:
            for mode in ("prediction","discovery"):
                for arm in GROUPS[group]:
                    if mode=="prediction" and arm=="random":
                        continue
                    for name,rows in targets.items():
                        spec = dict(registration=digest,target=name,seed=seed,mode=mode,arm=arm)
                        path = dest/"paid"/name/f"s{seed}"/mode/f"{arm}.json.gz"
                        jobs[pool.submit(trial,path,spec,domain,cases,rows,inputs[arm],masks[name])] = path
        try:
            for i,job in enumerate(as_completed(jobs),1):
                records[jobs[job]] = job.result()
                if i==1 or i%4==0:
                    print(group,i,len(jobs),round(time.perf_counter()-start,1),flush=True)
        except Exception:
            for job in jobs:
                job.cancel()
            raise
    results = freeze(directory/"trials.json.gz",[records[p] for p in jobs.values()])
    freeze(directory/"gate.json",dict(n=len(results),trials=sha256_file(directory/"trials.json.gz"),
               max_error=max(r["max_error"] for r in results),support=summary))
    write_json(directory/f"run_{time.time_ns()}.json",dict(workers=workers,wall_s=time.perf_counter()-start))
