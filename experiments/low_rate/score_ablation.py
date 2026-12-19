"""Isolate the RSS term of HRT-JF branch scoring using a frozen pilot joint model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np
from scipy.special import softmax

from experiments.parallel import initialize_worker
from experiments.query import QueryLedger,run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback,freeze,read_json,sha256_file,write_json
from testing_methods.history_transfer import joint_selection
from .design import OUT,SEEDS
from .matrix import branch,paid
from .selection import FIXED,permutation
from .scoring import audit,compare,support
from .paired import contrast,metric
from .pilot_results import checked
from .ramp_models import checked_split


def weight_error(queries,scale,coefficient):
    error = 0.
    previous = None
    for q in queries:
        f = q["feedback"]
        p = np.asarray(q["prequery_component_probabilities"])
        mu = np.asarray(q["prequery_rss_means"])
        var = np.asarray(q["prequery_rss_variances"])
        value = float(scale.transform(f["safety"]["rss_margin"]))
        ll = np.log(np.maximum(1.e-15,p if f["collision"] else 1.-p))
        ll -= .5*coefficient*(np.log(2*np.pi)+np.log(var)+(value-mu)**2/var)
        weights = np.asarray(q["prequery_component_weights"])
        if previous is not None:
            error = max(error,compare(0.,np.max(np.abs(previous-weights))))
        previous = np.asarray(q["component_weights_after_query"])
        expected = softmax(np.log(weights)+ll)
        error = max(error,compare(0.,np.max(np.abs(ll-q["prequery_log_likelihood"]))),
                    compare(0.,np.max(np.abs(expected-previous))))
    return error


def run(platform,workers):
    initialize_worker()
    if platform=="metadrive":
        from .ramp_models import DEST as root,public
        from .ramp_matrix import target_bank
    else:
        from .merge_models import DEST as root,public
        from .merge_matrix import targets as target_bank
    dest = root/"evaluation"
    control = checked(root,["cpu"])
    folder = dest/"score_ablation"
    spec = read_json(root/"registration.json")
    domain,cases = public(spec,"target")
    h_domain,h_cases = public(spec,"history")
    history = checked_split(root,"history",spec)
    hx = h_domain.features(h_cases)
    h = hx[np.any([[r["collision"] for r in rows] for rows in history.values()],axis=0)]
    x = domain.features(cases)
    model = branch(root,"joint")
    freeze(folder/"registration.json",dict(code=sha256_file(Path(__file__)),
        selector=sha256_file(Path(joint_selection.__file__)),cpu=sha256_file(dest/"cpu/gate.json"),
        bank=sha256_file(root/"gate.json"),trained=sha256_file(root/"models/joint/receipt.json"),
        scope="post hoc pilot mechanism diagnostic only. No tuning, scenario or model selection.",
        control="paired joint parent arm, including original .1 RSS term",
        intervention="set lambda_w=0 only, retain joint training, conditioning, adaptation and Risk-UCB",
        seeds=SEEDS,active=180,prefix=20,fixed=FIXED,lambda_r=.1,
        contrast="original minus zero coefficient. AURC, discovery AUC, hits, NLL, Brier and top20"))
    digest = sha256_file(folder/"registration.json")
    targets = target_bank(spec,"cpu")
    masks = {a:support(h,x,np.asarray([r["collision"] for r in rows]))[1] for a,rows in targets.items()}
    index = {c.scenario_id:i for i,c in enumerate(cases)}

    def trial(job):
        mode,key = job
        scene,a,seed = key
        path = folder/"paid"/a/f"s{seed}"/(mode+".json.gz")
        data = dict(mode=mode,target=a,arm="no_score",seed=seed,registration=digest)
        rows = targets[a]
        def reveal(c):
            return paid(c,rows[index[c.scenario_id]],"joint")
        fixed = mode=="prediction"
        sequence = permutation(len(cases),seed)
        budget = 100 if fixed else 180
        if path.exists():
            record = read_json(path)
        else:
            ledger = QueryLedger(cases,budget,reveal,allow_registration=False)
            task = dict(candidates=cases,domain=domain,initial_indices=sequence[:20],budget=budget,
                        query_order=sequence[:100] if fixed else None,snapshot_counts=FIXED if fixed else (),
                        joint_online=True,lambda_r=.1,lambda_w=0.,**model)
            start = time.perf_counter()
            result = run_isolated(joint_selection.select,task,ledger)
            result["queries"] = compact_feedback(result["queries"])
            records = compact_feedback(ledger.records)
            record = dict(specification=data,result=result,query_ledger=records,
                          paid_feedback_hash=paid_feedback_hash(records),wall_s=time.perf_counter()-start)
        scores = audit(record,data,cases,rows,reveal,masks[a])
        orig = read_json(dest/"paid"/a/f"s{seed}"/mode/"joint.json.gz")["result"]["queries"]
        queries = record["result"]["queries"]
        err = max(weight_error(orig,model["margin_scale"],.1),weight_error(queries,model["margin_scale"],0.))
        for u,v in zip(orig,queries,strict=True):
            if u["index"]!=v["index"]:
                if fixed or u["query"]<=20:
                    raise ValueError("Changed common order")
                break
            for k in ("prequery_component_probabilities","prequery_rss_means","prequery_rss_variances"):
                err = max(err,compare(0.,np.max(np.abs(np.subtract(u[k],v[k])))))
        if not path.exists():
            write_json(path,record)
        return dict(**scores,receipt=sha256_file(path),score_error=err)

    jobs = [(mode,key) for mode in control for key in sorted(control[mode])]
    with ThreadPoolExecutor(workers) as pool:
        rows = []
        for (mode,key),r in zip(jobs,pool.map(trial,jobs),strict=True):
            rows.append(r)
            control[mode][key]["no_score"] = r
            if len(rows)%4==0:
                print(len(rows),len(jobs),flush=True)
    freeze(folder/"trials.json.gz",rows)
    w = {"joint":1.,"no_score":-1.}
    paired = {k:contrast(control["discovery"],w,metric(k)) for k in ("aurc","auc","hits")}
    paired["prediction"] = {str(t):{k:contrast(control["prediction"],w,metric(f"fixed_{k}_{t}"))
                            for k in ("nll","brier","top20")} for t in FIXED}
    freeze(folder/"gate.json",dict(registration=digest,trials=sha256_file(folder/"trials.json.gz"),
        n=len(rows),max_error=max(max(r["max_error"],r["score_error"]) for r in rows),paired=paired))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("platform",choices=("highway","metadrive"))
    parser.add_argument("--workers",type=int,default=4)
    run(**vars(parser.parse_args()))
