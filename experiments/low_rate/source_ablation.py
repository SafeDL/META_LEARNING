"""Remove source components while retaining the trained target kernels in a pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

from experiments.parallel import initialize_worker
from experiments.storage import freeze,read_json,sha256_file
from .design import SEEDS
from .matrix import branch,trial
from .paired import contrast,metric
from .pilot_results import checked
from .ramp_models import checked_split
from .scoring import support
from .selection import FIXED


def run(platform,workers):
    initialize_worker()
    if platform=="metadrive":
        from .ramp_models import DEST as root,public
        from .ramp_matrix import target_bank
    else:
        from .merge_models import DEST as root,public
        from .merge_matrix import targets as target_bank
    dest = root/"evaluation"
    cells = checked(root,["cpu"])
    folder = dest/"source_ablation"
    spec = read_json(root/"registration.json")
    domain,cases = public(spec,"target")
    h_domain,h_cases = public(spec,"history")
    history = checked_split(root,"history",spec)
    h = h_domain.features(h_cases)[np.any([[r["collision"] for r in rows] for rows in history.values()],axis=0)]
    x = domain.features(cases)
    model = branch(root,"joint")
    freeze(folder/"registration.json",dict(code=sha256_file(Path(__file__)),
        cpu=sha256_file(dest/"cpu/gate.json"),parent=sha256_file(dest/"registration.json"),
        native=sha256_file(root/"gate.json"),trained=sha256_file(root/"models/joint/receipt.json"),
        scope="post hoc pilot mechanism diagnostic. W1 and MD-S1 CPU results already seen. No tuning.",
        control="original HRT-JF joint parent arm",
        intervention="Remove only historical component moments. Keep trained embedding, scale, "
                     "deep and raw targets with relative .225:.1 initial masses, joint feedback and Risk-UCB.",
        seeds=SEEDS,active=180,prefix=20,fixed=FIXED,lambda_r=.1,lambda_w=.1,
        contrast="joint minus representation, representation minus strict. AURC, AUC, hits, NLL, Brier and top20"))
    digest = sha256_file(folder/"registration.json")
    targets = target_bank(spec,"cpu")
    masks = {a:support(h,x,np.asarray([r["collision"] for r in rows]))[1] for a,rows in targets.items()}
    inputs = dict(model,sources={k:v[:0] for k,v in model["sources"].items()})

    def execute(job):
        mode,(_,a,s) = job
        path = folder/"paid"/a/f"s{s}"/(mode+".json.gz")
        trial_spec = dict(mode=mode,target=a,arm="joint",method="representation",seed=s,registration=digest)
        result = trial(path,trial_spec,domain,cases,targets[a],inputs,masks[a])
        names = read_json(path)["result"]["component_names"]
        if names!=["independent_target","physical_target"]:
            raise ValueError("Unexpected source branch")
        return result

    jobs = [(mode,key) for mode in cells for key in sorted(cells[mode])]
    with ThreadPoolExecutor(workers) as pool:
        results = []
        for (mode,key),r in zip(jobs,pool.map(execute,jobs),strict=True):
            results.append(r)
            cells[mode][key]["representation"] = r
            if len(results)%4==0:
                print(len(results),len(jobs),flush=True)
    paired = {}
    for a,b in (("joint","representation"),("representation","strict")):
        w = {a:1.,b:-1.}
        values = {k:contrast(cells["discovery"],w,metric(k)) for k in ("aurc","auc","hits")}
        values["prediction"] = {str(t):{k:contrast(cells["prediction"],w,metric(f"fixed_{k}_{t}"))
                              for k in ("nll","brier","top20")} for t in FIXED}
        paired[a+"-"+b] = values
    freeze(folder/"trials.json.gz",results)
    freeze(folder/"gate.json",dict(registration=digest,trials=sha256_file(folder/"trials.json.gz"),
           n=len(results),max_error=max(r["max_error"] for r in results),paired=paired))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("platform",choices=("highway","metadrive"))
    parser.add_argument("--workers",type=int,default=4)
    run(**vars(parser.parse_args()))
