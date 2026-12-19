"""Read-only replay of the published cohort scoring against native labels."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from experiments.evaluation import cohort_results as cr
from experiments.evaluation.discovery_headroom import paired_results, check
from experiments.parallel import initialize_worker, prepare_processes
from experiments.storage import read_json, write_json, sha256_file
from .design import ROOT, OUT, SEEDS


def scene_report(platform, scene):
    base_dir = cr.ablation.OUT/platform
    saved = paired_results(base_dir)
    check(saved["seeds"]==SEEDS and saved["metrics"]==list(cr.METRICS),scene)
    receipts = {r["file"]:r for r in saved["receipts"]}
    check(len(receipts)==len(saved["receipts"]),scene)
    history,banks,_ = cr.ablation.scene_inputs(platform,scene)
    check(set(banks)==set(saved["targets"]),scene)
    model,contract = cr.ablation.joint_model(platform,scene,history)
    controls = {cr.POOLED:cr.fair_replay.control_identity(platform,scene,cr.POOLED,model,contract),
                cr.TARGET:cr.fair_replay.control_identity(platform,scene,cr.TARGET,
                                                         cr.raw_kernel(model,joint=True),contract)}
    version = controls[cr.POOLED]["initial_model"]
    files, drifts, native, count = {}, {}, {}, Counter()
    for a,target in enumerate(saved["targets"]):
        bank = banks[target]
        labels,durations = cr.observations(platform,scene,target,bank)
        check(int(labels.sum())==saved["native_collisions"][f"{scene}/{target}"],target)
        native[target] = dict(count=len(labels),hits=int(labels.sum()),bank=bank[2],
                              simulation_s=float(durations.sum()))
        for k,seed in enumerate(SEEDS):
            split = cr.ev.split_candidates(bank[0], seed, budget=cr.ev.BUDGET[platform])
            for experiment in cr.ablation.EXPERIMENTS:
                ref = read_json(cr.ablation.reference_path(platform,scene,target,seed,experiment))["specification"]
                check(ref["source_model"]==ref["target_model"]==version,target)
                for m,method in enumerate(saved["methods"]):
                    if experiment=="prediction" and (method=="joint_greedy" or method in cr.SEALED_CONTROLS[2:]):
                        continue
                    directory,reused = cr.directory_for(platform,scene,target,seed,experiment,method)
                    expected = None
                    if method in controls:
                        expected = {**{key:ref[key] for key in cr.PAIR_KEYS},**controls[method]}
                    elif method in cr.ablation.MODES:
                        expected = cr.ablation.paired_identity(ref,method)
                    path = directory/f"{method}.json.gz"
                    file = path.relative_to(ROOT).as_posix()
                    if expected:
                        spec = read_json(path)["specification"]
                        for field in ("implementation","selector_sha256"):
                            if field in expected and expected[field]!=spec.get(field):
                                drifts.setdefault(file,{})[field] = dict(archived=spec.get(field),
                                                                        current=expected.pop(field))
                    values,identity = cr.md_summary.check_receipt(scene,target,seed,experiment,method,
                        bank,labels,durations,split,directory=directory,platform=platform,reused=reused,
                        expected_spec=expected)
                    check(identity==receipts[file] and file not in files,file)
                    reported = saved["task_metrics"][a][saved["scenes"].index(scene)][k][m]
                    part = reported[:2] if experiment=="discovery" else reported[2:]
                    np.testing.assert_allclose(np.asarray(part,dtype=float),values,atol=0,rtol=0,equal_nan=True)
                    files[file] = dict(ledger_sha256=sha256_file(directory/f"{method}_ledger.json.gz"),
                                       seed=seed,target=target,**identity)
                    count[experiment]+=1
        print(platform,scene,target,sum(count.values()),flush=True)
    report = dict(scene=scene,platform=platform,model=version,contract=contract,
                  source_differences=drifts,receipts=files,native=native,counts=count)
    write_json(OUT/"audit"/platform/f"{scene}.json.gz",report)
    return platform,scene,list(files)


if __name__=="__main__":
    prepare_processes()
    expected = {platform:paired_results(cr.ablation.OUT/platform) for platform in ("highway","metadrive")}
    seen = {p:set() for p in expected}
    with ProcessPoolExecutor(3,initializer=initialize_worker) as pool:
        jobs = [pool.submit(scene_report,p,s) for p,r in expected.items() for s in r["scenes"]]
        for job in as_completed(jobs):
            platform,scene,files = job.result()
            check(not seen[platform].intersection(files),scene)
            seen[platform].update(files)
    for p,r in expected.items():
        check(seen[p]=={q["file"] for q in r["receipts"]},p)
        print(p,len(seen[p]),"verified")
