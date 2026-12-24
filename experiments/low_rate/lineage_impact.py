"""Pre-target, matched checkpoint contrasts for HW-S2. Evaluation only."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.storage import freeze, read_json, sha256_file

from .design import OUT, SEEDS
from .driver_audit import PAIRS, pair, training
from .merge_bank import DEST
from .pilot_results import checked
from .ramp_models import checked_split

OUTPUT = OUT/"audit/drivers/highway_merge"
GROUPS = {"learned":["target_ppo","independent_ppo","target_dqn","independent_dqn","online_mc_ppo","decision_transformer"],
          "other":["target_linear_mpc","cbf_qp"]}
METHODS = ("joint","strict","gp50","offline","binary")


def register():
    spec = read_json(DEST/"registration.json")
    pilots = spec["roster"]["target"]
    if set(pilots)!=set(sum(GROUPS.values(),[])):
        raise ValueError("Unexpected HW-S2 pilot roster")
    actors = {}
    for first,last in PAIRS.values():
        for name in (first,last):
            path = OUT/"qualification/highway"/name/"qualification.json"
            if sha256_file(path)!=spec["weights"][name]["qualification"]:
                raise ValueError("Checkpoint identity changed")
            actors[name] = training(read_json(path)["actor"])
        if actors[first]["checkpoint"]!=actors[last]["initial"]:
            raise ValueError("Not a direct fine-tuning pair")
    return freeze(OUTPUT/"registration.json",dict(script=sha256_file(Path(__file__)),
        source=sha256_file(DEST/"registration.json"),pairs=PAIRS,actors=actors,groups=GROUPS,
        scope="HW-S2 pilot, before the independent 1200-coordinate target split. "
              "HW screens, W1 and MD-S1 already seen. Post-screen diagnostic, no tuning or eligibility.",
        primary="each fine-tuned checkpoint minus its own initializer on 1200 common points. Added, removed, "
                "paired count difference, noncollision exits, by native partner and pressure stratum.",
        methods=METHODS,seeds=SEEDS,metrics=["aurc","auc","hits"],
        contrasts="HRT-JF minus strict and GP50 per target. Also offline versus collision only and "
                  "joint versus offline. Difference between child and parent by pair. Each target pays independently. "
                  "Compare discovery of collisions added and retained within the pair at 60,100,180.",
        limitations="One checkpoint pair per family. No intervention on training, architecture or seed. "
                    "Same-coordinate parent labels only used on the evaluation side."))


def native():
    register()
    spec = read_json(DEST/"registration.json")
    coverage = read_json(DEST/"coverage.json")
    if coverage["source"]!=sha256_file(DEST/"gate.json") or not coverage["qualified"]:
        raise ValueError("Coverage gate incomplete")
    data = checked_split(DEST,"target",spec)
    strata = np.asarray(spec["design"]["target"]["strata"])
    if set(strata)!={0,1,2} or len(strata)!=1200:
        raise ValueError("Expected complete pressure strata")
    summary = {}
    for key,(p,q) in PAIRS.items():
        first,last = data[p],data[q]
        indices = partition_coordinates(first,last)
        by_stratum = {str(j):pair([r for i,r in enumerate(first) if strata[i]==j],
                                  [r for i,r in enumerate(last) if strata[i]==j]) for j in range(3)}
        counts = pair(first,last)
        if any(counts[k]!=sum(v[k] for v in by_stratum.values()) for k in ("n","added","removed","both","neither")):
            raise ValueError("Stratum partition invalid")
        roles = {k:dict(Counter((first if k=="removed" else last)[i]["partner"] for i in group))
                 for k,group in indices.items() if k!="neither"}
        summary[key] = dict(**counts,indices=indices,by_stratum=by_stratum,partners=roles,
            exits={a:sum(r["noncollision_offroad"] for r in data[a]) for a in (p,q)})
    return freeze(OUTPUT/"native.json",dict(registration=sha256_file(OUTPUT/"registration.json"),
           target=sha256_file(DEST/"target/trials.json.gz"),pairs=summary))


def partition_coordinates(first,last):
    result = {k:[] for k in ("both","neither","added","removed")}
    for i,(p,q) in enumerate(zip(first,last,strict=True)):
        if p["coordinate"]!=q["coordinate"]:
            raise ValueError("Unpaired coordinates")
        key = ("both" if q["collision"] else "removed") if p["collision"] else (
              "added" if q["collision"] else "neither")
        result[key].append(i)
    return result


def summarize():
    events = native()["pairs"]
    cells = checked(DEST,["cpu"])["discovery"]
    scene = read_json(DEST/"registration.json")["scene"]
    contrasts = [("joint","strict"),("joint","gp50"),("offline","binary"),("joint","offline")]
    task = {}
    for a in sum(GROUPS.values(),[]):
        task[a] = {}
        for m,n in contrasts:
            scores = {}
            for k in ("aurc","auc","hits"):
                vals = [cells[scene,a,s] for s in SEEDS]
                scores[k] = (None if any(v[m][k] is None for v in vals)
                             else float(np.mean([v[m][k]-v[n][k] for v in vals])))
            task[a][m+"-"+n] = scores
    chains = {}
    for key,(p,q) in PAIRS.items():
        diff = {c:{k:(task[q][c][k]-task[p][c][k] if None not in (task[q][c][k],task[p][c][k]) else None)
                   for k in task[p][c]} for c in task[p]}
        observed = {}
        for arm in METHODS:
            observed[arm] = {}
            for s in SEEDS:
                path = DEST/f"evaluation/paid/{q}/s{s}/discovery/{arm}.json.gz"
                order = read_json(path)["result"]["selected_indices"]
                groups = events[key]["indices"]
                counts = {str(b):{k:len(set(order[:b])&set(groups[k])) for k in ("both","added")}
                          for b in (60,100,180)}
                if sum(counts["180"].values())!=cells[scene,q,s][arm]["hits"]:
                    raise ValueError("New and retained do not partition child collisions")
                observed[arm][str(s)] = counts
        chains[key] = dict(difference_of_differences=diff,child_hits=observed)
    freeze(OUTPUT/"summary.json",dict(native=sha256_file(OUTPUT/"native.json"),
        source=sha256_file(DEST/"evaluation/cpu/gate.json"),targets=task,chains=chains))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("register","native","summarize"))
    {"register":register,"native":native,"summarize":summarize}[parser.parse_args().stage]()
