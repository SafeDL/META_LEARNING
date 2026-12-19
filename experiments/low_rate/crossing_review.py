"""Audit nominal and observed conflict times without rerunning either actor."""
from collections import defaultdict
from pathlib import Path
import argparse

import numpy as np

from experiments.storage import read_json,sha256_file,write_json
from .confirmation_screen import DEST,SCREEN
from .design import OUT
from .route_checks import CROSS


def first_pass(points,position,axis):
    signed = (np.asarray(points)-position)@axis
    reached = np.flatnonzero(signed>=0)
    return int(reached[0])/10 if reached.size else None


def describe(x):
    y = [v for v in x if v is not None]
    return dict(n=len(y),median=float(np.median(y)) if y else None)


def run(name,level):
    base = SCREEN/name/level
    spec = read_json(DEST/"registration.json")
    if spec["domains"][name]["kind"]!=CROSS:
        raise ValueError("Straight SX only")
    gate = read_json(base/"gate.json")
    data = read_json(base/"trials.json.gz")
    if gate["trials"]!=sha256_file(base/"trials.json.gz"):
        raise ValueError("Unverified native rows")
    labels = spec["design"][name][level]["strata"]
    geom = read_json(OUT/"geometry/metadrive.json")["routes"][CROSS][0]["geometry"]
    records = []
    groups = defaultdict(list)
    for a,cases in data.items():
        for i,r in enumerate(cases):
            file = base/f"native/{a}/{i:04d}.json.gz"
            if sha256_file(file)!=r["file_sha256"]:
                raise ValueError(file)
            trace = read_json(file)["trace"]
            _,distance,speed,_,left,_,right = r["coordinate"]
            for role,g in geom.items():
                j = role=="right_crosser"
                point = np.asarray(g["ego_xy"])
                t_ego = first_pass([f["ego"][:2] for f in trace],point,[1.,0.])
                t_other = first_pass([f[role][:2] for f in trace],point,[0.,1. if j else -1.])
                t = (distance+g["ego_station_m"]-geom["left_crosser"]["ego_station_m"])/speed
                offset = right if j else left
                hit = any(role in partners for _,partners,_ in r["contacts"])
                row = dict(ads=a,index=i,role=role,stratum=labels[i],contact=hit,
                           first_collision_s=r["first_collision_s"] if hit else None,
                           expected_ego_s=t,expected_delta_s=offset,ego_s=t_ego,other_s=t_other,
                           observed_delta_s=t_other-t_ego if None not in (t_ego,t_other) else None)
                records.append(row)
                groups[a,labels[i],role].append(row)
    summaries = []
    for (a,h,role),items in groups.items():
        summaries.append(dict(ads=a,stratum=h,role=role,n=len(items),contacts=sum(r["contact"] for r in items),
            **{k:describe([r[k] for r in items]) for k in
               ("expected_ego_s","ego_s","other_s","expected_delta_s","observed_delta_s","first_collision_s")}))
    write_json(base/"timing.json.gz",dict(code=sha256_file(Path(__file__)),gate=sha256_file(base/"gate.json"),
        scope="First sampled crossing of the conflict plane by each center. Missing if terminated earlier. "
              "Do not substitute collision time for an unobserved passage. 0.1 s sampling.",
        summary=summaries,records=records))
    for q in summaries:
        if q["stratum"]==2 and q["contacts"]>=20:
            print(q["ads"],q["role"],q["contacts"],q["first_collision_s"],q["observed_delta_s"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("level")
    run(**vars(parser.parse_args()))
