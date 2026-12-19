"""Frozen policy replay on existing blind screen states, without advancing physics."""
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from controllers.highway.decision_interface import public_world
from controllers.highway.learning import ACTION_INTERFACE, DiscreteDriver
from experiments.atbd.interactive.highway_scenes import load_highway_ads
from experiments.storage import read_json, freeze, sha256_file
from simulator.highway.observation import VehicleState, VisibleWorld
from .design import HW, OUT
from .driver_audit import PAIRS, training

DEST = OUT/"audit/drivers/actions"
VIEWS = ["recorded","without_rear","nearest_only","single_visible_front"]


def views(frame):
    ego,*others = [VehicleState(**a) for a in frame["actors"]]
    visible = tuple(v for v in others if v.actor_id in frame["visible_ids"])
    world = VisibleWorld(frame["time_s"],ego,visible)
    rank = lambda v:((v.x-ego.x)**2+(v.y-ego.y)**2,v.actor_id)
    front = [v for v in visible if v.x>ego.x and abs(v.y-ego.y)<2.2]
    return [public_world(replace(world,vehicles=tuple(actors))) for actors in (
        visible,[v for v in visible if v.actor_id!="overtake_rear"],
        sorted(visible,key=rank)[:1],sorted(front,key=rank)[:1] if front else visible)],bool(front)


def replay(model,records):
    driver = DiscreteDriver()
    observations,actions,front = [],[],[]
    error = 0.
    for tick in range(0,len(records)-1,4):
        frame = records[tick]
        worlds,has_front = views(frame)
        x = np.stack([driver.observation(w) for w in worlds])
        action = int(model.predict(x[0],deterministic=True)[0])
        actual = driver.command(action,worlds[0]).limited()
        logged = records[tick+1]["requested_control"]
        error = max(error,abs(actual.acceleration-logged["acceleration"]),
                    abs(actual.steering-logged["steering"]))
        observations.append(x)
        front.append(has_front)
        actions.append(action)
    if not error<1e-12:
        raise ValueError(("Recorded policy output drift",error))
    chosen = np.stack([np.array(actions)]+[model.predict(np.stack([x[i] for x in observations]),
                       deterministic=True)[0] for i in range(1,len(VIEWS))],axis=1)
    return chosen,np.array(front),error


def run():
    torch.set_num_threads(1)
    for level in ("base","open"):
        root = OUT/"screen"/HW/level
        check = read_json(root/"gate.json")
        if check["trials"]!=sha256_file(root/"trials.json.gz"):
            raise ValueError("Screen drift")
        actors = read_json(root/"registration.json")["actors"]
        weights = {a:training(actors[a]["actor"]) for a in sum(PAIRS.values(),())}
        freeze(DEST/level/"registration.json",dict(code=sha256_file(Path(__file__)),
            actors=weights,gate=sha256_file(root/"gate.json"),views=VIEWS,interface=ACTION_INTERFACE,
            scope="post hoc input sensitivity, not a driving result or a new ADS",
            input="same paid screen frame and recorded-policy intent. Recompute no physics. "
                  "Only remove visible actors. Single front uses nearest visible ahead within 2.2 m lateral. "
                  "Absent single front leaves observation unchanged. Step each original policy at 5 Hz.",
            diagnostics="No modified action is ever applied. Comparisons do not estimate prevented collisions."))
        rows = read_json(root/"trials.json.gz")
        for name in weights:
            model = load_highway_ads(name).policy.model
            sequences = []
            for i,row in enumerate(rows[name]):
                path = root/"native"/name/f"{i:04d}.json.gz"
                if sha256_file(path)!=row["file_sha256"]:
                    raise ValueError(path)
                action,front,error = replay(model,read_json(path)["trace"])
                sequences.append(dict(actions=action.tolist(),front=front.tolist(),error=error))
            freeze(DEST/level/f"{name}.json.gz",sequences)
            actions = np.concatenate([np.asarray(s["actions"]) for s in sequences])
            has_front = np.concatenate([s["front"] for s in sequences])
            summary = dict(n=len(actions),n_front=int(has_front.sum()),error=max(s["error"] for s in sequences),
                actions={k:dict(Counter(ACTION_INTERFACE["actions"][j] for j in actions[:,i]))
                         for i,k in enumerate(VIEWS)},
                slower_with_front={k:int((actions[has_front,i]==4).sum()) for i,k in enumerate(VIEWS)},
                slower_episodes={k:sum(any(row[i]==4 for row in s["actions"]) for s in sequences)
                                 for i,k in enumerate(VIEWS)})
            freeze(DEST/level/f"{name}.json",summary)
            print(level,name,summary["n"],summary["slower_episodes"],flush=True)


if __name__=="__main__":
    run()
