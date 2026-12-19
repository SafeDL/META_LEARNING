"""Paired native HighwayEnv replay. Use sealed samples only, never step the engine."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from matplotlib.patches import Patch
from PIL import Image

from experiments.low_rate.design import OUT, ROOT, SEEDS
from experiments.low_rate.pilot_results import checked
from experiments.storage import read_json, sha256_file, write_json

from .low_rate_pilot import COLORS, LABELS
from .replays import artwork, highway_strip
from .style import STYLE, WIDTH, plt

PILOT = OUT/"pilot/highway_merge"
EVIDENCE = OUT/"audit/drivers/highway_merge"
PARENT,CHILD = "independent_dqn","target_dqn"
METHODS = ("joint","strict","gp50")
CASE = 202
SEED = 23


def load():
    cells = checked(PILOT,["cpu"])["discovery"]
    manifest = read_json(PILOT/"registration.json")
    scene = manifest["scene"]
    records = read_json(PILOT/"target/trials.json.gz")
    labels = read_json(EVIDENCE/"native.json")
    linked = read_json(EVIDENCE/"summary.json")
    added = [i for i,(p,c) in enumerate(zip(records[PARENT],records[CHILD],strict=True))
             if c["collision"] and not p["collision"]]
    if (labels["target"]!=sha256_file(PILOT/"target/trials.json.gz")
            or linked["native"]!=sha256_file(EVIDENCE/"native.json")
            or added!=labels["pairs"]["dqn"]["indices"]["added"] or CASE!=min(added)):
        raise ValueError("Changed native DQN pair")
    curves,digests,frames = {},{},{}
    for ads in (PARENT,CHILD):
        path = PILOT/f"target/native/{ads}/{CASE:04d}.json.gz"
        data = read_json(path)
        digests[ads] = sha256_file(path)
        if (digests[ads]!=records[ads][CASE]["file_sha256"] or data["ads"]!=ads
                or data["registration"]!=sha256_file(PILOT/"registration.json")
                or data["coordinate"]!=records[CHILD][CASE]["coordinate"] or data["noncollision_offroad"]):
            raise ValueError("Trajectory mismatch")
        trace = data["trace"]
        if any(f["time_s"]!=i/20 for i,f in enumerate(trace)):
            raise ValueError("Invalid physical clock")
        frames[ads] = trace
        curves[ads] = {}
        for seed in SEEDS:
            group = {}
            for arm in METHODS:
                result = cells[scene,ads,seed][arm]
                receipt = PILOT/f"evaluation/paid/{ads}/s{seed}/discovery/{arm}.json.gz"
                order = read_json(receipt)["result"]["selected_indices"]
                t = order.index(CASE)+1 if CASE in order else None
                new = np.cumsum([ads==CHILD and i in added for i in order]).tolist()
                if ads==CHILD:
                    counts = linked["chains"]["dqn"]["child_hits"][arm][str(seed)]
                    if any(new[n-1]!=counts[str(n)]["added"] for n in (60,100,180)):
                        raise ValueError("Added collision count drift")
                group[arm] = dict(receipt=result["receipt"],query=t,added=new,all=result["curve"])
            curves[ads][str(seed)] = group
    hit = next(i for i,f in enumerate(frames[CHILD]) if f["collision"])
    if (any(f["collision"] for f in frames[PARENT]) or frames[CHILD][hit]["collision_partner"]!="merge_competitor"
            or frames[CHILD][0]["actors"]!=frames[PARENT][0]["actors"]):
        raise ValueError("Invalid matched native pair")
    return frames,dict(scene=scene,index=CASE,seed=SEED,added=added,curves=curves,native=digests,
        registration=sha256_file(PILOT/"registration.json"),summary=sha256_file(EVIDENCE/"summary.json"),
        coordinate=records[CHILD][CASE]["coordinate"],first_frame=hit,
        scope="Post hoc. Lowest index among child-only collisions. Same scene before and after fine-tuning. "
              "No parent label supplied to any selector. Diamonds denote paid queries of this case.")


def strip(trace,scene):
    actors = {r["actor_id"]:np.array([[f["actors"][j][k] for k in ("x","y","heading","length","width")]
                    for f in trace]) for j,r in enumerate(trace[0]["actors"])}
    edges = [(np.array([[0.,y],[510.,y]]),False,False) for y in (-2.,10.)]
    edges.extend((np.array([[x,y],[x+4,y]]),True,False) for x in range(0,510,8) for y in (2.,6.))
    return SimpleNamespace(actors=actors,scene=scene,times=np.array([f["time_s"] for f in trace]),
        collision=next((i for i,f in enumerate(trace) if f["collision"]),len(trace)),
        surfaces=[np.array([[0.,-2.],[510.,-2.],[510.,10.],[0.,10.]])],markings=edges,
        partner="merge_competitor",scenario_actor="merge_competitor",sidewalks=[])


def run():
    traces,data = load()
    scene,hit = data["scene"],data["first_frame"]
    panels = [(CHILD,hit-26,"Approach"),(PARENT,hit,"Initial DQN"),(CHILD,hit,"Fine-tuned DQN, first contact")]
    dest = ROOT/"figures/low_rate/highway/replay.png"
    dest.parent.mkdir(parents=True,exist_ok=True)
    with plt.rc_context(STYLE),patch.dict(artwork.HIGHWAY_ACTOR,{scene:"merge_competitor"}),patch.dict(
            highway_strip.ROLE_LABELS,{"merge_competitor":"Merger","overtake_rear":"Passer"}):
        fig = plt.figure(figsize=(WIDTH,6.3))
        for j,(ads,i,title) in enumerate(panels):
            ax = fig.add_axes((.087,.806-j*.193,.888,.147))
            replay = strip(traces[ads],scene)
            ax.set_aspect("equal")
            highway_strip.draw_highway_strip(ax,replay,i,((142.,276.),(13.7,-5.7)),x_label=j==2)
            ax.set_title(f"({chr(97+j)})   {title}   ·   {i/20:.2f} s",loc="left",fontsize=8.3,pad=3)
        vehicles = [
            Patch(color=artwork.EGO, label="Ego"),
            Patch(color=artwork.TRAFFIC, label="Merger"),
            Patch(color=artwork.OTHER, label="Lead and passer"),
        ]
        fig.legend(handles=vehicles,ncol=3,loc="lower center",bbox_to_anchor=(.5,.305),frameon=False)
        for j,(key,title) in enumerate([("all","All collisions"),("added","New collisions")]):
            ax = fig.add_axes((.087+.477*j,.108,.412,.167))
            ax.set_title(f"({chr(100+j)})   {title}  ↑   ·   seed {SEED}",loc="left",fontsize=8.3,pad=3)
            ax.set(xlim=(0,180),ylim=(-3,171) if not j else (-.3,12.6),xticks=[0,20,60,100,140,180],
                   yticks=[0,40,80,120,160] if not j else [0,3,6,9,12],xlabel="Paid queries")
            ax.grid(axis="y",lw=.4,color="#CCD7DB")
            ax.axvline(20,ls=":",lw=.7,color="#55636E")
            for arm,ls in zip(METHODS,("-","--",":"),strict=True):
                v = data["curves"][CHILD][str(SEED)][arm]
                ax.step(range(1,181),v[key],where="post",label=LABELS[arm],ls=ls,color=COLORS[arm],lw=1.17)
                t = v["query"]
                if t:
                    ax.plot(t,v[key][t-1],marker="D",ms=4.2,color=COLORS[arm],mec="white",mew=.45)
        handles,labels = ax.get_legend_handles_labels()
        fig.legend(handles,labels,ncol=3,loc="lower center",frameon=False)
        fig.savefig(dest,dpi=300)
        plt.close(fig)
    with Image.open(dest) as png:
        if png.size!=(2160,1890) or abs(png.info["dpi"][0]-300)>.01:
            raise ValueError("Incorrect replay format")
    write_json(OUT/"figures/merge_replay.json",dict(**data,panels=panels,sha256=sha256_file(dest)))


if __name__=="__main__":
    run()
