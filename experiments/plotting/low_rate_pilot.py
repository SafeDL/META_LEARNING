"""Paired pilot panels. Inputs are fixed comparison subsets of the registered CPU matrix."""
import argparse
from collections import defaultdict

import numpy as np
from PIL import Image
from matplotlib.patches import Patch

from experiments.low_rate.design import ROOT,OUT,SEEDS
from experiments.low_rate.pilot_results import checked
from experiments.low_rate.selection import FIXED
from experiments.low_rate.paired import contrast,metric,FACTORS
from experiments.storage import read_json,write_json,sha256_file
from .style import plt,STYLE,WIDTH

LABELS = {"joint":"Ours","strict":"Strict target only","gp50":"GP50","rgpe_mean":"RGPE-Mean",
          "static":"Static prior","random":"Random","binary":"Collision only","offline":"Offline RSS",
          "online":"Online RSS","frozen":"Frozen weights","greedy":"Joint greedy"}
COLORS = dict(zip(LABELS,["#006A78","#BF5F27","#364584","#9E4676","#5C8045","#6F787F","#73578B",
                          "#DA882E","#405AA1","#608143","#AB4D68"],strict=True))
BASE = ("joint","strict","gp50","rgpe_mean","static","random")
GRID = ("binary","offline","online","joint")
BUDGET = np.arange(1,181)


def collect(root):
    source = root/"evaluation/cpu/paired.json"
    stat = read_json(source)
    if stat["groups"]!={"cpu":sha256_file(root/"evaluation/cpu/gate.json")}:
        raise ValueError("Wrong comparison set")
    checked_cells = checked(root,["cpu"])
    cells = checked_cells["discovery"]
    predictions = checked_cells["prediction"]
    drivers = read_json(root/"coverage.json")["drivers"]
    output = dict(inputs={k:sha256_file(root/k) for k in ("evaluation/cpu/paired.json","coverage.json")},
        design="Single scene, CPU pilot contrasts only, not independent confirmation",
        method_subset=LABELS,missing=stat["missing"],arms={},differences={},drivers=drivers)
    for a in LABELS:
        active = [v[a] for v in cells.values()]
        valid = [r for r in active if r["k"]]
        recall = np.mean([np.array(r["curve"])/r["k"] for r in valid],axis=0)
        if (len(active)!=len(drivers)*5 or
                not abs(recall[20:].mean()-stat["active"][a]["aurc"])<1.e-12):
            raise ValueError("Recall mismatch")
        rows = defaultdict(list)
        for r in active:
            d = drivers[r["target"]]
            outside = {}
            for key,n in d["support"]["outside"].items():
                outside[key] = {b:v/n if n else None for b,v in r["outside"][key].items()}
            by_role = {role:{str(t):sum(i<=t for i in r["by_partner"].get(role,[])) for t in (60,100,180)}
                       for role in d["partners"]}
            rows[r["target"]].append(dict(seed=r["seed"],hits=r["hits"],aurc=r["aurc"],
                prefix=r["prefix"],outside=outside,by_role=by_role,first=r["first"],q50=r["q50"]))
        fixed = {}
        if a!="random":
            for k in ("nll","brier","top20"):
                fixed[k] = [float(np.mean([v[a]["scores"][str(t)][k] for v in predictions.values()]))
                            for t in FIXED]
        total = [sum(r["hits"] for r in active if r["seed"]==s) for s in SEEDS]
        if total!=[stat["active"][a]["hits_by_seed"][str(s)] for s in SEEDS]:
            raise ValueError("Seed totals mismatch")
        outside = [r for r in active if r["outside_k"]]
        exterior = {str(b):float(np.mean([r["outside"]["1.0"][str(b)]/r["outside_k"] for r in outside]))
                    if outside else None for b in (100,180)}
        output["arms"][a] = dict(recall=recall.tolist(),total=total,fixed=fixed,rows=dict(rows),
            outside=exterior,first=stat["active"][a]["first"],q50=stat["active"][a]["q50"])
    weights = {a:{"joint":1.,a:-1.} for a in LABELS if a!="joint"}
    weights.update({"rss_"+name:w for name,w in FACTORS.items()})
    for name,w in weights.items():
        stats = {m:contrast(cells,w,metric(m)) for m in ("aurc","hits","outside180")}
        if any(s!=stat["contrasts"][name][m] for m,s in stats.items()):
            raise ValueError("Different block estimator")
        output["differences"][name] = stats
    return output


def panel(ax,label):
    ax.set_title(label,loc="left",fontsize=8.6,pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#DDE2E6",lw=.45)


def line(ax,x,y,a,arms,*,markers=False):
    dashes = ["solid",(0,(4,1.6)),(0,(1,1.3)),(0,(5,1.5,1,1.5)),(0,(7,2)),(0,(2,2))]
    ax.plot(x,y,label=LABELS[a],color=COLORS[a],lw=1.55 if a=="joint" else 1.1,
            ls="solid" if a=="joint" else dashes[(arms.index(a)+int(arms[0]!="joint"))%6],
            marker="os^Dvx"[arms.index(a)] if markers else None,ms=3,zorder=4 if a=="joint" else 2)


def legend(fig,ax,n):
    handles,labels = ax.get_legend_handles_labels()
    fig.legend(handles,labels,ncol=n,frameon=False,loc="lower center",bbox_to_anchor=(.5,.002),
               columnspacing=1.35,handlelength=2.6)


def curves(data):
    fig,axes = plt.subplots(1,2,figsize=(WIDTH,2.56))
    fig.subplots_adjust(left=.059,right=.98,bottom=.275,top=.875,wspace=.22)
    for ax,key,title in zip(axes,("first","q50"),("(a)   Mean collision recall  ↑  (%)","(b)   Q50 still unreached  ↓  (%)")):
        panel(ax,title)
        for a in BASE:
            r = data["arms"][a]
            values = r["recall"] if key=="first" else np.asarray(r[key]["not_yet"][1:])/r[key]["denominator"]
            line(ax,BUDGET,100*np.array(values),a,BASE)
        ax.axvline(20,color="#81959D",ls=":",lw=.8)
        ax.set(xlim=(0,180),ylim=(-1,103),xticks=[0,20,60,100,140,180],xlabel="Paid queries")
    legend(fig,axes[0],6)
    return fig


def paired_bars(ax,data,terms,labels,k,color):
    estimates = [data["differences"][a][k]["macro"] for a in terms]
    factor = 1 if k=="hits" else 100
    y = factor*np.array([s["estimate"] for s in estimates])
    bounds = factor*np.array([s["interval"] for s in estimates])
    xx = np.arange(len(y))
    ax.axhline(0,color="#45545E",lw=.65)
    ax.bar(xx,y,width=.6,color=color)
    ax.errorbar(xx,y,yerr=np.maximum(0.,np.array([y-bounds[:,0],bounds[:,1]-y])),
                capsize=2.5,fmt="none",color="#233843",lw=.9)
    ax.set_xticks(xx,labels)
    ax.margins(y=.1)


def effects(data):
    fig,axes = plt.subplots(1,2,figsize=(WIDTH,2.38))
    fig.subplots_adjust(left=.06,right=.99,bottom=.265,top=.86,wspace=.22)
    for ax,k,title in zip(axes,("aurc","hits"),("(a)   ΔAURC  ↑  (pp)","(b)   ΔC(180)  ↑  (cases)")):
        panel(ax,title)
        paired_bars(ax,data,BASE[1:],["Strict\ntarget","GP50","RGPE-\nMean","Static\nprior","Random"],k,COLORS["joint"])
    fig.legend(handles=[Patch(color=COLORS["joint"],label="Ours − comparator, paired ADS bootstrap 95% interval")],
               frameon=False,loc="lower center")
    return fig


def totals(data):
    fig,axes = plt.subplots(1,2,figsize=(WIDTH,2.55))
    fig.subplots_adjust(left=.064,right=.99,bottom=.23,top=.86,wspace=.22)
    for ax,title in zip(axes,("(a)   Total C(180)  ↑  (cases per seed)","(b)   Outside-support recall  ↑  (%)")):
        panel(ax,title)
    for i,a in enumerate(BASE):
        r = data["arms"][a]
        for j,(x,y) in enumerate([(np.arange(5),r["total"]),(np.arange(2),100*np.array(list(r["outside"].values())))]):
            axes[j].bar(x+(i-2.5)*.14,y,width=.132,label=LABELS[a],color=COLORS[a])
    axes[0].set_xticks(np.arange(5),[f"s{s}" for s in SEEDS])
    axes[1].set_xticks([0,1],["100 queries","180 queries"])
    axes[1].set_ylim(0,102)
    legend(fig,axes[0],6)
    return fig


def fixed(data):
    fig,axes = plt.subplots(1,3,figsize=(WIDTH,2.45))
    fig.subplots_adjust(left=.062,right=.981,bottom=.285,top=.86,wspace=.32)
    for ax,key,title in zip(axes,("nll","brier","top20"),("(a)   NLL  ↓","(b)   Brier score  ↓","(c)   Hits in top 20  ↑")):
        panel(ax,title)
        for a in BASE[:-1]:
            line(ax,FIXED,data["arms"][a]["fixed"][key],a,BASE,markers=True)
        ax.set(xlim=(0,105),xticks=[5,20,40,60,100],xlabel="Paid queries")
    legend(fig,axes[0],5)
    return fig


def components(data):
    fig,axes = plt.subplots(1,2,figsize=(WIDTH,2.68))
    fig.subplots_adjust(left=.065,right=.99,bottom=.27,top=.87,wspace=.23)
    panel(axes[0],"(a)   Mean collision recall  ↑  (%)")
    for a in GRID:
        line(axes[0],BUDGET,np.array(data["arms"][a]["recall"])*100,a,GRID)
    axes[0].set(xlim=(0,180),ylim=(-1,103),xticks=[0,20,60,100,140,180],xlabel="Paid queries")
    panel(axes[1],"(b)   Paired AURC effects  ↑  (pp)")
    paired_bars(axes[1],data,["rss_offline","rss_online","rss_interaction","frozen","greedy"],
        ["Offline","Online","Interaction","Ours −\nfrozen","Ours −\ngreedy"],"aurc",
        ["#83588A"]*3+[COLORS["joint"]]*2)
    legend(fig,axes[0],4)
    return fig


def run(platform):
    root = OUT/"pilot"/("highway_merge" if platform=="highway" else "ramp_arrival_strata")
    data = collect(root)
    directory = ROOT/"figures/low_rate"/platform
    directory.mkdir(exist_ok=True,parents=True)
    assets = {}
    with plt.rc_context(STYLE):
        for fn in (curves,effects,totals,fixed,components):
            fig = fn(data)
            dest = directory/(fn.__name__+".png")
            fig.savefig(dest,dpi=300)
            plt.close(fig)
            with Image.open(dest) as image:
                if image.width!=2160 or abs(image.info["dpi"][0]-300)>.01:
                    raise ValueError("Unexpected dimensions")
                assets[fn.__name__] = dict(sha256=sha256_file(dest),pixels=image.size)
    write_json(OUT/f"figures/{platform}.json",dict(**data,assets=assets,prefixes=FIXED,seeds=SEEDS,
        notes="All panels have the same cohort. Right censor at 180. Outside radius 1.0. "
              "Intervals use paired ADS bootstrap. Component effects average over the opposite factor, "
              "interaction is a difference in differences. Pilot only."))
    print(list(assets))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("platform",choices=("metadrive","highway"))
    run(**vars(parser.parse_args()))
