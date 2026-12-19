"""Five comparison panels from the full, independently checked six-scene results."""
from pathlib import Path
from PIL import Image
import numpy as np
from matplotlib.patches import Patch

from experiments.low_rate.design import ROOT,OUT,SEEDS
from experiments.low_rate.confirmation_results import PLATFORMS,ARMS,FIXED,adjust
from experiments.storage import read_json,write_json,sha256_file
from .style import plt,STYLE,WIDTH
from .low_rate_pilot import BASE,GRID,BUDGET,LABELS,COLORS,line,paired_bars,legend,panel

BANKS = OUT/"confirmation/banks"
NAMES = ("HighwayEnv","MetaDrive")
COMPARATORS = ("strict","gp50","rgpe_mean","static","pooled","scenario_fuzz")


def prepare(summary):
    data = summary["platforms"]
    if adjust(data)!=summary["families"]:
        raise ValueError("Different comparison families")
    results = []
    for platform in PLATFORMS:
        values = data[platform]
        arms = values["levels"]
        if set(arms)!=set(ARMS):
            raise ValueError("Missing comparator")
        collisions = sum(v["k"] for v in values["tasks"])
        for a,r in arms.items():
            if (abs(np.mean(r["macro_curve"][20:])-r["metrics"]["aurc"]["macro"]["estimate"])>=1.e-12
                    or abs(np.mean(list(r["totals"].values()))/collisions-r["micro_curve"][-1])>=1.e-12):
                raise ValueError(("Different recall curve",platform,a))
            for event in ("first","q50"):
                p = r[event]["not_yet"]
                if len(p)!=181 or p[0]!=1 or np.max(np.diff(p))>1.e-12 or p[-1]<0:
                    raise ValueError("Invalid censoring")
            if a!="joint" and abs(arms["joint"]["metrics"]["aurc"]["macro"]["estimate"]-
                    r["metrics"]["aurc"]["macro"]["estimate"]-
                    values["contrasts"][a]["aurc"]["macro"]["estimate"])>=1.e-12:
                raise ValueError("Unpaired estimate")
        results.append(dict(arms=arms,differences=values["contrasts"]))
    return results


def layout(rows=2,cols=2,bottom=.16,height=4.55):
    fig,axes = plt.subplots(rows,cols,figsize=(WIDTH,height))
    fig.subplots_adjust(left=.067,right=.978,top=.93,bottom=bottom,hspace=.53,wspace=.29 if cols==3 else .23)
    return fig,axes


def frame(ax,i,j,n,label):
    panel(ax,f"({chr(97+i*n+j)})   {NAMES[i]}   ·   {label}")


def curve_axes(ax,i):
    ax.axvline(20,color="#81959D",ls=":",lw=.8)
    ax.set(xlim=(0,180),ylim=(-1,103),xticks=[0,20,60,100,140,180],yticks=[0,25,50,75,100])
    if i:
        ax.set_xlabel("Paid queries")


def curves(data):
    fig,axes = layout(cols=3,bottom=.155,height=4.6)
    for i,d in enumerate(data):
        for j,(key,title) in enumerate([("macro_curve","Recall ↑ (%)"),("first","No hit ↓ (%)"),("q50","Below Q50 ↓ (%)")]):
            ax = axes[i,j]
            frame(ax,i,j,3,title)
            for a in BASE:
                r = d["arms"][a][key]
                series = r if j==0 else r["not_yet"][1:]
                line(ax,BUDGET,100*np.array(series),a,BASE)
            curve_axes(ax,i)
    legend(fig,axes[0,0],6)
    return fig


def effects(data):
    fig,axes = layout(bottom=.133,height=4.45)
    for i,d in enumerate(data):
        for j,(key,title) in enumerate([("aurc","ΔAURC ↑ (pp)"),("hits","ΔC(180) ↑ (cases)")]):
            ax = axes[i,j]
            frame(ax,i,j,2,title)
            paired_bars(ax,d,COMPARATORS,["Strict\ntarget","GP50","RGPE-\nMean","Static\nprior",
                        "Pooled\nGP","Scenario-\nFuzz"],key,COLORS["joint"])
    fig.legend(handles=[Patch(color=COLORS["joint"],label="Ours − comparator, paired ADS bootstrap 95% interval")],
               frameon=False,loc="lower center")
    return fig


def totals(data):
    fig,axes = layout(bottom=.114,height=4.44)
    for i,d in enumerate(data):
        for j,title in enumerate(["Total C(180) ↑ (cases)","Outside-support recall ↑ (%)"]):
            ax = axes[i,j]
            frame(ax,i,j,2,title)
            for h,a in enumerate(BASE):
                r = d["arms"][a]
                vals = ([r["totals"][str(s)] for s in SEEDS] if j==0 else
                        [100*r["metrics"]["outside"+t][m]["estimate"] for t in ("100","180") for m in ("macro","micro")])
                ax.bar(np.arange(len(vals))+(h-2.5)*.14,vals,width=.133,label=LABELS[a],color=COLORS[a])
            if j:
                ax.set_xticks(np.arange(4),["Macro\n100","Micro\n100","Macro\n180","Micro\n180"])
                ax.set_ylim(0,103)
            else:
                ax.set_xticks(np.arange(5),[f"s{s}" for s in SEEDS])
    legend(fig,axes[0,0],6)
    return fig


def fixed(data):
    fig,axes = layout(cols=3,bottom=.16,height=4.52)
    for i,d in enumerate(data):
        for j,(key,title) in enumerate([("nll","NLL ↓"),("brier","Brier ↓"),("top20","Top 20 hits ↑")]):
            ax = axes[i,j]
            frame(ax,i,j,3,title)
            for a in BASE[:-1]:
                r = d["arms"][a]["fixed"]
                line(ax,FIXED,[r[str(t)][key] for t in FIXED],a,BASE,markers=True)
            ax.set(xlim=(0,105),xticks=[5,20,40,60,100])
            if i:
                ax.set_xlabel("Paid queries")
    legend(fig,axes[0,0],5)
    return fig


def components(data):
    fig,axes = layout()
    for i,d in enumerate(data):
        frame(axes[i,0],i,0,2,"Mean recall ↑ (%)")
        for a in GRID:
            line(axes[i,0],BUDGET,100*np.array(d["arms"][a]["macro_curve"]),a,GRID)
        curve_axes(axes[i,0],i)
        frame(axes[i,1],i,1,2,"AURC effects ↑ (pp)")
        paired_bars(axes[i,1],d,["rss_offline","rss_online","rss_interaction","frozen","greedy"],
            ["Offline","Online","Interaction","Ours −\nfrozen","Ours −\ngreedy"],"aurc",["#83588A"]*3+[COLORS["joint"]]*2)
    legend(fig,axes[0,0],4)
    return fig


def run():
    source = BANKS/"summary.json"
    summary = read_json(source)
    if (summary["registration"]!=sha256_file(BANKS/"registration.json")
            or summary["coverage"]!=sha256_file(BANKS/"coverage.json") or len(summary["groups"])!=6
            or any(sha256_file(BANKS/k/"evaluation"/g/"gate.json")!=h
                   for k,groups in summary["groups"].items() for g,h in groups.items())):
        raise ValueError("Changed confirmation artifacts")
    data = prepare(summary)
    directory = ROOT/"figures/low_rate/confirmation"
    directory.mkdir(exist_ok=True,parents=True)
    assets = {}
    with plt.rc_context(STYLE):
        for fn in (curves,effects,totals,fixed,components):
            fig = fn(data)
            dest = directory/(fn.__name__+".png")
            fig.savefig(dest,dpi=300)
            plt.close(fig)
            with Image.open(dest) as im:
                if im.size[0]!=2160 or abs(im.info["dpi"][0]-300)>.01:
                    raise ValueError("Incorrect print resolution")
                assets[fn.__name__] = dict(size=im.size,sha256=sha256_file(dest))
    write_json(OUT/"figures/confirmation.json",dict(source=sha256_file(source),script=sha256_file(Path(__file__)),
        assets=assets,curves=BASE,components=GRID,fixed=BASE[:-1],effects=COMPARATORS,labels=LABELS,
        checks="Macro and micro curve endpoints, censoring, paired means, independent groups and Holm families."))


if __name__=="__main__":
    run()
