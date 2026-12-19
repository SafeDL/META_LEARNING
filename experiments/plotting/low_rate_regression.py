"""Policy-balanced paired effects, with the observed policy range (not a CI)."""

import numpy as np
from PIL import Image
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.low_rate.design import OUT, ROOT
from experiments.storage import read_json, write_json, sha256_file
from .style import plt, STYLE, WIDTH


def draw():
    source = OUT/"audit/fixed_suite.json"
    if sha256_file(source)!=read_json(OUT/"audit/index.json")["artifacts"][source.name]:
        raise ValueError("Fixed-suite audit changed")
    report = read_json(source)
    names = {"detour":"DETOUR","birchler":"Birchler","sdc_scissor":"SDC-Scissor","spectre":"SPECTRE",
             "two_stage":"Two-Stage","global_weighting":"Global weighting","legacy_localrel":"LocalRel"}
    groups = report["groups"]["updated"]["methods"]
    dest = ROOT/"figures/low_rate/fixed_suite.png"
    dest.parent.mkdir(parents=True,exist_ok=True)
    palette = ["#166D81","#C27438"]
    data = []
    with plt.rc_context(STYLE):
        fig,axes = plt.subplots(2,1,figsize=(WIDTH,4.45))
        fig.subplots_adjust(left=.113,right=.985,top=.94,bottom=.168,hspace=.55)
        for ax,key,label,limits in zip(axes,["q90","new_in_first_100"],
             ["(a)   ΔQ90  ↓    (queries)","(b)   ΔNew@100  ↑    (collision cases)"],
             [(-1400,290),(-4.4,4.9)]):
            ax.grid(axis="y",color="#DDE2E6",lw=.5,zorder=0)
            ax.axhline(0,color="#263C46",lw=.75,zorder=3)
            ax.axvline(3.5,color="#9DAAB3",ls=":",lw=.7)
            ax.set_axisbelow(True)
            ax.set_xlim(-.5,6.5)
            ax.set_ylim(*limits)
            ax.set_title(label,loc="left",fontsize=8.5,pad=4)
            ax.set_xticks(range(7),list(names.values()))
            for i,name in enumerate(names):
                result = groups[name]["summary"]
                stat = result["metrics"][key]
                by_policy = np.asarray([d[key] for d in result["policy_means"].values()])
                low,high = stat["policy_range"]
                mu = stat["mean_delta"]
                expected_n = 18 if i<4 else 16
                if not (np.isclose(by_policy.mean(),mu,rtol=0,atol=1e-12)
                        and stat["paired_tasks"]==expected_n
                        and (low,high)==(min(by_policy),max(by_policy))):
                    raise ValueError(name)
                ax.bar(i,mu,width=.55,color=palette[int(i>=4)],zorder=2)
                ax.errorbar(i,mu,yerr=[[mu-low],[high-mu]],fmt="none",capsize=3,
                            color="#233444",lw=.95,zorder=4)
                ax.annotate(f"{mu:+.2f}",(i,high if mu>=0 else low),xytext=(0,4 if mu>=0 else -4),
                            ha="center",va="bottom" if mu>=0 else "top",textcoords="offset points",fontsize=7.5,
                            bbox=dict(facecolor="white",edgecolor="none",pad=.3))
                data.append(dict(comparator=name,metric=key,mean=mu,low=low,high=high,n=expected_n))
        fig.legend(handles=[Patch(color=palette[0],label="Ours − external (18 tasks, 3 policies)"),
                           Patch(color=palette[1],label="Ours − internal (16 tasks, 2 policies)"),
                           Line2D([],[],color="#233444",marker="|",lw=1,label="Observed policy range")],
                   loc="lower center",frameon=False,ncol=3,bbox_to_anchor=(.5,.017))
        fig.savefig(dest,dpi=300)
        plt.close(fig)
    with Image.open(dest) as im:
        if im.size!=(2160,1335) or abs(im.info["dpi"][0]-300)>.01:
            raise ValueError("Unexpected figure size")
    write_json(OUT/"figures/fixed_suite.json",dict(data=data,sha256=sha256_file(dest),
        source=sha256_file(source),caption="Ours minus each comparator on real weight changes. "
        "Intervals span policy means. The 500-query minimum applies to execution cost, not Q90."))


if __name__=="__main__":
    draw()
