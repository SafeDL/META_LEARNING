"""Pilot-only driver evidence linked to the frozen controller receipts."""
import numpy as np
from PIL import Image
from matplotlib.patches import Patch
from experiments.low_rate.design import OUT,ROOT,HW
from experiments.storage import read_json,sha256_file,write_json
from .style import WIDTH,STYLE,plt


def draw():
    directory = OUT/"audit/drivers"
    names = ["independent_ppo","target_ppo","independent_dqn","target_dqn"]
    data = np.zeros((4,4),int)
    manifest = {}
    def read(path):
        manifest[path.relative_to(ROOT).as_posix()] = sha256_file(path)
        return read_json(path)
    for level in ("base","open"):
        paired = read(directory/HW/(level+".json"))
        for i,name in enumerate(names):
            act = read(directory/"actions"/level/(name+".json"))
            if not act["error"]<1e-12:
                raise ValueError("Replay drift")
            data[i] += [paired["actors"][name]["hits"],act["slower_episodes"]["recorded"],
                        act["slower_episodes"]["without_rear"],act["n"]]
    md = read(OUT/"pilot/ramp_arrival_strata/coverage.json")
    targets = ["ccppo_round","md_ppo_hist","di_drive_macro_dqn","cbf_qp"]
    counts = np.array([[md["drivers"][a]["partners"].get(k,0) for k in ("ramp_merger","adj_passer")]
                       for a in targets])
    if not np.array_equal(counts.sum(axis=1),[md["drivers"][a]["k"] for a in targets]):
        raise ValueError("Not mutually exclusive contacts")
    color = ["#166D81","#D08A47"]
    dest = ROOT/"figures/low_rate/drivers.png"
    dest.parent.mkdir(exist_ok=True,parents=True)
    with plt.rc_context(STYLE):
        fig,axes = plt.subplots(1,3,figsize=(WIDTH,2.6))
        fig.subplots_adjust(left=.057,right=.992,top=.86,bottom=.31,wspace=.26)
        x = np.arange(4)
        labels = ["PPO\nparent","PPO\ntuned","DQN\nparent","DQN\ntuned"]
        for ax,heading,scale in zip(axes,["(a)  Crashes per 400 runs ↓","(b)  Runs with a slowdown request",
                                   "(c)  Crashes per 1,200 runs ↓"],[400,300,100],strict=True):
            ax.set_title(heading,loc="left",fontsize=8.2,pad=7)
            ax.grid(axis="y",lw=.45,color="#DDE4E7")
            ax.set_axisbelow(True)
            ax.set_ylim(0,scale)
            ax.set_xlim(-.52,3.52)
            ax.set_xticks(x,labels)
            ax.tick_params(axis="x",length=0,pad=5)
            ax.tick_params(axis="y",pad=2)
        for ax in axes[:2]:
            ax.axvline(1.5,ls=":",color="#9DACB4",lw=.65)
        axes[0].bar(x,data[:,0],width=.64,color="#39576F")
        for i,h in enumerate(data[:,0]):
            axes[0].text(i,h+8,str(h),ha="center",fontsize=7.6)
        for i,view in enumerate(["Recorded","Passer hidden"]):
            bars = axes[1].bar(x+.36*(i-.5),data[:,1+i],width=.34,color=color[i],label=view)
            axes[1].bar_label(bars,fontsize=6.3,padding=2)
        axes[1].legend(loc="upper center",bbox_to_anchor=(.5,-.245),frameon=False,ncol=2,
                       handlelength=.85,columnspacing=.9,handletextpad=.4)
        axes[2].set_xticks(x,["CCPPO","PPO","Macro\nDQN","CBF-QP"])
        for i,col in enumerate(["#63548C","#88B8A5"]):
            bottom = counts[:,:i].sum(axis=1)
            axes[2].bar(x,counts[:,i],width=.65,bottom=bottom,color=col,label=["Merger","Passer"][i])
            for j,h in enumerate(counts[:,i]):
                if h>=10:
                    axes[2].text(j,bottom[j]+h/2,str(h),color="white" if i==0 else "#182E35",
                                 va="center",ha="center",fontsize=7.3)
        for i,h in enumerate(counts.sum(axis=1)):
            axes[2].text(i,h+2,str(h),ha="center",fontsize=7.6)
        axes[2].legend(loc="upper center",bbox_to_anchor=(.5,-.245),frameon=False,ncol=2,
                       handlelength=.85,columnspacing=.9,handletextpad=.4)
        axes[0].legend(handles=[Patch(color="#39576F",label="HighwayEnv screening")],
                       loc="upper center",bbox_to_anchor=(.5,-.245),frameon=False,handlelength=.85)
        fig.savefig(dest,dpi=300)
        plt.close(fig)
    with Image.open(dest) as im:
        if im.size!=(2160,780) or abs(im.info["dpi"][0]-300)>.01:
            raise ValueError("Unexpected raster")
    write_json(OUT/"figures/drivers.json",dict(sources=manifest,sha256=sha256_file(dest),
        highway=dict(actors=names,columns=["crashes","recorded_slower","masked_slower","decisions"],
                     rows=data.tolist()),metadrive=dict(actors=targets,roles=["merger","passer"],rows=counts.tolist()),
        caption="HighwayEnv panels use the first two blind screen tiers. A slowdown means at least one "
                "slower intent in 400 runs per controller. Masked inputs are evaluated on unchanged recorded states. "
                "The MetaDrive pilot uses native collision partners and 1200 coordinates per driver."))


if __name__=="__main__":
    draw()
