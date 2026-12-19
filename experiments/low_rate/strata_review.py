"""Post hoc allocation/within-stratum decomposition. Never used to choose a case."""
from collections import defaultdict
from pathlib import Path
import argparse
import numpy as np

from experiments.storage import read_json,sha256_file,write_json
from .design import OUT
from .matrix import GROUPS
from .pilot_results import checked
from .ramp_models import checked_split

PILOTS = ("highway_merge","ramp_arrival_strata")


def decompose(z,y,order,prefix=20):
    """Hold the paid prefix and realized sequence of strata fixed. Randomize within each remaining stratum."""
    z,y,order = np.asarray(z),np.asarray(y),np.asarray(order)
    if (z.shape!=y.shape or not 0<prefix<len(order)<=len(z) or len(set(order))!=len(order)
            or order.min()<0 or order.max()>=len(z) or not np.isin(y,[0,1]).all()
            or not np.isin(z,[0,1,2]).all()):
        raise ValueError("Invalid diagnostic population")
    initial,future = order[:prefix],order[prefix:]
    hit = int(y[initial].sum())
    unseen = np.ones(len(z),dtype=bool)
    unseen[initial] = False
    sizes = np.bincount(z[unseen],minlength=3)
    k = np.bincount(z[unseen],weights=y[unseen],minlength=3)
    rates = np.divide(k,sizes,out=np.zeros(3),where=sizes>0)
    total = int(y.sum())
    counts = np.bincount(z[future],minlength=3)
    actual = hit+np.cumsum(y[future])
    balanced = hit+np.cumsum(rates[z[future]])
    uniform = hit+np.arange(1,len(future)+1)*k.sum()/sizes.sum()
    out = dict(total=total,prefix_hits=hit,remaining_n=sizes.tolist(),remaining_k=k.tolist(),
               allocation=counts.tolist(),hits_by_stratum=np.bincount(z[future],weights=y[future],minlength=3).tolist())
    for key,a in (("actual",actual),("uniform",uniform),("same_allocation",balanced),
                  ("between",balanced-uniform),("within",actual-balanced)):
        out[key] = dict(hits=float(a[-1]),aurc=float(a.mean()/total) if total else None)
    return out


def run(pilot):
    root = OUT/"pilot"/pilot
    spec = read_json(root/"registration.json")
    info = read_json(root/"coverage.json")
    if not info["qualified"] or info["source"]!=sha256_file(root/"gate.json"):
        raise ValueError("No verified population")
    sets = {}
    for split in ("history","target"):
        native = checked_split(root,split,spec)
        z = np.asarray(spec["design"][split]["strata"],dtype=int)
        labels = {a:np.asarray([r["collision"] for r in rows]) for a,rows in native.items()}
        y = np.stack(list(labels.values()))
        sets[split] = dict(n=np.bincount(z,minlength=3).tolist(),
            collisions={a:np.bincount(z[b],minlength=3).tolist() for a,b in labels.items()},
            union=np.bincount(z[y.any(0)],minlength=3).tolist(),
            hits=np.bincount(z,weights=y.sum(0),minlength=3).astype(int).tolist())
    groups = [g for g in GROUPS if (root/"evaluation"/g/"gate.json").exists()]
    rows = defaultdict(list)
    if groups:
        for (_,a,seed),arms in checked(root,groups)["discovery"].items():
            for k,r in arms.items():
                path = root/f"evaluation/paid/{a}/s{seed}/discovery/{k}.json.gz"
                order = read_json(path)["result"]["selected_indices"]
                result = decompose(z,labels[a],order)
                if (result["actual"]["hits"]!=r["hits"] or result["prefix_hits"]!=r["prefix"]
                        or result["total"]!=r["k"] or (r["k"] and abs(result["actual"]["aurc"]-r["aurc"])>=1.e-12)):
                    raise ValueError("Receipt mismatch")
                rows[k].append(dict(target=a,seed=seed,source=r["receipt"],**result))
    summary = {}
    for k,records in rows.items():
        parts = {}
        for key in ("actual","uniform","same_allocation","between","within"):
            parts[key] = {}
            for m in ("hits","aurc"):
                values = [v[key][m] for v in records if v[key][m] is not None]
                parts[key][m] = float(np.mean(values)) if values else None
        parts["allocation"] = np.mean([v["allocation"] for v in records],axis=0).tolist()
        summary[k] = parts
    path = root/"evaluation/strata.json"
    write_json(path,dict(code=sha256_file(Path(__file__)),coverage=sha256_file(root/"coverage.json"),
        groups={g:sha256_file(root/"evaluation"/g/"gate.json") for g in groups},sets=sets,summary=summary,
        scope="Exploratory, per-task/seed conditional expectation. Preserve paid prefix and realized "
              "stratum sequence. Remaining labels are evaluator-only. Not an implementable baseline, "
              "counterfactual policy, permutation p-value or proof of causal mediation.",rows=dict(rows)))
    lines = ["# 先导碰撞集中度与层内排序","","每列使用登记时的采样层。每个目标共用相同的候选坐标。"
             "碰撞次数按场景与控制器配对计数，碰撞并集只计不同坐标。",
             "","|分库|指标|压力层一|压力层二|错开到达层|","|---|---|---:|---:|---:|"]
    for split,bank in sets.items():
        for key,label in (("n","坐标数"),("hits","碰撞次数"),("union","碰撞并集")):
            lines.append(f"|{split}|{label}|"+"|".join(map(str,bank[key]))+"|")
        for a,values in bank["collisions"].items():
            lines.append(f"|{split}|{a}|"+"|".join(map(str,values))+"|")
    if groups:
        lines.extend(["","## 第 21–180 次平均召回分解","",
            "固定前 20 次的实际反馈。令每个层在扣除前缀后的剩余碰撞率为该层期望命中率。沿实际轨迹的层次顺序逐次累加该率，"
            "得到在各层内部不放回随机选点的期望命中。全池随机项使用扣除前缀后的全池碰撞率。"
            "分层分配差为层内随机期望减全池随机期望，层内差为实际命中减层内随机期望。"
            "三项累加后，按每个单元自己的碰撞总数归一化并取第 21–180 次的均值。零分母不计召回。",
            "","下表为已完成评估组 "+"、".join(groups)+" 的描述性分解。层分配由实际反馈影响，分解只描述已发生的轨迹，"
            "不能用来预测改变选例规则后的结果。所有剩余真值均限评估端使用。",
            "","|方法|实际召回|全池随机期望|分层分配差，百分点|层内差，百分点|实际终态命中|层内随机期望终态命中|",
            "|---|---:|---:|---:|---:|---:|---:|"])
        for arm,r in summary.items():
            lines.append(f"|{arm}|{r['actual']['aurc']:.2%}|{r['uniform']['aurc']:.2%}|"
               f"{100*r['between']['aurc']:+.2f}|{100*r['within']['aurc']:+.2f}|"
               f"{r['actual']['hits']:.2f}|{r['same_allocation']['hits']:.2f}|")
    lines.extend(["","[逐单元分母、原始回执摘要和计算结果](strata.json)"])
    path.with_suffix(".md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(pilot,sets["target"]["hits"],summary.get("joint"))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot",choices=PILOTS)
    run(parser.parse_args().pilot)
