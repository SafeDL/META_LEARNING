"""Evaluation-only diagnostics for the six confirmation scenes. Selection protocols remain frozen."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from experiments.storage import sha256_file,read_json,write_json

from .confirmation_bank import BANKS
from .confirmation_models import read_bank
from .pilot_results import checked
from .physical_report import NAMES
from .ramp_models import checked_split
from .strata_review import decompose
from .design import SEEDS
from .driver_audit import PAIRS

LEARNED = {"target_ppo","online_mc_ppo","decision_transformer","target_dqn","independent_ppo","independent_dqn",
           "ccppo_round","cl_inter","md_ppo_hist","di_drive_macro_dqn"}
PLANNERS = {"frenet_lattice","cbf_qp","target_linear_mpc"}
ARMS = ("joint","gp50","strict","binary","offline","frozen")


def avg(vals):
    return float(np.mean(list(vals)))


def sensitivity(rows):
    by_ads = defaultdict(list)
    for r in rows:
        by_ads[r["ads"]].append(r)
    out = dict(tasks=len(rows),ads=len(by_ads))
    for k in ("delta","between","within","hits","top20","nll","brier"):
        out[k] = avg(avg(x[k] for x in v) for v in by_ads.values())
        out[k+"_equal_tasks"] = avg(r[k] for r in rows)
    if abs(out["delta"]-out["between"]-out["within"])>=1.e-12:
        raise ValueError("Nonadditive components")
    return out


def pairs(bank,orders):
    result = {}
    for name,(parent,child) in PAIRS.items():
        if parent not in bank or child not in bank:
            continue
        before,after = [set(i for i,r in enumerate(bank[a]) if r["collision"]) for a in (parent,child)]
        added = after-before
        found = {a:{str(k):avg(len(added.intersection(orders[child,s,a][:k])) for s in SEEDS)
                    for k in (60,100,180)} for a in ARMS}
        result[name] = dict(parent=len(before),child=len(after),added=len(added),removed=len(before-after),
                            added_indices=sorted(added),removed_indices=sorted(before-after),found=found)
    return result


def analyze(slot):
    root = BANKS/slot
    spec = read_bank(root)
    drivers = read_json(root/"coverage.json")["drivers"]
    native = checked_split(root,"target",spec)
    matrix = checked(root,["cpu"])
    strata = spec["design"]["target"]["strata"]
    orders = {}
    rows = []
    by_seed = []
    for a,cases in native.items():
        if a not in LEARNED|PLANNERS:
            raise ValueError(a)
        labels = np.array([r["collision"] for r in cases])
        if not labels.any():
            raise ValueError("Diagnostic requires nonzero target")
        effects = defaultdict(list)
        for s in SEEDS:
            cell = spec["scene"],a,s
            active = matrix["discovery"][cell]
            fixed = matrix["prediction"][cell]
            contributions = {}
            for arm in ARMS:
                path = root/f"evaluation/paid/{a}/s{s}/discovery/{arm}.json.gz"
                order = read_json(path)["result"]["selected_indices"]
                orders[a,s,arm] = order
                decomposition = decompose(strata,labels,order)
                if abs(decomposition["actual"]["aurc"]-active[arm]["aurc"])>=1.e-12:
                    raise ValueError("Different paid trace")
                contributions[arm] = dict(source=active[arm]["receipt"],**decomposition)
            by_seed.append(dict(ads=a,seed=s,values=contributions))
            j,g = contributions["joint"],contributions["gp50"]
            for k in ("between","within"):
                effects[k].append(j[k]["aurc"]-g[k]["aurc"])
            effects["delta"].append(j["actual"]["aurc"]-g["actual"]["aurc"])
            effects["hits"].append(j["actual"]["hits"]-g["actual"]["hits"])
            for k in ("nll","brier","top20"):
                effects[k].append(fixed["joint"]["scores"]["20"][k]-fixed["gp50"]["scores"]["20"][k])
        rows.append(dict(slot=NAMES[slot],ads=a,lineage=drivers[a]["lineage"],kind="学习型" if a in LEARNED else "规划型",
            k=int(labels.sum()),counts=np.bincount(strata,weights=labels,minlength=3).astype(int).tolist(),
            **{k:avg(v) for k,v in effects.items()}))
    return dict(slot=slot,platform=spec["domain"]["platform"],source=sha256_file(root/"evaluation/cpu/gate.json"),
                strata=np.bincount(strata).tolist(),rows=rows,seeds=by_seed,chains=pairs(native,orders))


def run():
    results = {name:analyze(slot) for slot,name in NAMES.items()}
    groups = {}
    lines = ["# 独立确认的 ADS 构成与同坐标换权分析","",
        "本表在六场 CPU 组全部完成后复算。只使用独立确认任务，按场景配对 HRT-JF 与 GP50。"
        "早期召回采用第 21–180 次平均值。主分析在同一目标中先平均场景，再对 ADS 等权。"
        "逐任务等权、学习型与规划型分层、压力层分解和同谱系换权均作探索性解读。"
        "同点前代结果从未传给选择器。","",
        "## 构成敏感性","","表中差值均为 HRT-JF 减 GP50。召回差以百分点计，命中差按 180 次预算计。"
        "确认主表采用 ADS 等权。任务等权会让出现在多个场景中的 ADS 权重更大。"
        "分层分配与层内排序沿用[先导分解定义](../../pilot/highway_merge/evaluation/strata.md)，仅描述实际路径。","",
        "|平台|分组|任务|ADS|早期差，ADS 等权|早期差，任务等权|层分配差|层内差|命中差，ADS 等权|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for platform in ("highway","metadrive"):
        rows = [r for item in results.values() if item["platform"]==platform for r in item["rows"]]
        sets = {"全部":rows}
        for key in ("kind","slot","lineage","ads"):
            for name in sorted({r[key] for r in rows}):
                if key!="lineage":
                    sets[name] = [r for r in rows if r[key]==name]
                if key in ("slot","lineage"):
                    sets["去掉 "+name] = [r for r in rows if r[key]!=name]
        groups[platform] = {k:sensitivity(v) for k,v in sets.items()}
        for label,r in groups[platform].items():
            lines.append(f"|{platform}|{label}|{r['tasks']}|{r['ads']}|{100*r['delta']:+.2f}|"
                         f"{100*r['delta_equal_tasks']:+.2f}|{100*r['between']:+.2f}|{100*r['within']:+.2f}|"
                         f"{r['hits']:+.2f}|")
    lines += ["","## 换权与新增命中","",
        "同一场景下初始与微调策略分别在全部 1,200 个坐标上执行。末四列为微调后新增碰撞的五种子平均命中，"
        "分母为该行新增碰撞数。每个方法都对后代目标独立付费。","",
        "|场景|谱系|初始|微调|新增|消除|HRT-JF @100|GP50 @100|HRT-JF @180|GP50 @180|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,q in results.items():
        for name,r in q["chains"].items():
            v = r["found"]
            lines.append(f"|{key}|{name}|{r['parent']}|{r['child']}|{r['added']}|{r['removed']}|"
                         f"{v['joint']['100']:.1f}|{v['gp50']['100']:.1f}|{v['joint']['180']:.1f}|{v['gp50']['180']:.1f}|")
    lines += ["","## 全部任务与分层分母","",
              "三个采样层的坐标数和撞点数均按登记顺序列出。固定预测使用 20 点共同前缀、1,100 个共同留出点。","",
              "|场景|目标|坐标数|碰撞数|早期差，百分点|命中差|前 20 名命中差|NLL 差|Brier 差|",
              "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for key,q in results.items():
        for r in q["rows"]:
            lines.append(f"|{key}|{r['ads']}|{' / '.join(map(str,q['strata']))}|{' / '.join(map(str,r['counts']))}|"
                         f"{100*r['delta']:+.2f}|{r['hits']:+.2f}|{r['top20']:+.2f}|{r['nll']:+.4f}|{r['brier']:+.4f}|")
    lines += ["","[原生及账本核验、逐种子分解、换权坐标和分组](driver_sensitivity.json)。"
              "同一谱系只有一对初始与微调权重。不同控制器的输入、训练目标和适用场景也不同，不能由此识别训练方案的因果效应。"]
    write_json(BANKS/"driver_sensitivity.json",dict(script=sha256_file(Path(__file__)),scenes=results,groups=groups))
    (BANKS/"driver_sensitivity.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
