"""Evaluation-only decomposition of native pilot contacts after the complete CPU comparison."""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np

from experiments.storage import read_json,sha256_file,write_json
from .design import SEEDS
from .ramp_models import checked_split
from .scoring import support
from .pilot_results import checked


def roles(r):
    if not r["collision"]:
        return []
    return [r["partner"]] if "partner" in r else next(p for _,p,_ in r["contacts"] if p)


def compare_sets(k,a,b):
    return dict(total=len(k),ours=len(k&a),reference=len(k&b),common=len(k&a&b),
                only_ours=sorted(k&(a-b)),only_reference=sorted(k&(b-a)),neither=sorted(k-(a|b)))


def run(platform):
    if platform=="metadrive":
        from .ramp_models import DEST as root,public
    else:
        from .merge_models import DEST as root,public
    dest = root/"evaluation"
    verified = checked(root,["cpu"])["discovery"]
    coverage = read_json(root/"coverage.json")
    spec = read_json(root/"registration.json")
    history = checked_split(root,"history",spec)
    targets = checked_split(root,"target",spec)
    def features(split):
        d,b = public(spec,split)
        return d.features(b)
    hx = features("history")[np.any([[r["collision"] for r in rows] for rows in history.values()],axis=0)]
    x = features("target")
    cells = {}
    for a,rows in targets.items():
        pop = coverage["drivers"][a]
        info,masks = support(hx,x,np.asarray([r["collision"] for r in rows]))
        if info!=pop["support"] or Counter(p for r in rows for p in roles(r))!=pop["partners"]:
            raise ValueError("Changed support or roles")
        cases = {}
        hits = {i for i,r in enumerate(rows) if r["collision"]}
        for seed in SEEDS:
            methods = verified[spec["scene"],a,seed]
            selected = {}
            for arm,row in methods.items():
                paid = read_json(dest/"paid"/a/f"s{seed}"/"discovery"/f"{arm}.json.gz")
                order = paid["result"]["selected_indices"]
                if [r["feedback"]["collision"] for r in paid["query_ledger"]]!=[rows[i]["collision"] for i in order]:
                    raise ValueError("Paid event mismatch")
                selected[arm] = {b:set(order[:b])&hits for b in (60,100,180)}
                if (len(selected[arm][180])!=row["hits"] or
                    sum(masks["1.0"][i] for i in selected[arm][180])!=row["outside"]["1.0"]["180"]):
                    raise ValueError("Changed native counts")
            for role in ["all",*pop["partners"]]:
                by_role = {i for i in hits if role=="all" or role in roles(rows[i])}
                for region,subset in (("all",by_role),("outside",{i for i in by_role if masks["1.0"][i]})):
                    cell = cases.setdefault(role,{}).setdefault(region,dict(denominator=len(subset),arms={}))
                    for arm,v in selected.items():
                        if arm!="joint":
                            cell["arms"].setdefault(arm,{})[str(seed)] = {
                                str(b):compare_sets(subset,selected["joint"][b],v[b]) for b in (60,100,180)}
        cells[a] = cases
    output = dest/"cpu/roles.json"
    write_json(output,dict(code=sha256_file(Path(__file__)),parent=sha256_file(dest/"cpu/gate.json"),
        source=sha256_file(root/"coverage.json"),cells=cells,
        definition="Single scene. Simultaneous contacts count once per role and once overall. "
                   "Index lists are zero-based native positions. Evaluator only."))
    report = ["# 先导配对复核","",
              "每行按同一目标的五个种子求平均。命中数来自第 180 次查询，括号内是历史支撑外的命中数。"
              "多对象同一步接触按角色分别计数，总计按原生碰撞去重。支撑半径取去重后历史碰撞点最近邻距离中位数。",
              "","|目标|碰撞对象|原生碰撞数|HRT-JF|严格无史|GP50|纯碰撞|仅离线 RSS|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for a,cases in cells.items():
        for role,sections in cases.items():
            def column(name):
                field = "ours" if name=="joint" else "reference"
                def avg(section):
                    group = sections[section]["arms"]["strict" if name=="joint" else name]
                    return np.mean([group[str(s)]["180"][field] for s in SEEDS])
                return f"{avg('all'):.1f} ({avg('outside'):.1f})"
            values = [column(k) for k in ("joint","strict","gp50","binary","offline")]
            report.append(f"|{a}|{role}|{sections['all']['denominator']} ({sections['outside']['denominator']})|"
                          +"|".join(values)+"|")
    report.extend(["","[逐种子差异与遗漏坐标索引](roles.json)覆盖 CPU 组的全部对照及第 60、100、180 次查询。"
                   "各臂通过相同的 20 点前缀开始独立选择。此表只描述先导任务，不能分离训练数据、网络架构和控制接口的影响。",""])
    output.with_suffix(".md").write_text("\n".join(report),encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("platform",choices=("metadrive","highway"))
    run(**vars(parser.parse_args()))
