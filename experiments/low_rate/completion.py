"""Rebuild publication tables, link each denominator to its physical and paid evidence."""
from collections import Counter
from pathlib import Path

from PIL import Image
import numpy as np

from experiments.storage import read_json,sha256_file,write_json
from .design import OUT,ROOT,SEEDS
from .confirmation_bank import BANKS,PILOTS
from .confirmation_results import PLATFORMS,PRIMARY,ARMS,FIXED,adjust,aggregate
from .pilot_results import checked,GROUPS
from .confirmation_models import read_bank
from .physical_report import NAMES
from .paired import FACTORS

LABELS = dict(joint="HRT-JF",strict="严格无史",gp50="GP50",rgpe_mean="RGPE-Mean",static="静态先验",
    pooled="标准化合池 GP",scenario_fuzz="ScenarioFuzz",random="随机",binary="纯碰撞",offline="仅离线 RSS",
    online="仅在线 RSS",frozen="冻结权重",greedy="Joint greedy",rss_offline="离线主效应",rss_online="在线主效应",
    rss_interaction="交互效应")
PLATFORM = dict(highway="HighwayEnv",metadrive="MetaDrive")
FIG = ROOT/"figures/low_rate"


def ci(stats,scale=100):
    v = stats["estimate"]
    if v is None:
        return "未定义"
    if not stats["interval"]:
        return f"{scale*v:+.2f}"
    a,b = stats["interval"]
    return f"{scale*v:+.2f} [{scale*a:+.2f}, {scale*b:+.2f}]"


def table(d,p,tests):
    levels = d["levels"]
    rows = [f"## {PLATFORM[p]} 独立确认","",
            f"{len(d['tasks'])} 个任务，{len({r['ads'] for r in d['tasks']})} 个目标 ADS，"
            f"每个种子共 {levels['joint']['denominator_per_seed']:,} 次原生碰撞。"
            f"20 点共同前缀无命中 {d['zero20']}/{d['pairs']}。固定前缀后的平均命中上限为 {levels['joint']['cap']:.2f}。","",
            "|方法|AURC ↑|R60 ↑|R100 ↑|R180 宏 ↑|R180 微 ↑|C180 ↑|距上限 ↓|AUC ↑|首撞达成 ↑|Q50 达成 ↑|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        r = levels[a]
        m = r["metrics"]
        vals = [m[k]["macro"]["estimate"] for k in ("aurc","r60","r100","r180")]+[m["r180"]["micro"]["estimate"]]
        rows.append(f"|{LABELS[a]}|"+"|".join(f"{x:.2%}" for x in vals)+
                    f"|{m['hits']['macro']['estimate']:.2f}|{r['gap']:.2f}|{m['auc']['macro']['estimate']:.2f}|"
                    f"{1-r['first']['not_yet'][-1]:.2%}|{1-r['q50']['not_yet'][-1]:.2%}|")
    rows += ["","### 配对差与任务得失","",
             "主比较的 p 值使用双侧 ADS 整块符号翻转，两平台共四项做 Holm 校正。其余方法作描述性比较。"
             "区间为 ADS 整块配对重抽 10,000 次的百分位数，重抽种子为 202。胜平负、平均正部与平均负部均按任务的五种子终态命中差统计。","",
             "|对照|早期差，百分点 [95% 区间]|校正 p|命中差 [95% 区间]|胜/平/负|正部|负部|最差目标及命中差|",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    names = {read_json(BANKS/k/"registration.json")["scene"]:name for k,name in NAMES.items()}
    for a in ARMS[1:]:
        c = d["contrasts"][a]
        h = c["hits"]
        test = f"{tests['primary'][p+'/'+a]['holm']:.3f}" if a in PRIMARY else "—"
        bad = h["worst"]
        rows.append(f"|{LABELS[a]}|{ci(c['aurc']['macro'])}|{test}|{ci(h['macro'],1)}|"
                    f"{h['wins']}/{h['ties']}/{h['losses']}|{h['gain']:.2f}|{h['loss']:.2f}|"
                    f"{names[bad['scene']]} {bad['target']} {bad['delta']:+.2f}|")
    rows += ["","### 每种子总命中与支撑外召回","",
             "每种子总命中按任务加总。支撑外由历史碰撞点最近邻距离的中位数定义，宏平均按 ADS 等权，"
             "微平均按碰撞数汇总。完整数据另含半径系数 0.75 和 1.25 的敏感性及按实际碰撞对象统计的结果。","",
             "|方法|s11|s23|s37|s53|s71|支撑外 R100 宏/微|支撑外 R180 宏/微|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        r = levels[a]
        vals = [" / ".join(f"{r['metrics'][k][m]['estimate']:.2%}" for m in ("macro","micro"))
                for k in ("outside100","outside180")]
        rows.append(f"|{LABELS[a]}|"+"|".join(str(r["totals"][str(s)]) for s in SEEDS)+"|"+"|".join(vals)+"|")
    rows += ["","### RSS 四格与共同前缀","",
             "四格效应采用差的平均及双差，六项 AURC 检验构成单独的 Holm 族。低率按正式库实测非零且小于 10% 划分，"
             "零前缀指前 20 点没有碰撞。下表分层与终态差均为探索性结果。","",
             "|比较|早期差，百分点 [95% 区间]|校正 p|低率早期差|零前缀早期差|终态命中差|",
             "|---|---:|---:|---:|---:|---:|"]
    for a in (*PRIMARY,*["rss_"+k for k in FACTORS]):
        c = d["contrasts"][a]
        f = tests["primary" if a in PRIMARY else "rss"]
        rows.append(f"|{LABELS[a]}|{ci(c['aurc']['macro'])}|{f[p+'/'+a]['holm']:.3f}|"
                    f"{ci(c['subgroups']['observed/low']['aurc']['macro'])}|{ci(c['zero20']['aurc']['macro'])}|"
                    f"{ci(c['hits']['macro'],1)}|")
    rows += ["","### 固定预测","",
             "在共同前 100 点中取指定前缀，均使用其余 1,100 点计分。下表展示第 20 次结果，"
             "完整数据保留 "+ "、".join(map(str,FIXED))+" 次结果及分层对照。","",
             "|方法|NLL ↓|Brier ↓|前 20 名命中 ↑|","|---|---:|---:|---:|"]
    for a in ARMS:
        if a!="random":
            r = levels[a]["fixed"]["20"]
            rows.append(f"|{LABELS[a]}|{r['nll']:.5f}|{r['brier']:.5f}|{r['top20']:.2f}|")
    return rows+[""]


def figure_check():
    assets = {}
    for k in ("confirmation","highway","metadrive","fixed_suite","drivers","merge_replay","ramp_replay"):
        meta = read_json(OUT/f"figures/{k}.json")
        if "assets" in meta:
            paths = {f"{k}/{n}.png":a["sha256"] for n,a in meta["assets"].items()}
        else:
            paths = {{"merge_replay":"highway/replay","ramp_replay":"metadrive/replay"}.get(k,k)+".png":meta["sha256"]}
        for rel,digest in paths.items():
            path = FIG/rel
            if sha256_file(path)!=digest:
                raise ValueError(path)
            with Image.open(path) as im:
                if any(abs(v-300)>.01 for v in im.info["dpi"]):
                    raise ValueError("Invalid dpi")
                assets[rel] = dict(sha256=digest,size=im.size)
    return assets


def supplement(plan,resources):
    rows = ["","## 八场合并敏感性","","确认与先导使用相同的选例和计分入口。核对方法、反馈通道、固定预测前缀、"
            "种子与每条付费轨迹后，按平台各合并四场，仍按 ADS 等权。先导参与过开发，以下只作描述，不进入检验。","",
            "|方法|HighwayEnv AURC ↑|C180 ↑|MetaDrive AURC ↑|C180 ↑|","|---|---:|---:|---:|---:|"]
    matrices,timing = {},{}
    for p,k in (("highway","highway_merge"),("metadrive","ramp_arrival_strata")):
        root = OUT/"pilot"/k
        ref = read_json(root/"evaluation/registration.json")
        cells = dict(checked(root,list(GROUPS))["discovery"])
        clocks = {"付费账本":{},"含环境初始化与核验":{}}
        for slot,v in plan["banks"].items():
            if v["domain"]["platform"]!=p:
                continue
            root = BANKS/slot
            spec = read_json(root/"evaluation/registration.json")
            if any(ref[x]!=spec[x] for x in ("discovery","prediction","rss","groups","seeds","fixed")):
                raise ValueError("Incompatible pilot")
            data = checked(root,list(GROUPS))["discovery"]
            if set(cells)&set(data):
                raise ValueError("Repeated scene")
            cells.update(data)
            for label,clock in clocks.items():
                pairs = resources["online"][slot+" · "+label]["pairs"]
                costs = {(r["scene"],r["ads"],r["seed"]):r["measures"] for r in pairs}
                if (len(costs)!=len(pairs) or set(costs)!=set(data)
                    or any(c[a]["full_hits"]!=data[key][a]["hits"] for key,c in costs.items() for a in ARMS)):
                    raise ValueError("Unpaired time window")
                clock.update(costs)
        matrices[p],timing[p] = cells,clocks
    for a in ARMS:
        vals = [aggregate(cells,lambda r:[np.mean(r[a]["curve"][20:])/r[a]["k"],r[a]["hits"]])
                for cells in matrices.values()]
        rows.append(f"|{LABELS[a]}|"+"|".join(f"{x:.2%}|{y:.2f}" for x,y in vals)+"|")
    rows += ["","## 独立确认等时比较","","每个任务与种子取最快方法完成 180 次的时间窗。只计窗内已完成的查询。"
             "原生执行用时加选择与适配用时，第二种口径还计入环境初始化与核验。均未分摊离线训练、通信与启动时间。"
             "与确认主表采用相同的 ADS 权重。","",
             "|方法|HighwayEnv 账本次数 / 命中|含初始化次数 / 命中|MetaDrive 账本次数 / 命中|含初始化次数 / 命中|",
             "|---|---:|---:|---:|---:|"]
    for a in ARMS:
        vals = [aggregate(cells,lambda r:[r[a]["queries"],r[a]["hits"]])
                for clocks in timing.values() for cells in clocks.values()]
        rows.append(f"|{LABELS[a]}|"+"|".join(f"{x:.2f} / {y:.2f}" for x,y in vals)+"|")
    return rows


def run():
    path = BANKS/"summary.json"
    summary = read_json(path)
    plan = read_json(BANKS/"registration.json")
    resources = read_json(OUT/"resources.json")
    if (adjust(summary["platforms"])!=summary["families"] or plan["coverage"]["short"]
            or summary["registration"]!=sha256_file(BANKS/"registration.json")
            or summary["coverage"]!=sha256_file(BANKS/"coverage.json")
            or sha256_file(path)!=read_json(OUT/"figures/confirmation.json")["source"]):
        raise ValueError("Unverified confirmation results")
    lines = ["# 双平台低率发现与辅助反馈","",
        "[确认登记](banks/registration.json) · [正式分母](physical.md) · [完整配对数据](banks/summary.json) · "
        "[逐场景和谱系留一](banks/driver_sensitivity.md) · [资源与计时](../resources.md)","",
        "先导单列。独立确认按每个任务内平均种子、同一 ADS 内平均场景、最后平均 ADS 的顺序汇总。"
        "每条轨迹含共同的前 20 次查询，共 180 次。AURC 为第 21–180 次召回均值，AUC 为第 1–180 次累计命中均值。"
        "首次碰撞和 Q50 未达到时在第 180 次右删失。所有确认任务的碰撞分母均为正。"
        "全表的配对差为 HRT-JF 减对照，四格主效应和交互按独立对比计算。",""]
    for p in PLATFORMS:
        lines.extend(table(summary["platforms"][p],p,summary["families"]))
    lines += ["## 先导可行性比较","","先导使用相同预算，不参与确认估计及校正。下表各列分别为早期平均召回和平均终态命中。","",
              "|方法|HighwayEnv AURC ↑|C180 ↑|MetaDrive AURC ↑|C180 ↑|","|---|---:|---:|---:|---:|"]
    pilot = {k:read_json(OUT/f"pilot/{k}/evaluation/summary.json") for k in PILOTS}
    for a in ARMS:
        pair = [d["active"][a] for d in pilot.values()]
        lines.append(f"|{LABELS[a]}|"+"|".join(f"{v['aurc']:.2%}|{v['mean_hits']:.2f}" for v in pair)+"|")
    groups,errors,counts = {},[],Counter()
    for k,digests in {**summary["groups"],**{k:v["groups"] for k,v in pilot.items()}}.items():
        is_pilot = k in PILOTS
        root = OUT/"pilot"/k if is_pilot else BANKS/k
        spec = read_json(root/"registration.json") if is_pilot else read_bank(root)
        if set(digests)!={"cpu","cuda","graph"}:
            raise ValueError("Incomplete group")
        groups[k] = {}
        for g,digest in digests.items():
            folder = root/"evaluation"/g
            r = read_json(folder/"gate.json")
            if (sha256_file(folder/"gate.json")!=digest or sha256_file(folder/"trials.json.gz")!=r["trials"]
                    or r["max_error"]>=1.e-12 or r["n"]!=len(spec["roster"]["target"])*(105 if g=="cpu" else 10)):
                raise ValueError(folder)
            groups[k][g] = dict(n=r["n"],gate=digest,error=r["max_error"])
            errors.append(r["max_error"])
            counts["pilot" if is_pilot else "confirmation"]+=r["n"]
    if counts!={"pilot":1500,"confirmation":4500} or len(resources["online"])!=16:
        raise ValueError((counts,len(resources["online"])))
    lines.extend(supplement(plan,resources))
    files = ["audit/index.json","audit/fixed_suite.json","audit/w1/review.json","development/w1_joint/summary.json",
             "development/history_factorial/gate.json","resources.json","confirmation/physical.json",
             "confirmation/reactive_storage.json","confirmation/banks/coverage.json","confirmation/banks/registration.json",
             "confirmation/banks/summary.json","confirmation/banks/driver_sensitivity.json","confirmation/banks/shutdown.json"]
    physical = read_json(OUT/"confirmation/physical.json")
    report = dict(script=sha256_file(Path(__file__)),plan=sha256_file(ROOT/"docs/paper_revision_consensus.md"),
        registers={p:sha256_file(OUT/p) for p in files},groups=groups,counts=counts,
        max_error=max(errors),formal_executions=physical["formal_executions"],
        complete_native_including_screen=resources["total_native_complete"],coverage=plan["coverage"],
        observed_low=sum(d["n_low"] for d in physical["datasets"].values()),figures=figure_check())
    (BANKS.parent/"results.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    report["registers"]["confirmation/results.md"] = sha256_file(BANKS.parent/"results.md")
    write_json(OUT/"completion.json",report)
    print(counts,report["max_error"],len(report["figures"]),resources["total_native_complete"])


if __name__=="__main__":
    run()
