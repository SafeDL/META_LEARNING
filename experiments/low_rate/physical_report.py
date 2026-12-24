"""Audit the selected physical cohort and all rejected blind screens. No selector data."""
from collections import Counter
from itertools import combinations
from pathlib import Path

from experiments.storage import read_json, sha256_file, write_json

from .confirmation_bank import BANKS, DEST, OUT, PILOTS
from .confirmation_models import read_bank
from .ramp_models import checked_split

NAMES = {"wide_weaving_gap_negotiation":"HW-S3","wide_reactive_double_cutin":"HW-S4",
         "wide_cutout_emergency_evasion":"HW-S5","two_vehicle_unsignalized_intersection":"MD-S2",
         "two_vehicle_t_junction_merge":"MD-S3","two_vehicle_unprotected_left_turn":"MD-S4"}


def physical(root,spec):
    cov = read_json(root/"coverage.json")
    gates = read_json(root/"gate.json")
    if cov["source"]!=sha256_file(root/"gate.json") or not cov["qualified"]:
        raise ValueError("Incomplete coverage")
    splits = {}
    for split in ("history","target"):
        data = checked_split(root,split,spec)
        if gates["banks"][split]["trials"]!=sha256_file(root/split/"trials.json.gz"):
            raise ValueError("Changed physical bank")
        actors = {}
        sets = {}
        for a,cases in data.items():
            indices = {i for i,r in enumerate(cases) if r["collision"]}
            if len(indices)!=gates["banks"][split]["actors"][a]["k"]:
                raise ValueError("Changed collision count")
            events = Counter()
            for r in cases:
                for key,v in r.get("exposure",r.get("first_visible",{})).items():
                    if v is not None:
                        events[key]+=1
            actors[a] = dict(n=len(cases),k=len(indices),exposure=dict(events),
                early=sum(r["first_collision_s"] is not None and r["first_collision_s"]<=1. for r in cases),
                noncollision_offroad=sum(r["noncollision_offroad"] for r in cases),
                background=sum(r["background_contact"] for r in cases),
                verified=gates["banks"][split]["actors"][a])
            if actors[a]["background"]:
                raise ValueError("Unexpected background collision")
            sets[a] = indices
        union = set.union(*sets.values())
        if split=="history":
            if len(union)!=cov["history_union"]:
                raise ValueError("History union mismatch")
            for a,v in actors.items():
                v["unique"] = len(sets[a].difference(*(s for b,s in sets.items() if b!=a)))
        if split=="target":
            for a,v in actors.items():
                d = cov["drivers"][a]
                if d["k"]!=v["k"] or d["low"]!=(0<v["k"]<120):
                    raise ValueError("Wrong stratum")
                v["coverage"] = d
        splits[split] = dict(actors=actors,union=len(union),
            pairwise=[dict(a=a,b=b,shared=len(sets[a]&sets[b]),different=len(sets[a]^sets[b]))
                      for a,b in combinations(sets,2)])
    return dict(splits=splits,coverage=sha256_file(root/"coverage.json"),registration=sha256_file(root/"registration.json"),
                scene=spec["scene"],n_low=len(cov["observed_low"]),lineages=cov["lineages"],
                mean_outside=cov["mean_outside"],mixed=cov["mixed"])


def run():
    plan = read_json(BANKS/"registration.json")
    cohort = read_json(BANKS/"coverage.json")
    if cohort["supplement_required"] or cohort["registration"]!=sha256_file(BANKS/"registration.json"):
        raise ValueError("Review coverage")
    data,tiers = {},{}
    for name,slot in zip(("HW-S2","MD-S1"),PILOTS,strict=True):
        root = OUT/"pilot"/slot
        data[name] = physical(root,read_json(root/"registration.json"))
    for slot,name in NAMES.items():
        root = BANKS/slot
        spec = read_bank(root)
        data[name] = physical(root,spec)
        if cohort["coverage"][slot]!=data[name]["coverage"]:
            raise ValueError("Different cohort")
        for k,row in spec["evidence"].items():
            base = DEST/k
            if sha256_file(base/"gate.json")!=row["gate"]:
                raise ValueError("Changed screen")
            gate = read_json(base/"gate.json")
            if gate["trials"]!=sha256_file(base/"trials.json.gz"):
                raise ValueError("Changed physical records")
            selected = base.parent.name==spec["scene"] and base.name==spec["level"]
            if selected and (not gate["passed"] or gate["qualified"]!=spec["roster"]["target"]):
                raise ValueError("Changed roster")
            tiers[k] = dict(slot=name,selected=selected,gate=gate,resources=row["resources"])
    cost = sum(v["resources"]["total"] for v in tiers.values())
    executions = sum(r["n"] for d in data.values() for split in d["splits"].values() for r in split["actors"].values())
    targets = [v for d in data.values() for v in d["splits"]["target"]["actors"].values()]
    if (len(targets)!=plan["coverage"]["tasks"] or sum(r["coverage"]["screen_core"] for r in targets)
            !=plan["coverage"]["core"] or executions!=800*4*8+1200*len(targets)):
        raise ValueError("Wrong cohort")
    record = dict(script=sha256_file(Path(__file__)),plan=sha256_file(BANKS/"registration.json"),
        coverage=plan["coverage"],formal_executions=executions,confirmation_screen_executions=cost,
        datasets=data,tiers=tiers)
    write_json(DEST/"physical.json",record)
    lines = ["# 八场原生分库与独立确认准入","","[原始盲检登记](registration.json) · [补充域](replacements/) · "
             "[确认名单](banks/registration.json) · [正式覆盖](banks/coverage.json) · [计数和分母](physical.json)","",
             f"八场共有 {len(targets)} 个目标任务，{plan['coverage']['core']} 个为体检低率核心，"
             f"{sum(d['n_low'] for d in data.values())} 个在正式库中达到非零低率。"
             f"每场 4 个历史来源共用 800 个点，目标共用另 1,200 个点，共 {executions:,} 次原生执行。"
             "原生碰撞按控制器与坐标计数。历史并集只计不同坐标。先导与独立确认分开分析。", "",
             "MD-S3 使用 SSrS 高速织入。ST 候选因超过非碰撞越界门限退出。MD-S4 使用 SX 左转，"
             "错开到达层的初距和速度范围较窄。所有库都是人为构造的压力分布，不估计自然驾驶事故率。", "",
             "|槽位|正式候选|历史并集|目标数|实测低率|低率谱系数|碰撞次数|支撑外占比均值|混合目标数|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,d in data.items():
        t = d["splits"]["target"]["actors"]
        lines.append(f"|{name}|{d['scene']}|{d['splits']['history']['union']}|{len(t)}|{d['n_low']}|"
                     f"{len(d['lineages'])}|{sum(v['k'] for v in t.values())}|{d['mean_outside']:.1%}|{d['mixed']}|")
    lines += ["","## 目标分母","","体检核心按 200 点有 6–19 次碰撞判断。实测低率要求 1,200 点碰撞数在 1–119 之间。"
              "两列均保留，分层漂移不改变资格。零命中前缀以五个共同种子为分母。","",
              "|槽位|目标|体检核心|实测低率|碰撞数|支撑外|前缀零命中|非碰撞越界|首秒碰撞|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,d in data.items():
        for a,v in d["splits"]["target"]["actors"].items():
            r = v["coverage"]
            lines.append(f"|{name}|{a}|{int(r['screen_core'])}|{int(r['low'])}|{v['k']}|"
                         f"{r['support']['outside']['1.0']}|{r['zero20']}|{v['noncollision_offroad']}|{v['early']}|")
    lines += ["","## 独立确认的体检与替换","",f"共 {len(tiers)} 档、{cost:,} 次完整体检。每档每个 ADS 共用 200 个坐标。"
              "初选 44 项，先补检合格目标最少的槽位。多个候选合格时依次比较低率核心数、核心谱系数、碰撞角色数及登记顺序。"
              "仅相邻目标更多不改变排序。表中链接给出每个 ADS 的分组、碰撞、实际暴露和失败原因。"
              "双切入首次写入失败没有生成可复核的原生记录，见[单独登记](reactive_storage.json)。","",
              "|槽位|体检档|历史并集|核心数|合格数|门限与处理|","|---|---|---:|---:|---:|---|"]
    for k,row in tiers.items():
        g = row["gate"]
        reason = "纳入" if row["selected"] else "通过，排序未入选" if g["passed"] else "、".join(g["reasons"])
        lines.append(f"|{row['slot']}|[{k[7:]}]({k}/gate.json)|{g['history_union']}|"
                     f"{len(g['core'])}|{len(g['qualified'])}|{reason}|")
    (DEST/"physical.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(targets),executions,cost)


if __name__=="__main__":
    run()
