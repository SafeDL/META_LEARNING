"""Render paired tables from checked receipts, with negative effects retained."""
import csv
from collections import Counter
from statistics import mean

import numpy as np

from experiments.low_rate.paired import holm
from experiments.manifold_transfer.reports import report_path
from experiments.storage import freeze, read_json, sha256_file

from .calibrate import FROZEN
from .evaluate import RECENT, frozen
from .folds import OUT
from .statistics import LOWER, paired

METRICS = ["hits", "auc", "aurc", "efficiency", "r100", "uu100", "cluster100", "hits100",
           "reach50", "reach90", "q50", "q90", "paid", "auc500", "new100"]
PREDICTION = ["nll", "brier", "top20"]
RESOURCES = ["adaptation_s", "selection_s", "wall_s", "execution_s", "equivalent_s", "cpu_mb", "gpu_mb"]
TIME = [k+s for s in ("measured", "0.5", "5", "15", "30") for k in ("hits_", "completed_")]
NAMES = {"gp50":"GP50", "pooled":"Standardized Pooled GP", "rgpe_mean":"RGPE-Mean",
         "huang_bo_rf":"Huang-BO-RF", "atslg":"ATSLG", "hyperbo":"HyperBO",
         "strict":"严格无历史", "target_only_fair_joint":"纯目标联合反馈", "pooled_history":"历史合并高斯过程",
         "scenario_fuzz":"ScenarioFuzz", "static_prior":"静态先验", "static":"静态先验",
         "random":"随机", "paired_system_active_evaluation":"Paired-system active evaluation",
         "sdc_scissor":"SDC-Scissor", "spectre":"SPECTRE", "birchler":"Birchler", "detour":"DETOUR"}
ADS_NAMES = {
    "target_idm_mobil": "IDM-MOBIL", "target_fvdm_lane": "FVDM-Lane",
    "target_linear_mpc": "Linear-MPC", "target_nonlinear_trajectory": "Nonlinear-MPC",
    "target_uct": "UCT", "target_beam": "Beam-Search",
    "target_ppo": "PPO", "target_dqn": "DQN",
    "continuous_sac": "SAC", "decision_transformer": "Decision-Transformer",
    "online_mc_ppo": "MC-PPO", "social_attention_ddqn": "Social-DDQN",
    "history_idm_mobil": "IDM-MOBIL (Hist)", "history_fvdm_lane": "FVDM-Lane (Hist)",
    "history_linear_mpc": "Linear-MPC (Hist)", "history_nonlinear_trajectory": "Nonlinear-MPC (Hist)",
    "history_uct": "UCT (Hist)", "history_beam": "Beam-Search (Hist)",
    "history_ppo": "PPO (Hist)", "history_dqn_native": "DQN (Hist)",
    "ccppo_round": "CCPPO", "cl_inter": "CL-PPO",
    "md_ppo_hist": "PPO-MD", "di_drive_macro_dqn": "Macro-DQN",
    "coptidice": "COptiDICE", "frenet_lattice": "Frenet-Lattice",
    "cbf_qp": "CBF-QP", "md_idm_policy": "IDM-MD",
    "md_ppo_expert": "PPO-Expert (Hist)", "copo_inter": "CoPO (Hist)",
    "md_sac_hist": "SAC-MD (Hist)",
}
LABELS = dict(hits="C", auc="AUC", aurc="AURC", r100="R(100)", uu100="R_UU(100)", paid="付费查询",
              efficiency="Oracle 归一化效率", cluster100="Cluster Recall@100",
              reach50="Q50 达成率", reach90="Q90 达成率", q50="Q50", q90="Q90", auc500="AUC@500",
              new100="新增@100", top20="Top20", brier="Brier", nll="NLL", hits100="C(100)")

FAMILIES = {
    "自动驾驶文献": ("huang_bo_rf", "atslg", "scenario_fuzz", "detour", "birchler", "sdc_scissor", "spectre"),
    "通用方法移植": ("hyperbo", "rgpe_mean", "paired_system_active_evaluation"),
    "工程对照": ("strict", "gp50", "pooled", "target_only_fair_joint", "pooled_history",
                 "static_prior", "static", "random"),
}
FAMILY = {arm: label for label, arms in FAMILIES.items() for arm in arms}


def groups(rows):
    a,b,r,h = [[x for x in rows if x["library"]==lib] for lib in ("A","B","regression","reactive")]
    c = [x for x in b if x["cohort"]=="确认"]
    u = [x for x in r if x["changed"]]
    n = [x for x in u if x["methods"]["manifold"]["new"]]
    assert list(map(len,(a,b,c,u,n,r,h))) == [240,100,80,18,15,18,20]
    assert Counter(x["ads"] for x in u) == {"ppo":12,"continuous_sac":2,"dqn_continual":4}
    low = [x for x in a if not x["saturated"]]
    assert not any(x["saturated"] for x in b)
    return {"A":a, "A 去 DT":[x for x in a if x["ads"]!="decision_transformer"],
            "A 饱和":[x for x in a if x["saturated"]], "A 未饱和":low,
            "低碰撞率合并":low+b, "B 先导":[x for x in b if x["cohort"]=="先导"],
            "B 合并":b, "B 仅确认":c, "B 合并去 S2":[x for x in b if x["slot"]!="MD-S2"],
            "B 确认去 S2":[x for x in c if x["slot"]!="MD-S2"], "真实换权":u,
            "换权且有新增":n, "反应式交通":h}


def diagnose(rows):
    d = [r["diagnostic"] for r in rows]
    n = min(len(v["weights"]) for v in d)
    return dict(weights=np.mean([r["weights"][:n] for r in d], axis=0).tolist(),
                final=np.mean([r["weights"][-1] for r in d], axis=0).tolist(),
                exploration=mean(x["exploration"] for x in d))


def table(lines, data, keys):
    lines.extend(["","|指标|归属|对照|任务/轨迹/ADS|本文方法|对照均值|差值|95% 区间|胜/平/负|最差任务及差值|",
                  "|---|---|---|---:|---:|---:|---:|---|---|---|"])
    for k in keys:
        for name, values in data.items():
            if k not in values:
                continue
            v = values[k]
            ci = v["interval"]
            interval = f"[{ci[0]:+.5f}, {ci[1]:+.5f}]" if ci else "未定义"
            w = v["worst"]
            count = f"{v['tasks']}/{v['pairs']}/{v['n_ads']}"
            wtl = "/".join(map(str,v["wtl"]))
            flag = "↓" if k in LOWER else "↑"
            lines.append(f"|{LABELS.get(k,k)} {flag}|{FAMILY[name]}|{NAMES[name]}|{count}|{v['ours']:.5f}|"
                         f"{v['reference']:.5f}|{v['estimate']:+.5f}|{interval}|{wtl}|{w} {v['deltas'][w]:+.5f}|")
    lines.append("")


def details(lines, rows, stats):
    lines.extend(["", "## 分层及估计口径", "",
                  "按全库原生碰撞用例数 M 和预算 T 分层。Oracle 假设先选中全部可命中的碰撞用例，"
                  "上界是第 21 至 T 次 min(t,M)/M 的均值，不扣除共同前缀损失。"
                  "Cluster Recall@100 使用 1.5ρ 单链接，至少两个碰撞用例成簇，无簇记未定义。"
                  "分层及合并表中仅覆盖单平台的对照按各自有效配对报告。"
                  "场景内共享权重或同谱系依赖不因重复种子而消失。", "",
                  "|层|任务|零碰撞|簇数范围|不超过一簇|", "|---|---:|---:|---:|---:|"])
    for name, subset in groups(rows).items():
        tasks = {(r["ads"], r["scene"]):r for r in subset if "clusters" in r}
        counts = [r["clusters"] for r in tasks.values()]
        if counts:
            zero = sum(r["methods"]["manifold"]["total"] == 0 for r in tasks.values())
            lines.append(f"|{name}|{len(tasks)}|{zero}|{min(counts)}–{max(counts)}|{sum(n<=1 for n in counts)}|")
    lines.extend(["", "## 文献方法的有限候选池适配", "",
                  "[Huang-BO-RF](https://doi.org/10.1109/TITS.2024.3490616) 使用 100 棵树，"
                  "每步用付费 RSS 重新标准化，快照使用付费碰撞标签训练分类森林。"
                  "[HyperBO](https://www.jmlr.org/papers/v25/23-0269.html) 在各历史源内标准化 RSS，"
                  "共享两层均值网络和深度 Matérn-5/2 核，以 Adam 学习率 0.01 训练 100 步，种子 202。"
                  "在线用付费集合标准化 RSS，潜函数概率阈值 0.625。两者 UCB 系数为 1。"
                  "[ATSLG](https://arxiv.org/abs/2003.03712) 按登记改为合池二分类 Laplace GP 和目标残差，"
                  "原始归一化特征上 Matérn-5/2 长度 0.3、方差 4。候选等暴露，按碰撞概率均值加认知标准差选例。"
                  "这些读数仅适用于本协议。配对系统主动评估按仓库引用的预印本列入通用移植。", "",
                  "## 新增付费回放", "", "|方法|轨迹|查询|等效仿真秒|主存峰值 MiB|显存峰值 MiB|",
                  "|---|---:|---:|---:|---:|---:|"])
    for arm in ("manifold", "strict", *RECENT):
        runs = [r["methods"][arm] for r in rows if arm in r["methods"] and
                (arm != "strict" or r["library"] == "A")]
        assert len(runs) == {"manifold":378,"strict":240}.get(arm,340)
        lines.append(f"|{NAMES.get(arm, '本文方法')}|{len(runs)}|{sum(v['paid'] for v in runs)}|"
                     f"{sum(v['equivalent_s'] for v in runs):.2f}|{max(v['cpu_mb'] for v in runs):.2f}|"
                     f"{max(v['gpu_mb'] for v in runs):.2f}|")
    for arm in ("atslg", "hyperbo"):
        receipts = [read_json(p)["resources"] for p in (OUT/"baselines"/arm).glob("*.json")]
        lines.append(f"\n{NAMES[arm]} 离线 {len(receipts)} 个场景，单场景平均墙钟 "
                     f"{mean(v['wall_s'] for v in receipts):.2f} 秒，单进程主存峰值 "
                     f"{max(v['sampled_peak_cpu_bytes'] for v in receipts)/2**20:.2f} MiB。")
    lines.extend(["", "## 回归等时边界", "",
                  "精确 GP 矩阵分解的单步成本随已付费数按三次方增长。单次仿真越便宜，"
                  "计算占比越高。下表为窗内命中差，负值表示同等时间损失，离散假设之间不插值。", "",
                  "|对照|实测|0.5 s|5 s|15 s|30 s|", "|---|---:|---:|---:|---:|"])
    for arm, data in stats["真实换权"].items():
        gains = [f"{data[k]['estimate']:+.3f}" if k in data else "缺测" for k in TIME[::2]]
        lines.append(f"|{NAMES[arm]}|"+"|".join(gains)+"|")
    beam = [r for r in rows if "components" in r["diagnostic"]]
    assert len(beam) == 5
    names = beam[0]["diagnostic"]["names"]
    assert all(r["diagnostic"]["names"] == names for r in beam)
    lines.extend(["", "## target_beam 在 cut_out_rear_gap 的查询轨迹", "",
                  "五种子平均。命中为本次付费后累计值，各分支权重取本次查询前。", "",
                  "|查询|累计命中|"+"|".join(names)+"|共享目标|原始目标|",
                  "|---:|---:|"+"---:|"*(len(names)+2)])
    for t in (1, 20, 21, 40, 60, 80, 100, 150, 200):
        hits = mean(r["diagnostic"]["hits"][t-1] for r in beam)
        w = np.mean([r["diagnostic"]["components"][t-1] for r in beam], axis=0)
        lines.append(f"|{t}|{hits:.2f}|"+"|".join(f"{v:.5f}" for v in w)+"|")
    lines.extend(["", "回归轮次门控轨迹详见 gates.csv。全部不利任务及差值见 losses.csv。"
                  "逐项统计含未四舍五入的配对差及区间，见 paired.json.gz。"])
    with (OUT/"gates.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["library","ads","scene","version","seed","query","hits","history","shared","raw",*names])
        for r in rows:
            diag = r["diagnostic"]
            for t, w in enumerate(diag["weights"]):
                source = diag["components"][t][:-2] if "components" in diag else [""]*len(names)
                writer.writerow([r["library"],r["ads"],r["scene"],r["version"],r["seed"],t+1,
                                 diag["hits"][t],*w,*source])
    with (OUT/"losses.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["group","arm","metric","task","ours_minus_reference"])
        for group, arms in stats.items():
            for arm, metrics in arms.items():
                for k, v in metrics.items():
                    writer.writerows([group,arm,k,name,v["deltas"][name]] for name in v["harmed"])
    with (OUT/"contrasts.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["分组","归属","对照","指标","方向","任务","配对数","ADS","本文方法","对照均值",
                         "配对差","下限","上限","胜","平","负","最差任务","最差差值"])
        for group, arms in stats.items():
            for arm, metrics in arms.items():
                for k, v in metrics.items():
                    worst = v["worst"]
                    writer.writerow([group,FAMILY[arm],NAMES[arm],k,"↓" if k in LOWER else "↑",
                                     v["tasks"],v["pairs"],v["n_ads"],v["ours"],v["reference"],
                                     v["estimate"],*(v["interval"] or ["",""]),*v["wtl"],worst,v["deltas"][worst]])


def validate(rows):
    for r in rows:
        m = r["methods"]
        ours = m["manifold"]
        assert len(r["initial"]) == 20 and len(r["diagnostic"]["hits"]) == ours["paid"]
        if r["library"] in ("A","B"):
            for arm in ("manifold", "strict", "gp50", *RECENT):
                assert set(PREDICTION) <= m[arm].keys()
                assert m[arm]["paid"] == r["budget"]
                assert m[arm]["efficiency"] is None or 0 <= m[arm]["efficiency"] <= 1+1e-12
                assert (m[arm]["cluster100"] is None) == (r["clusters"] == 0)
        if r["library"] == "regression":
            assert r["changed"] and ours["paid"] == max(500, ours["q90"] or 0)
        for arm, values in m.items():
            assert all(np.isfinite(v) for v in values.values() if v is not None)
            assert values["total"] == ours["total"]
            if arm in ("manifold", *RECENT, "strict"):
                assert set(TIME) <= values.keys()
                for key in TIME[::2]:
                    assert values[key] <= values["hits"]


def paired_statistics(rows):
    validate(rows)
    groups_by_name = groups(rows)
    stats, diagnostic = {}, {}
    for group, subset in groups_by_name.items():
        diagnostic[group] = diagnose(subset)
        stats[group] = {}
        roster = set().union(*(r["methods"] for r in subset))
        assert roster - {"manifold", "joint"} <= FAMILY.keys() == NAMES.keys()
        for arm in FAMILY:
            if arm not in roster:
                continue
            data = stats[group][arm] = {}
            for k in METRICS+PREDICTION+RESOURCES+TIME:
                test = k=="aurc" and group in ("A","B 合并") and arm in ("strict","gp50")
                value = paired(subset,arm,k,test)
                if value:
                    data[k] = value
    raw = {g+"/"+a:stats[g][a]["aurc"]["p"] for g in ("A","B 合并")
           for a in ("strict","gp50")}
    adjusted = holm(raw)
    return dict(groups=stats, diagnostic=diagnostic, raw=raw, holm={k:adjusted[k] for k in raw})


def main():
    from .expansion_report import source

    ev = source("evaluation.json.gz")
    rows = ev["rows"]
    groups_by_name = groups(rows)
    data = paired_statistics(rows)
    stats, diagnostic = data["groups"], data["diagnostic"]
    raw, adjusted = data["raw"], data["holm"]
    runs = [r["methods"]["manifold"] for r in rows]
    digest, _ = frozen()
    assert all(r["calibration"] == digest for r in rows)
    history = read_json(OUT/"antihijack.json.gz")
    setting = read_json(FROZEN)["settings"]
    lines = ["# 共享流形迁移主评估", "",
             f"冻结 SHA-256 `{sha256_file(FROZEN)}`。本文方法共 {len(rows)} 条主动轨迹。新增原生执行 0。"
             f"末次评测进程墙钟 {ev['wall_s']:.2f} 秒。账本独立复算最大绝对误差 {ev['max_error']:.3g}。",
             f"本文方法付费 {sum(r['paid'] for r in runs):,} 次，等效仿真 {sum(r['equivalent_s'] for r in runs):,.1f} 秒，"
             f"选择器单进程采样主存峰值 {max(r['cpu_mb'] for r in runs):.1f} MiB，显存分配 0。"
             "不同批次并发负载不同，耗时差不能解释成受控硬件加速比。",
             "", f"历史留一共 {len(history['folds'])} 折，历史训练剔除全部验证用例。"
             f"初始权重 {setting['w0']}，转移保底 {setting['share_target']}，K={setting['k']}，"
             f"采集形式 {setting['acquisition']}，κ₀={setting['kappa']}。",
             "", "差值均为本文方法减对照。箭头标出较优方向。召回、达成率与 AUC@500 用 0 到 1 的比例。"
             "AUC 为全预算累计命中数的均值。AURC 只计第 21 次至预算末。R_UU(100) 为历史支撑外宏召回，"
             "支撑半径用去重历史碰撞用例最近邻距离的中位数。A 和反应式交通预算 200，B 为 180。",
             "", "每项先取共同种子均值，回归按场景内轮次平均，再按场景和 ADS 逐层等权。"
             "区间取 10,000 次 ADS 整块配对重抽样的 2.5% 和 97.5% 分位数，种子 202。"
             "胜平负和最差差值按任务，绝对差不超过 1e-12 为平。逐任务差值和全部受损任务在 paired.json.gz。"
             "回归策略块少，区间仅描述登记队列。DT 使用 DQN 示范。结果只计压力分布中的碰撞用例。",
             "", "全库零碰撞时保留绝对命中，召回及其达标时间未定义。Q50、Q90 未达标按右删失处理，"
             "表中查询数仅对共同达成的轨迹配对，达成率按全部非零任务计算。无可配对数据的单元省略。"
             "回归在 max(500,Q90) 停止，零碰撞在 500 停止。新增指相邻版本同点由无碰撞变为碰撞。",
             "", "A 和 B 固定前缀为 20 次，分别使用登记的 1800 和 1100 点留出集。静态或其他缺少预测快照的臂不补跑。"
             "两个平台分别与严格无历史及 GP50 作 AURC 双侧整块符号翻转检验，四项共同进行 Holm 校正。",
             "", *[f"- {k} 原始 p={p:.10g}，Holm p={adjusted[k]:.10g}" for k,p in raw.items()],
             "", "## 场景来源", ""]
    for s in sorted({(r["slot"],r["cohort"],r["scene"]) for r in groups_by_name["B 合并"]}):
        targets = sorted({r["ads"] for r in groups_by_name["B 合并"] if r["slot"]==s[0]})
        lines.append(f"- {' · '.join(s)}，{', '.join(targets)}")
    lines.extend(["", "## 资源与诊断口径", "",
                  "i9-14900K，CPU 16 个工作槽，每进程单线程，GPU 仅见于既有回执。时间单位秒，内存单位 MiB。"
                  "wall_s 为选择器实测墙钟，含揭示等待。execution_s 为付费点封存执行墙钟之和，equivalent_s 为对应仿真秒数。"
                  "未将并行进程时间相加。共同窗取同任务同种子各臂跑完的最短时间，计适配、选例及执行，"
                  "回归基线仅存排序总耗时的部分近似在首笔一次计入，无法核验逐笔分布。measured 使用回执执行时长，其余用每次 0.5、5、15、30 秒假设。"
                  "hits 和 completed 分别为窗内命中与完成查询数。各方法来自不同实测批次。",
                  "", "门控依次为历史迁移、共享流形纯目标和原始物理纯目标。"
                  "探索占比按第 21 至 80 次所选点的采集增量绝对值占增量与基准值绝对值之和的比例计算。"])
    details(lines, rows, stats)
    for group, data in stats.items():
        d = diagnostic[group]
        curve = "、".join("/".join(f"{w:.4f}" for w in v)
                         for v in ([d["weights"][i-1] for i in (1,21,60,100)] + [d["final"]]))
        lines.extend(["",f"## {group}", "",
                      f"第 1、21、60、100 次及末次查询前的轨迹平均门控权重为 {curve}。"
                      f"前 60 次主动查询探索占比 {d['exploration']:.2%}。"])
        table(lines,data,METRICS)
        if any("nll" in v for v in data.values()):
            lines.append("### 第 21 次查询前的留出预测")
            table(lines,data,PREDICTION)
        lines.append("### 单轨迹资源")
        table(lines,data,RESOURCES)
        lines.append("### 共同时间窗")
        table(lines,data,TIME)
    freeze(OUT/"paired.json.gz", data)
    report_path("paired").write_text("\n".join(lines),encoding="utf-8")


if __name__ == "__main__":
    main()
