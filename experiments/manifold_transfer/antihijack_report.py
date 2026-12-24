"""Paired fold estimates for the final historical comparison."""

from collections import defaultdict
from itertools import combinations
from math import fsum

import numpy as np

from experiments.low_rate.paired import effect
from experiments.manifold_transfer.reports import report_path
from experiments.storage import read_json, write_json

from .folds import OUT
from .route_screen import METRICS, table
from .statistics import LOWER

EXPLORATION = ("greedy_sym", "d_sym_k4", "branch_lq", "mix_quantile", "reducible_lq")
PRIORS = ("d_sym_k4", "prior_third", "lq_050", "flat_uniform")
NAMES = EXPLORATION + PRIORS[1:]
REGIMES = ("B-Covered", "B-Mismatched", "A 3≤M≤20")
SENSITIVITY = ("全部 M≥3", "A M≥3", "B M≥3", "B-Mismatched")
SEARCH_PAIRS = [(a, b) for a in EXPLORATION for b in EXPLORATION[:2] if a != b]
PRIOR_PAIRS = list(combinations(PRIORS, 2))
COLUMNS = {**METRICS, "reach50": "Q50 达成率", "reach90": "Q90 达成率"}


def compare(rows, delta, lower):
    blocks = defaultdict(list)
    for f, d in zip(rows, delta, strict=True):
        blocks[f["held"]].append(d)
    stats = effect([(fsum(blocks[k]), len(blocks[k])) for k in sorted(blocks)])
    gain = -delta if lower else delta
    worst = int(gain.argmin())
    wins = int((gain > 1e-12).sum())
    losses = [rows[i]["id"] for i in np.flatnonzero(gain < -1e-12)]
    return dict(**stats, wtl=[wins, len(rows)-wins-len(losses), len(losses)], harmed=losses,
                worst=rows[worst]["id"], worst_delta=float(delta[worst]))


def summarize(folds):
    metrics = {}
    for key in COLUMNS:
        rows = [f for f in folds if f["arms"]["d_sym_k4"][key] is not None]
        if not rows:
            continue
        values = {a: np.array([f["arms"][a][key] for f in rows]) for a in NAMES}
        assert all(np.isfinite(x).all() for x in values.values())
        pairs = {a+"/"+b: compare(rows, values[a]-values[b], key in LOWER)
                 for a, b in SEARCH_PAIRS + PRIOR_PAIRS}
        metrics[key] = dict(n=len(rows), blocks=len({r["held"] for r in rows}),
                            means={a: fsum(x)/len(x) for a, x in values.items()}, pairs=pairs)
    return dict(n=len(folds), clusters_le_one=sum(f["clusters"] <= 1 for f in folds),
                ids=[f["id"] for f in folds], metrics=metrics)


def strata(folds):
    groups = {}
    for platform in ("全部", "A", "B", "B仅确认"):
        rows = [f for f in folds if platform in ("全部", f["platform"])
                or (platform == "B仅确认" and f["cohort"] == "确认")]
        for lo, hi, label in [(3, 400, "M≥3"), (1, 400, "M≥1"), (1, 2, "M=1–2"),
                              (3, 20, "3≤M≤20"), (1, 20, "1≤M≤20"),
                              (21, 60, "20<M≤60"), (61, 400, "M>60")]:
            subset = [f for f in rows if lo <= f["total"] <= hi]
            if subset:
                groups[platform+" "+label] = subset
    stable = groups["B M≥3"]
    groups["B-Covered"] = [f for f in stable if f["held"] != "target_linear_mpc"]
    groups["B-Mismatched"] = [f for f in stable if f["held"] == "target_linear_mpc"]
    assert {f["held"] for f in groups["B-Covered"]} == {"md_ppo_expert", "md_sac_hist", "copo_inter"}
    assert [len(groups[k]) for k in REGIMES] == [24, 4, 8]
    assert [len(groups[k]) for k in SENSITIVITY] == [91, 63, 28, 4]
    assert len(groups["全部 M≥1"]) == 95
    return groups


def aggregate(folds, plan, wall):
    original = read_json(OUT / "contest.json.gz")
    old = {r["id"]: r for r in original["folds"]}
    assert old.keys() == {f["id"] for f in folds}
    for f in folds:
        ref = old[f["id"]]
        assert all(f[k] == ref[k] for k in ("total", "outside", "clusters", "radius", "kernel"))
        seeds = f["seeds"]
        assert len(seeds) == 5 and all(set(s) == set(NAMES) for s in seeds)
        f["arms"] = {}
        for a in NAMES:
            values = {}
            for key in COLUMNS:
                x = [s[a][key] for s in seeds]
                if None in x:
                    assert all(v is None for v in x)
                    values[key] = None
                else:
                    values[key] = float(np.mean(x))
                if a in plan["references"] and key in METRICS:
                    assert values[key] == ref["arms"][a][key]
            f["arms"][a] = values
    runs = [s[a] for f in folds for s in f["seeds"] for a in plan["arms"]]
    assert len(runs) == 2880 and all(r["total"] or r["hits"] == 0 for r in runs)
    maxima = {k: max(r["residuals"][k] for r in runs if k in r["residuals"])
              for k in ("gate", "moments", "score", "cdf")}
    resources = dict(trajectories=len(runs), paid=sum(r["paid"] for r in runs),
                     equivalent_s=fsum(r["equivalent_s"] for r in runs), wall_s=wall,
                     peak_cpu_mb=max(r["cpu_mb"] for r in runs), peak_gpu_mb=max(r["gpu_mb"] for r in runs),
                     error=max(r["error"] for r in runs), residuals=maxima)
    assert resources["paid"] == 556800 and resources["error"] < 1e-12
    groups = {k: summarize(v) for k, v in strata(folds).items()}
    return dict(protocol=plan, resources=resources, folds=folds, groups=groups)


def number(value, digits=6):
    return "—" if value is None else f"{value:.{digits}f}"


def mean_table(lines, group, names):
    metrics = group["metrics"]
    table(lines, ["臂", *COLUMNS.values()], [
        [a, *(number(metrics[k]["means"][a]) if k in metrics else "—" for k in COLUMNS)]
        for a in names])


def comparison(lines, label, group, names, pairs):
    lines.extend(["", f"### {label}（{group['n']} 折）"])
    mean_table(lines, group, names)
    rows = []
    for key, metric in group["metrics"].items():
        for a, b in pairs:
            pair = metric["pairs"][a+"/"+b]
            ci = pair["interval"]
            bounds = f"[{ci[0]:+.6f}, {ci[1]:+.6f}]" if ci else "—（单块）"
            rows.append([COLUMNS[key], a, b, f"{metric['n']}/{metric['blocks']}",
                         f"{pair['estimate']:+.6f}", bounds, "/".join(map(str, pair["wtl"])),
                         pair["worst"], f"{pair['worst_delta']:+.6f}"])
    table(lines, ["指标", "臂", "参照", "折/ADS", "差", "95% 区间", "胜/平/负", "最差折", "最差差值"], rows)


def render(data):
    groups, folds, res = (data[k] for k in ("groups", "folds", "resources"))
    err = res["residuals"]
    lines = ["# 历史来源留一终验 · 抗异方差劫持与先验结构", "",
             "仅使用封存历史来源。96 折 × 5 种子（11、23、37、53、71）× 6 个新臂，"
             "另配对读取 d_sym_k4、lq_050 的 960 条既有轨迹。未冻结配置。"
             "平台 A 每条预算 200、平台 B 每条 180，均含同折同种子的共同前 20 次。"
             "留出整个 ADS，并从训练来源同步排除验证具体场景。选择器只接收公开输入和付费碰撞反馈。",
             "", "本文用 M 表示留出折的碰撞用例数，另用源数表示可迁移的历史分支数（A 为 7，B 为 3）。"
             "先在折内平均五种子，再等权平均有效折。AURC 取第 21 次至末步的累计召回均值，"
             "AURC@100 截至第 100 次。R_UU(100) 只计历史支撑外碰撞。"
             "ρ 为去重训练碰撞用例的最近邻距离中位数。按 1.5ρ 单链接聚类，至少两个碰撞用例构成一簇。"
             "零簇或零分母记为 —。NLL、Brier 与 Top20 在共同前缀外全部用例上评估，Top20 为命中数。"
             "Q50、Q90 未达按预算右删失，达成率分母为非零碰撞轨迹。命中仅指登记压力分布下的碰撞用例。",
             "", "差值均为行臂减参照，用原始单位，召回差乘 100 即百分点。NLL、Brier 和耗时越小越好。"
             "胜平负按折计算，绝对差不超过 1e-12 记平。按留出 ADS 整块重采样 10,000 次（种子 202），"
             "同一 ADS 的场景和方向一同抽取，按重采样折数重新加权。报告 2.5% 与 97.5% 分位数。"
             "单 ADS 时重抽分位点均等于点估计，无法估计跨 ADS 的区间。胜平负和最差折仍逐折报告。"
             "区间为描述性逐项区间，不作多重比较显著性裁决。",
             "", "## 运行成本与核验", "",
             f"i9-14900K，16 个并发选择器进程，Torch 每进程单线程。每种子独立进程，轮换首臂。"
             f"本轮 {res['trajectories']:,} 条轨迹、付费 {res['paid']:,} 次，新增原生执行 0，"
             f"等效历史仿真 {res['equivalent_s']:,.2f} 秒。整轮回放墙钟 {res['wall_s']:.2f} 秒，"
             f"单进程采样主存峰值 {res['peak_cpu_mb']:.2f} MiB，显存分配峰值 {res['peak_gpu_mb']:.2f} MiB。"
             "单条墙钟含等待，重叠进程的墙钟不累加。两个存量臂的单条耗时沿用原测量，未计入本轮总耗时。",
             "", f"最大绝对误差 {res['error']:.6g}。门控 {err['gate']:.6g}，矩与概率 {err['moments']:.6g}，"
             f"直接采集分 {err['score']:.6g}，独立复算混合 CDF {err['cdf']:.6g}。"
             "所有轨迹均核对预算、无重复、共同前缀及付费标签，五个同门控臂另核对前缀后整份预测。"
             "有效数值无 NaN 或 Inf。逐种子指标、逐折均值、分组配对和受损折清单见 本地压缩汇总 `results/manifold_transfer/antihijack.json.gz`。"]
    timing = []
    for a in NAMES:
        runs = [s[a] for f in folds for s in f["seeds"]]
        timing.append([a, len(runs), sum(r["paid"] for r in runs),
                       *(number(np.mean([r[k] for r in runs]))
                         for k in ("selection_s", "adaptation_s", "wall_s", "equivalent_s")),
                       number(max(r["cpu_mb"] for r in runs), 2), f"{max(r['error'] for r in runs):.6g}"])
    table(lines, ["臂", "轨迹", "付费", "选例 s/条", "适配 s/条", "墙钟 s/条", "等效 s/条",
                  "主存峰值 MiB", "最大误差"], timing)
    lines.extend(["", "## 专项表 1 · 范式体制对照", "",
                  "五臂均采用对称门控 (1/2, 1/4, 1/4) 和 K=4。greedy_sym 按潜均值排序，其余 κ=0.5。"
                  "B-Covered 含 md_ppo_expert、copo_inter、md_sac_hist 三个强化学习块。"
                  "B-Mismatched 仅含历史留出的 target_linear_mpc，限 M≥3。"])
    for label in REGIMES:
        comparison(lines, label, groups[label], EXPLORATION, SEARCH_PAIRS)
    lines.extend(["", "### cut_out_rear_gap/history_beam 两方向明细"])
    beam = [f for f in folds if f["scene"] == "cut_out_rear_gap" and f["held"] == "history_beam"]
    assert len(beam) == 2
    table(lines, ["方向", "M", "簇数", "臂", *list(COLUMNS.values())[:5],
                  "ΔAURC 对贪心", "ΔAURC 对 d_sym_k4", "ΔR(100) 对贪心", "ΔR(100) 对 d_sym_k4"],
          [[f["direction"], f["total"], f["clusters"], a,
            *(number(f["arms"][a][k]) for k in list(COLUMNS)[:5]),
            *(number(f["arms"][a][k]-f["arms"][b][k]) for k in ("aurc", "r100")
              for b in EXPLORATION[:2])] for f in beam for a in EXPLORATION])
    lines.extend(["", "## 专项表 2 · 先验结构敏感性", "",
                  "四臂均用 latent_quantile、K=4、κ=0.5。d_sym_k4 初始与切换质量均为 (1/2, 1/4, 1/4)，"
                  "prior_third 均为 (1/3, 1/3, 1/3)，flat_uniform 两者均为每分支 A 1/9、B 1/5。"
                  "据存量 protocol.json，lq_050 仅初始质量为 (2/3, 1/6, 1/6)，"
                  "切换质量为 (1/2, 1/4, 1/4)，不能解读为全程历史偏重。"])
    for label in SENSITIVITY:
        comparison(lines, label, groups[label], PRIORS, PRIOR_PAIRS)
    lines.extend(["", "## 全库、平台及碰撞规模分层", "",
                  "B 含先导与确认两部分。确认单列。下表中费用与发现指标均按同一折集汇总。"])
    for label, group in groups.items():
        m = group["metrics"]
        lines.extend(["", f"### {label}（{group['n']} 折）", "",
                      f"簇数≤1 有 {group['clusters_le_one']} 折。"
                      + "，".join(f"{COLUMNS[k]} 有效 {m.get(k, {}).get('n', 0)} 折"
                                 for k in ("uu100", "cluster100"))+"。"])
        mean_table(lines, group, NAMES)
    lines.extend(["", "## 逐折分母", "", "M=0 时各臂命中均为 0，召回未定义。M=1–2 仅用于敏感性与分层。"])
    table(lines, ["组别", "场景/留出 ADS/方向", "源数", "M", "支撑外", "簇数"],
          [[f["cohort"], f["id"], f["sources"], f["total"], f["outside"], f["clusters"]] for f in folds])
    return "\n".join(lines)+"\n"


def publish(folds, plan, wall):
    data = aggregate(folds, plan, wall)
    markdown = render(data)
    write_json(OUT / "antihijack.json.gz", data)
    report_path("antihijack").write_text(markdown, encoding="utf-8")
    print(data["resources"])
