"""Summarize the history-only contest. No winner selection or configuration writes."""
import csv
from itertools import combinations
from math import fsum

import numpy as np
from scipy.stats import rankdata

from experiments.manifold_transfer.reports import report_path
from experiments.parallel import initialize_worker
from experiments.storage import read_json, write_json

from .calibrate import ARMS, HISTORY, OUT, SEEDS
from .statistics import LOWER

NAMES = list(ARMS)
METRICS = dict(aurc="AURC", r100="R(100)", aurc100="AURC@100", uu100="R_UU(100)",
               cluster100="Cluster Recall@100", nll="NLL", brier="Brier", top20="Top20",
               hits="命中", wall_s="墙钟 s", adaptation_s="适配 s", selection_s="选例 s",
               equivalent_s="等效仿真 s")
REFERENCE = "lq_050"


def fold_means(fold):
    seeds = fold["seeds"]
    assert len(seeds) == len(SEEDS) and all(r.keys() == ARMS.keys() for r in seeds)
    means = {}
    for seed in seeds:
        assert all(seed[a]["paid"] == (200 if fold["platform"] == "A" else 180)
                   and seed[a]["total"] == fold["total"] for a in ARMS)
        for a, cfg in ARMS.items():
            if cfg.w0 == ARMS[REFERENCE].w0 and cfg.k == ARMS[REFERENCE].k:
                assert all(seed[a][k] == seed[REFERENCE][k] for k in ("nll", "brier", "top20"))
    for name in ARMS:
        means[name] = {}
        for key in METRICS:
            x = [s[name][key] for s in seeds]
            if None in x:
                assert all(v is None for v in x)
                means[name][key] = None
            else:
                assert np.isfinite(x).all()
                means[name][key] = float(np.mean(x))
    return dict(id=f"{fold['scene']}/{fold['held']}/{fold['direction']}", arms=means,
                **{k: v for k, v in fold.items() if k != "seeds"})


def contrasts(folds, values, lower):
    """Rows are matched folds, columns are arms. Resample sums and counts together."""
    ids, group = np.unique([r["held"] for r in folds], return_inverse=True)
    counts = np.bincount(group)
    sums = np.zeros((len(ids), len(NAMES)))
    np.add.at(sums, group, values)
    pairs = list(combinations(range(len(NAMES)), 2))
    left, right = np.array(pairs).T
    delta = values[:, left]-values[:, right]
    if len(ids) > 1:
        draws = np.random.default_rng(202).integers(len(ids), size=(10000, len(ids)))
        freq = np.stack([(draws == i).sum(1) for i in range(len(ids))], axis=1)
        bootstrap = (freq @ (sums[:, left]-sums[:, right])) / (freq @ counts)[:, None]
        bounds = np.quantile(bootstrap, [.025, .975], axis=0)
    results = {}
    for j, (a, b) in enumerate(pairs):
        for sign, x, y in ((1, a, b), (-1, b, a)):
            d = sign*delta[:, j]
            gain = -d if lower else d
            worst = int(gain.argmin())
            win, loss = int((gain > 1e-12).sum()), int((gain < -1e-12).sum())
            interval = sorted((sign*bounds[:, j]).tolist()) if len(ids) > 1 else None
            results[NAMES[x]+"/"+NAMES[y]] = dict(
                estimate=fsum(d)/len(d), interval=interval, wtl=[win, len(d)-win-loss, loss],
                worst=folds[worst]["id"], worst_delta=float(d[worst]))
    return results


def summarize(folds):
    metrics = {}
    for key in METRICS:
        rows = [f for f in folds if f["arms"][REFERENCE][key] is not None]
        if not rows:
            continue
        x = np.array([[f["arms"][name][key] for name in ARMS] for f in rows])
        assert np.isfinite(x).all()
        metrics[key] = dict(n=len(rows), blocks=len({f["held"] for f in rows}),
                            means={a: fsum(x[:, i])/len(x) for i, a in enumerate(ARMS)},
                            pairs=contrasts(rows, x, key in LOWER))
    return dict(n=len(folds), clusters_le_one=sum(f["clusters"] <= 1 for f in folds),
                metrics=metrics)


def summaries(folds):
    groups, ranks = {}, {}
    for platform in ("全部", "A", "B", "B仅确认"):
        bank = [f for f in folds if platform in ("全部", f["platform"])
                or (platform == "B仅确认" and f["cohort"] == "确认")]
        for lo, hi, label in [(3, 400, "M≥3"), (1, 400, "M≥1"), (1, 2, "M=1–2"),
                              (3, 20, "3≤M≤20"), (1, 20, "1≤M≤20"),
                              (21, 60, "20<M≤60"), (61, 400, "M>60")]:
            rows = [f for f in bank if lo <= f["total"] <= hi]
            if rows:
                groups[platform+" "+label] = summarize(rows)
    for label in ("M≥3", "M≥1"):
        scores = []
        for p in ("A", "B"):
            metrics = groups[p+" "+label]["metrics"]
            x = np.array([[metrics[key]["means"][a] for a in ARMS] for key in ("aurc", "r100")])
            scores.append((rankdata(-x, axis=1)-1).mean(0)/(len(ARMS)-1))
        ranks[label] = dict(zip(ARMS, np.mean(scores, axis=0).tolist()))
    return groups, ranks


def table(lines, header, rows):
    lines.extend(["", "|"+"|".join(header)+"|", "|"+"---|"*len(header)])
    lines.extend("|"+"|".join(map(str, row))+"|" for row in rows)


def display(group, name, key):
    m = group["metrics"].get(key)
    return f"{m['means'][name]:.5f}" if m else "—"


def render(data):
    groups, ranks, folds = (data[k] for k in ("groups", "ranks", "folds"))
    lines = ["# 历史来源留一竞选", "",
             "96 折，每折 5 个共同种子，每种子 12 臂。A 预算 200，B 预算 180，均含共同前 20 次。"
             "先在折内平均种子，再等权平均有效折。综合秩按 A、B 各半，平台内 AURC 与 R(100) 各半，"
             "并列取平均秩，减 1 后除以 11，越小越好。其余合并读数按折等权。仅作历史定标，未冻结配置。",
             "", "AURC 从第 21 次计至预算末，AURC@100 计至第 100 次，累计命中包含前缀。"
             "R_UU(100) 分母为历史支撑外的碰撞数。ρ 为去重训练碰撞用例的最近邻距离中位数。"
             "Cluster Recall@100 统计 1.5ρ 单链接、至少两个碰撞用例的簇，零簇时未定义。"
             "NLL、Brier 和 Top20 按前 20 次后的全部未查询用例计算，Top20 为命中个数。"
             "无有效分母用 —。所有命中仅代表登记压力分布下的碰撞用例。",
             "", "## 综合秩与平台读数"]
    table(lines, ["臂", "M≥3 秩↓", "M≥1 秩↓", "A AURC", "A R(100)", "B AURC", "B R(100)"],
          [[a, *(f"{ranks[s][a]:.5f}" for s in ranks),
            *(display(groups[p+" M≥3"], a, k) for p in ("A", "B") for k in ("aurc", "r100"))] for a in ARMS])
    lines.extend(["", "平台读数取 M≥3。下表给出全部分组。B 的匝道合流为先导，其余为确认。"
                  "各折来源和簇数见文末。", "", "## 资源与核验", "", data["resources"]])
    for platform in ("A", "B"):
        rows = [f for f in folds if f["platform"] == platform]
        lines.extend(["", f"平台 {platform} 共 {len(rows)} 折，零碰撞 {sum(f['total'] == 0 for f in rows)} 折，"
                      f"超稀疏 {sum(1 <= f['total'] <= 2 for f in rows)} 折，"
                      f"零簇 {sum(f['clusters'] == 0 for f in rows)} 折，"
                      f"簇数不超过 1 的有 {sum(f['clusters'] <= 1 for f in rows)} 折（含零碰撞）。"])
    lines.extend(["", "前段回放与仓库测试并行，单条耗时受系统负载影响。每个种子启动独立进程，"
                  "按折和种子轮换首个执行臂。适配与选例时间单列，等效仿真按历史原生时长计。"])
    for label, group in groups.items():
        metrics = group["metrics"]
        lines.extend(["", f"## {label}，{group['n']} 折", "",
                      f"簇数不超过 1 的折有 {group['clusters_le_one']} 个。"
                      + "，".join(f"{METRICS[k]} 有效 {metrics.get(k, {}).get('n', 0)} 折"
                                  for k in ("uu100", "cluster100"))+"。"])
        table(lines, ["臂", *METRICS.values()],
              [[a, *(display(group, a, k) for k in METRICS)] for a in ARMS])
    lines.extend(["", "## 配对差与受损折", "",
                  "下表以兼作保底和采集实验交点的 lq_050 为参照。差值为行臂减参照。"
                  "按留出 ADS 整块重采样 10,000 次，种子 202，取 2.5% 和 97.5% 分位数。"
                  "同一来源的场景和方向一起抽取，单块无区间。胜平负和最差折按方向统计，绝对差不超过 1e-12 为平。"
                  "NLL、Brier 与耗时越低越好。所有分组、指标和两两比较见 本地 `results/manifold_transfer/contest_pairs.csv`，"
                  "逐折读数见 同目录的 `contest.json.gz`。"])
    for label, group in groups.items():
        if not label.endswith((" M≥3", " M≥1")):
            continue
        lines.extend(["", "### "+label])
        rows = []
        for key in ("aurc", "r100", "aurc100", "uu100", "cluster100"):
            if key not in group["metrics"]:
                continue
            metric = group["metrics"][key]
            for name in ARMS:
                if name == REFERENCE:
                    continue
                pair = metric["pairs"][name+"/"+REFERENCE]
                ci = pair["interval"]
                rows.append([METRICS[key], name, f"{metric['n']}/{metric['blocks']}",
                             f"{pair['estimate']:+.6f}", f"[{ci[0]:+.6f}, {ci[1]:+.6f}]" if ci else "—",
                             "/".join(map(str, pair["wtl"])), pair["worst"], f"{pair['worst_delta']:+.6f}"])
        table(lines, ["指标", "臂", "折/ADS", "差", "95% 区间", "胜/平/负", "最差折", "最差差值"], rows)
    lines.extend(["", "## 逐折分母", "", "M=0 各臂绝对命中均为 0，召回未定义。M=1–2 仅计入敏感性和相应分层。"])
    table(lines, ["来源", "场景/ADS/方向", "M", "支撑外", "簇数", "分层"],
          [[f["cohort"], f["id"], f["total"], f["outside"], f["clusters"],
            "稳定" if f["total"] >= 3 else "超稀疏" if f["total"] else "零碰撞"] for f in folds])
    report_path("contest").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    initialize_worker()
    saved = read_json(HISTORY/"paired.json.gz")
    folds = [fold_means(f) for f in saved["folds"]]
    assert len({f["id"] for f in folds}) == len(folds) == 96
    runs = [r for f in saved["folds"] for s in f["seeds"] for r in s.values()]
    assert len(runs) == 5760 and all(r["total"] or r["hits"] == 0 for r in runs)
    peak = max(r["cpu_mb"] for r in runs)
    error = max(r["error"] for r in runs)
    assert error < 1e-12 and all(r["gpu_mb"] == 0 for r in runs)
    resources = (f"i9-14900K，16 个并发选择器进程，每进程 Torch 单线程。5,760 条轨迹付费 "
                 f"{sum(r['paid'] for r in runs):,} 次，等效仿真 {sum(r['equivalent_s'] for r in runs):,.1f} 秒。"
                 f"新增原生执行 0。竞选墙钟 {saved['wall_s']:.2f} 秒，单进程采样主存峰值 {peak:.1f} MiB，显存分配 0。"
                 f"逐笔账本和指标复算最大绝对误差 {error:.3g}。单条墙钟含揭示等待，进程并发时间不累加。")
    groups, ranks = summaries(folds)
    data = dict(folds=folds, groups=groups, ranks=ranks, resources=resources, protocol=saved["protocol"])
    write_json(OUT/"contest.json.gz", data)
    render(data)
    with (OUT/"contest_pairs.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["分组", "指标", "折数", "ADS", "臂", "参照", "均值", "参照均值", "差",
                         "下限", "上限", "胜", "平", "负", "最差折", "最差差值"])
        for label, group in groups.items():
            for k, m in group["metrics"].items():
                for pair, r in m["pairs"].items():
                    a, b = pair.split("/")
                    writer.writerow([label, METRICS[k], m["n"], m["blocks"], a, b, m["means"][a], m["means"][b],
                                     r["estimate"], *(r["interval"] or ["", ""]), *r["wtl"], r["worst"], r["worst_delta"]])
    print(resources)


if __name__ == "__main__":
    main()
