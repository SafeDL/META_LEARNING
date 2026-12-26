"""Re-verify all naturalistic paid ledgers and publish whole-ADS paired contrasts."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.low_rate.paired import holm
from experiments.manifold_transfer.reports import report_path
from experiments.plotting.manuscript.theme import _find_forbidden_hits
from experiments.storage import read_json, sha256_file, write_json, write_json_text

from . import naturalistic_gmm as gmm
from . import naturalistic_gmm_bank as bank
from . import naturalistic_gmm_eval as replay
from . import naturalistic_gmm_models as models
from .statistics import LOWER, paired

REPORT = report_path("naturalistic_gmm_benchmark")
RESULT = gmm.BASE / "naturalistic_gmm_benchmark.json.gz"
METHOD = dict(manifold="Ours", huang_bo_rf="Huang-BO-RF", atslg="ATSLG", scenario_fuzz="ScenarioFuzz",
              hyperbo="HyperBO", rgpe_mean="RGPE-Mean", gp50="GP50", strict="严格无历史",
              pooled="Standardized Pooled GP", static="静态先验", random="随机顺序",
              no_offline_rss="离线仅碰撞", flat_uniform="均匀份额", full_var_lq="完整潜方差",
              prob_ucb="概率空间 UCB", latent_greedy="潜均值贪心")
for name in replay.SUBSET:
    METHOD[name] = METHOD[name.removesuffix("_m4")] + " (M=4)"
SCENE = dict(zip(gmm.SCENES, ("highD LVD", "highD Cut-In", "exiD Merging", "inD SCP",
                              "inD LTAP-OD", "rounD Roundabout"), strict=True))
ADS = {gmm.ADS[a]: a for a in bank.TARGETS}
REFERENCES = (*replay.PUBLISHED, *replay.TRANSFER, *replay.ENGINEERING)
M4_REFERENCES = (*replay.SUBSET[1:], "huang_bo_rf", "gp50", "strict")
RECALL = ("aurc", "efficiency", "r100", "uu100", "cluster100")
CENSORED = tuple(f"{key}{k}" for k in (50, 90) for key in ("q", "restricted", "reach", "censor"))
HITS = tuple(f"hits{k}" for k in (10, 20, 50, 100, 180))
DURATIONS = ("measured", "0.5", "5", "15", "30")
TIMES = tuple(f"{key}_{k}" for k in DURATIONS for key in ("hits", "completed"))
COSTS = ("selection_s", "adaptation_s", "decision_s", "step_ms", "wall_s", "initialization_s",
         "cpu_mb", "gpu_mb", "execution_s", "equivalent_s")
METRICS = (*RECALL, *CENSORED, *HITS, "nll", "brier", "nll20", "brier20", *TIMES, *COSTS)
SMALL = LOWER | set(COSTS) | {"restricted50", "restricted90", "censor50", "censor90", "nll20", "brier20"}


def slices(rows):
    positive = [r for r in rows if r["total_collisions"]]
    sparse = [r for r in positive if r["total_collisions"] < replay.BUDGET]
    low = [r for r in positive if r["scene"] not in (gmm.SCP, gmm.LEFT)]
    assert [len(x) // 5 for x in (rows, positive, sparse, low)] == [48, 42, 20, 26]
    assert [len({r["ads"] for r in x}) for x in (rows, positive, sparse, low)] == [8, 8, 7, 8]
    assert set(ADS) - {r["ads"] for r in sparse} == {"IDM-MD"}
    result = dict(all=rows, positive=positive, sparse=sparse, low=low)
    result.update({s: [r for r in rows if r["scene"] == s] for s in SCENE})
    planners = {gmm.ADS[a] for a in bank.TARGETS[:3]}
    cuts = dict(no_idm=lambda r: r["ads"] != "IDM-MD",
                planning=lambda r: r["ads"] in planners,
                learning=lambda r: r["ads"] not in planners,
                no_cl_roundabout=lambda r: (r["ads"], r["scene"]) != ("CL-PPO", gmm.ROUND),
                clean=lambda r: r["offroad_rate"] <= .1)
    for name, keep in cuts.items():
        result[name] = [r for r in rows if keep(r)]
        result[name + "_sparse"] = [r for r in sparse if keep(r)]
    return result


def task_name(key):
    ads, scene = key.split("/")
    return gmm.ADS[ads] + " × " + SCENE[scene]


def contrast(rows, left, right, keys):
    # Preserve the registry's ADS sort order for the seeded bootstrap.
    pairs = [dict(ads=ADS[r["ads"]], scene=r["scene"], version="",
                  methods={"manifold": r["methods"][left], "reference": r["methods"][right]})
             for r in rows]
    result = {}
    for key in keys:
        values = paired(pairs, "reference", key, inference=key == "aurc")
        if values is None:
            continue
        if key in METRICS and key not in ("q50", "q90"):
            assert values["pairs"] == 5 * values["tasks"]
        deltas = {task_name(k): v for k, v in values["deltas"].items()}
        direction = -1 if key in SMALL else 1
        wins = sum(direction * v > 1e-12 for v in deltas.values())
        harmed = [k for k, v in deltas.items() if direction * v < -1e-12]
        worst = min(deltas, key=lambda k: direction * deltas[k])
        values.update(deltas=deltas, worst=worst, worst_delta=deltas[worst], harmed=harmed,
                      wtl=[wins, len(deltas) - wins - len(harmed), len(harmed)])
        result[key] = values
    return result


def macro(rows, arm, key):
    tasks = defaultdict(list)
    for r in rows:
        value = r["methods"][arm].get(key)
        if value is not None:
            tasks[r["ads"], r["scene"]].append(value)
    if not tasks:
        return None
    blocks = defaultdict(list)
    for (ads, _), values in tasks.items():
        blocks[ads].append(np.mean(values))
    return float(np.mean([np.mean(v) for v in blocks.values()]))


def summarize(rows, roster, keys):
    assert len({(r["ads"], r["scene"], r["seed"]) for r in rows}) == len(rows)
    assert all(set(r["methods"]) == set(roster) for r in rows)
    cells = sorted({(r["ads"], r["scene"]) for r in rows})
    assert len(cells) * 5 == len(rows)
    means = {a: {k: macro(rows, a, k) for k in keys} for a in roster}
    result = dict(tasks=len(cells), blocks=len({a for a, _ in cells}), cells=list(map(list, cells)), means=means,
                  positive=sum(r["total_collisions"] > 0 for r in rows) // 5,
                  zero_prefix=sum(r["prefix_hits"] == 0 for r in rows), trajectories=len(rows))
    for left, others in (("manifold", roster[1:]), ("manifold_m4", M4_REFERENCES)):
        if left not in roster:
            continue
        stats = {a: contrast(rows, left, a, keys) for a in others}
        raw = {a: pair["aurc"]["p"] for a, pair in stats.items() if pair.get("aurc", {}).get("p") is not None}
        if raw:
            for a, p in holm(raw).items():
                stats[a]["aurc"]["holm"] = p
        result[left] = stats
    return result


def aggregate(rows):
    groups = {}
    for mode, roster in (("discovery", replay.MAIN), ("cold_start", replay.COLD)):
        groups[mode] = {}
        for name, sub in slices(rows[mode]).items():
            if not sub:
                continue
            if mode == "cold_start" and name not in ("all", "positive", "sparse", "low", *SCENE):
                continue
            groups[mode][name] = summarize(sub, roster, METRICS)
            print(mode, name, len(sub), flush=True)
    keys = [f"{key}{k}" for k in replay.COUNTS for key in ("nll", "brier")]
    fixed = {}
    assert all(set(keys) <= v.keys() for r in rows["prediction"] for v in r["methods"].values())
    # No extrapolation of the adaptive search to a common fixed feedback sequence.
    for name, sub in slices(rows["prediction"]).items():
        fixed[name] = {arm: {key: macro(sub, arm, key) for key in keys} for arm in replay.FIXED}
    groups["prediction"] = fixed
    return groups


def resources(rows, files):
    sealed = read_json(bank.SUMMARY)
    training = read_json(models.SUMMARY)
    runs = {}
    for mode, roster in replay.PROTOCOLS.items():
        runs[mode] = {}
        for arm in roster:
            group = [r["methods"][arm] for r in rows[mode]]
            values = {k: float((max if k in ("cpu_mb", "gpu_mb") else np.mean)([v[k] for v in group]))
                      for k in COSTS}
            runs[mode][arm] = dict(values, runs=len(group), paid=sum(v["paid"] for v in group))
    return dict(arms=runs, native=sealed["total"], training_s=training["training_s"],
                training_span_s=training["span_s"], cpu_workers=replay.CPU, cuda_workers=replay.CUDA,
                gpu="NVIDIA GeForce RTX 4090 D", memory_mib="per-process sampled RSS and allocated CUDA",
                replay_span_s=max(f["ended"] for batch in files.values() for f in batch.values())
                - min(f["started"] for batch in files.values() for f in batch.values()))


def number(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}"


def percent(x):
    return "—" if x is None else f"{100*x:.1f}%"


def interval(pair, digits=4):
    ci = pair["interval"]
    bounds = f"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]" if ci else "—"
    return f"{pair['estimate']:+.{digits}f} {bounds}"


def table(lines, header, rows):
    lines.extend(["", "|" + header + "|", "|---" * len(header.split("|")) + "|"])
    for row in rows:
        assert len(row) == len(header.split("|")), row
        lines.append("|" + "|".join(map(str, row)) + "|")
    lines.append("")


def ranking(lines, section, opponents, left="manifold", show_task_delta=False):
    def row(arm):
        info = section[left][arm]["aurc"]
        worst = info["worst"]
        task_delta = [f"{info['task_delta']:+.4f}"] if show_task_delta else []
        return [METHOD[arm], number(info["ours"]), number(info["reference"]), interval(info), *task_delta,
                "/".join(map(str, info["wtl"])), f"{worst} {info['worst_delta']:+.4f}",
                number(info.get("holm"))]

    extra = "|任务等权差值" if show_task_delta else ""
    table(lines, f"对照|{METHOD[left]}|对照 AURC|差值与 95% 区间{extra}|胜/平/负|最差任务及差值|Holm p",
          [row(a) for a in opponents])


def statistics_tables(lines, data):
    discovery, cold = (data["groups"][k] for k in ("discovery", "cold_start"))
    all_tasks, positive, sparse, low = (discovery[k] for k in ("all", "positive", "sparse", "low"))
    a, b = all_tasks["means"], sparse["means"]
    lines.extend(["## 发现表现", "",
                  "AURC 从共同前缀后的第一次查询平均至 180。效率除以同窗内 Oracle 召回上限的均值。"
                  "支撑半径取历史碰撞去重后的最近邻距离中位数，所有方法共用六源参照。"
                  "R_UU(100) 仅计支撑外碰撞。簇以 1.5 倍半径做单链接，至少两例。"
                  "召回指标越大越好，零分母留空。", "",
                  "### 有碰撞主队列 · 42 项任务，8 个 ADS 块"])
    ranking(lines, positive, REFERENCES)
    lines.extend(["### 真稀疏层 · 全池 1 至 179 次碰撞，20 项任务，7 个 ADS 块", "",
                  "IDM-MD 的六项全池碰撞数依次为 0、0、684、574、969、418，均不满足本层条件。"
                  "整块重抽只使用有有效任务的 7 套 ADS，不向空块补零。"])
    ranking(lines, sparse, REFERENCES)
    lines.append("### 低率四场景 · 两个高速直道场景、匝道合流与环岛，26 项有碰撞任务，8 个 ADS 块")
    ranking(lines, low, REFERENCES)
    lines.append("### 主协议端点")
    lines.append("召回与效率按 42 项有碰撞任务统计。C(k) 含付费前缀，按全部 48 项统计。")
    table(lines, "方法|AURC|效率|R(100)|R_UU(100)|簇覆盖@100|C(10)|C(20)|C(50)|C(100)|C(180)",
          [[METHOD[m], *[number(a[m][k]) for k in RECALL], *[number(a[m][k], 2) for k in HITS]]
           for m in replay.MAIN])
    lines.append("### 右删失")
    lines.append("Q50 和 Q90 分别取首次达到 50% 和 90% 全池碰撞的付费序号。"
                 "未达到者保留空值。表中限制均值按 min(Q, 180) 计算，达标率和删失率相加为 100%。"
                 "仅双方达标的条件比较另存于结构化结果，不作为总体达标速度。")
    table(lines, "方法|Q50 限制均值|达标|删失|Q90 限制均值|达标|删失",
          [[METHOD[m], *[f(a[m][f"{k}{p}"]) for p in (50, 90)
                         for k, f in (("restricted", lambda v: number(v, 2)), ("reach", percent), ("censor", percent))]]
           for m in replay.MAIN])
    lines.extend(["## 极短冷启动", "",
                  "前缀 5，预算 180，AURC 从第 6 次起算。"
                  f"有碰撞任务中，前五次全零的配对轨迹为 {cold['positive']['zero_prefix']}/210，"
                  f"真稀疏层为 {cold['sparse']['zero_prefix']}/100。"])
    for label, key in (("42 项有碰撞任务", "positive"), ("20 项真稀疏任务", "sparse")):
        section = cold[key]
        lines.append("### " + label)
        table(lines, "方法|C(10)|C(20)|C(50)|C(100)|C(180)|AURC|Ours 差值与 95% 区间|胜/平/负",
              [[METHOD[m], *[number(section["means"][m][k], 3) for k in HITS],
                number(section["means"][m]["aurc"]),
                interval(section["manifold"][m]["aurc"]) if m != "manifold" else "—",
                "/".join(map(str, section["manifold"][m]["aurc"]["wtl"])) if m != "manifold" else "—"]
               for m in replay.COLD])
    lines.extend(["## 五项机理消融", "",
                  "离线仅碰撞移除历史 RSS，均匀份额将初始与回注份额均分给所有分量，"
                  "完整潜方差保留异方差先验块金。概率空间 UCB 和潜均值贪心分别改变打分空间和探索项。"
                  "比较仅反映单项变更在本队列的效果。"])
    table(lines, "变体|主 AURC|主差值与 95% 区间|真稀疏 AURC|真稀疏差值与 95% 区间|主簇覆盖|真稀疏簇覆盖",
          [[METHOD[m], number(a[m]["aurc"]), interval(positive["manifold"][m]["aurc"]),
            number(b[m]["aurc"]), interval(sparse["manifold"][m]["aurc"]),
            number(a[m]["cluster100"]), number(b[m]["cluster100"])] for m in replay.ABLATIONS])
    lines.extend(["## 敏感性核查", "", "### 一、同一候选池和前缀下的历史源数量", "",
                  "四源保留 Route-MPC (Hist)、PPO-Expert (Hist)、CoPO (Hist) 和 IPPO (Hist)。"
                  "六源增加 Route-IDM-MOBIL (Hist) 与 Route-FVDM (Hist)。同一评测池没有补跑历史 ADS。"
                  "AURC、差值与 95% 区间按 ADS 等权。任务等权差值直接平均各任务的配对差值。"])
    for key, title in (("positive", "主队列"), ("low", "低率四场景"), ("sparse", "真稀疏层")):
        lines.append(f"#### {title}")
        ranking(lines, discovery[key], ["manifold_m4"], show_task_delta=True)
        ranking(lines, discovery[key], M4_REFERENCES, "manifold_m4", show_task_delta=True)
    lines.append("### 二、目标 ADS 谱系与类别")
    lines.append("规划与规则类为 CBF-QP、Frenet-Lattice 和 IDM-MD。学习类为 COptiDICE、Macro-DQN、CCPPO、CL-PPO 和 PPO-MD。")
    for k, title in (("no_idm", "剔除 IDM-MD"), ("planning", "规划与规则类"), ("learning", "学习类"),
                     ("no_cl_roundabout", "剔除 CL-PPO × rounD Roundabout"), ("clean", "剔除超阈值任务")):
        section = discovery[k]
        if k == "no_cl_roundabout":
            lines.extend(["### 三、非碰撞出界", "",
                          "出界率取未碰撞且出界的用例数除以全池 1,200 例。两种筛法分别执行，"
                          "超过 10% 的任务只有 CL-PPO × rounD Roundabout（615/1,200，51.25%）。"])
        lines.append(f"#### {title} · {section['positive']} 项有碰撞任务，{section['blocks']} 个 ADS 块")
        if k == "clean" and section["cells"] == discovery["no_cl_roundabout"]["cells"]:
            assert section == discovery["no_cl_roundabout"]
            lines.append("两种筛法的任务集合、各端点及配对区间逐项相同。")
        else:
            ranking(lines, section, REFERENCES)
    lines.extend(["## 分功能场景", "", "表中为各方法的 AURC。全池零碰撞任务在该列留出，绝对计数仍含全部 8 套目标 ADS。"])
    table(lines, "方法|" + "|".join(f"{label}（{discovery[s]['positive']}/8）" for s, label in SCENE.items()),
          [[METHOD[m], *[number(discovery[s]["means"][m]["aurc"]) for s in SCENE]] for m in replay.MAIN])
    table(lines, "全池碰撞数|" + "|".join(SCENE.values()),
          [[name, *[next(r["total_collisions"] for r in data["rows"]["discovery"]
                         if r["ads"] == name and r["scene"] == s) for s in SCENE]] for name in ADS])
    lines.extend(["## 固定前缀概率校准", "",
                  "含全部 48 项任务。NLL 和 Brier 越低越好。前 20 次后对剩余 1,180 例评分。"
                  "另在固定顺序的前 100 次之外保留相同的 1,100 例，比较第 20、50、100 次之后的概率。"
                  "仅支持固定顺序的基线提供后两次快照，随机顺序无概率模型。"])
    forecasts = data["groups"]["prediction"]["all"]
    table(lines, "方法|NLL 20（1,180）|Brier 20（1,180）|NLL 20|Brier 20|NLL 50|Brier 50|NLL 100|Brier 100",
          [[METHOD[m], *[number(a[m][k], 5) for k in ("nll", "brier", "nll20", "brier20")],
            *[number(forecasts.get(m, {}).get(k), 5) for k in ("nll50", "brier50", "nll100", "brier100")]]
           for m in replay.MAIN if m != "random"])


def realism_tables(lines, audit):
    test = audit["test"]
    lines.extend(["## 独立留出 Test 录像审计", "",
                  "按整录像划分。highD、exiD、inD、rounD 分别留出 9、19、7、5 段。"
                  "每类功能场景只用留出冲突观测估计中心、尺度和全协方差混合模型，"
                  "沿用生成模型的分量数、PCG64(202) 和 0.05² 对角正则。"
                  "审计密度及分位数没有参与采样、选例、训练和超参选择。"
                  "highD 按实际执行速度还原时距及速度比，并按原训练速度范围逆映射自车速度。"
                  "Cut-In 只有 39 条观测，尾部密度对样本构成较敏感。", "",
                  "LL 是六维原观测单位下的平均自然对数密度。标准化 LL 加回各维尺度对数之和，便于跨场景描述。"
                  "95% 和 99% 指六个边际区间同时满足，分别使用 2.5% 至 97.5% 和 0.5% 至 99.5% 分位数。"
                  "分位盒没有固定的联合覆盖率。命中按每次付费碰撞计，跨轨迹重复命中保留，"
                  "不将这些记录视为独立样本。"])
    table(lines, "功能场景|有观测的录像|观测数|分量数|GMM 池标准化 LL|均匀盒标准化 LL|GMM 池 95% / 99%|均匀盒 95% / 99%",
          [[label, len(test["models"][s]["recordings"]), test["models"][s]["n"], test["models"][s]["components"],
            *[number(audit["scenes"][s][m]["standardized_ll"], 3) for m in ("candidates", "uniform")],
            *[" / ".join(percent(audit["scenes"][s][m][k]) for k in ("box95", "box99"))
              for m in ("candidates", "uniform")]] for s, label in SCENE.items()])
    lines.append("### 跨场景汇总")
    lines.append("均匀盒与 GMM 各含每场景 1,200 个不同候选。均匀盒仅按相同物理边界抽样，"
                 "没有执行碰撞仿真。候选池之间比较采样分布，碰撞行之间比较发现结果。"
                 "合并均值按行内样本数加权。")
    names = dict(candidates="GMM 候选池", uniform="均匀盒候选池", collisions="GMM 全池碰撞")
    names.update(METHOD)

    def summary(label, values):
        return [label, values["n"], number(values["ll"], 3), number(values["standardized_ll"], 3),
                percent(values["box95"]), percent(values["box99"])]

    header = "样本|数量|LL|标准化 LL|95% 盒|99% 盒"
    table(lines, header, [summary(label, audit["pooled"][arm]) for arm, label in names.items()])
    lines.extend(["### 与平台 B 准均匀宽域库同任务对照", "",
                  "仅比较匝道合流、交叉口直行和无保护左转的 21 个共同任务。"
                  "原 T 形路口没有对应功能场景，旧库也不含本次的两种高速直道任务和环岛。"
                  "分别列全池碰撞与 Ours 在五种子下的实付命中。历史源、候选边界与各场景命中构成均可能变化，"
                  "这项描述性对照不能单独识别抽样分布的因果效应。"])
    matched = dict(matched_pool="GMM 全池碰撞", wide_pool="宽域全池碰撞", matched="GMM 命中", wide_paid="宽域命中")
    table(lines, header, [summary(label + " · " + sample, values[key])
                          for label, values in [("合并", audit["pooled"]),
                                                *((SCENE[s], audit["scenes"][s]) for s in SCENE)]
                          for key, sample in matched.items() if key in values])
    lines.append("按相同 ADS、功能场景及种子配对，先在单条轨迹内平均碰撞命中。"
                 "任一方未命中时该对的似然和入盒比例无定义。下表按 ADS 等权，比例差使用 0 至 1 尺度。")
    table(lines, "指标|任务/配对/块|GMM|宽域|差值与 95% 区间|胜/平/负|最差任务及差值",
          [[key, f"{s['tasks']}/{s['pairs']}/{s['n_ads']}", number(s["ours"]), number(s["reference"]),
            interval(s), "/".join(map(str, s["wtl"])), f"{s['worst']} {s['worst_delta']:+.4f}"]
           for key, s in audit["paired"].items()])
    lines.append("### 分功能场景的碰撞命中")
    table(lines, header, [summary(SCENE[s] + " · " + METHOD[m], audit["scenes"][s][m])
                          for s in SCENE for m in ("manifold", *REFERENCES)])


def costs_table(lines, costs, section):
    native, arms = costs["native"], costs["arms"]["discovery"]
    lines.extend(["## 计算与查询成本", "",
                  f"封存建库共 {native['n']:,} 次物理执行，等效仿真 {native['simulation_s']:,.1f} s，"
                  f"采集池墙钟 {native['pool_wall_s']:,.1f} s。离线训练各作业计时合计 {costs['training_s']:,.1f} s，"
                  f"离线作业首尾跨度 {costs['training_span_s']:,.1f} s。"
                  f"本次回放首尾跨度 {costs['replay_span_s']:,.1f} s。跨度含等待，不能将并发作业耗时直接相加。", "",
                  f"CPU 采用 {costs['cpu_workers']} 个单线程选择器，Pooled GP 在 {costs['gpu']} 上串行运行。"
                  "主协议每方法 240 条轨迹。时间按轨迹平均，决策为选例加适配，单步除以 180。"
                  "初始化列单列方法另行记录的推断开销。墙钟包含进程内初始化与揭示等待。"
                  "主存为进程驻留内存采样峰值，显存为分配峰值，含同批驻留开销。"
                  "原生耗时与等效仿真均来自命中及未命中的全部实付用例。"])
    table(lines, "方法|初始化 s|选例 s|适配 s|决策 s|单步 ms|墙钟 s|主存 MiB|显存 MiB|原生耗时 s|等效仿真 s",
          [[METHOD[m], *[number(arms[m][k], 3) for k in
                          ("initialization_s", "selection_s", "adaptation_s", "decision_s", "step_ms",
                           "wall_s", "cpu_mb", "gpu_mb", "execution_s", "equivalent_s")]] for m in replay.MAIN])
    lines.extend(["### 共同时间窗内的平均碰撞数", "",
                  "在每项任务、种子和协议内，以最快完成 180 次的时间截断所有方法。"
                  "按账本累计逐步选例、适配与实测原生执行时间，或用固定秒数替换原生时间。"
                  "共同窗口不含单列的初始化耗时。所有 48 项任务均计入。"])
    table(lines, "方法|实测|5 s|15 s|30 s|实测完成数|5 s 完成数|15 s 完成数|30 s 完成数",
          [[METHOD[m], *[number(section["means"][m][f"{key}_{k}"], 2)
                         for key in ("hits", "completed") for k in ("measured", "5", "15", "30")]]
           for m in replay.MAIN])


def markdown(data):
    groups = data["groups"]["discovery"]
    lines = ["# 自然驾驶联合 GMM 的闭环失效发现评测", "",
             "在 MetaDrive 3D 封存库中，6 个功能场景与 8 套目标 ADS 构成 48 项任务。"
             "每个逻辑场景包含 600 个历史与 1,200 个互斥的待测具体场景（测试用例），"
             "场景参数由整录像隔离拟合的联合 GMM 提议生成，经训练观测支撑截断、物理映射、逻辑场景域约束与可执行性筛选构建。"
             "42 项任务有碰撞，6 项全池零碰撞。后者保留绝对命中、校准与成本，召回和达标时间未定义。", "",
             "主协议预算 180，前 20 次按相同随机排列付费，配对种子为 11、23、37、53、71。"
             "Ours 使用冻结的 1/2、1/4、1/4 初始及回注份额，k = 4，κ = 0.5，"
             "以基于可约残差方差的潜风险矩评分选例，不额外倾斜自然驾驶密度。", "",
             "自动驾驶领域已发表方法为 Huang-BO-RF、ATSLG 和 ScenarioFuzz。"
             "通用元学习或贝叶斯优化移植方法为 HyperBO 和 RGPE-Mean。"
             "本文工程对照为 GP50、严格无历史、Standardized Pooled GP、静态先验和随机顺序。", "",
             "先平均任务内种子，再平均每套 ADS 的有效功能场景，最后等权平均 ADS。"
             "差值取 Ours 减对照，95% 区间按整套 ADS 配对重抽 10,000 次，种子 202。"
             "胜平负按任务，平局容差 1e−12。AURC 双侧符号翻转检验在各层内按同一左臂的对照族做 Holm 校正，"
             "其余区间为逐项描述。逐项分母、受损任务、差值、区间与最差任务见结构化报告。", "",
             f"冻结 SHA-256 为 `{replay.ANCHOR}`。"
             f"已核验 {data['ledgers']:,} 本独立账本，共 {data['paid_queries']:,} 次付费揭示，新增物理调用 0。"
             f"最大复算误差 {data['max_error']:.3g}。", "",
             "## 结果摘要", ""]
    for key, label in (("positive", "主队列"), ("sparse", "真稀疏层"), ("low", "低率四场景")):
        part = groups[key]
        best = max(REFERENCES, key=lambda name: part["means"][name]["aurc"])
        stat = part["manifold"][best]["aurc"]
        lines.append(f"- {label}中，Ours 的 AURC 为 {stat['ours']:.4f}，对照中最高的是 {METHOD[best]}"
                     f"（{stat['reference']:.4f}），差值 {interval(stat)}，"
                     f"受损 {stat['wtl'][2]}/{stat['tasks']} 项。")
    lines.extend(["", "计数仅指登记候选分布下的碰撞用例，不能外推为独立软件缺陷、自然事故率或道路安全改善。", ""])
    statistics_tables(lines, data)
    realism_tables(lines, data["reality"])
    costs_table(lines, data["costs"], groups["all"])
    text = "\n".join(lines) + "\n"
    assert _find_forbidden_hits(text) == []
    return text


def main():
    start = perf_counter()
    rows, files = replay.evaluation()
    costs = resources(rows, files)
    ledgers = sum(len(r["methods"]) for batch in rows.values() for r in batch)
    queries = sum(r["budget"] * len(r["methods"]) for batch in rows.values() for r in batch)
    assert ledgers == 8640 and queries == 1420800
    assert all(r["new_physical_calls"] == 0 for batch in rows.values() for r in batch)
    maximum = max(r["error"] for batch in rows.values() for r in batch)
    assert maximum < 1e-9
    data = dict(rows=rows, files=files, groups=aggregate(rows), costs=costs,
                reality=replay.reality(rows["discovery"]), bootstrap=dict(draws=10000, seed=202, unit="ADS"),
                calibration=replay.ANCHOR, new_physical_calls=0, max_error=maximum,
                ledgers=ledgers, paid_queries=queries, methods=METHOD, scenes=SCENE, seeds=replay.SEEDS,
                inputs={p.name: sha256_file(p) for p in
                        (bank.REG, bank.SUMMARY, models.SUMMARY, gmm.MODELS, replay.TEST,
                         Path(replay.__file__), Path(__file__))})
    data["reality"]["paired"] = contrast(data["reality"]["pairs"], "manifold", "wide",
                                        ("ll", "standardized_ll", "box95", "box99"))
    replay.check_lock()
    data["analysis_s"] = perf_counter() - start
    text = markdown(data)
    write_json(RESULT, data)
    write_json_text(REPORT, text)
    assert read_json(RESULT) == data
    print(REPORT, maximum, queries, flush=True)


if __name__ == "__main__":
    main()
