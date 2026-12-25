"""Paired whole-ADS reports for the supplemental experiments."""

from collections import defaultdict
from statistics import mean

from experiments.manifold_transfer.reports import report_path
from experiments.storage import read_json, sha256_file, write_json

from .evaluate import frozen
from .folds import OUT
from .report import LABELS, NAMES
from .statistics import LOWER, paired

NAMES = dict(
    NAMES,
    manifold="本文方法",
    manifold_full="本文完整历史",
    manifold_mismatch="本文错配",
    atslg_mismatch="ATSLG 错配",
    hyperbo_mismatch="HyperBO 错配",
    atslg_full="ATSLG 完整历史",
    hyperbo_full="HyperBO 完整历史",
)
LABELS = dict(
    LABELS,
    first="First-Hit 共同首撞",
    first_censored="First-Hit 删失至 100",
    reached="首撞达成率",
    hits20="C(20)",
    hits50="C(50)",
    r50="R(50)",
)
SMALLER = LOWER | {"first", "first_censored"}
DISCOVERY = ["aurc", "r100", "uu100", "cluster100", "efficiency", "hits100", "hits", "nll", "brier", "top20"]
SUITE = ["q90", "reach90", "hits100", "auc500", "new100", "paid"]
COLD_KEYS = [
    "reached",
    "first_censored",
    "first",
    "hits20",
    "hits50",
    "hits100",
    "r50",
    "r100",
    "aurc",
    "efficiency",
    "uu100",
    "cluster100",
    "nll",
    "brier",
    "top20",
]


def groups(rows):
    a, b, reg = [[r for r in rows if r["library"] == lib] for lib in ("A", "B", "regression")]
    low = [r for r in a if not r["saturated"]]
    c = [r for r in b if r["cohort"] == "确认"]
    assert [len(a), len(b), len(low), len(c)] == [240, 100, 85, 80]
    layers = {
        "A": a,
        "A 未饱和": low,
        "低碰撞率合并": low + b,
        "B 合并": b,
        "B 仅确认": c,
        "B 合并去 MD-S2": [r for r in b if r["slot"] != "MD-S2"],
        "B 确认去 MD-S2": [r for r in c if r["slot"] != "MD-S2"],
        "A 饱和": [r for r in a if r["saturated"]],
    }
    for name, n in zip(layers, [12, 9, 15, 6]):
        assert len({r["ads"] for r in layers[name]}) == n
    if reg:
        with_new = [r for r in reg if r["methods"]["manifold"]["new"]]
        assert len(reg) == 18 and len(with_new) == 15
        layers.update({"真实换权": reg, "换权且有新增": with_new})
    if "removed" in b[0]:
        planning = [r for r in b if r["removed"] == "planning"]
        learning = [r for r in b if r["removed"] == "learning"]
        assert len(planning) == 30 and len(learning) == 70
        layers.update({"B 规划型": planning, "B 学习型": learning})
        for slot in ("MD-S1", "MD-S3"):
            layers[slot + " 学习型"] = [r for r in learning if r["slot"] == slot]
    return layers


def contrast(rows, left, right, keys):
    # Reuse the registered aggregator, including within-scene averaging of policy versions.
    values = {}
    for key in keys:
        field = "q50" if key in ("first", "first_censored") else key
        pairs = []
        for r in rows:
            methods = r["methods"]
            if left in methods and right in methods:
                pair = {
                    k: {field: methods[name].get(key)} for k, name in (("manifold", left), ("ref", right))
                }
                pairs.append(dict(ads=r["ads"], scene=r["scene"], version=r["version"], methods=pair))
        stat = paired(pairs, "ref", field)
        if stat:
            stat["gain"] = (-1 if key in SMALLER else 1) * stat["estimate"]
            values[key] = stat
    return values


def comparisons(study, rows):
    if study != "mismatch":
        arms = sorted(set.union(*(set(r["methods"]) for r in rows)) - {"manifold"})
        return [("manifold", a) for a in arms]
    reduced = ["manifold_mismatch", "hyperbo_mismatch", "atslg_mismatch"]
    return [(reduced[0], other) for other in (*reduced[1:], "full_var_lq_mismatch")] + [
        (a, other) for a in reduced for other in ("strict", "gp50", a.replace("mismatch", "full"))
    ]


def summarize(study, rows):
    stats = {}
    for label, subset in groups(rows).items():
        keys = (
            COLD_KEYS
            if study == "cold_start"
            else (SUITE if subset[0]["library"] == "regression" else DISCOVERY)
        )
        stats[label] = {
            left + " vs " + right: contrast(subset, left, right, keys)
            for left, right in comparisons(study, subset)
        }
    return stats


def table(lines, stats):
    lines.extend(
        [
            "",
            "|指标|左臂|右臂|任务/配对/ADS|左均值|右均值|差值|95% 区间|胜/平/负|最差任务与差值|",
            "|---|---|---|---|---:|---:|---:|---|---|---|",
        ]
    )
    for k in dict.fromkeys(k for data in stats.values() for k in data):
        for pair, data in stats.items():
            if k not in data:
                continue
            left, right = pair.split(" vs ")
            v = data[k]
            w = v["worst"]
            ci = v["interval"]
            interval = f"[{ci[0]:+.6f}, {ci[1]:+.6f}]" if ci else "未定义"
            label = LABELS.get(k, k) + (" ↓" if k in SMALLER else " ↑")
            lines.append(
                f"|{label}|{NAMES.get(left,left)}|{NAMES.get(right,right)}|"
                f"{v['tasks']}/{v['pairs']}/{v['n_ads']}|{v['ours']:.6f}|{v['reference']:.6f}|"
                f"{v['estimate']:+.6f}|{interval}|{'/'.join(map(str,v['wtl']))}|"
                f"{w} {v['deltas'][w]:+.6f}|"
            )
    lines.append("")


def resources(rows):
    data = defaultdict(list)
    for r in rows:
        for arm in r["paid_feedback_hash"]:
            data[arm].append(r["methods"][arm])
    return {
        a: dict(
            runs=len(v),
            paid=sum(x["paid"] for x in v),
            equivalent_s=sum(x["equivalent_s"] for x in v),
            **{k: mean(x[k] for x in v) for k in ("execution_s", "adaptation_s", "selection_s", "wall_s")},
            **{k: max(x[k] for x in v) for k in ("cpu_mb", "gpu_mb")},
        )
        for a, v in data.items()
    }


def publish(study, title, rows, stats, summary, extra):
    peak = max(r["error"] for r in rows)
    assert peak < 1e-12 and all(r["new_physical_calls"] == 0 for r in rows)
    digest, _ = frozen()
    assert all(r["calibration"] == digest for r in rows)
    if (OUT / (study + ".json.gz")).exists():
        from .expansion_report import source

        registered = source(study + ".json.gz")
        assert stats == registered["groups"], study
        print(study, "paired outcomes verified. Original measurements preserved.")
        return
    totals = resources(rows)
    batches = [read_json(OUT / "paid" / study / "batch.json")]
    if study == "ablations":
        batches.insert(0, read_json(OUT / "paid/ablations/regression/batch.json"))
    elif study == "mismatch":
        batches.insert(0, read_json(OUT / "mismatch/models/batch.json"))
    elif study == "cold_start" and (OUT/"paid/cold_start/execution.json").exists():
        batches.insert(0, read_json(OUT/"paid/cold_start/execution.json"))
        summary = [*summary, "", "首批付费回执全部落盘后，共同剔除集排序触发前缀校验中断。"
                   "第一段计时从进程启动至最后一份回执落盘，第二段为保留原前缀后的只读复算。"
                   "两段之间的排查时间未计入，未重复查询。"]
    report = dict(
        rows=rows,
        groups=stats,
        calibration=digest,
        max_error=peak,
        new_physical_calls=0,
        evaluation_sha256=sha256_file(OUT / "evaluation.json.gz"),
        resources=totals,
        batches=batches,
        bootstrap=dict(draws=10000, seed=202, unit="ADS", tolerance=1e-12),
        **extra,
    )
    write_json(OUT / (study + ".json.gz"), report)
    lines = [
        "# " + title,
        "",
        *summary,
        "",
        "## 配对口径",
        "",
        "差值为左臂减右臂，箭头给出优劣方向。召回率、AURC 与效率按比例报告。"
        "先在任务内平均配对种子，再在功能场景内平均换权轮次，最后按功能场景和 ADS 逐层等权。"
        "95% 区间由 ADS 整块配对重抽样 10,000 次取得，种子 202。胜平负按任务，容差 1e-12。"
        "无共同观测的单元省略，最差差值及所有受损任务保存在配套 JSON 中。"
        "各层均为描述性分析，少块区间尤其不稳定，DT 使用 DQN 示范。只计登记压力分布下的碰撞用例。",
        "",
        "沿用主协议分层，A 未饱和为 M < 200，低碰撞率合并再纳入 B 全部任务。"
        "逻辑场景保持不变，历史档案与待测具体场景（测试用例）互斥。"
        "R_UU 和簇覆盖均固定主协议评估掩码，1.5ρ 单链接，至少两个碰撞用例成簇。"
        "无历史支撑外碰撞、无簇或零碰撞时相应比例未定义。"
        "Oracle 分母使用同窗 min(t,M)/M 均值。Top20 按命中数。",
        "",
        "自动驾驶文献方法为 Huang-BO-RF、ATSLG，通用方法移植为 HyperBO、RGPE-Mean，"
        "严格无历史和 GP50 为工程对照。其余干预为本文消融或历史子集变更。",
        "",
    ]
    layers = groups(rows)
    for slot, cohort, scene in sorted({(r["slot"], r["cohort"], r["scene"]) for r in layers["B 合并"]}):
        ads = sorted({r["ads"] for r in layers["B 合并"] if r["slot"] == slot})
        lines.append(f"- {slot} · {cohort} · {scene} · {', '.join(ads)}")
    lines.extend(
        [
            "",
            "## 回放成本",
            "",
            f"冻结摘要 `{digest}`。新增物理执行 0，最大复算误差 {peak:.3g}。"
            "i9-14900K，CPU 每槽单线程。各批工作槽数及墙钟分别为 "
            + "、".join(f"{b['workers']} 槽 {b['wall_s']:.2f} 秒" for b in batches)
            + "。"
            "查询与等效仿真为合计，其余秒数为单轨迹均值，内存为进程峰值。墙钟含揭示等待，"
            "原生执行秒数取封存记录。并发耗时不用于受控加速比。",
            "",
            "|方法|轨迹|查询|等效仿真 s|原生执行 s|适配 s|选例 s|墙钟 s|主存 MiB|显存 MiB|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a, v in totals.items():
        lines.append(
            f"|{a}|{v['runs']}|{v['paid']}|"
            + "|".join(
                f"{v[k]:.3f}"
                for k in (
                    "equivalent_s",
                    "execution_s",
                    "adaptation_s",
                    "selection_s",
                    "wall_s",
                    "cpu_mb",
                    "gpu_mb",
                )
            )
            + "|"
        )
    for label, subset in layers.items():
        lines.extend(["", "## " + label, ""])
        if "clusters" in subset[0]:
            small = {(r["ads"], r["scene"]) for r in subset if r["clusters"] <= 1}
            lines.append(f"至多一簇的任务 {len(small)} 项。")
        table(lines, stats[label])
    report_path(study).write_text("\n".join(lines), encoding="utf-8")
    print(study, sum(v["runs"] for v in totals.values()), peak, flush=True)
