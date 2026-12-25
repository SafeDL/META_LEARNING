"""Paired whole-ADS inference, coverage checks and manuscript names."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.manifold_transfer.reports import report_path
from experiments.storage import read_json, write_json
from testing_methods.manifold_transfer.selection import Gate

from .evaluate import frozen
from .folds import BANKS, OUT, SEEDS
from .lock import CONFIG
from .regression_arms import ARMS
from .report import ADS_NAMES, LABELS, NAMES, RESOURCES, TIME
from .study_report import contrast as registered_contrast

DISCOVERY = ("aurc", "efficiency", "r100", "uu100", "cluster100", "nll", "brier", "top20")
LABEL = dict(LABELS, escape="首次越线步数", censored="未越线比例", auc500="AUC@500")
METHOD = dict(
    NAMES,
    manifold="本文方法",
    manifold_full="本文完整历史",
    manifold_mismatch="本文错配",
    hyperbo_mismatch="HyperBO 错配",
    atslg_mismatch="ATSLG 错配",
    hyperbo_full="HyperBO 完整历史",
    atslg_full="ATSLG 完整历史",
)
NAMES_ADS = dict(ADS_NAMES, ppo="PPO", dqn_continual="持续训练 DQN")
SLOTS = {p.name: f"MD-S{i}" for i, p in enumerate(BANKS, 1)}
ANCHOR = "05755dd67dbec6cf14c5da093aed877fb79da63dc682ed6b4da9f2f27057001a"
PROTOCOL = (
    "同一功能场景和逻辑场景内，历史与待测具体场景（测试用例）互斥。差值取左减右。"
    "先在任务内平均种子，再在功能场景内平均轮次或方向，最后按功能场景、ADS 逐层等权。"
    "95% 区间按 ADS 整块配对重抽 10,000 次，种子 202，单块区间未定义。"
    "胜平负按任务，容差 1e-12。受损任务与逐项差值见配套 JSON。"
    "无共同有效观测的指标省略。区间为逐项描述，未作多重检验裁决。"
    "耗时单位为秒，CPU 每进程单线程，墙钟含揭示等待，并发运行的时间不能相加。"
    "NLL、Brier、达标查询数、未越线比例、逃逸步数及成本越低越好。"
    "碰撞仅指登记压力分布下的用例。"
)
DISCOVERY_NOTE = (
    "平台 A 预算 200，平台 B 为完整 8 套 ADS、26 项任务，预算 180。"
    "配对种子 11、23、37、53、71，共同前缀 20。AURC 从第 21 次计至末次，"
    "Oracle 效率以同窗 min(t,碰撞数) 除以碰撞数的均值为分母。"
    "R_UU(100) 限于历史支撑外碰撞，簇按 1.5 倍历史支撑半径单链接，至少两例。"
    "留出预测取第 21 次查询前的快照。零分母记为未定义。Decision-Transformer 使用 DQN 示范。"
    "Huang-BO-RF、ATSLG、ScenarioFuzz 属自动驾驶文献方法，HyperBO、RGPE-Mean 为通用移植，"
    "GP50、严格无历史、合并 GP、静态和随机为工程对照。"
)


def contrast(rows, left, right, keys):
    stats = registered_contrast(rows, left, right, keys)
    for k in ("escape", "censored"):
        if k in stats:
            v = stats[k]
            v["gain"] = -v["estimate"]
            v["wtl"].reverse()
            v["harmed"] = [t for t, d in v["deltas"].items() if d > 1e-12]
            v["worst"] = max(v["deltas"], key=v["deltas"].get)
    return stats


def canonical(task):
    ads, scene, *rest = task.split("/")
    if ads == "target_linear_mpc" and scene in SLOTS:
        ads = "Route-MPC (Hist)"
    return "/".join([NAMES_ADS.get(ads, ads), SLOTS.get(scene, scene), *rest])


def table(lines, stats):
    lines.extend(
        [
            "",
            "|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|",
            "|---|---|---|---:|---:|---:|---|---|---|",
        ]
    )
    for key in dict.fromkeys(k for pair in stats.values() for k in pair):
        for pair, data in stats.items():
            if key not in data:
                continue
            left, right = (METHOD.get(k, k) for k in pair.split(" vs "))
            v = data[key]
            ci, w = v["interval"], v["worst"]
            interval = f"[{ci[0]:+.6f}, {ci[1]:+.6f}]" if ci else "—"
            lines.append(
                f"|{left}|{right}|{LABEL.get(key,key)}|{v['tasks']}/{v['pairs']}/{v['n_ads']}|"
                f"{v['ours']:.6f}|{v['reference']:.6f}|{v['estimate']:+.6f} {interval}|"
                f"{'/'.join(map(str,v['wtl']))}|{canonical(w)} {v['deltas'][w]:+.6f}|"
            )


def resources(rows):
    selected = defaultdict(list)
    for row in rows:
        for a in row.get("paid_feedback_hash", ("hyperbo", "huang_bo_rf")):
            selected[a].append(row["methods"][a])
    result = {}
    for a, values in selected.items():
        summary = dict(runs=len(values), paid=sum(v["paid"] for v in values))
        for metric in RESOURCES:
            reducer = max if metric in ("cpu_mb", "gpu_mb") else np.mean
            summary[metric] = float(reducer([v[metric] for v in values]))
        result[a] = summary
    return result


def publish(name, title, notes, rows, groups, **extra):
    peak = max(r["error"] for r in rows)
    assert 0 <= peak < 1e-12
    assert all(r["new_physical_calls"] == 0 and r["calibration"] == ANCHOR for r in rows)
    data = dict(
        rows=rows,
        groups=groups,
        max_error=peak,
        new_physical_calls=0,
        nonfinite=0,
        calibration=ANCHOR,
        bootstrap=dict(unit="ADS", draws=10000, seed=202),
        resources=resources(rows),
        **extra,
    )
    json.dumps(data, allow_nan=False)
    lines = [
        "# " + title,
        "",
        *notes,
        "",
        PROTOCOL,
        "",
        f"冻结摘要 `{ANCHOR}`。new_physical_calls = 0，nonfinite = 0，最大绝对复算误差 {peak:.6g}。",
        "",
        "## 付费回放成本",
        "",
        "按所列回执汇总，查询为合计，秒数按轨迹平均，主存与显存取进程峰值。"
        "原生实测取封存记录，历史留一回放只计等效仿真时间。各不同规模合并计时。",
        "",
        "|方法|轨迹|查询|适配 s|选例 s|墙钟 s|原生实测 s|等效仿真 s|主存 MiB|显存 MiB|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, v in data["resources"].items():
        cells = "|".join(f"{v[k]:.4f}" for k in RESOURCES)
        lines.append(f"|{METHOD.get(a,a)}|{v['runs']}|{v['paid']}|{cells}|")
    for label, stats in groups.items():
        lines.extend(["", "## " + label])
        table(lines, stats)
    text = "\n".join(lines) + "\n"
    assert all(
        s not in text
        for s in ("坐标", "target_", "md_", "_hist", "_round", "_inter", "HRT-JF", "joint")
    )
    write_json(OUT / (name + ".json.gz"), data)
    report_path(name).write_text(text, encoding="utf-8")
    print(name, len(rows), peak, flush=True)


def key(row):
    return row["scene"], row["ads"], row["seed"]


def receipt(row, arm):
    scene, ads, seed = key(row)
    rel = Path(scene) / ads / str(seed)
    extra = ads in ("coptidice", "md_idm_policy")
    folder = OUT / "paid"
    if arm in ("flat_uniform_mismatch", "online_rank_rss_mismatch"):
        return folder / "mismatch_gating" / rel / (arm + ".json.gz")
    if arm == "flat_uniform":
        return folder / ("expansion_ablations" if extra else "ablations") / rel / (arm + ".json.gz")
    if extra:
        study = "mismatch" if arm.endswith("_mismatch") else "discovery"
        return OUT / "platform_b_expansion/paid" / rel / study / (arm + ".json.gz")
    if arm.endswith("_mismatch"):
        return folder / "mismatch" / rel / (arm + ".json.gz")
    return folder / row["library"] / rel / "result.json.gz"


def crossings(weights, path, arm):
    for i, w in enumerate(weights):
        if sum(w[-2:]) > 0.5:
            return dict(escape=i, censored=0)
    # The ledger records pre-query weights. Include the post-budget update.
    data = read_json(path)
    q = data["result"]["queries"][-1]
    assert q["query"] == len(weights) and q["feedback"] == data["query_ledger"][-1]["feedback"]
    cfg = ARMS["flat_uniform"] if arm.startswith("flat_uniform") else CONFIG
    gate = Gate([1.0] * (len(q["weights"]) - 2), cfg, len(weights))
    gate.weights = torch.tensor(q["weights"], dtype=torch.double)
    p = torch.tensor(q["component_p"], dtype=torch.double)
    ll = (p if q["feedback"]["collision"] else 1 - p).log()
    if arm == "online_rank_rss_mismatch":
        ll += 0.1 * torch.tensor(q["rss_ll"], dtype=torch.double)
    gate.update(ll)
    return dict(escape=len(weights), censored=int(gate.weights[-2:].sum() <= 0.5))


def verified_rows():
    from .expansion_report import source

    assert frozen()[0] == ANCHOR
    extension = read_json(OUT / "platform_b_expansion.json.gz")
    assert extension["calibration"] == ANCHOR and extension["new_physical_calls"] == 0
    assert extension["max_error"] < 1e-12
    extra = extension["rows"]
    main = [r for r in source("evaluation.json.gz")["rows"] if r["library"] in ("A", "B")]
    discovery = {key(r): r for r in main + extra["discovery"]}
    original = source("ablations.json.gz")["rows"]
    a = {key(r): r for r in original if r["library"] in ("A", "B")}
    mismatch = source("mismatch.json.gz")["rows"] + extra["mismatch"]
    assert len(discovery) == len(mismatch) == 370 and len(a) == 340
    assert len({k[:2] for k in discovery}) == 74
    assert all((s, t, seed) in discovery for s, t, _ in discovery for seed in SEEDS)
    aligned, removed = [], []
    for row in mismatch:
        scene, ads, seed = k = key(row)
        ref = discovery[k]
        assert all(ref[j] == row[j] for j in ("initial", "digest", "calibration", "budget"))
        path = OUT / "paid/mismatch_gating" / scene / ads / str(seed) / "metrics.json.gz"
        data = read_json(path)
        assert data["subset_sha256"] == row["subset_sha256"] and data["removed"] == row["removed"]
        assert data["new_physical_calls"] == 0
        if k not in a:
            new = read_json(
                OUT / "paid/expansion_ablations" / scene / ads / str(seed) / "metrics.json.gz"
            )
            assert new["new_physical_calls"] == 0
            archived = read_json(receipt(ref, "manifold"))
            assert archived["paid_feedback_hash"] == ref["paid_feedback_hash"]["manifold"]
            trace = [q["weights"] for q in archived["result"]["queries"]]
            a[k] = dict(
                ref,
                methods=dict(new["methods"], manifold=ref["methods"]["manifold"]),
                error=max(ref["error"], new["error"]),
                weights=dict(new["weights"], manifold=trace),
                paid_feedback_hash=new["paid_feedback_hash"],
            )
        ab = a[k]
        assert ab["initial"] == ref["initial"] and ab["digest"] == ref["digest"]
        assert ab["methods"]["manifold"] == ref["methods"]["manifold"]
        if row["library"] == "A" and not row["saturated"]:
            path = OUT / "paid/expansion_ablations" / scene / ads / str(seed) / "metrics.json.gz"
            more = read_json(path)
            ab["methods"].update(more["methods"])
            ab["error"] = max(ab["error"], more["error"])
            ab["paid_feedback_hash"].update(more["paid_feedback_hash"])
        aligned.append(ab)
        methods = dict(row["methods"], **data["methods"])
        for name in ("flat_uniform", "online_rank_rss", "full_var_lq"):
            methods[name + "_full"] = ab["methods"][name]
        weights = dict(row["weights"], **data["weights"])
        for name, trace in weights.items():
            methods[name].update(crossings(trace, receipt(row, name), name))
        removed.append(
            dict(
                row,
                methods=methods,
                error=max(row["error"], data["error"]),
                weights=weights,
                paid_feedback_hash=dict(row["paid_feedback_hash"], **data["paid_feedback_hash"]),
            )
        )
    return discovery, aligned, removed


def layers(rows):
    a, b = [[r for r in rows if r["library"] == k] for k in ("A", "B")]
    low = [r for r in a if not r["saturated"]]
    groups = {"平台 A": a, "平台 B": b, "平台 A 未饱和": low, "低碰撞率合并": low + b}
    assert [(len(v) // 5, len({r["ads"] for r in v})) for v in groups.values()] == [
        (48, 12),
        (26, 8),
        (17, 9),
        (43, 17),
    ]
    return groups


def mismatch_layers(removed):
    subs = layers(removed)
    b = subs["平台 B"]
    for k, n, count, label in [("planning", 8, 3, "规划及非学习型"), ("learning", 18, 5, "学习型")]:
        selected = [r for r in b if r["removed"] == k]
        assert len(selected) == 5 * n and len({r["ads"] for r in selected}) == count
        subs["平台 B " + label] = selected
    for slot in ("MD-S1", "MD-S3"):
        selected = [r for r in subs["平台 B 学习型"] if r["slot"] == slot]
        subs[slot + " 学习型"] = selected
        subs[slot + " PPO-MD"] = [r for r in selected if r["ads"] == "md_ppo_hist"]
    return subs


def ablations():
    from .expansion_ablations import complete_straddle
    from .study_replay import roster

    complete_straddle()
    main, rows, removed = verified_rows()
    groups = {}
    for name, subset in layers(rows).items():
        arms = roster("ablations", "A" if name == "平台 A" else "B")
        groups[name] = {
            "manifold vs " + a: contrast(subset, "manifold", a, DISCOVERY) for a in arms
        }
        assert all(v["aurc"]["pairs"] == len(subset) for v in groups[name].values())
    sub = [r for r in main.values() if r["library"] == "B" and r["slot"] != "MD-S2"]
    assert len(sub) == 90
    controls = [
        "huang_bo_rf",
        "hyperbo",
        "atslg",
        "rgpe_mean",
        "scenario_fuzz",
        "gp50",
        "strict",
        "pooled",
        "static",
        "random",
    ]
    groups["平台 B 去 MD-S2"] = {
        "manifold vs " + a: contrast(sub, "manifold", a, DISCOVERY) for a in controls
    }
    batch = read_json(OUT / "paid/expansion_ablations/batch.json")
    batch["straddle"] = read_json(OUT / "paid/expansion_ablations/straddle.json")
    publish(
        "platform_b_ablations",
        "完整平台消融与去除 MD-S2 的敏感性",
        [
            DISCOVERY_NOTE,
            "",
            "消融均与冻结方法共用前缀和原生响应。随机排序没有预测快照。去除 MD-S2 后保留 18 项。",
        ],
        rows,
        groups,
        batch=batch,
        sensitivity=[
            dict(r, methods={a: r["methods"][a] for a in ["manifold", *controls]}) for r in sub
        ],
    )
    subs = mismatch_layers(removed)
    pairs = []
    for name in ("manifold", "flat_uniform", "online_rank_rss"):
        left = name + "_mismatch"
        for right in (
            "manifold_mismatch",
            "flat_uniform_mismatch",
            "online_rank_rss_mismatch",
            "full_var_lq_mismatch",
            "hyperbo_mismatch",
            "atslg_mismatch",
            "gp50",
            "strict",
            "manifold_full",
            name + "_full",
        ):
            if left != right and (right, left) not in pairs and (left, right) not in pairs:
                pairs.append((left, right))
    pairs.extend((a + "_mismatch", a + "_full") for a in ("hyperbo", "atslg", "full_var_lq"))
    groups = {
        k: {
            f"{left} vs {right}": contrast(v, left, right, (*DISCOVERY, "escape", "censored"))
            for left, right in pairs
        }
        for k, v in subs.items()
    }
    publish(
        "mismatch_gating",
        "留出同范式历史后的门控对照",
        [
            DISCOVERY_NOTE,
            "",
            "24 个子集核均直接读取封存权重。规划及非学习型留 3 个学习源，学习型留 1 个规划源。"
            "MD-S1 与 MD-S3 的 Route-MPC (Hist) 各有 1、3 个碰撞用例。"
            "逃逸取纯目标权重首次严格超过 0.5 时的已付费次数，含初值与最后一次更新，未越线截至预算末。"
            "与完整历史相比同时改变了离线训练集，门控净效应只比较同一子集内的干预。",
        ],
        removed,
        groups,
        batch=batch,
    )


def regression_table():
    from .regression_recent import CACHE

    assert frozen()[0] == ANCHOR
    rows = read_json(CACHE / "metrics.json.gz")
    positive = [r for r in rows if r["methods"]["manifold"]["new"]]
    assert len(rows) == 18 and len(positive) == 15
    keys = [
        "q90",
        "q50",
        "reach90",
        "reach50",
        "auc500",
        "hits100",
        "new100",
        "paid",
        *TIME,
        *RESOURCES,
    ]
    groups = {
        name: {
            "manifold vs " + a: contrast(v, "manifold", a, keys)
            for a in ("hyperbo", "huang_bo_rf", "sdc_scissor", "spectre", "detour", "birchler")
        }
        for name, v in [("真实换权", rows), ("确有新增碰撞", positive)]
    }
    batch = read_json(CACHE / "batch.json")
    publish(
        "regression_recent",
        "真实换权后的回归复测",
        [
            "PPO 12 项、持续训练 DQN 4 项、SAC 2 项。各轮使用封存的同一 20 例前缀与种子 81001，"
            "最早在 500 次且达到 90% 召回后停止，未达阈值右删失。新增命中由评估端对前代真值计分。"
            "HyperBO 仅在对应历史档案上训练 100 步，设计不同时分别计算独立似然后求和。"
            "Huang-BO-RF 每步以已付费反馈重拟合 100 棵树。其余四项为公开离线回归对照。",
            "",
            "每项在七臂最短完成时间内计累计命中（hits）和已完成查询（completed）。"
            "measured 使用封存实测执行秒数，其余按每例 0.5、5、15、30 秒计。"
            "均含适配与选例，排除离线训练。原有方法沿用封存计时，进程负载有别。"
            "仅三个 ADS 块，重采样区间不支持跨谱系泛化。",
        ],
        rows,
        groups,
        batch=batch,
    )
