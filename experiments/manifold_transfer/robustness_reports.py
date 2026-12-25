"""Task-paired, equally weighted ADS summaries with independent arithmetic checks."""

import json
from collections import defaultdict
from functools import lru_cache
from statistics import fmean

import numpy as np

from experiments.manifold_transfer.reports import report_path
from experiments.storage import read_json, write_json

from .evaluate import frozen
from .folds import OUT
from .paired_reports import ANCHOR, NAMES_ADS, PROTOCOL, SLOTS, table
from .statistics import LOWER

KEYS = ("aurc", "r100", "cluster100", "nll")
BASE = ("manifold", "hyperbo", "huang_bo_rf", "atslg", "gp50", "strict")
NOTES = (
    "共同前缀 20。自动驾驶文献方法包括 Huang-BO-RF、ATSLG、ScenarioFuzz、SDC-Scissor、"
    "SPECTRE、DETOUR 和 Birchler。HyperBO、RGPE-Mean 和 Paired-system active evaluation "
    "属于通用方法的领域移植。GP50、严格无历史、合并 GP、纯目标联合反馈、静态和随机为工程对照。"
    "本文方法的各干预臂为机理消融。"
)
FIXED = (
    "平台 A 预算 200，平台 B8 预算 180。配对种子 11、23、37、53、71。"
    "AURC 从第 21 次至预算末。每个固定预算完整执行，未达 90% 的比例记作 censored。"
    "无碰撞或无合格簇时对应召回未定义，保留空值。簇沿用原始物理输入和封存半径。"
    "NLL 用第 21 次选例前的快照，在封存固定预测留出集上计算。"
)
FORBIDDEN = ("坐标", "target_", "md_", "_hist", "_round", "_inter", '"joint"')


def record(task, seed):
    return dict(
        library=task["library"],
        ads=NAMES_ADS[task["ads"]],
        scene=SLOTS.get(task["scene"], task["scene"]),
        seed=seed,
        version=task["version"],
        digest=task["digest"],
        methods={},
        error=0.0,
        new_physical_calls=0,
        receipts={},
    )


@lru_cache(None)
def draws(n):
    return np.random.default_rng(202).integers(n, size=(10000, n))


def paired(rows, left, right, key):
    tasks = defaultdict(list)
    for r in rows:
        a, b = [r["methods"].get(m, {}).get(key) for m in (left, right)]
        if a is not None and b is not None:
            tasks[r["ads"], r["scene"], r["version"]].append((a, b, a - b))
    if not tasks:
        return None
    cells = defaultdict(list)
    delta = {}
    for (ads, scene, version), pairs in sorted(tasks.items()):
        data = [fmean(x) for x in zip(*pairs)]
        cells[ads, scene].append(data)
        delta["/".join(filter(None, (ads, scene, version)))] = data[-1]
    blocks = defaultdict(list)
    for (ads, _), values in cells.items():
        blocks[ads].append([fmean(x) for x in zip(*values)])
    z = np.array([[fmean(x) for x in zip(*v)] for v in blocks.values()])
    n = len(z)
    idx = draws(n)
    interval = (
        np.quantile(z[:, 2][idx].mean(1), [0.025, 0.975]).tolist() if n > 1 else None
    )
    direction = -1 if key in LOWER or key in ("censored", "slot_s") else 1
    wins = sum(direction * v > 1e-12 for v in delta.values())
    losses = sum(direction * v < -1e-12 for v in delta.values())
    return dict(
        ours=fmean(z[:, 0]),
        reference=fmean(z[:, 1]),
        estimate=fmean(z[:, 2]),
        interval=interval,
        n_ads=n,
        tasks=len(tasks),
        pairs=sum(map(len, tasks.values())),
        wtl=[wins, len(tasks) - wins - losses, losses],
        worst=min(delta, key=lambda k: direction * delta[k]),
        deltas=delta,
        blocks=dict(zip(blocks, z[:, 2].tolist())),
        missing=len(rows) - sum(map(len, tasks.values())),
    )


def matrix(rows, pairs, keys):
    out = {}
    for left, right in pairs:
        values = {k: v for k in keys if (v := paired(rows, left, right, k))}
        if values:
            out[left + " vs " + right] = values
    return out


def audit_pairs(groups):
    peak = 0.0
    for group in groups.values():
        for stats in group.values():
            for v in stats.values():
                cells = defaultdict(list)
                for name, d in v["deltas"].items():
                    cells[tuple(name.split("/")[:2])].append(d)
                blocks = defaultdict(list)
                for (ads, _), entries in cells.items():
                    blocks[ads].append(np.mean(entries))
                values = np.array([np.mean(x) for x in blocks.values()])
                peak = max(
                    peak,
                    abs(float(values.mean()) - v["estimate"]),
                    float(np.max(abs(values - list(v["blocks"].values())))),
                )
                if v["interval"]:
                    distribution = values[draws(len(values))].mean(axis=1)
                    peak = max(
                        peak,
                        float(
                            max(
                                abs(
                                    np.percentile(distribution, [2.5, 97.5])
                                    - v["interval"]
                                )
                            )
                        ),
                    )
    return peak


def publish(name, title, lines, rows, groups, **details):
    assert frozen()[0] == ANCHOR
    peak = max(audit_pairs(groups), max(r["error"] for r in rows))
    assert peak < 1e-12 and not any(r["new_physical_calls"] for r in rows)
    data = dict(
        calibration=ANCHOR,
        nonfinite=0,
        new_physical_calls=0,
        max_error=peak,
        bootstrap=dict(unit="ADS", draws=10000, seed=202),
        rows=rows,
        groups=groups,
        **details,
    )
    body = [
        "# " + title,
        "",
        NOTES,
        "",
        PROTOCOL,
        "",
        *lines,
        "",
        f"冻结摘要 `{ANCHOR}`。new_physical_calls = 0，nonfinite = 0，最大复算误差 {peak:.6g}。",
    ]
    for label, group in groups.items():
        body.extend(["", "## " + label])
        table(body, group)
    md = "\n".join(body) + "\n"
    raw = json.dumps(data, allow_nan=False, ensure_ascii=False)
    for token in FORBIDDEN:
        assert token not in md and token not in raw, token
    path = OUT / (name + ".json.gz")
    if name == "naturalistic_exposure" and path.exists():
        # These receipts also independently identify the original discovery runs.
        original = read_json(path)
        assert original["calibration"] == ANCHOR and original["groups"] == groups
        print(name, "paired outcomes verified. Original receipt references preserved.")
        return
    write_json(path, data)
    report_path(name).write_text(md, encoding="utf8")
    assert read_json(OUT / (name + ".json.gz")) == data
    print(name, len(rows), peak, flush=True)
