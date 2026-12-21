"""Paired fixed-suite timing and ledger checks for the lazy low-rank fit."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.low_rate.matrix import paid
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback, read_json, sha256_file, write_json
from testing_methods.manifold_transfer import scaling, selection

from . import regression_scaling as prior
from . import regression_recent as recent
from .banks import archived
from .evaluate import frozen
from .folds import OUT
from .ledger import SuiteLedger, costs
from .robustness_reports import matrix, publish, record
from .statistics import endpoints, prediction
from .study_replay import verify

ARM = "lazy_nystrom"
CACHE = OUT / "paid/lazy_nystrom_scaling"
FITS = ("manifold", "lazy_stride", "nystrom_laplace", ARM)
ARMS = (*FITS, *recent.ARMS, "sdc_scissor", "spectre", "detour", "birchler")
KEYS = ["q90", "q50", "auc500", "hits100", "new100", "censored", "paid",
        "adaptation_s", "selection_s", "wall_s", "cpu_mb", "nll",
        *["hits_" + k for k in prior.WINDOWS]]
NOTES = ("Huang-BO-RF（IEEE T-ITS 2025）与 ATSLG（IEEE T-ITS 2022）属自动驾驶文献，"
         "HyperBO（JMLR 2024）为通用移植，Standardized Pooled GP 属工程对照。")
TIMING = ("共同窗取各臂累计适配、选例和执行时间的最早终点。measured 使用逐例执行墙钟，"
          "其余用假定每例秒数。受控串行计时每次只运行一条，主存为采样峰值 MiB。"
          "倍数为冻结墙钟均值除以各臂均值。删失为未达到 90% 召回，达标查询数只计有效配对。")


def public_inputs(task, arm, seed, initial):
    if arm in FITS:
        args = dict(x=task["x"], base=task["base"], sources=task["sources"], initial=initial,
                    budget=len(task["cases"]), cfg=frozen()[1])
        if arm == "manifold":
            return selection.select, args
        return scaling.select, dict(args, arm=arm)
    if arm in recent.ARMS:
        args = dict(x=task["x"], initial=initial, budget=len(task["cases"]), seed=seed, method=arm)
        if arm == "hyperbo":
            args["prior"] = task["hyperbo"]
        return recent.select, args
    from .metadrive_replay import rank
    return rank, dict(candidates=task["cases"], domain=task["domain"], method=arm,
                      initial_indices=initial, history=None if arm == "birchler" else task["history"])


def execute(task, arm, seed, initial, path):
    cases = task["cases"]
    positions = {c.scenario_id: i for i, c in enumerate(cases)}
    channel = "strict" if arm in (*recent.ARMS, "spectre") else "binary"

    def reveal(case):
        return paid(case, task["rows"][positions[case.scenario_id]], channel)

    ledger = SuiteLedger(cases, reveal, int(task["labels"].sum()))
    selector, args = public_inputs(task, arm, seed, initial)
    spec = dict(inputs=task["inputs"], seed=seed, initial=initial, method=arm,
                calibration=frozen()[0], code=sha256_file(Path(scaling.__file__)))
    if not path.exists():
        result = run_isolated(selector, args, ledger, signal_evaluator_stop=True)
        records = compact_feedback(ledger.records)
        result["queries"] = compact_feedback(result["queries"])
        write_json(path, dict(specification=spec, result=result, query_ledger=records,
                              paid_feedback_hash=paid_feedback_hash(records), new_physical_calls=0))
    data = read_json(path)
    ledger.budget = len(data["query_ledger"])
    result = verify(data, ledger, initial, spec)
    print(task["ads"], task["scene"], task["version"], seed, arm, ledger.budget,
          result["resources"]["wall_s"], flush=True)
    return result


def new_path(task, serial):
    return (CACHE / ("serial" if serial else "parallel") / task["scene"] /
            task["ads"] / task["version"] / (ARM + ".json.gz"))


def run(task, serial=False):
    return execute(task, ARM, 81001, task["prefix"], new_path(task, serial))


def measure(row, task, results):
    times, curves = {}, {}
    methods = row["methods"]
    anchor = results["manifold"]
    for a, r in results.items():
        idx = r["selected_indices"]
        v, err = endpoints(idx, task["labels"], None, task["previous"])
        assert len(idx) == min(len(task["cases"]), max(500, v["q90"] or len(task["cases"])))
        if a in FITS:
            assert r["snapshot"] == anchor["snapshot"]
            for q, ref in zip(r["queries"][:201], anchor["queries"][:201], strict=True):
                assert all(q[k] == ref[k] for k in ref if k not in ("feedback", "selection_s", "adaptation_s"))
            err = max(err, prior.audit_scores(r, task, frozen()[1]))
        if "snapshot" in r:
            snap = r["snapshot"]
            p = np.zeros(len(task["labels"]))
            p[snap["indices"]] = snap["probabilities"]
            v.update(prediction(p, snap["indices"], task["labels"]))
        row["error"] = max(row["error"], err)
        resources, times[a] = costs(r, task["durations"])
        methods[a] = dict(v, **resources, censored=1 - v["reach90"])
        if a == ARM:
            methods[a].update(refresh=r["refresh"], surprise=r["surprise"])
        curves[a] = task["labels"][idx].cumsum()
    for key in prior.WINDOWS:
        finish = {a: np.cumsum(t[:, 0] + t[:, 1] + (t[:, 2] if key == "measured" else float(key)))
                  for a, t in times.items()}
        window = min(f[-1] for f in finish.values())
        for a, f in finish.items():
            count = int(np.searchsorted(f, window, side="right"))
            methods[a]["window_" + key] = float(window)
            methods[a]["completed_" + key] = count
            methods[a]["hits_" + key] = int(curves[a][count - 1]) if count else 0
    row.update(initial=anchor["selected_indices"][:20], exact_decisions=201)
    return row


def collect(task, refs, serial=False):
    row = record(task, 81001)
    folder = Path(task["scene"]) / task["ads"] / task["version"]
    cache = prior.CACHE / ("serial" if serial else "parallel") / folder
    paths = {a: cache / (a + ".json.gz") for a in FITS[:-1]}
    if not serial:
        paths.update({k: v for k, v in task["receipts"].items() if k != "joint"})
        paths["manifold"] = OUT / "paid/regression" / folder / "81001/result.json.gz"
        paths.update({a: recent.directory(task) / (a + ".json.gz") for a in recent.ARMS})
    paths[ARM] = new_path(task, serial)
    results = {a: archived(path, task["cases"], task["labels"], task["prefix"], {})
               for a, path in paths.items()}
    row["receipts"] = {a: sha256_file(p) for a, p in paths.items()}
    measure(row, task, results)
    ref, = [r for r in refs if all(r[k] == row[k] for k in ("ads", "scene", "version", "digest"))]
    for a, v in row["methods"].items():
        if a != ARM:
            assert all(v[k] == ref["methods"][a][k] for k in KEYS if not k.startswith("hits_") and k != "nll")
    return row


def timing_lines(regular, bench, serial):
    lines = [TIMING, "", "|后端|全体倍数|串行倍数|", "|---|---:|---:|"]
    for a in FITS[1:]:
        stats = [g[a + " vs manifold"]["wall_s"] for g in (regular, bench)]
        lines.append("|" + a + "|" + "|".join(f'{s["reference"]/s["ours"]:.4f}' for s in stats) + "|")
    lines.extend(["", "|受控任务|臂|查询|适配 s|选例 s|墙钟 s|峰值 MiB|",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for r in serial:
        for a, v in r["methods"].items():
            lines.append(f'|{r["ads"]}/{r["scene"]}/{r["version"]}|{a}|{v["paid"]}|'
                         f'{v["adaptation_s"]:.4f}|{v["selection_s"]:.4f}|{v["wall_s"]:.4f}|{v["cpu_mb"]:.2f}|')
    return lines


def report(tasks):
    refs = read_json(OUT / "regression_scaling.json.gz")
    rows = [collect(t, refs["rows"]) for t in tasks]
    serial = [collect(t, refs["controlled"], True) for t in prior.representatives(tasks)]
    new = [r for r in rows if r["methods"]["manifold"]["new"]]
    assert len(new) == 15 and all(set(r["methods"]) == set(ARMS) for r in rows)
    pairs = [(ARM, a) for a in ARMS if a != ARM]
    speed = [(a, "manifold") for a in FITS[1:]]
    full = matrix(rows, pairs + speed, KEYS)
    bench = matrix(serial, speed, KEYS)
    groups = {"真实换权 18 项": full, "有新增碰撞 15 项": matrix(new, pairs, ["new100"]),
              "三条受控轨迹": bench}
    h = full[ARM + " vs hyperbo"]
    lines = [NOTES, "", "平台 A 三个 ADS 块，种子 81001。按 max(500, Q90) 停止，上限为候选池耗尽。"
             "前 201 次决策逐项对照冻结路径，快照、选例、权重、分支矩和分数一致。"
             "观测数超过 200 后使用秩 160 的对角修正近似，200 起每百步重选主元。"
             "第 201 步、每五步、低于 0.2 的意外命中或权重恢复至 0.001 时全量刷新活跃分支，其余步秩一更新。",
             "", "全体采用原始回执计时与本轮 12 路并行计时，负载有差异。受控任务沿用各族冻结查询最少的一项，"
             "旧臂沿用已封存同任务单线程计时。NLL 在共同前缀以外的全池计算，无预测的排序臂留空。",
             "", f'相对 HyperBO 墙钟差 {h["wall_s"]["estimate"]:+.4f} 秒。共同窗命中差依次为 '
             + "、".join(f'{k} {h["hits_"+k]["estimate"]:+.4f}' for k in prior.WINDOWS) + "。",
             "", *timing_lines(full, bench, serial)]
    publish("lazy_nystrom_scaling", "惰性低秩推断的真实换权回放", lines, rows, groups,
            controlled=serial, workers=12)



def main():
    initialize_worker()
    tasks = recent.prepare()
    refs = read_json(OUT / "regression_recent.json.gz")["rows"]
    for task in tasks:
        ref, = [r for r in refs if all(r[k] == task[k] for k in ("ads", "scene", "version", "digest"))]
        assert ref["initial"] == task["prefix"] and task["seeds"] == [ref["seed"]] == [81001]
        task["anchor"] = ref["methods"]
    for task in prior.representatives(tasks):
        run(task, True)
    with ThreadPoolExecutor(12) as pool:
        for result in pool.map(run, tasks):
            del result
    report(tasks)


if __name__ == "__main__":
    main()
