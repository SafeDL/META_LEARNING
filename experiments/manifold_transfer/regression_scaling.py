"""Fixed-suite evaluator. The only stop signal comes from SuiteLedger."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.low_rate.matrix import paid
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback, read_json, sha256_file, write_json
from testing_methods.history_transfer.joint_likelihood import MarginScale
from testing_methods.manifold_transfer import selection

from . import regression_recent as recent
from .banks import archived
from .evaluate import frozen
from .folds import OUT
from .ledger import SuiteLedger, costs
from .statistics import endpoints
from .study_replay import verify

CACHE = OUT / "paid/regression_scaling"
ARMS = ("lazy_stride", "nystrom_laplace", "nystrom_rank_rss")


def prepare():
    from experiments.comparisons.regression.matrix import scene_tasks

    tasks = recent.prepare()
    refs = read_json(OUT / "regression_recent.json.gz")["rows"]
    for task in tasks:
        key = task["ads"], task["scene"]
        (ref,) = [
            r
            for r in refs
            if r["digest"] == task["digest"]
            and (r["ads"], r["scene"], r["version"]) == (*key, task["version"])
        ]
        assert ref["initial"] == task["prefix"] and task["seeds"] == [ref["seed"]] == [
            81001
        ]
        spec = next(scene_tasks(*key))[-1]
        task["scale"] = MarginScale(**spec["margin_scale"])
        task["anchor"] = ref["methods"]
    return tasks


def run(task, arm, controlled=False):
    from testing_methods.manifold_transfer import scaling

    (seed,) = task["seeds"]
    cases, prefix = task["cases"], task["prefix"]
    positions = {c.scenario_id: i for i, c in enumerate(cases)}
    channel = "strict" if arm == "nystrom_rank_rss" else "binary"

    def reveal(case):
        return paid(case, task["rows"][positions[case.scenario_id]], channel)

    root = CACHE / ("serial" if controlled else "parallel")
    path = root / task["scene"] / task["ads"] / task["version"] / (arm + ".json.gz")
    ledger = SuiteLedger(cases, reveal, int(task["labels"].sum()))
    digest, cfg = frozen()
    spec = dict(
        inputs=task["inputs"],
        seed=seed,
        initial=prefix,
        method=arm,
        calibration=digest,
        code=sha256_file(Path(scaling.__file__)),
    )
    public = dict(
        x=task["x"],
        base=task["base"],
        sources=task["sources"],
        initial=prefix,
        budget=len(cases),
        cfg=cfg,
    )
    selector = selection.select
    if arm != "manifold":
        selector = scaling.select
        public.update(arm=arm, scale=task["scale"])
    if not path.exists():
        result = run_isolated(selector, public, ledger, signal_evaluator_stop=True)
        records = compact_feedback(ledger.records)
        result["queries"] = compact_feedback(result["queries"])
        write_json(
            path,
            dict(
                specification=spec,
                result=result,
                query_ledger=records,
                paid_feedback_hash=paid_feedback_hash(records),
                new_physical_calls=0,
            ),
        )
    data = read_json(path)
    ledger.budget = len(data["query_ledger"])
    result = verify(data, ledger, prefix, spec)
    values, err = endpoints(
        result["selected_indices"], task["labels"], None, task["previous"]
    )
    assert len(result["queries"]) == max(500, values["q90"] or len(cases))
    ref = (
        OUT
        / "paid/regression"
        / task["scene"]
        / task["ads"]
        / task["version"]
        / str(seed)
    )
    anchor = read_json(ref / "result.json.gz")["result"]
    assert result["snapshot"] == anchor["snapshot"]
    for a, b in zip(result["queries"][:201], anchor["queries"][:201], strict=True):
        assert all(
            a[k] == b[k]
            for k in b
            if k not in ("feedback", "selection_s", "adaptation_s")
        ), a["query"]
    if controlled and arm == "manifold":
        assert result["selected_indices"] == anchor["selected_indices"]
    print(
        task["ads"],
        task["scene"],
        task["version"],
        arm,
        values["q90"],
        result["resources"]["wall_s"],
        flush=True,
    )
    return data


def representatives(tasks):
    for family in ("ppo", "dqn_continual", "continuous_sac"):
        yield min(
            (t for t in tasks if t["ads"] == family),
            key=lambda t: t["anchor"]["manifold"]["paid"],
        )


def execute(tasks):
    start = perf_counter()
    for task in representatives(tasks):
        for arm in (*ARMS, "manifold"):
            run(task, arm, True)
    print("serial", perf_counter() - start, flush=True)
    with ThreadPoolExecutor(16) as pool:
        jobs = [pool.submit(run, t, a) for t in tasks for a in ARMS]
        for job in as_completed(jobs):
            job.result()
    print("complete", perf_counter() - start, flush=True)


def audit_scores(result, task, cfg):
    from scipy.special import expit, ndtri, softmax

    from testing_methods.common.classification import NODES, WEIGHTS

    from .study_audit import error

    qs = result["queries"]
    order = result["selected_indices"]

    def col(key):
        return np.array([q[key] for q in qs])

    w, m, v, p = map(col, ("weights", "component_mean", "component_var", "component_p"))
    y = task["labels"][order]
    assert np.array_equal(col("hits"), y.cumsum() - y)
    raw = expit(m[..., None] + np.sqrt(2 * v.clip(1e-12))[..., None] * NODES)
    ll = np.log(np.where(y[:, None], p, 1 - p))
    peak = 0.0
    if "rss_ll" in qs[-1]:
        obs = task["scale"].transform(
            [q["feedback"]["safety"]["rss_margin"] for q in qs]
        )
        for i, q in enumerate(qs[200:], 200):
            z = ndtri(
                ((obs[:i] < obs[i]).sum() + 0.5 * (obs[: i + 1] == obs[i]).sum())
                / (i + 1)
            )
            rss = -0.5 * (
                np.log(2 * np.pi * np.array(q["rank_var"]))
                + (z - np.array(q["z_pred"])) ** 2 / q["rank_var"]
            )
            peak = max(peak, error(rss - q["rss_ll"], z - q["z_target"]))
            ll[i] += 0.1 * rss
    mass = np.array(task["sources"]["weights"])
    prior = np.r_[0.5 * mass / mass.sum(), 0.25, 0.25]
    updated = 0.98 * softmax(np.log(w) + ll, axis=1) + 0.02 * prior
    center = (w * m).sum(1)
    dis = (w * (m - center[:, None]) ** 2).sum(1)
    residual = v.copy()
    residual[:, :-2] -= task["sources"]["blocks"][:, order, 0, 0].T.clip(0)
    bonus = cfg.kappa * np.sqrt(np.maximum(0, 500 - np.arange(1, len(qs) + 1)) / 480)
    bonus[:20] = 0.0
    scores = center + bonus * np.sqrt((w * residual.clip(0)).sum(1) + dis)
    return max(
        peak,
        error(
            np.vstack([prior, updated[:-1]]) - w,
            (raw @ WEIGHTS).clip(1e-15, 1 - 1e-15) - p,
            (w * p).sum(1) - col("probability"),
            center - col("center"),
            dis - col("dis"),
            (w * v).sum(1) - col("within"),
            scores - col("score"),
        ),
    )


WINDOWS = ("measured", "0.5", "1", "5", "15", "30")


def measure(task, serial=False):
    from .robustness_reports import record

    (seed,) = task["seeds"]
    row = record(task, seed)
    methods, times, curves = row["methods"], {}, {}
    results = {}
    if not serial:
        folder = (
            OUT
            / "paid/regression"
            / task["scene"]
            / task["ads"]
            / task["version"]
            / str(seed)
        )
        paths = dict(task["receipts"], manifold=folder / "result.json.gz")
        paths.update(
            {a: recent.directory(task) / (a + ".json.gz") for a in recent.ARMS}
        )
        for a, path in paths.items():
            if a != "joint":
                results[a] = archived(
                    path, task["cases"], task["labels"], task["prefix"], {}
                )
                row["receipts"][a] = sha256_file(path)
    for arm in (*ARMS, "manifold") if serial else ARMS:
        data = run(task, arm, serial)
        row["receipts"][arm] = data["paid_feedback_hash"]
        result = results[arm] = data["result"]
        row["error"] = max(row["error"], audit_scores(result, task, frozen()[1]))
    for a, r in results.items():
        idx = r["selected_indices"]
        v, err = endpoints(idx, task["labels"], None, task["previous"])
        row["error"] = max(row["error"], err)
        resources, times[a] = costs(r, task["durations"])
        methods[a] = dict(v, **resources, censored=1 - v["reach90"])
        curves[a] = task["labels"][idx].cumsum()
        if a in task["anchor"]:
            assert all(v[k] == task["anchor"][a][k] for k in v)
    for key in WINDOWS:
        finish = {
            a: np.cumsum(
                t[:, 0] + t[:, 1] + (t[:, 2] if key == "measured" else float(key))
            )
            for a, t in times.items()
        }
        window = min(f[-1] for f in finish.values())
        for a, f in finish.items():
            count = int(np.searchsorted(f, window, side="right"))
            methods[a]["window_" + key] = float(window)
            methods[a]["completed_" + key] = count
            methods[a]["hits_" + key] = int(curves[a][count - 1]) if count else 0
    row.update(initial=task["prefix"], exact_decisions=201)
    return row


def report(tasks):
    from .robustness_reports import matrix, publish

    rows = [measure(t) for t in tasks]
    serial = [measure(t, True) for t in representatives(tasks)]
    new = [r for r in rows if r["methods"]["manifold"]["new"]]
    assert len(new) == 15
    controls = sorted(set(rows[0]["methods"]) - set(ARMS))
    assert len(controls) == 7
    pairs = [(a, b) for a in ARMS for b in controls]
    pairs.append((ARMS[-1], ARMS[1]))
    keys = [
        "q90",
        "q50",
        "auc500",
        "hits100",
        "new100",
        "censored",
        "paid",
        "adaptation_s",
        "selection_s",
        "wall_s",
        "cpu_mb",
        *["hits_" + k for k in WINDOWS],
    ]
    groups = {
        "换权 18 项 / 3 块": matrix(rows, pairs, keys),
        "有新增碰撞 15 项": matrix(
            new, pairs, ["new100", "hits100", "q90", "censored"]
        ),
        "受控串行计时": matrix(serial, [(a, "manifold") for a in ARMS], keys),
    }
    lines = [
        "18 项沿用登记种子 81001，PPO 12、持续训练 DQN 4、SAC 2。每条轨迹至少查询 500 次且达到 90% 召回才停止，耗尽仍未达标记右删失。只有 3 个 ADS 块。",
        "",
        "N≤200 直接调用冻结拟合、预测和采集，逐条比对前 201 次选例、分支矩、概率、权重、分数及预测快照，相同。之后核参数固定。"
        "Nyström 在第 200 个观测的核上选 160 个主元，此后每百步重选，补足残差对角并加 1e−5。权重低于 0.001 的分支每十步更新。"
        "秩门控用截至本次的观测及逐次先验预测计算并列中秩正态分数，方差只累积过去残差，首次用于第 201 条反馈后的门控，系数 0.1。"
        "因此不可能改善 new@100。lazy_stride 在 N=201、N 为 5 的倍数、上次命中且预测概率小于 0.2 或失活分支恢复时重解，失活阈值 0.001，其余执行单站点秩一更新。",
        "",
        "共同窗取所有参比臂适配、选例和执行累计时间的最小终点。measured 为封存原生秒数，其余为假定每例秒数。"
        "完整矩阵沿用既有方法原计时，负载不同。受控计时每族取冻结付费数最少的一条，逐臂单独启动，含查询等待，主存按 10 ms 采样。倍数为冻结墙钟均值除以干预臂均值。",
        "",
        "|后端|全体倍数|串行倍数|相对 HyperBO 的非负固定窗（秒）|",
        "|---|---:|---:|---|",
    ]
    for a in ARMS:
        stats, bench = [
            g[a + " vs manifold"]["wall_s"]
            for g in (groups["换权 18 项 / 3 块"], groups["受控串行计时"])
        ]
        wins = [
            k
            for k in WINDOWS[1:]
            if groups["换权 18 项 / 3 块"][a + " vs hyperbo"]["hits_" + k]["estimate"]
            >= 0
        ]
        lines.append(
            f'|{a}|{stats["reference"]/stats["ours"]:.3f}|{bench["reference"]/bench["ours"]:.3f}|{", ".join(wins) or "未观察到"}|'
        )
    lines += [
        "",
        "仅判断离散时间窗，命中差无需单调，不外推连续拐点。",
        "",
        "|受控任务|臂|查询|适配 s|选例 s|墙钟 s|峰值 MiB|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in serial:
        for a, v in r["methods"].items():
            lines.append(
                f'|{r["ads"]}/{r["scene"]}/{r["version"]}|{a}|{v["paid"]}|{v["adaptation_s"]:.4f}|{v["selection_s"]:.4f}|{v["wall_s"]:.4f}|{v["cpu_mb"]:.2f}|'
            )
    publish(
        "regression_scaling",
        "真实换权后的长预算推断",
        lines,
        rows,
        groups,
        controlled=serial,
    )


if __name__ == "__main__":
    initialize_worker()
    inputs = prepare()
    execute(inputs)
    report(inputs)
