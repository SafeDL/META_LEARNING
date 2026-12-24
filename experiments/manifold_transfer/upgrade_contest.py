"""Audited, history-only comparison of gates, search rules and their combination."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit, softmax

from experiments.initialization import initial_indices
from experiments.low_rate.scoring import support
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback, read_json, sha256_file, write_json
from testing_methods.common.classification import NODES, WEIGHTS, torch_moments
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer.joint_learning import load
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources
from testing_methods.manifold_transfer import ablations, search, selection

from .antihijack import HISTORY_ROOTS, INPUTS
from .antihijack_report import strata
from .calibrate import HISTORY, cluster_recall, clusters, seconds
from .folds import FORMAL_SCENARIOS, OUT, SEEDS, WORKERS, jobs
from .ledger import audit, costs, fixed_metrics
from .lock import CONFIG
from .paired_reports import ANCHOR, DISCOVERY, publish
from .reports import report_path
from .statistics import endpoints
from .study_audit import error, intervention
from .study_replay import Transport, batch, verify
from .study_report import contrast

ROOT = Path.cwd().resolve()
CACHE = OUT / "paid/upgrade_contest"
NAME = "upgrade_contest"
ALLOWED = {
    *INPUTS,
    OUT / "antihijack.json.gz",
    OUT / "calibration_frozen.json",
    OUT / "calibration_frozen.sha256",
}
DEFAULT = "reducible_lq"
SINGLES = (DEFAULT, "prob_ucb", "full_var_lq", "latent_greedy", *search.GATES, *search.SEARCHES)
METRICS = (*DISCOVERY, "wall_s", "selection_s", "adaptation_s")


def history_only(event, args):
    if event != "open" or isinstance(args[0], int):
        return
    name = os.fsdecode(args[0])
    if "results" not in name.lower() and Path(name).is_absolute():
        return
    path = Path(name).resolve()
    if not path.is_relative_to(ROOT / "results"):
        return
    path = path.relative_to(ROOT)
    if path == report_path("upgrade_contest") or path.is_relative_to(CACHE) or (
        path.parent == OUT
        and path.name
        in {"upgrade_contest.json.gz", "upgrade_contest.json.tmp"}
    ):
        return
    if args[1] in ("r", "rb") and (
        path in ALLOWED or any(path.is_relative_to(p) for p in HISTORY_ROOTS)
    ):
        return
    raise PermissionError(path)


def inputs(name, public, scale):
    if name in (DEFAULT, "latent_greedy", "full_var_lq"):
        cfg = {
            "latent_greedy": replace(CONFIG, acquisition="greedy", kappa=0.0),
            "full_var_lq": replace(CONFIG, acquisition="latent_quantile"),
        }.get(name, CONFIG)
        return selection.select, dict(public, cfg=cfg), False
    if name in ("prob_ucb", "online_rank_rss"):
        rank = name == "online_rank_rss"
        return (
            ablations.select,
            dict(public, cfg=CONFIG, arm=name, scale=scale if rank else None),
            rank,
        )
    parts = name.split("+")
    rule = parts[0] if parts[0] in search.GATES else "binary"
    method = parts[-1] if parts[-1] in search.SEARCHES else DEFAULT
    rank = rule == "online_rank_rss"
    return (
        search.select,
        dict(public, cfg=CONFIG, rule=rule, search=method, scale=scale if rank else None),
        rank,
    )


def candidate_audit(result, public):
    queries = result["queries"]
    rule, method = public["rule"], public["search"]

    def col(k):
        return np.asarray([q[k] for q in queries])

    w, mu, var, p = map(col, ("weights", "component_mean", "component_var", "component_p"))
    y = np.array([q["feedback"]["collision"] for q in queries])
    assert np.array_equal(y.cumsum() - y, col("hits"))
    prior = np.r_[np.full(w.shape[1] - 2, 0.5 / (w.shape[1] - 2)), 0.25, 0.25]
    ll = np.log(np.where(y[:, None], p, 1 - p))
    checks = []
    if rule == "sparse_shrink":
        src = public["sources"]
        v = src["blocks"][:, :, 0, 0].clip(0) + np.exp(2 * float(public["base"].log_scale))
        z = src["means"][:, :, 0, None] + np.sqrt(2 * v[..., None]) * NODES
        mass = (expit(z) @ WEIGHTS).clip(1e-15, 1 - 1e-15).sum(1)
        gamma = mass / (1 + mass)
        checks.append(gamma - np.array(result["gamma"]))
        hist = ll[~y, :-2]
        ref = ll[~y, -2, None]
        ll[~y, :-2] = hist - np.maximum(hist - ref, 0) * (1 - gamma)
    elif rule == "bounded_zero_gate":
        ll[~y, :-2] = np.minimum(ll[~y, :-2], ll[~y, -2:].max(1, keepdims=True))
    elif rule == "online_rank_rss":
        ll += 0.1 * col("rss_ll")
    eta = CONFIG.k / min(200, len(y))
    post = (1 - eta) * softmax(np.log(w) + ll, axis=1) + eta * prior
    center = (w * mu).sum(1)
    dis = (w * (mu - center[:, None]) ** 2).sum(1)
    prob = expit(mu[..., None] + np.sqrt(2 * var.clip(1e-12))[..., None] * NODES) @ WEIGHTS
    checks.extend(
        [
            np.vstack([prior, post[:-1]]) - w,
            w.sum(1) - 1,
            center - col("center"),
            prob - p,
            (w * p).sum(1) - col("probability"),
            dis - col("dis"),
            (w * var).sum(1) - col("within"),
        ]
    )
    residual = var.copy()
    residual[:, :-2] -= public["sources"]["blocks"][:, result["selected_indices"], 0, 0].T.clip(0)
    step = np.arange(1, len(y) + 1)
    bonus = CONFIG.kappa * np.sqrt((len(y) - step) / (len(y) - 20))
    base = center + bonus * np.sqrt(dis + (w * residual.clip(0)).sum(1))
    base[:20] = center[:20]
    if rule == "online_rank_rss":
        # Reuse the independent rank and margin audit with its own acquisition projection.
        proxy = dict(result, queries=[dict(q, score=s) for q, s in zip(queries, base, strict=True)])
        checks.append(intervention(proxy, dict(public, arm=rule)))
    if method == DEFAULT:
        checks.append(base - col("score"))
    else:
        checks.append(center[:20] - col("score")[:20])
        remaining = np.ones(len(public["x"]), dtype=bool)
        remaining[result["selected_indices"][:20]] = False
        for i, q in enumerate(queries[20:], 20):
            prob = q["probability"]
            if method == "gp_ids":
                # The nonlinear ratio magnifies last-bit differences between dot
                # and matrix-vector reductions. Reproduce the actual column layout.
                j = int(remaining[: q["index"]].sum())
                shape = (len(w[i]), int(remaining.sum()))
                m = torch.zeros(shape, dtype=torch.double)
                v = torch.zeros_like(m)
                m[:, j] = torch.from_numpy(mu[i])
                v[:, j] = torch.from_numpy(var[i])
                matrix = torch_moments(m, v)[0].clamp(search.EPS, 1 - search.EPS)
                decision_p = float((torch.from_numpy(w[i]) @ matrix)[j])
                checks.append(decision_p - prob)
                prob = decision_p
            remaining[q["index"]] = False
            value = prob
            if not q["greedy"]:
                change = q["negative"] + prob * (q["positive"] - q["negative"]) - q["baseline"]
                if method == "ens_mixture":
                    value += change
                elif method == "risk_epig":
                    value = -change
                else:
                    info = max(q["branch"], 0) + max(-change, 0) + search.EPS
                    gap = q["upper"] - prob
                    value = -(gap * gap) / info
            checks.append(q["score"] - value)
    assert all(np.isfinite(a).all() for a in checks)
    return error(*checks)


def trial(fold, task, seed, names, offset):
    path = CACHE / fold["id"] / str(seed)
    initial = initial_indices(len(task["cases"]), 20, seed)
    public = dict(
        x=task["x"],
        base=task["base"],
        sources=task["sources"],
        initial=initial,
        budget=task["budget"],
    )
    calls = {a: inputs(a, public, task["scale"]) for a in names}
    files = {a: path / (a + ".json.gz") for a in names}
    specs = {
        a: dict(
            arm=a,
            seed=seed,
            initial=initial,
            kernel=fold["kernel"],
            fold=fold["id"],
            settings=ANCHOR,
            shortlist=search.SHORTLIST,
        )
        for a in names
    }
    missing = [a for a in names if not files[a].exists()]
    if missing:
        offset %= len(missing)
        missing = missing[offset:] + missing[:offset]
        transport = Transport(task, task["budget"], [calls[a] for a in missing])
        output = run_isolated(batch, dict(calls=[calls[a][:2] for a in missing]), transport)
        for a, r, ledger in zip(missing, output["rows"], transport.ledgers, strict=True):
            records = compact_feedback(ledger.records)
            r["queries"] = compact_feedback(r["queries"])
            write_json(
                files[a],
                dict(
                    specification=specs[a],
                    result=r,
                    query_ledger=records,
                    paid_feedback_hash=paid_feedback_hash(records),
                    new_physical_calls=0,
                ),
            )
    ledgers = Transport(task, task["budget"], calls.values()).ledgers
    methods, hashes = {}, {}
    y = task["labels"]
    for a, ledger in zip(names, ledgers, strict=True):
        data = read_json(files[a])
        r = verify(data, ledger, initial, specs[a])
        hashes[a] = data["paid_feedback_hash"]
        selector, args, _ = calls[a]
        if selector is selection.select:
            err = audit(r, data["query_ledger"], task["cases"], ledger.execute, args)
        elif selector is ablations.select:
            err = intervention(r, args)
        else:
            err = candidate_audit(r, args)
        idx = r["selected_indices"]
        values, peak = endpoints(idx, y, task["outside"])
        values.update(fixed_metrics(r, initial, y))
        values.update(
            costs(r, task["durations"])[0],
            cluster100=cluster_recall(task["groups"], idx),
            error=max(peak, err),
        )
        if a in (DEFAULT, "latent_greedy", "full_var_lq"):
            reference = {"latent_greedy": "greedy_sym", "full_var_lq": "d_sym_k4"}.get(a, a)
            file = "contest.json.gz" if a == "full_var_lq" else "antihijack.json.gz"
            archived = read_json(HISTORY / fold["id"] / str(seed) / file)[reference]
            assert idx == archived["indices"] and archived["snapshot"] == r["snapshot"]
            assert archived["labels"] == y[idx].tolist()
            ref = fold["seeds"][SEEDS.index(seed)][reference]
            for k in set(values) - {"cpu_mb", "selection_s", "adaptation_s", "wall_s", "error"}:
                assert values[k] == ref[k], (k, values[k], ref[k])
        methods[a] = values
    return dict(
        ads=fold["held"],
        scene=fold["scene"],
        version=str(fold["direction"]),
        seed=seed,
        fold=fold["id"],
        methods=methods,
        paid_feedback_hash=hashes,
        new_physical_calls=0,
        error=max(v["error"] for v in methods.values()),
        calibration=ANCHOR,
    )


def prepare(folds):
    for scene, _, direction, train, held in jobs():
        fid = f"{scene}/{held.source_id}/{direction}"
        fold = folds[fid]
        folder = HISTORY / fid
        assert fold["kernel"] == sha256_file(folder / "target_kernel.pt")
        assert read_json(folder / "training.json")["validation"] == [
            c.scenario_id for c in held.scenarios
        ]
        base, meta = load(folder / "target_kernel.pt")
        assert meta["history_fingerprints"] == archive_fingerprints(train)
        assert held.source_id not in meta["history_fingerprints"]
        scale = MarginScale(**meta["margin_scale"])
        sources = build_sources(base, train, held.scenarios, scale)
        hx = np.concatenate([a.x[a.collision] for a in train])
        info, masks = support(hx, held.x, held.collision)
        groups = clusters(held.x, held.collision, info["radius"])
        assert (info["radius"], len(groups), int(held.collision.sum())) == (
            fold["radius"],
            fold["clusters"],
            fold["total"],
        )
        rows = [
            dict(collision=bool(y), rss=float(m), wall_s=0.0)
            for y, m in zip(held.collision, held.continuous_margin, strict=True)
        ]
        yield fold, dict(
            x=held.x,
            cases=held.scenarios,
            rows=rows,
            scale=scale,
            labels=held.collision,
            budget=200 if scene in FORMAL_SCENARIOS else 180,
            base=base,
            sources=sources,
            groups=groups,
            outside=masks["1.0"],
            durations=seconds(scene, held),
        )


def stage(inputs_by_fold, names):
    start = perf_counter()
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = [
            pool.submit(trial, fold, task, seed, names, i * len(SEEDS) + j)
            for i, (fold, task) in enumerate(inputs_by_fold)
            for j, seed in enumerate(SEEDS)
        ]
        for n, job in enumerate(as_completed(pending), 1):
            job.result()
            if n % 10 == 0:
                print(names[0], n, perf_counter() - start, flush=True)
    assert len(pending) == 480
    return [j.result() for j in pending]


def subsets(rows, folds):
    groups = strata(list(folds.values()))
    result = {"全库 96 折": rows}
    for name in ("全部 M≥3", "A M≥3", "B M≥3", "B-Covered", "B-Mismatched"):
        ids = {f["id"] for f in groups[name]}
        result[name] = [r for r in rows if r["fold"] in ids]
    result["极稀疏 M≤20"] = [r for r in rows if folds[r["fold"]]["total"] <= 20]
    return result


def winner(group, names):
    # Equal-weight mean gain in the three bounded discovery endpoints.
    scores = {}
    for name in names:
        stats = contrast(group, name, DEFAULT, ("cluster100", "uu100", "aurc"))
        scores[name] = sum(v["estimate"] for v in stats.values()) / 3
    return max(scores, key=scores.get), scores


def main():
    from .evaluate import frozen

    initialize_worker()
    assert frozen()[0] == ANCHOR
    start = perf_counter()
    folds = {f["id"]: f for f in read_json(OUT / "antihijack.json.gz")["folds"]}
    assert len(folds) == 96
    prepared = list(prepare(folds))
    rows = stage(prepared, SINGLES)
    valid = subsets(rows, folds)["全部 M≥3"]
    gate, g = winner(valid, search.GATES)
    method, s = winner(valid, search.SEARCHES)
    combinations = list(
        dict.fromkeys([gate + "+" + method, "online_rank_rss+" + method, gate + "+ens_mixture"])
    )[:2]
    if len(combinations) == 1:
        combinations.append(gate + "+risk_epig")
    selection_record = dict(
        gates=g, searches=s, combinations=combinations, criteria=["cluster100", "uu100", "aurc"]
    )
    singles = {name: contrast(valid, name, DEFAULT, METRICS) for name in SINGLES[1:]}
    write_json(CACHE / "single_factors.json.gz", dict(selection=selection_record, stats=singles))
    for row, extra in zip(rows, stage(prepared, combinations), strict=True):
        assert (row["fold"], row["seed"]) == (extra["fold"], extra["seed"])
        row["methods"].update(extra["methods"])
        row["paid_feedback_hash"].update(extra["paid_feedback_hash"])
        row["error"] = max(row["error"], extra["error"])
    batch_path = CACHE / "batch.json"
    if not batch_path.exists():
        write_json(batch_path, dict(wall_s=perf_counter() - start, workers=WORKERS))
    assert frozen()[0] == ANCHOR
    report(rows, folds, selection_record, read_json(batch_path))


def nugget_error():
    rng = np.random.default_rng(202)
    x = rng.normal(size=(12, 5))
    k = x @ x.T
    observed = k[:5, :5] + np.eye(5)
    residual = k[5:, 5:] - k[5:, :5] @ np.linalg.solve(observed, k[:5, 5:])
    noisy = k.copy()
    noisy[5:, 5:] += np.diag(rng.uniform(0, 10, 7))
    adjusted = noisy[5:, 5:] - noisy[5:, :5] @ np.linalg.solve(observed, noisy[:5, 5:])
    return error((residual - adjusted)[~np.eye(7, dtype=bool)])


def report(rows, folds, record, batch_info):
    pairs = [(name, DEFAULT) for name in (*SINGLES[1:], *record["combinations"])]
    pairs += [(a, "prob_ucb") for a in (*search.SEARCHES, *record["combinations"])]
    for name in record["combinations"]:
        gate, method = name.split("+")
        pairs.extend([(name, gate), (name, method)])
    groups = {}
    for label, subset in subsets(rows, folds).items():
        stats = {a + " vs " + b: contrast(subset, a, b, METRICS) for a, b in pairs}
        for name in record["combinations"]:
            gate, method = name.split("+")
            interactions = []
            for r in subset:
                arms = r["methods"]

                def diff(a, b):
                    return {
                        k: arms[a][k] - arms[b][k]
                        for k in METRICS
                        if k in arms[a] and arms[a][k] is not None and arms[b][k] is not None
                    }

                interactions.append(
                    dict(r, methods={"combined": diff(name, gate), "single": diff(method, DEFAULT)})
                )
            stats[name + " 增量 vs " + method + " 增量"] = contrast(
                interactions, "combined", "single", METRICS
            )
        groups[label] = stats
    runs = [v for r in rows for v in r["methods"].values()]
    assert len(runs) == 5760
    residual = nugget_error()
    notes = [
        "历史留一 96 折，每折同时排除留出 ADS 与验证具体场景。所有评估及选择进程仅开放历史输入。"
        "5 个共同种子为 11、23、37、53、71，前缀 20，A 预算 200，B 预算 180。"
        "M 为折内碰撞数。零碰撞折保留绝对命中，比例未定义。B-Covered 留出学习型，"
        "B-Mismatched 留出 Route-MPC (Hist)，后者仅一块。对 480 条冻结轨迹逐一核对顺序、"
        "标签、整份前缀外快照和冻结读数，漂移为 0。潜均值贪心与完整方差另对照 960 条历史轨迹。",
        "",
        f"共 {len(runs)} 条轨迹、{sum(x['paid'] for x in runs)} 次付费查询，"
        f"本次汇总与续跑墙钟 {batch_info['wall_s']:.2f} 秒。每槽单线程，轮换首臂。"
        "AURC 从第 21 步起计，支撑外召回和 1.5 倍支撑半径单链接簇覆盖沿用历史协议。"
        "表中 ADS 等权，区别于原终验的折等权汇总，逐折冻结读数不变。",
        "",
        "## 单因素与正交选择",
        "",
        "在 91 个 M≥3 折上，按簇召回、支撑外召回与 AURC 相对冻结臂的等权平均增益选各类首名。"
        "组合只在汇总单因素后运行。增量行左侧为组合减门控，右侧为搜索减冻结，两者之差为交互。"
        "选择与评价共用历史折，区间为探索性描述。",
        "",
        *[
            f"- {a} 的综合增益为 {v:+.6f}"
            for a, v in {**record["gates"], **record["searches"]}.items()
        ],
        "- 联合验证包括 " + "、".join(record["combinations"]),
        "",
        "## 门控与一步前瞻",
        "",
        "稀疏收缩按源先验期望碰撞总数 m 取 m/(m+1)，只缩小零标签时相对共享纯目标的优势。"
        "零标签封顶取两个纯目标对数似然的较大值。二者对命中均使用完整伯努利似然。"
        "因果秩复用逐步裕度预测与前缀中秩，碰撞 GP 保持单通道。",
        "",
        "设 D 为已付费点，U 为未测点。固定当前 Laplace 曲率 W，条件协方差为 "
        "K_UU + diag(v_U) − K_UD (K_DD + diag(v_D) + W⁻¹)⁻¹ K_DU。"
        f"两个不同未测点之间 diag(v_U) 的贡献为零，独立数值复核误差 {residual:.3g}。"
        "这不意味着整体预测对块金不敏感。新观测的自方差 s² 含块金，且门控概率也依赖它。"
        "对新点二次展开，令 w=p(1−p)，由 Woodbury 公式得到均值增量 k(y−p)/(1+w s²)，"
        "方差减少 w k²/(1+w s²)。此处固定旧站点，精确对应一次局部二次更新，"
        "重新收敛的非线性 Laplace 后验可与它有差异。",
        "",
        f"候选最多 {search.SHORTLIST} 个，一半取最高混合风险，另一半取互斥的最大概率标准差。"
        "当前风险、最终查询概率和门控用精确 Gauss-Hermite 积分。"
        "两种假设反馈分别执行伯努利贝叶斯更新与 Fixed-Share，未来概率采用"
        " σ(μ/√(1+πs²/8)) 的变化量加当前精确概率，限于概率范围。"
        "组合中的秩门控仅在真实付费反馈后加入裕度似然。",
        "",
        "ENS 把余下 H−1 次查询近似为一次批量选择。对每种假设反馈，将剔除当前点的前 H−1 项"
        "概率总和减去同池原总和，按当前命中概率求期望后加即时概率。H 从 min(T,500) 减已付费数。"
        "纯 EPIG 按剩余点当前风险归一化加权，计算边际熵减期望条件熵，近似值可能为负。"
        "IDS 采用最高的概率均值加一个标准差（上限 1）减当前概率为遗憾，"
        "最小化遗憾平方除以非负分支互信息、截零 EPIG 和 1e−15 之和。终步均为概率贪心。",
    ]
    publish(
        NAME,
        "历史留一门控与主动搜索竞选",
        notes,
        rows,
        groups,
        selection=record,
        frozen_drift=0,
        nugget_error=residual,
        batch=batch_info,
    )


if __name__ in ("__main__", "__mp_main__"):
    sys.addaudithook(history_only)

if __name__ == "__main__":
    main()
