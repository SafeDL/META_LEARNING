"""Offline-only change proxy calibration and stopped, metered revision replay."""

import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit

from experiments.costs import measure_resources
from experiments.initialization import initial_indices
from experiments.manifold_transfer.reports import report_path
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback, read_json, sha256_file, write_json
from testing_methods.common.classification import torch_moments
from testing_methods.manifold_transfer import scaling, selection

from . import upgrade_contest as history
from .evaluate import frozen
from .folds import OUT, SEEDS
from .ledger import SuiteLedger, audit, fixed_metrics
from .lock import CONFIG
from .paired_reports import ANCHOR, canonical
from .statistics import endpoints
from .study_replay import Transport, batch, verify

CACHE = OUT / "paid/regression_novelty"
GRID = (0., .25, .50, 1., 2.)
WORKERS = 14


def previous_mean(sources, proxy):
    means = np.asarray(sources["means"])[:, :, 0]
    if proxy:
        return np.average(means, axis=0, weights=sources["weights"])
    return means[-1]


def change_aware_lq(cfg, t, budget, w, mean, var, extra, previous, gamma, t0):
    moments = selection.decompose(w[:, None], mean, var)
    baseline = selection.acquire(cfg, t, budget, w[:, None], var, moments, extra, t0=t0)
    end = min(budget, 500)
    if not gamma or t <= t0 or t >= end:
        return baseline
    lam = math.sqrt((end - t) / (end - t0))
    pure = (w[-2:, None] * mean[-2:]).sum(0) / w[-2:].sum()
    reducible = torch.cat(((var[:-2] - extra).clamp_min(0), var[-2:]))
    sigma = ((w[:, None] * reducible).sum(0) + moments[2]).sqrt()
    return baseline + gamma * lam * (1 - previous.sigmoid()) * (sigma + (pure - previous).relu())


@measure_resources
def select(oracle, x, base, sources, initial, budget, cfg, gamma, proxy):
    torch.set_num_threads(1)
    model = selection.Model(base, x, sources)
    gate = selection.Gate(sources["weights"], cfg, budget)
    prev = torch.as_tensor(previous_mean(sources, proxy), dtype=torch.double)
    remaining = torch.ones(len(x), dtype=torch.bool)
    paid, labels, queries = [], [], []
    t0 = len(initial)
    backend = None
    for t in range(1, budget + 1):
        start = perf_counter()
        if len(paid) == scaling.LIMIT + 1:
            with torch.no_grad():
                backend = scaling.LongFit(model, paid, True)
        w = gate.weights
        state = scaling.fit(model, paid, labels, t0, backend, w, queries[-1] if queries else None)
        ready = perf_counter()
        ix = torch.tensor([initial[t-1]]) if t <= t0 else remaining.nonzero().flatten()
        if backend is None:
            mean, var = model.predict(ix, paid, state)
        else:
            mean, var = backend.mu[:, ix], backend.var[:, ix]
        center, within, dis = selection.decompose(w[:, None], mean, var)
        if t == t0 + 1:
            probability = w @ torch_moments(mean, var)[0].clamp(1e-15, 1-1e-15)
            snapshot = dict(indices=ix.tolist(), probabilities=probability.tolist())
        score = change_aware_lq(cfg, t, budget, w, mean, var, model.extra[:, ix], prev[ix], gamma, t0)
        assert torch.isfinite(score).all()
        j = int(score.argmax())
        i = int(ix[j])
        p = torch_moments(mean[:, j], var[:, j])[0].clamp(1e-15, 1-1e-15)
        q = dict(query=t, index=i, probability=float(w @ p), hits=sum(labels),
                 center=float(center[j]), within=float(within[j]), dis=float(dis[j]),
                 score=float(score[j]), weights=w.tolist(), component_p=p.tolist(),
                 component_mean=mean[:, j].tolist(), component_var=var[:, j].tolist())
        q["selection_s"] = perf_counter() - ready
        f = oracle.query(i, purpose="initial" if t <= t0 else "target")
        update = perf_counter()
        gate.update((p if f.collision else 1-p).log())
        remaining[i] = False
        paid.append(i)
        labels.append(f.collision)
        q.update(adaptation_s=ready-start+(perf_counter()-update), feedback=f.to_dict())
        queries.append(q)
        if oracle.stopped:
            break
    return dict(queries=queries, selected_indices=paid, snapshot=snapshot)


def check(result, records, ledger, args):
    order, q = result["selected_indices"], result["queries"]
    w, m, v = [np.array([r[k] for r in q]) for k in ("weights", "component_mean", "component_var")]
    src = args["sources"]
    prev = previous_mean(src, args["proxy"])[order]
    pure = (w[:, -2:] * m[:, -2:]).sum(1) / w[:, -2:].sum(1)
    residual = v.copy()
    residual[:, :-2] -= np.maximum(0, src["blocks"][:, order, 0, 0].T)
    sigma = np.sqrt((w * (residual.clip(0) + (m - (w*m).sum(1)[:, None])**2)).sum(1))
    t0, end = len(args["initial"]), min(500, args["budget"])
    t = np.arange(1, len(q)+1)
    lam = np.sqrt(np.maximum(0, end-t) / (end-t0)) * (t > t0)
    bonus = args["gamma"] * lam * expit(-prev) * (sigma + np.maximum(0, pure-prev))
    corrected = [dict(a, score=a["score"] - float(b)) for a, b in zip(q, bonus, strict=True)]
    return audit(dict(result, queries=corrected), records, ledger.candidates, ledger.execute, args)


def receipt(spec, result, ledger):
    records = compact_feedback(ledger.records)
    result["queries"] = compact_feedback(result["queries"])
    return dict(specification=spec, result=result, query_ledger=records,
                paid_feedback_hash=paid_feedback_hash(records), new_physical_calls=0)


def trial(fold, task):
    path = CACHE / "proxy" / fold["id"] / "replay.json.gz"
    calls, specs = [], []
    for seed in SEEDS:
        initial = initial_indices(len(task["cases"]), 20, seed)
        for g in GRID:
            args = dict(x=task["x"], base=task["base"], sources=task["sources"], initial=initial,
                        budget=task["budget"], cfg=CONFIG, gamma=g, proxy=True)
            calls.append((select, args, False))
            specs.append(dict(kernel=fold["kernel"], seed=seed, gamma=g, initial=initial, calibration=ANCHOR))
    transport = Transport(task, task["budget"], calls)
    if not path.exists():
        result = run_isolated(batch, dict(calls=[c[:2] for c in calls]), transport)
        write_json(path, [receipt(*item) for item in zip(specs, result["rows"], transport.ledgers, strict=True)])
    rows = []
    for spec, data, ledger, (_, args, _) in zip(specs, read_json(path), transport.ledgers, calls, strict=True):
        initial, seed = spec["initial"], spec["seed"]
        r = verify(data, ledger, initial, spec)
        err = check(r, data["query_ledger"], ledger, args)
        vals, peak = endpoints(r["selected_indices"], task["labels"], task["outside"])
        vals.update(fixed_metrics(r, initial, task["labels"]))
        if spec["gamma"] == 0:
            ref = read_json(history.HISTORY / fold["id"] / str(seed) / "antihijack.json.gz")["reducible_lq"]
            assert ref["indices"] == r["selected_indices"] and ref["snapshot"] == r["snapshot"]
            assert ref["labels"] == task["labels"][r["selected_indices"]].tolist()
            expected = fold["seeds"][SEEDS.index(seed)]["reducible_lq"]
            assert all(vals[k] == expected[k] for k in ("nll", "brier", "aurc", "uu100"))
            rows.append(dict(ads=fold["held"], scene=fold["scene"], version=str(fold["direction"]),
                             seed=seed, methods={}, hashes={}, error=0.))
        assert r["snapshot"] == ref["snapshot"]
        key = str(spec["gamma"])
        rows[-1]["methods"][key] = vals
        rows[-1]["hashes"][key] = data["paid_feedback_hash"]
        rows[-1]["error"] = max(rows[-1]["error"], peak, err)
    return rows


def calibrate():
    initialize_worker()
    history.CACHE = CACHE / "proxy"
    sys.addaudithook(history.history_only)
    assert frozen()[0] == ANCHOR
    folds = {f["id"]: f for f in read_json(OUT / "antihijack.json.gz")["folds"]}
    assert len(folds) == 96
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(trial, *pair) for pair in history.prepare(folds)]
        for n, job in enumerate(as_completed(futures), 1):
            job.result()
            print("checked", n, flush=True)
    rows = [r for job in futures for r in job.result()]
    write_json(CACHE / "proxy/rows.json.gz", rows)


NAME = "change_aware_lq"
CONTROLS = ("manifold", "hyperbo", "huang_bo_rf", "sdc_scissor", "lazy_stride")
METRICS = ("new50", "new100", "hits100", "q90", "censored", "auc500", "nll", "brier")


def choose(curve):
    valid = [g for g in GRID if curve[g]["loss"] <= .015]
    if valid == [0.]:
        return min(GRID[1:], key=lambda g: (curve[g]["loss"], g))
    return max(valid, key=lambda g: (curve[g]["uu100"], -curve[g]["loss"], -g))


def verify_zero():
    """Compare all disclosed predictions, gates and scores with the unmodified selector."""
    ignored = {"selection_s", "adaptation_s"}
    count = 0
    for path in (CACHE / "proxy").rglob("replay.json.gz"):
        folder = OUT / "paid/upgrade_contest" / path.parent.relative_to(CACHE / "proxy")
        for saved in read_json(path)[::len(GRID)]:
            spec = saved["specification"]
            assert spec["gamma"] == 0
            ref = read_json(folder / str(spec["seed"]) / "reducible_lq.json.gz")
            for data in (ref, saved):
                assert data["paid_feedback_hash"] == paid_feedback_hash(data["query_ledger"])
            for a, b in zip(ref["query_ledger"], saved["query_ledger"], strict=True):
                assert a.keys() == b.keys() and all(a[k] == b[k] for k in a.keys() - {"wall_s"})
            for a, b in zip(saved["result"]["queries"], ref["result"]["queries"], strict=True):
                assert a.keys() == b.keys() and all(a[k] == b[k] for k in a.keys() - ignored)
                count += 1
    assert count == 5 * (64 * 200 + 32 * 180)
    return count


def freeze_gamma():
    from .robustness_reports import audit_pairs, matrix
    rows = read_json(CACHE / "proxy/rows.json.gz")
    assert len(rows) == 480
    for r in rows:
        r["ads"], r["scene"] = canonical(f'{r["ads"]}/{r["scene"]}').split("/")
    keys = ("aurc", "uu100", "nll", "brier")
    stats = matrix(rows, [(str(g), "0.0") for g in GRID], keys)
    curve = {}
    for g in GRID:
        data = stats[str(g) + " vs 0.0"]
        assert all(data[k]["estimate"] == 0 for k in ("nll", "brier"))
        curve[g] = dict(aurc=data["aurc"]["ours"], uu100=data["uu100"]["ours"],
                        loss=-data["aurc"]["estimate"])
    winner = choose(curve)
    assert max(audit_pairs({"proxy": stats}), max(r["error"] for r in rows)) < 1e-12
    path = CACHE / "proxy/gamma.json"
    record = dict(gamma=winner, curve={str(k): v for k, v in curve.items()}, zero_checks=verify_zero(),
                  evidence=sha256_file(CACHE / "proxy/rows.json.gz"), calibration=ANCHOR)
    if not path.exists():
        write_json(path, record)
    assert read_json(path) == record
    print("frozen gamma", record, flush=True)
    return winner, rows, stats


def highway():
    from experiments.comparisons.regression import matrix
    from experiments.comparisons.regression.fixed_inputs import VERSION_DIRECTORIES, VERSIONS
    from experiments.scenarios import features
    from testing_methods.common.response import shared_domain
    from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources

    refs = read_json(OUT / "regression_recent.json.gz")["rows"]
    for ads, scene in sorted({(r["ads"], r["scene"]) for r in refs}):
        for _, _, version, root, reg, cases, sources, kernel, base, spec in matrix.scene_tasks(ads, scene):
            match = [r for r in refs if (ads, scene, version) == (r["ads"], r["scene"], r["version"])]
            if not match:
                continue
            ref, = match
            prev = VERSIONS[VERSIONS.index(version)-1]
            assert reg["checkpoints"][prev]["sha256"] != reg["checkpoints"][version]["sha256"]
            assert sources[-1].source_id in (("h0", "parent") if version == "R0" else
                                             (f"paid_policy_{int(version[1:])}",))
            path = root / "truth" / VERSION_DIRECTORIES[version] / "sealed.json"
            assert ref["digest"] == sha256_file(path) and ref["seed"] == 81001
            assert ref["initial"] == reg["initial_indices"]
            truth = read_json(path)
            rows = [dict(collision=q["collision"], wall_s=q["execution_s"]) for q in truth["feedback"]]
            assert [q["scenario_id"] for q in truth["feedback"]] == [c.scenario_id for c in cases]
            yield dict(platform="A", ads=ads, scene=scene, version=version, cases=cases,
                       base=base, sources=build_sources(base, sources, cases, MarginScale(**spec["margin_scale"])),
                       x=features(cases, domain=shared_domain(sources)), digest=ref["digest"], rows=rows,
                       labels=np.array([r["collision"] for r in rows]), initial=ref["initial"],
                       old_path=root / "truth" / VERSION_DIRECTORIES[prev] / "sealed.json",
                       kernel=sha256_file(kernel), seconds=ref["methods"]["manifold"]["wall_s"])


def drive():
    from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources

    from . import metadrive_replay as md

    record = read_json(md.ROOT / "admission_audit.json")
    protocol = read_json(md.ROOT / "protocol.json")
    assert not record["stop"] and sha256_file(md.ROOT / "protocol.json") == record["protocol"]
    for item in record["rows"]:
        if not item["admitted"]:
            continue
        a, s, v = (item[k] for k in ("ads", "scene", "version"))
        task = dict(platform="B", ads=a, scene=s, version=v, weights=protocol["weights"][a],
                    hashes={k: b["sha256"] for k, b in record["banks"].items()})
        domain, cases, archives = md.public_history(task)
        assert archives[-1].source_id == "v" + v[1:]
        kernel = md.ROOT / "models" / s / a / "kernel.pt"
        assert sha256_file(kernel) == read_json(kernel.with_suffix(".json"))["sha256"]
        base, meta = md.load(kernel)
        sources = build_sources(base, archives, cases, MarginScale(**meta["margin_scale"]))
        index = int(v[1:]) + 1
        rows = md.read_bank(task, index, "target")
        yield dict(task, base=base, sources=sources, x=domain.features(cases), cases=cases,
                   rows=rows, labels=np.array([r["collision"] for r in rows]),
                   digest=task["hashes"][f"{s}/{a}/v{index}/target"], kernel=sha256_file(kernel))


def revision(task, seed, gamma):
    from experiments.low_rate.matrix import paid

    cases = task["cases"]
    ids = {c.scenario_id: i for i, c in enumerate(cases)}
    initial = task.get("initial", initial_indices(len(cases), 20, seed))
    args = dict(x=task["x"], base=task["base"], sources=task["sources"], initial=initial,
                budget=len(cases), cfg=CONFIG, gamma=gamma, proxy=False)
    ledger = SuiteLedger(cases, lambda c: paid(c, task["rows"][ids[c.scenario_id]], "binary"),
                         int(task["labels"].sum()))
    folder = Path(task["scene"]) / task["ads"] / task["version"]
    path = CACHE / task["platform"] / folder / str(seed) / "result.json.gz"
    spec = dict(digest=task["digest"], seed=seed, initial=initial, gamma=gamma, calibration=ANCHOR,
                kernel=task["kernel"], sources=task["sources"]["names"])
    if not path.exists():
        r = run_isolated(select, args, ledger, signal_evaluator_stop=True)
        write_json(path, receipt(spec, r, ledger))
    data = read_json(path)
    ledger.budget = len(data["query_ledger"])
    result = verify(data, ledger, initial, spec)
    err = check(result, data["query_ledger"], ledger, args)
    print("verified", folder, seed, ledger.budget, err, flush=True)
    return task, seed, initial, path, err


def references(task, seed):
    from experiments.comparisons.regression.matrix import OUT as fixed
    from experiments.protocol import ROOT
    from experiments.source_registration import maintained_path

    from . import metadrive_replay as md
    from .regression_recent import directory
    from .regression_scaling import CACHE as scale

    if task["platform"] == "B":
        return {a: md.path_for(task, seed, a, False) for a in CONTROLS}
    key = Path(task["scene"]) / task["ads"] / task["version"]
    ref, = [r for r in read_json(fixed / "paired_results.json")["rows"]
            if (r["policy"], r["scene"], r["version"]) == (task["ads"], task["scene"], task["version"])]
    sdc = ref["receipts"]["sdc_scissor"]
    paths = dict(manifold=OUT / "paid/regression" / key / str(seed) / "result.json.gz",
                 lazy_stride=scale / "parallel" / key / "lazy_stride.json.gz",
                 sdc_scissor=ROOT / maintained_path(sdc["path"]))
    assert sha256_file(paths["sdc_scissor"]) == sdc["sha256"]
    paths.update({a: directory(task) / (a + ".json.gz") for a in ("hyperbo", "huang_bo_rf")})
    return paths


def score(task, seed, initial, path, err):
    """Evaluator only. Called after the final selector process has terminated."""
    from . import metadrive_replay as md
    from .banks import archived
    from .paired_reports import NAMES_ADS

    if task["platform"] == "A":
        old = read_json(task["old_path"])["feedback"]
        assert [q["scenario_id"] for q in old] == [c.scenario_id for c in task["cases"]]
    else:
        old = md.read_bank(task, int(task["version"][1:]), "target")
    previous = np.array([r["collision"] for r in old])
    y = task["labels"]
    new = y & ~previous
    methods, hashes = {}, {}
    for a, p in {**references(task, seed), NAME: path}.items():
        hashes[a] = sha256_file(p)
        result = archived(p, task["cases"], y, initial, {})
        idx = result["selected_indices"]
        vals, peak = endpoints(idx, y, None, previous)
        assert len(idx) == min(len(y), max(500, vals["q90"] or len(y)))
        assert vals["new100"] == int(new[idx[:100]].sum())
        vals.update(new50=int(new[idx[:50]].sum()), censored=int(vals["q90"] is None))
        if a == "manifold":
            snapshot = result["snapshot"]
        if a in (NAME, "lazy_stride"):
            assert result["snapshot"] == snapshot
        if a == "lazy_stride":
            same_backend = result
        if a == NAME and read_json(path)["specification"]["gamma"] == 0:
            assert idx == same_backend["selected_indices"]
            for q, ref in zip(result["queries"], same_backend["queries"], strict=True):
                assert all(q[k] == ref[k] for k in ref.keys() - {"adaptation_s", "selection_s"})
        if "snapshot" in result:
            vals.update(fixed_metrics(result, initial, y))
        methods[a] = vals
        err = max(err, peak)
    assert all(methods[NAME][k] == methods["manifold"][k] for k in ("nll", "brier"))
    return dict(ads=NAMES_ADS.get(task["ads"], task["ads"]), scene=task["scene"], version=task["version"],
                seed=seed, methods=methods, receipts=hashes, error=err, new_physical_calls=0,
                library=task["platform"], initial=initial, digest=task["digest"])


def replay():
    initialize_worker()
    assert frozen()[0] == ANCHOR
    gamma, proxy, stats = freeze_gamma()
    tasks = sorted(highway(), key=lambda t: -t["seconds"])
    assert len(tasks) == 18
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(revision, t, 81001, gamma) for t in tasks]
        jobs.extend(pool.submit(revision, t, s, gamma) for t in drive() for s in SEEDS)
        assert len(jobs) == 108
        for job in as_completed(jobs):
            job.result()
    rows = [score(*j.result()) for j in jobs]
    report(rows, gamma, proxy, stats)



def report(rows, gamma, proxy, stats):
    import json

    from .paired_reports import PROTOCOL, table
    from .robustness_reports import NOTES, audit_pairs, matrix

    groups = {"历史留一池": stats}
    lines = [
        "Huang-BO-RF（IEEE T-ITS 2025）、ATSLG（IEEE T-ITS 2022）和 SDC-Scissor 属自动驾驶文献方法，"
        "HyperBO（JMLR 2024）为通用方法移植。Standardized Pooled GP 属工程对照。",
        "",
        "## 定标与隔离",
        "",
        "以独立训练档案的源权重加权潜均值代理前版。96 折含零分母折，逐指标剔除未定义值。"
        "AURC 从第 21 次至历史预算末（A 为 200，B 为 180）。支撑外召回使用封存的历史碰撞半径。"
        "γ 为零的 480 条路径逐例对照冻结索引、反馈、分支矩、门控、分数和预测快照，五档的固定前缀 NLL、Brier 差均为零。",
        "",
        "|γ|AURC|损失 pp|支撑外召回@100|有效折|",
        "|---:|---:|---:|---:|---:|",
    ]
    for g in GRID:
        a, u = (stats[str(g)+" vs 0.0"][k] for k in ("aurc", "uu100"))
        lines.append(f'|{g}|{a["ours"]:.6f}|{-100*a["estimate"]:.6f}|{u["ours"]:.6f}|{u["tasks"]}|')
    lines += [
        "",
        f"在损失不超过 1.5 pp 的档中最大化支撑外召回，同分取损失较小再取 γ 较小者。"
        f"正值全超限则取损失最小的正值。锁定 γ = {gamma}。",
        "",
        "真实换权采用紧邻前版独立历史档案的潜均值 m，纯目标均值 u=(w₁μ₁+w₂μ₂)/(w₁+w₂)，"
        "下标依次为共享核和原始核的纯目标分支。令 σ 为扣除历史不可约方差后的分支内方差与分支间方差之和的平方根。"
        "第 t 次决策的分数为混合均值 + 0.5λσ + γλ(1−sigmoid(m))(σ+max(0,u−m))，"
        "λ=√(max(500−t,0)/480)，历史定标将 500 换为实际预算。前 20 次固定。"
        "前版测试池标签只由评估器在选例结束后读取。纯排序法没有概率快照，NLL、Brier 留空。",
        "",
        "平台 A 种子 81001，平台 B 及历史池种子 11、23、37、53、71。"
        "付费观测数不超过 200 时精确拟合，之后采用 lazy_stride。本文方法指封存精确参考，另列同后端对照。"
        "按 max(500,Q90) 停止，最晚至候选耗尽，B 上限 1200。Q90 仅统计双侧达标，另列右删失率。"
        "新增为本次碰撞且前版未碰撞的测试用例数。AUC@500 为前 500 次累计召回均值。"
        "NLL 和 Brier 在第 21 次决策前按共同前缀外全池复算。"
    ]
    lines += ["", "平台 A 有 15 项发生新增。平台 B 全部 18 项均有新增，其中 SB3-PPO 的 MD-S2 首轮有 2 例，"
              "另 17 项符合原研究的新增至少 5 例子集。"]
    if gamma == 0:
        lines += ["", "各正档的支撑外召回均低于零档。冻结值为零，真实换权同后端路径逐项一致。"
                  "相对于精确参考的差异来自长程近似，不能计为版本变化项的效果。"]
    for lib, count in (("A", 15), ("B", 17)):
        full = [r for r in rows if r["library"] == lib]
        new = [r for r in full if r["methods"][NAME]["new"] >= (5 if lib == "B" else 1)]
        if lib == "B":
            assert all(r["methods"][NAME]["new"] for r in full)
        assert len(new) == count * (5 if lib == "B" else 1)
        for label, subset in (("全体", full), ("有新增" if lib == "A" else "新增至少 5 例", new)):
            groups[lib + " " + label] = matrix(subset, [(NAME, a) for a in CONTROLS], METRICS)
        v = groups[lib + " 全体"][NAME + " vs manifold"]
        lines += ["", f'{lib} 相对精确参考的 new@100 差 {v["new100"]["estimate"]:+.4f}，'
                  f'C(100) 差 {v["hits100"]["estimate"]:+.4f}，AUC@500 差 {v["auc500"]["estimate"]:+.6f}。']
    errors = dict(proxy=max(r["error"] for r in proxy), revision=max(r["error"] for r in rows),
                  paired=audit_pairs(groups))
    peak = max(errors.values())
    assert peak < 1e-12 and frozen()[0] == ANCHOR and not any(r["new_physical_calls"] for r in rows)
    lines += ["", f"历史账本最大误差 {errors['proxy']:.6g}，真实换权账本 {errors['revision']:.6g}，"
              f"配对统计 {errors['paired']:.6g}。冻结摘要 `{ANCHOR}`。new_physical_calls = 0。"]
    body = ["# 版本变化敏感的回归选例", "", NOTES, "", PROTOCOL, "", *lines]
    for label, group in groups.items():
        body.extend(["", "## " + label])
        table(body, group)
    data = dict(calibration=ANCHOR, gamma=gamma, rows=rows, proxy=proxy, groups=groups,
                bootstrap=dict(unit="ADS", draws=10000, seed=202), notes=[NOTES, PROTOCOL, *lines],
                errors=errors, max_err=peak, max_error=peak, zero_checks=92800,
                prefix_difference=dict(nll=0, brier=0), coords=0, new_physical_calls=0, nonfinite=0)
    md = "\n".join(body) + "\n"
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False)
    for token in ("坐标", "target_", "md_", "_hist", "_round", "_inter", "HRT-JF"):
        assert token not in md and token not in raw
    path = OUT / "regression_novelty.json.gz"
    write_json(path, data)
    report_path("regression_novelty").write_text(md, encoding="utf8")
    assert read_json(path) == data
    print(errors)


if __name__ == "__main__":
    {"calibrate": calibrate, "replay": replay}[sys.argv[1]]()

