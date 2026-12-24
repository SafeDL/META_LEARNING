"""Paired prior dilution and joint offline contamination, using historical data only."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.costs import PeakMemory
from experiments.parallel import initialize_worker
from experiments.storage import read_json, sha256_file, write_json
from testing_methods.baselines import recent, rgpe
from testing_methods.common.gp_laplace import PRIOR_JITTER
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer import joint_learning
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources

from . import study_inputs
from . import study_replay as replay
from . import subset_training as subsets
from .banks import orders
from .evaluate import frozen
from .expansion_ablations import expansion, paid_batch
from .folds import BANKS, FORMAL_SCENARIOS, OUT, SEEDS, WORKERS, histories
from .paired_reports import (
    ANCHOR,
    DISCOVERY_NOTE,
    METHOD,
    contrast,
    crossings,
    key,
    publish,
    receipt,
    verified_rows,
)

CACHE = OUT / "paid/dilution_stress"
MODELS = CACHE / "models"
SIZES = (4, 8, 16, 32)
POLICIES = ("manifold", "flat_uniform")
TRANSFER = ("hyperbo", "atslg", "rgpe_mean")
CONTROLS = ("gp50", "strict")
METRICS = ("aurc", "r100", "cluster100", "nll", "escape", "censored")
SEED = 202
SCENES = [*FORMAL_SCENARIOS, *(p.name for p in BANKS)]


def historical_io(event, args):
    if event != "open" or isinstance(args[0], int):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    if not path.is_relative_to(subsets.ROOT / "results"):
        return
    if path.is_relative_to(subsets.ROOT / MODELS):
        return
    if args[1] in ("r", "rb") and (
        path in subsets.INPUTS or any(path.is_relative_to(p) for p in subsets.HISTORY)
    ):
        return
    raise PermissionError(path)


def isolate():
    initialize_worker()
    sys.addaudithook(historical_io)


def contaminated(scene, history, removed, size):
    """Nested streams share the same seed and use retained historical responses only."""
    train = subsets.subset(scene, removed, history) if removed != "full" else history
    assert all(a.role == "history" for a in train)
    result = list(train)
    rng = np.random.default_rng([SEED, SCENES.index(scene)])
    for j in range(size - len(history)):
        a = train[int(rng.integers(len(train)))]
        m = a.continuous_margin
        kind = ("permuted", "reversed", "white")[j % 3]
        if kind == "permuted":
            idx = rng.permutation(len(m))
            y, rss = a.collision[idx], m[idx]
        elif kind == "reversed":
            y = ~a.collision
            rss = np.empty_like(m)
            rss[np.argsort(m, kind="stable")] = np.sort(m)[::-1]
        else:
            y = rng.random(len(m)) < a.collision.mean()
            rss = rng.choice(m, size=len(m), replace=True)
        result.append(
            replace(
                a,
                source_id=f"{kind}_{j}",
                family="synthetic",
                lineage=kind,
                collision=y,
                rss_margin=rss,
                provenance=dict(parent=a.source_id, seed=SEED),
            )
        )
    return result


def collapsed_atslg(history):
    """Eliminate duplicate latent inputs, retaining the independent diagonal jitter."""
    x = torch.as_tensor(history[0].x, dtype=torch.double)
    assert all(a.role == "history" and np.array_equal(a.x, x.numpy()) for a in history)
    kernel = 4 * recent.matern(x, x, recent.LENGTH)
    y = torch.tensor(np.stack([a.collision for a in history]), dtype=x.dtype)
    alpha = torch.zeros_like(y)
    for step in range(100):
        shared = kernel @ alpha.sum(0)
        f = shared + PRIOR_JITTER * alpha
        p = f.sigmoid()
        gradient = (y - p - alpha).abs().max()
        if gradient < 8e-13:
            return dict(x=x, alpha=alpha.sum(0), gradient=float(gradient), steps=step)
        w = (p * (1 - p)).clamp_min(1e-12)
        denom = 1 + PRIOR_JITTER * w
        # Near a fixed point solve for a small correction to avoid cancellation
        # when the individual positive and negative dual coefficients nearly sum to zero.
        refine = step >= 10
        b = (y - p - alpha if refine else y - p + w * f) / denom
        weight = w / denom
        root = weight.sum(0).sqrt()
        matrix = root[:, None] * kernel * root
        matrix.diagonal().add_(1)
        rhs = root * (kernel @ b.sum(0))
        latent = torch.cholesky_solve(rhs[:, None], torch.linalg.cholesky(matrix))[:, 0] / root
        candidate = b - weight * latent
        if refine:
            candidate += alpha

        # Damped Newton in dual coordinates, with the original Bernoulli objective.
        def objective(a):
            z = kernel @ a.sum(0) + PRIOR_JITTER * a
            return 0.5 * (z * a).sum() + torch.nn.functional.binary_cross_entropy_with_logits(
                z, y, reduction="sum"
            )

        old = objective(alpha)
        for _ in range(32):
            if objective(candidate) <= old + 1e-10:
                break
            candidate = (candidate + alpha) / 2
        alpha = candidate
    raise FloatingPointError(float(gradient))


def rgpe_parameters(history):
    center, scale, models = rgpe.fit_history(history)
    return dict(
        center=center,
        scale=scale,
        models=[dict(x=gp.x, y=gp.y, parameters=gp.parameters) for gp in models],
    )


def rank_selector(oracle, fitted_history, **args):
    center, scale = fitted_history["center"], fitted_history["scale"]
    start = perf_counter()
    models = [rgpe.GaussianProcess(**v) for v in fitted_history["models"]]
    elapsed = perf_counter() - start
    result = rgpe.select(oracle=oracle, fitted_history=(center, scale, models), **args)
    result["model_inference_s"] += elapsed
    result["resources"]["wall_s"] += elapsed
    return result


def pretrain(scene, history, removed, size):
    folder = MODELS / scene / removed / str(size)
    if (folder / "receipt.json").exists():
        return str(folder)
    train = contaminated(scene, history, removed, size)
    assert len(train) == size - (0 if removed == "full" else len(subsets.SOURCES["B"][removed]))
    folder.mkdir(parents=True, exist_ok=True)
    hashes, resources = {}, {}
    for name in ("target_kernel", "hyperbo", "atslg", "rgpe_mean") if size > 4 else ("rgpe_mean",):
        path = folder / (name + ".pt")
        with PeakMemory() as memory:
            if name == "target_kernel":
                joint_learning.train_target(train, path, lambda_r=0.1, config=subsets.config(scene))
            else:
                if name == "hyperbo":
                    result = recent.train(train, name)
                elif name == "atslg":
                    result = collapsed_atslg(train)
                else:
                    result = rgpe_parameters(train)
                    result["models"] = [
                        {k: torch.as_tensor(v) for k, v in m.items()} for m in result["models"]
                    ]
                torch.save(result, path)
        hashes[name] = sha256_file(path)
        resources[name] = memory.result
    write_json(
        folder / "receipt.json",
        dict(
            history=archive_fingerprints(train),
            hashes=hashes,
            resources=resources,
            seed=SEED,
            removed=removed,
            size=size,
            new_physical_calls=0,
        ),
    )
    return str(folder)


def offline():
    isolate()
    start = perf_counter()
    with ProcessPoolExecutor(WORKERS, initializer=isolate) as pool:
        tasks = []
        for p in reversed(BANKS):
            history, _ = histories(p.name)
            for size in reversed(SIZES):
                for removed in ("full", "planning", "learning"):
                    if size == 4 and removed == "full":
                        continue
                    tasks.append(pool.submit(pretrain, p.name, history, removed, size))
        assert len(tasks) == 44
        for i, job in enumerate(as_completed(tasks), 1):
            print(i, job.result(), perf_counter() - start, flush=True)
    if not (MODELS / "batch.json").exists():
        write_json(MODELS / "batch.json", dict(wall_s=perf_counter() - start, workers=WORKERS))


def offline_inputs(folder, train, cases):
    meta = read_json(folder / "receipt.json")
    assert meta["history"] == archive_fingerprints(train) and meta["new_physical_calls"] == 0
    inputs = dict(priors={})
    for name, sha in meta["hashes"].items():
        path = folder / (name + ".pt")
        assert sha256_file(path) == sha
        if name == "target_kernel":
            base, spec = joint_learning.load(path)
            assert spec["history_fingerprints"] == meta["history"]
            scale = MarginScale(**spec["margin_scale"])
            inputs.update(
                base=base,
                scale=scale,
                model_hash=sha,
                sources=build_sources(base, train, cases, scale),
            )
        elif name == "rgpe_mean":
            model = torch.load(path, map_location="cpu", weights_only=True)
            model["models"] = [{k: v.numpy() for k, v in m.items()} for m in model["models"]]
            inputs.update(fitted_history=model, rgpe_hash=sha)
        else:
            inputs["priors"][name] = (sha, torch.load(path, map_location="cpu", weights_only=True))
    return inputs


def online_inputs(task, train):
    retained = task["sources"]["names"]
    assert [a.source_id for a in train[: len(retained)]] == retained
    extra = build_sources(task["base"], train[len(retained) :], task["cases"], task["scale"])
    src = task["sources"]
    sources = dict(names=retained + extra["names"], weights=np.full(len(train), 1 / len(train)))
    for k in ("means", "blocks"):
        sources[k] = np.concatenate([src[k], extra[k]])
    return dict(sources=sources)


def replay_one(task, seed, layer, size, removed, arms):
    folder = CACHE / layer / removed / str(size) / task["scene"] / task["ads"] / str(seed)
    prefix, _ = orders(task, seed)
    calls, specs = {}, {}
    for a in arms:
        call = replay.inputs(task, a, prefix, task["budget"], seed)
        if a == "rgpe_mean":
            call = rank_selector, call[1], True
        calls[a] = call
        spec = replay.identity(task, seed, a, prefix, task["budget"])
        spec.update(layer=layer, nominal=size, scenario=removed, noise_seed=SEED)
        if a == "rgpe_mean":
            spec["rgpe"] = task["rgpe_hash"]
        specs[a] = spec
    result = paid_batch(task, seed, folder, calls, specs)
    result["actual"] = len(task["sources"]["names"])
    write_json(folder / "metrics.json.gz", result)
    return str(folder)


def panels():
    refs = study_inputs.references()
    selected = [
        k for k, rows in refs.items() if rows[11]["library"] == "B" or not rows[11]["saturated"]
    ]
    assert len(selected) == 37
    for p in expansion():
        yield p
    for study in ("mismatch", "ablations"):
        yield from study_inputs.tasks(study, only=selected)


def replay_jobs(pool):
    sources = {}
    models = {}
    previous = None
    for task in panels():
        scene = task["scene"]
        if previous != scene:
            models.clear()
            previous = scene
        if scene not in sources:
            sources[scene] = histories(scene)[0]
        history = sources[scene]
        removed = task.get("removed", "full")
        for size in reversed(SIZES):
            for layer in ("online", "end_to_end"):
                if size < len(history) or (task["library"] == "A" and layer != "online"):
                    continue
                if size == len(history) and (layer == "online" or removed == "full"):
                    continue
                arms = (
                    POLICIES
                    if layer == "online"
                    else ((*POLICIES, *TRANSFER) if size > 4 else ("rgpe_mean",))
                )
                model_key = removed, size, layer
                if model_key not in models:
                    train = contaminated(scene, history, removed, size)
                    folder = MODELS / scene / removed / str(size)
                    model = (
                        online_inputs(task, train)
                        if layer == "online"
                        else offline_inputs(folder, train, task["cases"])
                    )
                    models[model_key] = model
                run_task = dict(task, **models[model_key])
                for seed in SEEDS:
                    yield pool.submit(replay_one, run_task, seed, layer, size, removed, arms)


def run():
    from concurrent.futures import FIRST_COMPLETED, wait

    initialize_worker()
    assert frozen()[0] == ANCHOR
    start = perf_counter()
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = set()
        n = 0
        for job in replay_jobs(pool):
            pending.add(job)
            if len(pending) >= 2 * WORKERS:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for finished in done:
                    n += 1
                    path = finished.result()
                    if n % 10 == 0:
                        print(n, path, perf_counter() - start, flush=True)
        for job in as_completed(pending):
            job.result()
            n += 1
    assert n == 2030 and frozen()[0] == ANCHOR
    if not (CACHE / "batch.json").exists():
        write_json(
            CACHE / "batch.json", dict(wall_s=perf_counter() - start, workers=WORKERS, jobs=n)
        )
    report()


def records():
    main, full, mismatch = verified_rows()
    reduced = {key(r): r for r in mismatch}
    for original in full:
        scene, ads, seed = k = key(original)
        b = original["library"] == "B"
        if not b and original["saturated"]:
            continue
        for row in (original, reduced[k]):
            removed = row.get("removed", "full")
            suffix = "_mismatch" if removed != "full" else ""
            base = 4 if b else 8
            for layer in ("online", "end_to_end") if b else ("online",):
                for size in SIZES:
                    if size < base:
                        continue
                    methods = {a: main[k]["methods"][a] for a in CONTROLS}
                    errors = [row["error"], main[k]["error"]]
                    hashes = {}
                    expected = POLICIES if layer == "online" else (*POLICIES, *TRANSFER)
                    if size == base:
                        for a in expected:
                            if suffix and a == "rgpe_mean":
                                continue
                            if a in POLICIES:
                                values = dict(row["methods"][a + suffix])
                                if not suffix:
                                    values.update(crossings(row["weights"][a], receipt(row, a), a))
                            elif suffix:
                                values = row["methods"][a + suffix]
                            else:
                                values = main[k]["methods"][a]
                            methods[a] = values
                    actual = size - (base - len(reduced[k]["sources"]) if suffix else 0)
                    if size > base or (suffix and layer == "end_to_end"):
                        folder = CACHE / layer / removed / str(size) / scene / ads / str(seed)
                        extra = read_json(folder / "metrics.json.gz")
                        assert extra["actual"] == actual and extra["new_physical_calls"] == 0
                        errors.append(extra["error"])
                        hashes = extra["paid_feedback_hash"]
                        for a, weights in extra["weights"].items():
                            extra["methods"][a].update(
                                crossings(weights, folder / (a + ".json.gz"), a)
                            )
                        methods.update(extra["methods"])
                    assert set(methods) == set((*expected, *CONTROLS))
                    yield dict(
                        library=row["library"],
                        layer=layer,
                        scene=scene,
                        ads=ads,
                        seed=seed,
                        version="",
                        group="错配" if suffix else "全覆盖",
                        removed=removed,
                        size=size,
                        actual=actual,
                        methods=methods,
                        paid_feedback_hash=hashes,
                        calibration=ANCHOR,
                        error=max(errors),
                        new_physical_calls=0,
                    )


def mean_values(rows, arm):
    return {k: v["ours"] for k, v in contrast(rows, arm, arm, METRICS).items()}


def report():
    rows = list(records())
    assert len(rows) == 2590
    groups, curves, slopes = {}, {}, {}
    notes = [
        DISCOVERY_NOTE,
        "",
        "在线层仅用原核在合成档案上计算新增先验。端到端层在同一污染档案上重训 1,500 步的联合核、"
        "HyperBO、ATSLG 及 RGPE-Mean。对称与均匀两臂共用核、二值后验、固定共享率和可约方差采集。"
        "GP50 与严格无历史沿用原回执，不随污染变化。M=4 的错配 RGPE-Mean 按留存源另拟合，"
        "其余无噪声端点复用封存或本批已核验回执。",
        "",
        "每场景只从保留历史中抽取母源。按打乱响应、反转标签并倒排裕度秩、独立白噪声循环追加。"
        "白噪声标签为母源碰撞率的伯努利抽样，裕度独立地从母源经验分布有放回抽样。"
        "随机种子 202 与场景序号决定嵌套序列。ATSLG 逐观测保留抖动项，用同输入的 Newton 右端"
        "及曲率之和求解 800 阶系统，避免显式构造 25,600 阶矩阵。",
        "",
        "M 是移除同范式前的名义规模。平台 B 添加 0、4、12、28 源，A 添加 0、8、24 源。"
        "错配的真实源数 A 为 6，B 规划及非学习型为 3，B 学习型为 1。均匀先验按实际源数展开。"
        "斜率为各规模 ADS 等权读数对 ln(M+2) 的最小二乘斜率。截尾步数在纯目标权重首次严格超过"
        " 0.5 时取已付费数，含初值及末步更新，未越线记预算末。单源均匀门控初值即超过阈值。"
        "非混合臂不定义逃逸。",
        "",
        "|层与平台|历史|方法|M 或斜率|实际源数|AURC|R(100)|簇召回|NLL|逃逸步|未越线比例|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for layer, platform in (("online", "A"), ("online", "B"), ("end_to_end", "B")):
        label = (
            ("在线门控" if layer == "online" else "端到端")
            + " · "
            + ("A 未饱和" if platform == "A" else "B")
        )
        sizes = SIZES[1:] if platform == "A" else SIZES
        for group in ("全覆盖", "错配"):
            selected = [
                r
                for r in rows
                if (r["layer"], r["library"], r["group"]) == (layer, platform, group)
            ]
            panels_by_size = {m: [r for r in selected if r["size"] == m] for m in sizes}
            methods = list(selected[0]["methods"])
            for m, subset in panels_by_size.items():
                assert len(subset) == (85 if platform == "A" else 130)
                pairs = [("manifold", a) for a in methods if a != "manifold"]
                pairs.extend(("flat_uniform", a) for a in CONTROLS)
                groups[f"{label} · {group} · M={m}"] = {
                    a + " vs " + b: contrast(subset, a, b, METRICS) for a, b in pairs
                }
            for a in methods:
                name = f"{label}/{group}/{a}"
                curve = {m: mean_values(v, a) for m, v in panels_by_size.items()}
                slopes[name] = {
                    k: float(
                        np.polyfit(np.log(np.asarray(sizes) + 2), [curve[m][k] for m in sizes], 1)[
                            0
                        ]
                    )
                    for k in curve[sizes[0]]
                }
                curves[name] = curve
                for m, values in [*curve.items(), ("斜率", slopes[name])]:
                    actual = "/".join(
                        str(n) for n in sorted({r["actual"] for r in panels_by_size.get(m, [])})
                    )
                    cells = "|".join(f"{values[k]:.6f}" if k in values else "—" for k in METRICS)
                    notes.append(f"|{label}|{group}|{METHOD.get(a,a)}|{m}|{actual or '—'}|{cells}|")
    publish(
        "dilution_stress",
        "门控稀释与端到端历史污染",
        notes,
        rows,
        groups,
        curves=curves,
        slopes=slopes,
        batch=read_json(CACHE / "batch.json"),
        offline=read_json(MODELS / "batch.json"),
        models=[read_json(p) for p in sorted(MODELS.rglob("receipt.json"))],
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["offline"]:
        offline()
    elif sys.argv[1:] == ["report"]:
        report()
    elif not sys.argv[1:]:
        import subprocess

        if not (MODELS / "batch.json").exists():
            subprocess.run([sys.executable, "-B", "-m", __spec__.name, "offline"], check=True)
        run()
    else:
        raise ValueError(sys.argv[1:])
