"""Label-independent dimension stress and prefix-free historical training."""

from dataclasses import replace
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch

from experiments.costs import measure_resources
from experiments.domain import Domain
from experiments.schema import Scenario
from experiments.storage import read_json, sha256_file, write_json
from testing_methods.baselines import recent
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer.inference import TARGET_PARAMETERS
from testing_methods.history_transfer.joint_learning import train_target, load
from testing_methods.history_transfer.joint_likelihood import (
    StandardizedJointKernel,
    MarginScale,
    build_sources,
    evidence,
    posterior,
    logistic_moments,
)
from testing_methods.history_transfer.training import DEFAULT
from testing_methods.selection import greedy_index

from . import robustness_replay as rr
from .folds import OUT, BANKS, histories
from .paired_reports import SLOTS
from .robustness_reports import BASE, KEYS, FIXED, matrix, publish

NAME = "high_dim_stress"
CACHE = OUT / "high_dim"


def augment(x):
    x = np.asarray(x, dtype="<f8")
    assert x.shape[1] == 6 and np.isfinite(x).all()
    noise = []
    for row in x:
        key = sha256(b"202/" + row.tobytes()).digest()
        noise.append(
            np.random.default_rng(int.from_bytes(key[:16], "little")).random(15)
        )
    return np.column_stack((x, noise))


def encode(cases, x, dim):
    assert len(x) == len(cases) and dim in (6, 21)
    z = augment(x[:, :6]) if dim == 21 else x[:, :6]
    fields = [f"x{i}" for i in range(dim)]
    domain = Domain(dict.fromkeys(fields, (0.0, 1.0)), dict.fromkeys(fields, 0.001), {})
    converted = [
        Scenario(c.scenario_id, c.kind, dict(zip(fields, row.tolist())))
        for c, row in zip(cases, z)
    ]
    assert np.array_equal(domain.features(converted), z)
    assert len({c.coordinate() for c in converted}) == len(cases)
    return domain, converted


def transform(history, dim):
    if not history or any(a.role != "history" for a in history):
        raise ValueError("Training only accepts history")
    archives = []
    for a in history:
        domain, cases = encode(a.scenarios, a.x, dim)
        archives.append(replace(a, scenarios=cases, domain=domain))
    return archives


def shrinkage(values):
    x = np.asarray(values, float)
    assert x.shape == (21,) and x.min() >= 0 and x[:6].mean() > 0
    signal, noise = x[:6].mean(), x[6:].mean()
    return dict(
        per_dimension=x.tolist(),
        signal=float(signal),
        noise=float(noise),
        ratio=float(noise / signal),
        contraction=float(1 - noise / signal),
    )


def sensitivity(model, x):
    w = model.embedding[0].weight.detach().norm(dim=0).cpu().numpy()
    xv = torch.tensor(
        x, dtype=torch.double, requires_grad=True, device=model.mean.device
    )
    z = model.features(xv)
    jac = torch.stack(
        [torch.autograd.grad(v.sum(), xv, retain_graph=True)[0] for v in z.T]
    )
    return dict(
        weight=shrinkage(w), gradient=shrinkage(jac.norm(dim=0).mean(0).cpu().numpy())
    )


def train(scene, history, dim):
    data = transform(history, dim)
    folder = CACHE / SLOTS[scene] / str(dim)
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "training.json"
    paths = {a: folder / (a + ".pt") for a in ("kernel", "hyperbo", "atslg")}
    digests = archive_fingerprints(data)
    if not receipt.exists():
        elapsed = {}
        torch.cuda.synchronize()
        start = perf_counter()
        model, scale = train_target(
            data,
            paths["kernel"],
            lambda_r=0.1,
            config=replace(DEFAULT, budget=180, device="cuda"),
        )
        torch.cuda.synchronize()
        elapsed["kernel"] = perf_counter() - start
        norms = sensitivity(model, data[0].x) if dim == 21 else {}
        del model
        for a in ("hyperbo", "atslg"):
            start = perf_counter()
            prior = recent.train(data, a)
            torch.save(prior, paths[a])
            elapsed[a] = perf_counter() - start
        write_json(
            receipt,
            dict(
                elapsed=elapsed,
                norms=norms,
                history=digests,
                files={a: sha256_file(p) for a, p in paths.items()},
            ),
        )
    meta = read_json(receipt)
    assert digests == meta["history"] and all(
        sha256_file(paths[k]) == v for k, v in meta["files"].items()
    )
    print(scene, dim, meta["elapsed"], flush=True)
    return meta


def history_guard(event, args):
    """The trainer may open registrations, source measurements and its own cache."""
    if (
        event != "open"
        or not isinstance(args[0], str)
        or "results" not in args[0].lower()
    ):
        return
    from pathlib import Path

    path = Path(args[0]).resolve()
    root = Path.cwd()
    if not path.is_relative_to(root / "results") or path.is_relative_to(root / CACHE):
        return
    for bank in BANKS:
        if args[1] in ("r", "rb") and (
            path.is_relative_to(root / bank / "history")
            or path
            in (
                root / bank / "registration.json",
                root / bank / "models/safety.json.gz",
            )
        ):
            return
    raise PermissionError(path)


def offline():
    import sys

    rr.initialize_worker()
    sys.addaudithook(history_guard)
    for root in BANKS:
        history, _ = histories(root.name)
        for dim in (21, 6):
            train(root.name, history, dim)


def prior(task, history, dim):
    scene = task["scene"]
    folder = CACHE / SLOTS[scene] / str(dim)
    data = transform(history, dim)
    domain, cases = encode(task["cases"], task["x"], dim)
    meta = read_json(folder / "training.json")
    assert archive_fingerprints(data) == meta["history"]
    assert all(sha256_file(folder / (k + ".pt")) == v for k, v in meta["files"].items())
    base, spec = load(folder / "kernel.pt")
    scale = MarginScale(**spec["margin_scale"])
    assert (
        scale == MarginScale.historical(data)
        and spec["history_fingerprints"] == meta["history"]
    )
    sources = build_sources(base, data, cases, scale)
    x = domain.features(cases)
    path = folder / "prior.npz"
    values = dict(x=x, **sources)
    if not path.exists():
        np.savez_compressed(path, **values)
    with np.load(path) as inp:
        for k, v in values.items():
            assert np.array_equal(inp[k], v)
    priors = {
        a: (
            meta["files"][a],
            torch.load(folder / (a + ".pt"), weights_only=True, map_location="cpu"),
        )
        for a in ("hyperbo", "atslg")
    }
    summary = dict(
        elapsed=meta["elapsed"],
        norms=meta["norms"],
        files=meta["files"],
        prior=sha256_file(path),
        original_dim=task["x"].shape[1],
    )
    return (
        dict(
            x=x,
            domain=domain,
            cases=cases,
            base=base,
            scale=scale,
            sources=sources,
            priors=priors,
        ),
        summary,
    )


@measure_resources
def ard(oracle, x, initial, budget, scale, method, ids):
    """Adapt centered log inverse length multipliers in addition to the scalar kernel."""
    torch.set_num_threads(1)
    full = method == "gp50"
    z = torch.tensor(x, dtype=torch.double)
    idx, labels, margins, queries = [], [], [], []
    remaining = np.ones(len(x), bool)
    for n in range(budget):
        start = perf_counter()
        model = StandardizedJointKernel(z.size(1), deep=False).double()
        for name, param in model.named_parameters():
            param.requires_grad_(full or name in TARGET_PARAMETERS)
        log_a = torch.zeros(z.size(1), dtype=z.dtype, requires_grad=True)
        optim = torch.optim.Adam(
            [*filter(lambda p: p.requires_grad, model.parameters()), log_a], lr=0.01
        )
        if n:
            for _ in range(50 if full else 10):
                optim.zero_grad(set_to_none=True)
                encoded = z[idx] * (log_a - log_a.mean()).exp()
                loss = evidence(model, encoded, labels, margins, 0.1)
                loss.backward()
                for group in [*model.adaptation_groups(), [log_a]]:
                    torch.nn.utils.clip_grad_norm_(group, 5, error_if_nonfinite=True)
                optim.step()
        with torch.no_grad():
            scaled = z * (log_a - log_a.mean()).exp()
            observed = scaled[idx]
            state = posterior(
                model,
                model.point_mean(n),
                model.kernel_from_features(observed),
                labels,
                margins,
            )
            ready = perf_counter()
            prescribed = n < len(initial)
            pool = np.array([initial[n]]) if prescribed else np.flatnonzero(remaining)
            predictions = []
            for batch in scaled[pool].split(128):
                m, b = state.predict(
                    model.point_mean(len(batch)),
                    model.kernel_from_features(batch, observed),
                    model.point_covariance(len(batch)),
                )
                predictions.append(logistic_moments(m[:, 0], b[:, 0, 0])[0])
            p = torch.cat(predictions).numpy()
            assert np.isfinite(p).all()
            if n == len(initial):
                snapshot = dict(indices=pool.tolist(), probabilities=p.tolist())
            j = min(np.flatnonzero(p >= p.max() - 1e-12), key=lambda i: ids[pool[i]])
            i = int(pool[j])
            q = dict(
                index=i,
                query=n + 1,
                probability=float(p[j]),
                log_scales=(log_a - log_a.mean()).tolist(),
                selection_s=perf_counter() - ready,
            )
        f = oracle.query(i, purpose="initial" if prescribed else "target")
        update = perf_counter()
        idx.append(i)
        remaining[i] = False
        labels.append(f.collision)
        margins.append(float(scale.transform(f.safety.rss_margin)))
        q.update(
            feedback=f.to_dict(), adaptation_s=ready - start + (perf_counter() - update)
        )
        queries.append(q)
    return dict(selected_indices=idx, queries=queries, snapshot=snapshot)


def jobs_for(task, seed, models):
    prefix, _ = rr.orders(task, seed)
    jobs = {}
    for dim in (21, 6):
        model, summary = models[task["scene"], dim]
        inputs = dict(task, **model)
        for a in BASE:
            fn, args, rss = rr.study_replay.inputs(
                inputs, a, prefix, task["budget"], seed
            )
            spec = dict(files=summary["files"], prior=summary["prior"])
            jobs[f"{dim}D." + a] = (fn, args, "strict" if rss else "binary", None, spec)
            if a in ("gp50", "strict") and dim == 21:
                scale = model["scale"] if a == "gp50" else MarginScale(0, 1)
                public = dict(
                    x=model["x"],
                    initial=prefix,
                    budget=task["budget"],
                    scale=scale,
                    method=a,
                    ids=[c.scenario_id for c in task["cases"]],
                )
                jobs["21D." + a + ".ARD"] = (ard, public, "strict", None, spec)
    return jobs


def trial(task, seed, models, read_only=False):
    jobs = jobs_for(task, seed, models)
    row, results = rr.replay(NAME, task, seed, jobs, read_only=read_only)
    from .study_audit import intervention

    for a in BASE:
        v = rr.clean(task, seed, a)
        row["methods"]["sealed." + a] = dict(v, slot_s=v["selection_s"] / v["paid"])
    for key in ("21D.manifold", "6D.manifold"):
        row["error"] = max(
            row["error"], intervention(results[key], dict(jobs[key][1], arm="manifold"))
        )
    return row


def report(rows, models):
    keys = (
        *KEYS,
        "censored",
        "slot_s",
        "wall_s",
        "adaptation_s",
        "selection_s",
        "cpu_mb",
    )
    arms = [k for k in rows[0]["methods"] if k.startswith("21D.")]
    groups = {}
    for label, prefix in (("原始封存回执", "sealed."), ("纯六维重训", "6D.")):
        groups["B8 · 26 项 / 8 块 · 相对" + label] = matrix(
            rows, [(a, prefix + a.split(".")[1]) for a in arms], keys
        )
    groups["21D 内部配对"] = matrix(
        rows,
        [("21D.manifold", a) for a in arms if a != "21D.manifold"]
        + [(a, a.removesuffix(".ARD")) for a in arms if a.endswith(".ARD")],
        keys,
    )
    lines = [
        FIXED,
        "",
        "原封存回执使用六个物理量及路线独热列，MD-S1、MD-S3 为九列，MD-S2、MD-S4 为七列。"
        "为分开路线删减和冗余干扰，同时报告按相同流程重训的纯六维对照。两种新输入均保留原顺序的六个归一化物理量。"
        "以常量 202 和这六个双精度数的小端字节计算 SHA-256，前 128 位初始化 PCG64，按行抽取十五个独立均匀数，跨源和目标共用同一函数。"
        "历史侧训练 1500 步双输出深核、100 步 HyperBO 以及 ATSLG 历史分类先验，训练过程不读取目标响应。",
        "",
        "本文方法和 HyperBO 通过学习嵌入加权，未启用显式 ARD。ATSLG 使用各向同性核。Huang-BO-RF 依靠树分裂选特征。"
        "GP50 和严格无历史默认各向同性，ARD 臂在每个付费前缀把特征乘 exp(a−mean(a))，从零开始与核参数同步优化 50 或 10 步。"
        "slot_s 为选例秒数除以 180，GP50 的原实现把预测计入适配，比较总费用宜看墙钟。",
        "",
        "第 j 维权重为输入层第 j 列 L2 范数，梯度为历史设计上嵌入向量对输入 j 的偏导向量 L2 范数均值。"
        "比值为十五维干扰的每维均值除以六维有效量的每维均值。收缩率为 1 减比值，负数表示放大。逐维值及模型摘要见 JSON。",
        "",
        "|场景|权重 有效/干扰|比值|梯度 有效/干扰|比值|核 s|HyperBO s|ATSLG s|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summary = {}
    for (scene, dim), (_, meta) in models.items():
        tag = SLOTS[scene]
        summary[f"{tag}.{dim}D"] = meta
        if dim == 21:
            w, g = (meta["norms"][k] for k in ("weight", "gradient"))
            t = meta["elapsed"]
            lines.append(
                f'|{tag}|{w["signal"]:.4f}/{w["noise"]:.4f}|{w["ratio"]:.4f}|{g["signal"]:.4f}/{g["noise"]:.4f}|{g["ratio"]:.4f}|{t["kernel"]:.2f}|{t["hyperbo"]:.2f}|{t["atslg"]:.2f}|'
            )
    publish(NAME, "冗余特征对有限预算发现的影响", lines, rows, groups, offline=summary)


def main(inputs=None, read_only=False):
    if not read_only:
        from multiprocessing import get_context

        worker = get_context("spawn").Process(target=offline)
        worker.start()
        worker.join()
        if worker.exitcode:
            raise RuntimeError("History-only training failed")
    tasks = [t for t in (inputs or rr.tasks()) if t["library"] == "B"]
    assert len(tasks) == 26
    models = {}
    for root in BANKS:
        history, _ = histories(root.name)
        task = next(t for t in tasks if t["scene"] == root.name)
        for dim in (21, 6):
            models[root.name, dim] = prior(task, history, dim)
    rows = rr.dispatch(trial, tasks, models, read_only)
    report(rows, models)


if __name__ == "__main__":
    main()
