"""Recorder-split natural density proxies on the finite sealed discovery pools."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import logsumexp

from experiments.costs import measure_resources
from experiments.storage import read_json, sha256_file, write_json

from .folds import BANKS, FORMAL_SCENARIOS, OUT

ROOT = Path("natural_dataset")
CACHE = OUT / "naturalistic"
SCENES = (*FORMAL_SCENARIOS, *(p.name for p in BANKS))
NODES = (20, 50, 100, 150, 180, 200)
FLOOR = 0.05


def check_split(records, split):
    groups = [set(records[split == j].tolist()) for j in range(3)]
    assert set(split) == {0, 1, 2} and sum(map(len, groups)) == len(set(records))
    return [sorted(g) for g in groups]


def highd():
    root = ROOT / "highD/prepared"
    schema = read_json(root / "scenario_conditions/dataset_schema.json")
    manifest = read_json(root / "driver_behavior/manifest.json")
    audit = read_json(root / "data_usage_audit.json")
    assert audit["status"] == "passed" and schema["split_index"] == dict(
        train=0, val=1, test=2
    )
    a = np.load(root / "scenario_conditions/dataset.npz")
    rec, split = a["recording_id"], a["split_index"]
    groups = check_split(rec, split)
    assert (
        dict(zip(("train", "val", "test"), groups))
        == audit["split_recordings"]
        == manifest["split_recordings"]
    )
    seq = root / "sequence_cache"
    assert np.array_equal(
        a["segment_id"], np.load(seq / "sequence_id.npy", mmap_mode="r")
    )
    assert np.array_equal(split, np.load(seq / "split_index.npy"))
    states = np.load(seq / "agent_states.npy", mmap_mode="r")
    valid = np.load(seq / "agent_valid.npy", mmap_mode="r")[:, 24:]
    features, sizes = a["features"], a["vehicle_dimensions"]
    np.testing.assert_allclose(states[:, 24, 0, 2], features[:, 0], atol=1e-4)
    speed = features[:, 0]
    chunks = [[] for _ in range(4)]

    def add(scene, mask, *fields):
        chunks[scene].append(np.column_stack([rec, split, speed, *fields])[mask])

    front = valid[:, :, 1].all(1)
    braking = -states[:, 24:, 1, 4].min(1)
    gap = features[:, 2] - 0.5 * (sizes[:, 0, 0] + sizes[:, 1, 0])
    add(0, front & (braking > 0.25) & (gap > 0), -features[:, 4], gap, braking)
    for j in (1, 3, 4, 5, 6):
        shift = states[:, 24:, j, 1] - states[:, 24:25, j, 1]
        f = 2 + 4 * (j - 1)
        sign = np.sign(shift[:, -1]) if j == 1 else -np.sign(features[:, f + 1])
        progress = shift * sign[:, None]
        onset = (progress >= 0.35).argmax(1)
        finish = (progress >= 3.15).argmax(1)
        duration = (finish - onset) / 25.0
        keep = valid[:, :, j].all(1) & (duration > 0.3)
        if j == 1:
            for rear, side in ((4, 1), (6, -1)):
                add(
                    2,
                    keep & (sign == side) & valid[:, 0, rear],
                    -features[:, 2 + 4 * (rear - 1)],
                    duration,
                )
        else:
            dx, dv = features[:, f], features[:, f + 2]
            gap = dx - 0.5 * (sizes[:, 0, 0] + sizes[:, j, 0])
            if j in (3, 5):
                add(1, keep & (gap > 0), -dv, gap, duration)
            add(3, keep & (abs(dx) <= 25), dx, dv, duration)
    return [np.vstack(x) for x in chunks], groups


def traffic(item):
    """Intersect constant-velocity rays of simultaneous tracks in metric space."""
    dataset, i = item
    root = ROOT / dataset / "data"
    meta = pd.read_csv(root / f"{i:02d}_recordingMeta.csv").iloc[0]
    assert meta.recordingId == i
    rate = int(meta.frameRate)
    ids = pd.read_csv(root / f"{i:02d}_tracksMeta.csv")
    cars = ids.loc[
        ids["class"].isin(["car", "van", "truck_bus", "truck", "bus"]), "trackId"
    ]
    cols = ["frame", "trackId", "xCenter", "yCenter", "xVelocity", "yVelocity"]
    data = pd.read_csv(root / f"{i:02d}_tracks.csv", usecols=cols)
    data = data[(data.frame % rate == 0) & data.trackId.isin(cars)]
    a = data[cols].to_numpy(float)
    v = np.linalg.norm(a[:, 4:], axis=1)
    a = a[(v >= 2) & (v <= 45)]
    # The frame dimension separates the spatial trees by more than the search radius.
    u, v = (
        cKDTree(a[:, [0, 2, 3]] * [150, 1, 1]).query_pairs(110, output_type="ndarray").T
    )
    u, v = np.r_[u, v], np.r_[v, u]
    velocity = a[:, 4:]
    speed = np.linalg.norm(velocity, axis=1)
    unit = velocity / speed[:, None]
    e, b = unit[u], unit[v]
    dx = a[v, 2:4] - a[u, 2:4]

    def cross(x, y):
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    cosine = (e * b).sum(1)
    sine = cross(e, b)
    div = np.where(abs(sine) > 1e-6, sine, 1.0)
    d = cross(dx, b) / div
    other = cross(dx, e) / div
    dt = other / speed[v] - d / speed[u]
    projection = (dx * e).sum(1)
    lateral = abs(cross(dx, e))
    highway = dataset == "exiD"
    valid = (d > 5) & (d < 85) & (other > 0) & (other < 105) & (abs(dt) <= 6)
    rays = valid & (
        (cosine > 0.7) & (abs(sine) > 0.02) if highway else (abs(cosine) < 0.65)
    )
    pairs = np.column_stack((d, speed[u], speed[v], dt))[rays]
    if highway:
        rear = (
            (cosine > 0.96)
            & (lateral > 2)
            & (lateral < 8)
            & (projection < -5)
            & (projection > -80)
        )
        extra = np.column_stack((-projection, speed[v] - speed[u]))[rear]
    else:
        # Opposing traffic at the midpoint of the approach, as a left-turn proxy.
        opposite = (
            (cosine < -0.85) & (lateral < 12) & (projection > 10) & (projection < 110)
        )
        mid = projection / 2
        lag = mid / speed[v] - mid / speed[u]
        extra = np.column_stack((mid, speed[u], speed[v], lag))[
            opposite & (abs(lag) <= 6)
        ]
    split = 2 if i % 5 == 0 else (1 if i % 5 == 1 else 0)
    return [
        np.column_stack((np.full(len(x), i), np.full(len(x), split), x))
        for x in (pairs, extra)
    ]


def samples():
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / "observations.npz"
    if not path.exists():
        arrays, groups = highd()
        print("highD", [x.shape for x in arrays], flush=True)
        groups_by_dataset = {"highD": groups}
        with ThreadPoolExecutor(12) as pool:
            for name, n in (("exiD", 93), ("inD", 33)):
                source = list(pool.map(traffic, [(name, i) for i in range(n)]))
                arrays.extend(np.vstack(x) for x in zip(*source))
                records = np.arange(n)
                groups_by_dataset[name] = check_split(
                    records, np.choose(np.minimum(records % 5, 2), [2, 1, 0])
                )
                print(name, [x.shape for x in arrays[-2:]], flush=True)
        write_json(CACHE / "splits.json", groups_by_dataset)
        np.savez_compressed(path, *arrays)
    with np.load(path) as data:
        return [data[k] for k in data], read_json(CACHE / "splits.json")


def ess(w):
    w = np.asarray(w, float)
    assert np.isfinite(w).all() and w.min() >= 0 and w.sum() > 0
    return min(float(len(w)), float(w.sum() ** 2 / (w @ w)))


def fit_gmm(x, k):
    """Diagonal components, deterministic initialization, minimum sd 8% of domain width."""
    rng = np.random.default_rng(202)
    mu = x[rng.choice(len(x), k, replace=False)]
    variance = np.broadcast_to(np.maximum(x.var(0), 0.08**2), mu.shape)
    mass = np.full(k, 1 / k)
    for _ in range(45):
        ll = mixture(x, (mass, mu, variance))
        resp = np.exp(ll - logsumexp(ll, axis=1, keepdims=True))
        counts = resp.sum(0).clip(1e-14)
        mass = counts / counts.sum()
        mu = resp.T @ x / counts[:, None]
        variance = np.maximum((resp.T @ (x * x)) / counts[:, None] - mu**2, 0.08**2)
    return mass, mu, variance


def mixture(x, model):
    weights, mu, v = model
    return (
        np.log(weights)
        - 0.5 * np.log(2 * np.pi * v).sum(1)
        - 0.5 * (((x[:, None, :] - mu) ** 2) / v).sum(2)
    )


def factor(data, bounds, pool):
    d = data[:, 2:]
    width = np.ptp(bounds, axis=1)
    z = (d - bounds[:, 0]) / width
    x = (pool - bounds[:, 0]) / width
    split = data[:, 1].astype(int)
    groups = check_split(data[:, 0].astype(int), split)
    train, val, test = [z[split == i] for i in range(3)]

    def likelihood(xx, model):
        return logsumexp(mixture(xx, model), axis=1) - np.log(width).sum()

    scores = [float(likelihood(val, fit_gmm(train, k)).mean()) for k in (1, 4, 8)]
    k = (1, 4, 8)[int(np.argmax(scores))]
    model = fit_gmm(z[split != 2], k)
    low, high = np.quantile(z[split != 2], [0.005, 0.995], axis=0)
    overlap = np.all((x >= low) & (x <= high), axis=1)
    inside = ((z >= 0) & (z <= 1)).all(1)
    audit = dict(
        recordings=list(map(len, groups)),
        samples=list(map(len, (train, val, test))),
        components=k,
        val_ll=scores,
        test_ll=float(likelihood(test, model).mean()),
        in_domain=[float(inside[split == s].mean()) for s in range(3)],
        pool_overlap=float(overlap.mean()),
        model=[a.tolist() for a in model],
    )
    return likelihood(x, model), overlap, audit


def exposure(scene, pool, bounds, arrays):
    j = SCENES.index(scene)
    parts = [(j, [0, 1, 2, 3])]
    if j == 2:
        parts = [(2, [0, 1, 3])]
    if j >= 4:
        first = [4, 6, 4, 7][j - 4]
        second = [5, 6, 4, 6][j - 4]
        parts = [(first, [0, 1, 2, 3]), (second, [4, 5])]
    logs = np.zeros(len(pool))
    overlap = np.ones(len(pool), bool)
    fits = []
    for i, columns in parts:
        data = arrays[i]
        if len(columns) == 2:
            data = data[:, [0, 1, -2, -1]]
        log, ok, fit = factor(data, bounds[columns], pool[:, columns])
        logs += log
        overlap &= ok
        fits.append(dict(columns=columns, **fit))
    if j == 2:
        logs -= np.log(np.ptp(bounds[2]))
    weights = (1 - FLOOR) * np.exp(logs - logsumexp(logs)) + FLOOR / len(logs)
    assert np.isclose(weights.sum(), 1.0)
    return weights, dict(
        factors=fits,
        overlap=float(overlap.mean()),
        ess=ess(weights),
        fraction=ess(weights) / len(weights),
        n=len(weights),
        max_share=float(weights.max()),
        quantiles=np.quantile(weights, [0.05, 0.5, 0.95, 0.99]).tolist(),
        test_ll=sum(f["test_ll"] for f in fits),
        bounds=bounds.tolist(),
    )


def densities(tasks, read_only=False):
    from experiments.scenarios import DOMAINS

    from .paired_reports import SLOTS

    if read_only:
        splits = read_json(CACHE / "splits.json")
    else:
        arrays, splits = samples()
    weights, audit = {}, {}
    for scene in SCENES:
        task = next(t for t in tasks if t["scene"] == scene)
        domain = task["domain"] or DOMAINS[scene]
        bounds = domain.bounds
        assert np.array_equal(domain.features(task["cases"]), task["x"])
        pool = np.array([[c.parameters[k] for k in bounds] for c in task["cases"]])
        assert all(task["cases"] == t["cases"] for t in tasks if t["scene"] == scene)
        tag = SLOTS.get(scene, scene)
        path = CACHE / (scene + ".json.gz")
        if read_only:
            saved = read_json(path)
            w, info = np.asarray(saved["weights"]), saved["audit"]
            assert info["fields"] == list(bounds) and len(w) == len(pool)
            assert ess(w) == info["ess"] and abs(w.sum() - 1) < 1e-12
        else:
            w, info = exposure(scene, pool, np.asarray(list(bounds.values())), arrays)
            info["fields"] = list(bounds)
            write_json(path, dict(weights=w.tolist(), audit=info))
        weights[scene] = w
        audit[tag] = info
        print(tag, info["ess"], info["overlap"], info["test_ll"], flush=True)
    return weights, audit, splits


@measure_resources
def select(oracle, x, base, sources, initial, budget, cfg, weights):
    import torch

    from testing_methods.common.classification import torch_moments
    from testing_methods.manifold_transfer.selection import Gate, Model

    torch.set_num_threads(1)
    model = Model(base, x, sources)
    gate = Gate(sources["weights"], cfg, budget)
    remaining = torch.ones(len(x), dtype=torch.bool)
    exposure_mass = torch.as_tensor(weights, dtype=torch.double)
    idx, labels, queries = [], [], []
    for n in range(budget):
        start = perf_counter()
        state = model.fit(idx, labels, warmup=len(initial))
        ready = perf_counter()
        warm = n < len(initial)
        ix = torch.tensor([initial[n]]) if warm else remaining.nonzero().flatten()
        mean, var = model.predict(ix, idx, state)
        p = torch_moments(mean, var)[0].clamp(1e-15, 1 - 1e-15)
        w = gate.weights
        mix = w @ p
        if n == len(initial):
            snapshot = dict(indices=ix.tolist(), probabilities=mix.tolist())
        score = exposure_mass[ix] * mix
        j = int(score.argmax())
        i = int(ix[j])
        q = dict(
            query=n + 1,
            index=i,
            score=float(score[j]),
            probability=float(mix[j]),
            weights=w.tolist(),
            component_p=p[:, j].tolist(),
            selection_s=perf_counter() - ready,
        )
        feedback = oracle.query(i, purpose="initial" if warm else "target")
        update = perf_counter()
        idx.append(i)
        labels.append(feedback.collision)
        remaining[i] = False
        gate.update((p[:, j] if feedback.collision else 1 - p[:, j]).log())
        q.update(
            feedback=feedback.to_dict(),
            adaptation_s=ready - start + (perf_counter() - update),
        )
        queries.append(q)
    return dict(selected_indices=idx, queries=queries, snapshot=snapshot)


def weighted(order, labels, w):
    from math import fsum

    y = np.asarray(labels, bool)
    mass = y * w
    total = fsum(mass)
    top = np.argsort(-w, kind="stable")[: len(y) // 5]
    high = np.zeros_like(y)
    high[top] = y[top]
    n = len(order)
    cumulative = mass[order].cumsum()
    aurc = float(cumulative[20:].mean() / total) if total else None
    ref = (
        fsum(mass[i] * (n - max(t, 20)) for t, i in enumerate(order))
        / ((n - 20) * total)
        if total
        else None
    )
    error = abs(aurc - ref) if total else 0.0
    values = dict(
        w_aurc=aurc,
        w_r100=float(cumulative[99] / total) if total else None,
        top100=float(high[order[:100]].sum() / high.sum()) if high.any() else None,
        top_total=int(high.sum()),
        risk_total=total,
    )
    for k in NODES:
        if k <= n:
            values[f"risk{k}"] = float(cumulative[k - 1])
            error = max(error, abs(fsum(mass[order[:k]]) - cumulative[k - 1]))
    return values, float(error)


def trial(task, seed, weights, read_only=False):
    from . import robustness_replay as rr
    from .robustness_reports import record
    from .statistics import endpoints
    from .study_audit import error

    prefix, _ = rr.orders(task, seed)
    w = weights[task["scene"]]
    row = record(task, seed)
    row.update(initial=prefix, low=task["low"], budget=task["budget"])
    if task["low"]:
        public = dict(
            x=task["x"],
            base=task["base"],
            sources=task["sources"],
            initial=prefix,
            budget=task["budget"],
            cfg=rr.frozen()[1],
            weights=w,
        )
        from hashlib import sha256

        spec = dict(density=sha256(w.tobytes()).hexdigest())
        job = (select, public, "binary", None, spec)
        base, results = rr.replay(
            "naturalistic_exposure", task, seed, {"exposure": job}, read_only=read_only
        )
        row["receipts"].update(base["receipts"])
        row["error"] = base["error"]
        q = results["exposure"]["queries"]
        p = np.array([x["component_p"] for x in q])
        gate = np.array([x["weights"] for x in q])
        mix = np.sum(p * gate, axis=1)
        likelihood = np.where(
            np.array([x["feedback"]["collision"] for x in q])[:, None], p, 1 - p
        )
        eta = 4 / task["budget"]
        update = gate * likelihood
        prior = np.array(task["sources"]["weights"])
        prior = np.r_[0.5 * prior / prior.sum(), 0.25, 0.25]
        predicted = (1 - eta) * update / update.sum(1, keepdims=True) + eta * prior
        row["error"] = max(
            row["error"],
            error(
                mix - [x["probability"] for x in q],
                mix * w[results["exposure"]["selected_indices"]]
                - [x["score"] for x in q],
                np.vstack((prior, predicted[:-1])) - gate,
            ),
        )
    else:
        results = {}
    for arm, path, separate in rr.receipts(task, seed):
        result = rr.read_receipt(task, seed, path, separate)
        assert len(result["selected_indices"]) == task["budget"]
        results[arm] = result
        row["receipts"][arm] = sha256_file(path)
    for arm, result in results.items():
        indices = result["selected_indices"]
        metrics, err = endpoints(indices, task["labels"], task["outside"])
        if arm != "exposure":
            assert metrics["aurc"] == task["refs"][seed]["methods"][arm]["aurc"]
        v, delta = weighted(indices, task["labels"], w)
        key = {
            "target_only_fair_joint": "pure_feedback",
            "pooled_history": "history_pool",
            "static_prior": "static",
        }.get(arm, arm)
        row["methods"][key] = dict(
            v, aurc=metrics["aurc"], censored=1 - metrics["reach90"]
        )
        if key != arm:
            row["receipts"][key] = row["receipts"].pop(arm)
        row["error"] = max(row["error"], err, delta)
    return row


def report(rows, audit, splits):
    from .robustness_reports import BASE, FIXED, matrix, publish

    groups = {}
    keys = [
        "w_aurc",
        "w_r100",
        "top100",
        "aurc",
        "censored",
        *["risk" + str(t) for t in NODES],
    ]
    low = [r for r in rows if r["low"]]
    assert len(rows) == 370 and len(low) == 215
    for label, sub in (
        ("全部 74 项", [r for r in rows]),
        ("平台 A 48 项 / 12 块", [r for r in rows if r["library"] == "A"]),
        ("平台 B8 26 项 / 8 块", [r for r in rows if r["library"] == "B"]),
        ("低碰撞率 43 项 / 17 块", low),
    ):
        arms = sorted(
            set.union(*(set(r["methods"]) for r in sub)) - {"manifold", "exposure"}
        )
        groups["被动暴露 · " + label] = matrix(
            sub, [("manifold", a) for a in arms], keys
        )
    groups["主动暴露 · 43 项 / 17 块"] = matrix(
        low, [("exposure", a) for a in BASE], keys
    )
    lines = [
        FIXED,
        "",
        "## 观测映射与外推范围",
        "",
        "highD 按 split_index 和录像清单划分。使用第 24 帧起的 150 帧，速度来自 ego_vx_mps，纵距用 rel_x，闭合速度取 −rel_vx，净距扣除双方半车长之和。"
        "跟驰取全程有效、初始净距为正且同道前车峰值减速度大于 0.25 m/s² 的片段，制动强度取 −min(ax)。"
        "横移时长用背景车从横移 0.35 m 至 3.15 m 的首次到达帧差除以 25，要求全程可见且时长大于 0.3 s。"
        "切入用相邻前车朝本车道横移且净距为正。侧侵用相邻前后车朝本车道横移且 |rel_x|≤25 m，保留带符号的 rel_x、rel_vx。"
        "切出用同道前车横移及同侧相邻后车初始中心距 −rel_x。障碍物距离不可观测，严格独立均匀，留出似然只评可观测三维。",
        "",
        "exiD 和 inD 的录像 ID 除以 5，余 0 为测试、余 1 为验证、其余为训练。按 recordingMeta 帧率每秒抽一帧。"
        "只保留 tracksMeta 中 car、van、truck_bus、truck、bus，速度为平面速度模 2–45 m/s。xCenter、yCenter 以米计。"
        "同帧车距≤110 m，沿两车速度射线求交，沿程距离分别 d∈(5,85)、b∈(0,105) m，时差 δ=b/u−d/v，|δ|≤6 s。"
        "exiD 要求夹角余弦大于 0.7 且正弦绝对值大于 0.02，inD 要求余弦绝对值小于 0.65。"
        "设 F=(d,v,u,δ) 的联合密度，G=(u,δ) 的独立拟合密度。MD-S3 与 MD-S2 各用所在数据集的 F×G。"
        "MD-S1 用 exiD 的 F 乘相邻后车距离及速度增量联合密度，要求余弦大于 0.96、侧距 2–8 m、后距 5–80 m。"
        "MD-S4 用 inD 对向车纵向投影中点作为冲突点，以投影半长替换双方沿程距离，余弦小于 −0.85、侧距小于 12 m、纵向投影 10–110 m、|δ|≤6 s，乘 inD 的 G。"
        "这是一组运动学代理，忽略实际转向意图、信号、路网和双车依赖。各离散路线和侧别等权。",
        "",
        "各因子按登记域宽缩放，训练集以 EM 迭代 45 次拟合 1、4、8 分量对角高斯混合，分量内各维标准差至少为域宽的 8%。"
        "按验证集平均对数似然择优，用训练和验证合并重拟合。测试似然为截断前每样本自然对数密度，独立因子逐项相加。"
        "在封存离散池截断归一，w=0.95q/Σq+0.05/N。支撑重叠为池中同时落入拟合样本各维 0.5%–99.5% 区间的比例。"
        "反向入域率、分量、参数域及录像编号见 JSON。ESS=1/Σw²。",
        "",
        "|功能场景|录像数 训/验/测|样本数 训/验/测|分量|测试 LL|重叠|ESS|ESS/N|最大权重|权重 P5/P50/P95/P99|",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for tag, v in audit.items():

        def fields(k):
            return " · ".join("/".join(map(str, f[k])) for f in v["factors"])

        quant = "/".join(f"{x:.3g}" for x in v["quantiles"])
        components = "/".join(str(f["components"]) for f in v["factors"])
        lines.append(
            f'|{tag}|{fields("recordings")}|{fields("samples")}|{components}|{v["test_ll"]:.3f}|{v["overlap"]:.3%}|{v["ess"]:.1f}|{v["fraction"]:.3%}|{v["max_share"]:.3%}|{quant}|'
        )
    lines.extend(["", "|功能场景|字段及截断区间|", "|---|---|"])
    for tag, v in audit.items():
        lines.append(
            "|"
            + tag
            + "|"
            + "，".join(
                f"{k} [{a:g}, {b:g}]" for k, (a, b) in zip(v["fields"], v["bounds"])
            )
            + "|"
        )
    lines.extend(
        [
            "",
            "risk 为所选碰撞的权重和，W-R 为 risk 除以全池碰撞权重和，W-AURC 从第 21 步起平均 W-R。"
            "top100 为前 100 次在全池权重最高 20% 内的碰撞召回，平权按池序，分母为零时未定义。"
            "主动臂最大化 w 乘冻结混合碰撞概率，代替探索分数。全部汇总仅在两臂都有回执的任务配对，200 步仅适用平台 A。"
            "权重是测试库内相对暴露，不能解释为道路碰撞率。跟驰制动候选池与中心支撑不重合，结果依赖极端制动外推。切出测试样本仅 17 条。",
        ]
    )
    publish(
        "naturalistic_exposure",
        "自然驾驶暴露加权回放",
        lines,
        rows,
        groups,
        density=audit,
        splits=splits,
    )


def main(inputs=None, read_only=False):
    from . import robustness_replay as rr

    inputs = inputs or rr.tasks()
    weights, audit, splits = densities(inputs, read_only)
    rows = rr.dispatch(trial, inputs, weights, read_only)
    report(rows, audit, splits)


if __name__ == "__main__":
    main()
