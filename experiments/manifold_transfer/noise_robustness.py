"""Paired label perturbations on the evaluator side of the disclosure boundary."""

from dataclasses import replace
from hashlib import sha256

import numpy as np

from . import robustness_replay as rr
from .folds import histories
from .paired_reports import SLOTS
from .robustness_reports import BASE, FIXED, KEYS, matrix, publish
from .study_audit import intervention

ARMS = (*BASE, "online_rank_rss")
CONDITIONS = ("boundary", "uniform05", "uniform10")
NAME = "noise_robustness"


def flip_probability(r, tau):
    assert tau > 0
    return 0.2 * np.exp(-np.abs(r) / tau)


def random_fields(scene, ads, seed, count):
    code = sha256(f"{scene}/{ads}/{seed}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(code[:16], "little"))
    return rng.random(count), rng.normal(0, 0.1, count)


def calibration(history):
    assert all(a.role == "history" for a in history)
    r = np.concatenate([np.abs(a.continuous_margin[~a.collision]) for a in history])
    ceiling = np.quantile(r, 0.25)
    near = r[r <= ceiling]
    tau = float(np.median(near))
    assert tau > 0
    return dict(total=len(r), near=len(near), ceiling=float(ceiling), tau=tau)


def perturb(execution, rss, draw, tau, condition):
    f = execution.feedback
    p = (
        flip_probability(rss, tau)
        if condition == "boundary"
        else (0.05 if condition == "uniform05" else 0.10)
    )
    return replace(
        execution, feedback=replace(f, collision=bool(f.collision ^ (draw < p)))
    )


class Jitter:
    def __init__(self, scale, noise):
        self.scale, self.noise = scale, noise
        self.indices = []

    def transform(self, value):
        return (
            self.scale.transform(value)
            + self.noise[self.indices[-1] if np.ndim(value) == 0 else self.indices]
        )


def jitter_rank(oracle, noise, **public):
    from testing_methods.manifold_transfer.ablations import select

    scale = Jitter(public["scale"], noise)

    class PaidOnly:
        def query(self, index, *, purpose):
            f = oracle.query(index, purpose=purpose)
            scale.indices.append(index)
            return f

    public["scale"] = scale
    return select(oracle=PaidOnly(), **public)


def noise_jobs(task, seed, condition, tau):
    prefix, _ = rr.orders(task, seed)
    u, z = random_fields(task["scene"], task["ads"], seed, len(task["labels"]))
    jobs = {}
    for a in ARMS:
        fn, args, rss = rr.study_replay.inputs(task, a, prefix, task["budget"], seed)
        if a == "online_rank_rss" and condition == "boundary":
            fn = jitter_rank
            args["noise"] = z

        # For binary-only selectors, compute p using the paid evaluator row and redact RSS.
        def disclose(i, execution, c=condition):
            return perturb(execution, task["rows"][i]["rss"], u[i], tau, c)

        jobs[condition + "." + a] = (
            fn,
            args,
            "strict" if rss else "binary",
            disclose,
            dict(tau=tau),
        )
    return jobs


def trial(task, seed, scales, read_only=False):
    tau = scales[task["scene"]]["tau"]
    base = rr.record(task, seed)
    u, _ = random_fields(task["scene"], task["ads"], seed, len(task["cases"]))
    for arm in ARMS:
        base["methods"][arm] = rr.clean(task, seed, arm)
    base["rates"] = {}
    for condition in CONDITIONS:
        jobs = noise_jobs(task, seed, condition, tau)
        row, results = rr.replay(NAME, task, seed, jobs, read_only=read_only)
        base["methods"].update(row["methods"])
        base["receipts"].update(row["receipts"])
        base.update(initial=row["initial"], budget=row["budget"])
        base["error"] = max(base["error"], row["error"])
        for label, r in results.items():
            arm = label.split(".")[1]
            idx = r["selected_indices"]
            y = task["labels"][idx]
            margins = np.array([task["rows"][i]["rss"] for i in idx])
            flips = np.array([q["feedback"]["collision"] for q in r["queries"]]) ^ y
            expected = (
                0.2 * np.exp(-np.abs(margins) / tau)
                if condition == "boundary"
                else {"uniform05": 0.05, "uniform10": 0.10}[condition]
            )
            assert np.array_equal(flips, u[idx] < expected)
            groups = dict(
                distant_miss=(abs(margins) > tau) & ~y,
                all=np.ones(len(y), bool),
                collision=y,
                safe=~y,
                near=abs(margins) <= tau,
                far=(margins > tau) & ~y,
            )
            base["rates"][label] = {
                k: [int(flips[g].sum()), int(g.sum())] for k, g in groups.items()
            }
            for k, (num, denom) in base["rates"][label].items():
                base["methods"][label]["flip_" + k] = num / denom if denom else None
            if arm in ("online_rank_rss", "manifold"):
                public = jobs[label][1].copy()
                public.setdefault("arm", arm)
                if "noise" in public:
                    scale = Jitter(public["scale"], public["noise"])
                    scale.indices = idx
                    public["scale"] = scale
                base["error"] = max(base["error"], intervention(r, public))
    return base


def report(rows, scales):
    keys = (*KEYS, "censored")
    contrasts = [(c + "." + a, a) for c in CONDITIONS for a in ARMS]
    groups = {"相对无噪回执 · 43 项 / 17 块": matrix(rows, contrasts, keys)}
    for c in CONDITIONS:
        groups[c] = matrix(
            rows, [(c + ".manifold", c + "." + a) for a in ARMS[1:]], keys
        )
    lines = [
        FIXED,
        "",
        "每个场景仅从历史未碰撞样本取 |RSS| 的下四分位内样本为近失，τ 为其中位数。两平台均取封存的归一化最小 RSS 裕度。"
        "boundary 的翻转概率为 0.20 exp(−|RSS|/τ)，均匀对照为 5% 和 10%。"
        "按功能场景、ADS、种子固定随机流，按候选序号取同一均匀数，只在查询付费后翻转。"
        "边界工况的秩门控在标准化后叠加独立 N(0,0.1²) 抖动，其他 RSS 使用者不加抖动。"
        "全部指标用无噪底标。差值为含噪减无噪，前三个召回指标下降和 NLL 上升均表示退化。",
        "",
        "|功能场景|历史非碰撞|近失数|四分位上界|τ|",
        "|---|---:|---:|---:|---:|",
    ]
    for tag, v in scales.items():
        lines.append(
            f'|{tag}|{v["total"]}|{v["near"]}|{v["ceiling"]:.6g}|{v["tau"]:.6g}|'
        )
    lines += [
        "",
        "翻转率按各臂实际付费记录汇总。近区为 |RSS|≤τ，远安全区要求未碰撞且 RSS>τ，没有满足该条件的已付费记录。另列 |RSS|>τ 的未碰撞远区，负裕度仍表示安全包络被侵入。分母为零记缺失。各任务的分子和分母见 JSON。",
        "",
        "|工况及方法|总体|碰撞|非碰撞|近区|远安全区|远区未碰撞|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    rates = {}
    for label, _ in contrasts:
        rates[label] = {}
        cells = []
        for k in ("all", "collision", "safe", "near", "far", "distant_miss"):
            num, den = np.sum([r["rates"][label][k] for r in rows], axis=0)
            rates[label][k] = float(num / den) if den else None
            cells.append(f"{num/den:.3%}" if den else "—")
        lines.append("|" + label + "|" + "|".join(cells) + "|")
    publish(
        NAME, "近失边界反馈噪声", lines, rows, groups, scales=scales, flip_rates=rates
    )


def main(inputs=None, read_only=False):
    tasks = [t for t in (inputs or rr.tasks()) if t["low"]]
    scales = {
        s: calibration(histories(s)[0]) for s in sorted({t["scene"] for t in tasks})
    }
    print(scales, flush=True)
    rows = rr.dispatch(trial, tasks, scales, read_only)
    report(rows, {SLOTS.get(k, k): v for k, v in scales.items()})


if __name__ == "__main__":
    main()
