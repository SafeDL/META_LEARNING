"""Paired whole-ADS estimates and fixed-pool sensitivity analyses."""
import json
from collections import defaultdict

import numpy as np

from experiments.low_rate.paired import effect
from experiments.manifold_transfer.reports import report_path
from experiments.plotting.manuscript.theme import _find_forbidden_hits
from experiments.storage import read_json, sha256_file, write_json, write_json_text

from . import naturalistic_gmm as gmm
from . import naturalistic_gmm_bank as bank
from . import naturalistic_gmm_eval as ng
from . import naturalistic_gmm_report as published
from .folds import OUT, SEEDS
from .report import ADS_NAMES

ADS = {a: gmm.ADS[a] for a in bank.TARGETS}
ADS.update({key: name for key, name in ADS_NAMES.items() if "(Hist)" not in name})
REGISTRY = {name: key for key, name in ADS.items()}
assert len(REGISTRY) == len(ADS) == 20
BASELINES = published.REFERENCES
PRIMARY = ("hyperbo", "huang_bo_rf", "atslg", "rgpe_mean", "gp50", "strict")


def safe(text):
    assert _find_forbidden_hits(text) == []
    return text


def pair(rows, difference, *, lower=False):
    """Preserve the registry key order when drawing paired ADS blocks."""
    tasks = defaultdict(dict)
    for row in rows:
        d = difference(row)
        if d is None:
            continue
        ads = REGISTRY.get(row["ads"], row["ads"])
        cell = tasks[ads, row["scene"]]
        assert row["seed"] not in cell and np.isfinite(d)
        cell[row["seed"]] = d
    if not tasks:
        return None
    blocks = defaultdict(list)
    deltas = {}
    for (ads, scene), values in sorted(tasks.items()):
        assert sorted(values) == SEEDS
        d = float(np.mean([values[s] for s in SEEDS]))
        blocks[ads].append(d)
        deltas[ADS[ads] + "/" + scene] = d
    means = {ADS[a]: float(np.mean(v)) for a, v in blocks.items()}
    stats = effect([(v, 1) for v in means.values()])
    direction = -1 if lower else 1
    worst = min(deltas, key=lambda k: direction*deltas[k])
    wins = sum(direction*x > 1e-12 for x in deltas.values())
    losses = sum(direction*x < -1e-12 for x in deltas.values())
    stats.update(tasks=len(deltas), pairs=5*len(deltas), task_delta=float(np.mean(list(deltas.values()))),
                 wtl=[wins, len(deltas)-wins-losses, losses], worst=worst, worst_delta=deltas[worst],
                 block_deltas=means)
    if len(means) > 1:
        loo = {a: float(np.mean([v for b, v in means.items() if b != a])) for a in means}
        stats.update(leave_one_out=loo, minimum=min(loo.values()), maximum=max(loo.values()),
                     omit_min=min(loo, key=loo.get), omit_max=max(loo, key=loo.get))
    return stats


def compare(rows, left, right, metric="aurc"):
    def difference(r):
        a, b = (r["methods"][k][metric] for k in (left, right))
        return None if a is None or b is None else a-b
    return pair(rows, difference, lower=metric in ("nll", "nll20", "brier"))


def wide(ablations, expansion):
    from .expansion_report import paper, source
    original = [r for r in source("evaluation.json.gz")["rows"] if r["library"] in ("A", "B")]
    index = {(r["scene"], r["ads"], r["seed"]): r for r in paper(original + expansion["rows"]["discovery"])}
    rows = []
    for r in ablations["rows"]:
        match = index.pop((r["scene"], r["ads"], r["seed"]))
        assert all(match[k] == r[k] for k in ("digest", "initial", "saturated", "budget"))
        for k in ("aurc", "r100", "uu100", "cluster100", "nll"):
            assert r["methods"]["manifold"][k] == match["methods"]["manifold"][k]
        rows.append(dict(r, methods={**match["methods"], **r["methods"]}))
    assert not index
    return rows


def robustness(rows, roster, tasks, ads):
    results = {arm: compare(rows, "manifold", arm) for arm in roster}
    assert all((v["tasks"], v["n_ads"]) == (tasks, ads) for v in results.values())
    return results


def boxes(data):
    """Rescore fixed trajectories. Only the recall denominator and event indicator change."""
    roster = ("manifold", *BASELINES, *ng.ABLATIONS, "manifold_m4")
    reg = read_json(bank.REG)
    meta = read_json(bank.SUMMARY)
    test = data["reality"]["test"]
    assert test == read_json(ng.TEST) and test["split"] == 2
    masks = {}
    for scene in gmm.SCENES:
        physical = np.asarray([v["row"][1:] for v in reg["plans"][scene]["target"]["cases"]])
        membership = ng.test_scores(scene, physical, test["models"][scene])[:, 2:].T.astype(bool)
        assert np.all(~membership[0] | membership[1])
        for ads in bank.TARGETS:
            path = bank.BANKS / scene / "target" / ads / "trials.json.gz"
            assert sha256_file(path) == meta["scenes"][scene][ads]["trials_sha256"]
            y = np.asarray([r["collision"] for r in read_json(path)], bool)
            masks[scene, gmm.ADS[ads]] = np.vstack((y, y & membership))
    counts = {a: np.zeros(3, int) for a in roster}
    valid = []
    for r in data["rows"]["discovery"]:
        labels = masks[r["scene"], r["ads"]]
        totals = labels.sum(1)
        assert totals[0] == r["total_collisions"]
        methods = {}
        for a in roster:
            m = r["methods"][a]
            hits = labels[:, m["selected_indices"]]
            assert (np.flatnonzero(hits[0])+1).tolist() == m["hits_at"]
            counts[a] += hits.sum(1)
            if totals.min():
                scores = hits.cumsum(1)[:, 20:].mean(1) / totals
                assert abs(scores[0]-m["aurc"]) < 1e-12
                methods[a] = dict(aurc=m["aurc"], box95=float(scores[1]), box99=float(scores[2]))
        if methods:
            valid.append(dict(r, methods=methods))
    assert len(valid) == 39*5
    summary = {}
    for arm, values in counts.items():
        n, mid, high = values.tolist()
        old = data["reality"]["pooled"][arm]
        assert n == old["n"] and abs(mid/n-old["box95"]) < 1e-12 and abs(high/n-old["box99"]) < 1e-12
        summary[arm] = dict(hits=n, box95=mid, box99=high, fraction95=mid/n, fraction99=high/n)
    contrasts = {a: {k: compare(valid, "manifold", a, k) for k in ("aurc", "box95", "box99")}
                 for a in (*PRIMARY[:3], "gp50", "strict", "no_offline_rss", "prob_ucb")}
    return dict(counts=summary, pool=sum(v.sum(1) for v in masks.values()).tolist(),
                tasks=len(valid)//5, contrasts=contrasts,
                excluded=[list(k) for k, v in masks.items() if v[0].any() and not v[1].any()])


def final_step(rows):
    assert len(rows) == 210 and all(r["error"] < 1e-10 for r in rows)

    def summarize(part):
        d = [r["hits"] for r in part]
        result = dict(n=len(part), different=sum(r["latent"] != r["probability"] for r in part),
                      wins=d.count(1), ties=d.count(0), losses=d.count(-1))
        for k in ("aurc", "hits"):
            stats = pair(part, lambda r: r[k])
            stats["max_abs"] = max(abs(r[k]) for r in part)
            result[k] = stats
        return result

    sparse = [r for r in rows if r["total"] < 180]
    assert len(sparse) == 100
    return dict(direction="probability minus latent", verified=len(rows), max_error=max(r["error"] for r in rows),
                positive=summarize(rows), sparse=summarize(sparse), rows=rows)


def f3b(data, terminal, ablations, expansion):
    all_wide = wide(ablations, expansion)
    low = [r for r in all_wide if not r["saturated"]]
    slices = published.slices(data["rows"]["discovery"])
    assert {(r["scene"], r["ads"], r["seed"]) for r in terminal} == {
        (r["scene"], r["ads"], r["seed"]) for r in slices["positive"]}
    roster = (*BASELINES, *ng.ABLATIONS, "manifold_m4")
    results = dict(wide=robustness(all_wide, PRIMARY, 74, 20),
                   low=robustness(low, (*BASELINES, *ng.ABLATIONS, "online_rank_rss"), 43, 17),
                   positive=robustness(slices["positive"], roster, 42, 8),
                   sparse=robustness(slices["sparse"], roster, 20, 7))
    excluded = {a: results["sparse"][a]["leave_one_out"]["COptiDICE"] for a in ("no_offline_rss", "hyperbo")}
    return dict(bootstrap=dict(draws=10000, seed=202, unit="ADS"), direction="Ours minus reference",
                robustness=results, sparse_without_coptidice=excluded, boxes=boxes(data), terminal=final_step(terminal))


def brief(data):
    out = dict(hyperbo={k: v["hyperbo"]["estimate"] for k, v in data["robustness"].items()},
               sparse_without_coptidice=data["sparse_without_coptidice"], boxes=data["boxes"]["counts"]["manifold"],
               terminal={k: v for k, v in data["terminal"]["positive"].items() if k not in ("aurc", "hits")},
               max_error=data["terminal"]["max_error"])
    print(safe(json.dumps(out, allow_nan=False)), flush=True)


def calibration(probabilities, labels):
    """ECE and sufficient statistics for both deterministic 10-bin partitions."""
    p, y = np.asarray(probabilities, float), np.asarray(labels, bool)
    assert p.shape == y.shape == (1100,) and np.all((p >= 0) & (p <= 1))
    values = dict(nll=float(-np.log(np.where(y, p, 1-p).clip(1e-15, 1)).mean()),
                  brier=float(np.square(p-y).mean()))
    width = np.minimum((p*10).astype(int), 9)
    for name, chunks in (("width", [np.flatnonzero(width == i) for i in range(10)]),
                         ("frequency", np.split(np.argsort(p, kind="stable"), 10))):
        bins = [dict(n=len(ix), sum_p=float(p[ix].sum()), hits=int(y[ix].sum()),
                     predicted=float(p[ix].mean()) if len(ix) else None,
                     observed=float(y[ix].mean()) if len(ix) else None) for ix in chunks]
        assert sum(b["n"] for b in bins) == len(y)
        values["bins_"+name] = bins
        values["ece_"+name] = sum(abs(b["sum_p"]-b["hits"]) for b in bins)/len(y)
    return values


RATIOS = {"1+3": ("r13_a", "r13_b", "r13_c"), "2+2": ("r22_a", "r22_b", "r22_c"),
          "3+1": ("r31_a", "r31_b", "r31_c")}
F2_KEYS = ("aurc", "r100", "nll20")


def average_ratios(methods):
    """Average subsets inside one task and seed, before any block aggregation."""
    for ratio, group in RATIOS.items():
        result = {}
        for k in F2_KEYS:
            values = [methods[a][k] for a in group]
            assert all(v is None for v in values) or all(v is not None for v in values)
            result[k] = None if values[0] is None else float(np.mean(values))
        methods[ratio] = result


def summarize_ratios(rows):
    layers = published.slices(rows)
    parts = {k: layers[k] for k in ("positive", "sparse", "low")}
    for k, n, blocks in (("planning", 13, 3), ("learning", 29, 5)):
        parts[k] = [r for r in layers[k] if r["total_collisions"]]
        assert len(parts[k]) == n*5 and len({r["ads"] for r in parts[k]}) == blocks
    contrasts = (("2+2", "1+3"), ("2+2", "3+1"), ("3+3", "2+2"))
    groups = {}
    all_subsets = sum(RATIOS.values(), ())
    for name, subset in parts.items():
        means = {a: {k: published.macro(subset, a, k) for k in F2_KEYS}
                 for a in (*all_subsets, *RATIOS, "3+3")}
        ranges = {}
        for ratio, members in {**RATIOS, "all": all_subsets}.items():
            ranges[ratio] = {}
            for k in F2_KEYS:
                values = [means[a][k] for a in members]
                ranges[ratio][k] = [min(values), max(values)]
        pairs = {a+" vs "+b: {k: compare(subset, a, b, k) for k in F2_KEYS} for a, b in contrasts}
        groups[name] = dict(tasks=len(subset)//5, means=means, ranges=ranges, contrasts=pairs)
    return groups


def summarize_ablation(rows, arms, mismatch=False):
    result = {arm: {k: compare(rows, "manifold", arm, k)
                    for k in ("aurc", "r100", "uu100", "cluster100", "nll20")} for arm in arms}
    if mismatch:
        for arm in ("manifold", *arms):
            stats = compare(rows, arm, "strict")
            stats["loss_rate"] = stats["wtl"][2]/stats["tasks"]
            result.setdefault("vs_strict", {})[arm] = stats
    return result


def summarize_calibration(rows):
    """ADS-macro scores plus pooled sufficient statistics for the reliability curves."""
    result = {}
    for arm in rows[0]["methods"]:
        result[arm] = {}
        for step in ("20", "50", "100"):
            scores = [r["methods"][arm][step] for r in rows]
            samples = [dict(ads=r["ads"], scene=r["scene"], methods={arm: s})
                       for r, s in zip(rows, scores, strict=True)]
            averages = {k: published.macro(samples, arm, k)
                        for k in ("nll", "brier", "ece_width", "ece_frequency")}
            for name in ("bins_width", "bins_frequency"):
                bins = []
                for i in range(10):
                    n, prob, hits = (sum(s[name][i][k] for s in scores) for k in ("n", "sum_p", "hits"))
                    bins.append(dict(n=n, hits=hits, sum_p=prob, predicted=prob/n if n else None,
                                     observed=hits/n if n else None))
                assert sum(b["n"] for b in bins) == len(rows)*1100
                averages[name] = bins
            result[arm][step] = averages
    return result


def interval(s):
    if not s:
        return "—"
    if not s["interval"]:
        return f"{s['estimate']:+.5g}"
    lo, hi = s["interval"]
    return f"{s['estimate']:+.5g} [{lo:+.5g}, {hi:+.5g}]"


def contrast_cells(values):
    cells = [interval(values[k]) for k in ("aurc", "r100", "uu100", "cluster100", "nll20")]
    s = values["aurc"]
    return [*cells, "/".join(map(str, s["wtl"])), f"{s['worst']}（{s['worst_delta']:+.5g}）"]


def family_tables(data, cohorts, mismatch):
    identity = data["m1_identity"]
    family_mismatch = {"mismatch": "范式错配", "mismatch_multi": "多源错配", "mismatch_a": "平台 A",
                       "mismatch_b_planning": "平台 B 非学习", "mismatch_b_learning": "平台 B 学习"}
    family_cohorts = {"low": "宽域低碰撞率", **family_mismatch, "all": "自然驾驶全队列",
                      "positive": "自然驾驶主队列", "sparse": "真稀疏层"}
    lines = ["## 族间动态门控对照", "",
             "与固定初始门控、完整方法构成三级嵌套门控对照。保留全部历史分支和两条目标分支的残差拟合与预测。"
             "各历史源在历史族内等权，以各源碰撞概率的均值更新历史族权重。历史族、共享特征分支和原始特征分支的初始权重"
             "与回注比例均为 1/2、1/4、1/4。每条轨迹的前 20 次查询相同。", "",
             f"平台 B 学习层仅有一个历史源（M=1）。Ours 的逐步对照使用 {identity['original']} 条原始回执"
             f"和 {identity['replay']} 条独立隔离重放回执，均核对封存逐步权重和任务指标。"
             f"与 Ours 逐步比较时，"
             f"{identity['exact_indices']}/{identity['trajectories']} 条轨迹的选例顺序完全相同，"
             f"逐步量最大绝对差为 {identity['max_trajectory_diff']:.5g}，"
             f"五项指标最大绝对差为 {identity['max_metric_diff']:.5g}。"
             f"全部 {data['trajectories']} 条轨迹的 NumPy 复算最大绝对误差为 {data['max_error']:.5g}。", "",
             "前两表按标题顺序相减，NLL@20 越低越好。各指标仅纳入有定义的配对任务。"
             "多源错配为剔除单源平台 B 学习层后的 56 项 / 15 块。"
             "自然驾驶全队列的 48 项任务均计入 NLL@20，其中 42 项有碰撞，可计算 AURC。"]
    for key, heading in (("ours_minus_family", "Ours 减族间动态门控"),
                         ("family_minus_frozen", "族间动态门控减固定初始门控")):
        lines.extend(["", f"### {heading}", "",
                      "|队列|AURC|R(100)|R_UU(100)|碰撞簇召回率@100|NLL@20|AURC 胜/平/负|最差任务及差值|",
                      "|---|---|---|---|---|---|---|---|"])
        for cohort, title in family_cohorts.items():
            lines.append("|" + "|".join([title, *contrast_cells(data[key][cohort])]) + "|")
    lines.extend(["", "### 范式错配下的负迁移", "",
                  "各方法的 AURC 差均以严格无历史为参照。负迁移比例按 AURC 下降的任务数占比计算。", "",
                  "|错配层|Ours 差|负迁移比例|族间动态门控差|负迁移比例|固定初始门控差|负迁移比例|",
                  "|---|---|---|---|---|---|---|"])
    for cohort, title in family_mismatch.items():
        cells = [title]
        for arm in ("manifold", "family_only_gate", "frozen_init_gate"):
            s = data["vs_strict"][cohort][arm]
            cells.extend([interval(s), f"{s['loss_rate']:.2%}（{s['wtl'][2]}/{s['tasks']}）"])
        lines.append("|" + "|".join(cells) + "|")
    return [*lines, ""]


def markdown(data):
    labels = dict(zip(data["arms"], ("仅保留嵌入", "原始特征残差", "固定初始门控", "纯贝叶斯门控"), strict=True))
    mismatch = {"mismatch": "范式错配", "mismatch_a": "平台 A",
                "mismatch_b_planning": "平台 B 非学习", "mismatch_b_learning": "平台 B 学习"}
    cohorts = {"low": "宽域低碰撞率", **mismatch, "all": "自然驾驶全队列",
               "positive": "自然驾驶主队列", "sparse": "真稀疏层"}
    lines = ["# 固定预算失效发现补充核验", "",
             "每项任务先平均五个种子，再对每套 ADS 的有效场景取均值，最后对 ADS 等权平均。"
             "差值按表头顺序相减，95% 区间用种子 202 整块配对重抽 10,000 次。", "",
             "## 同骨架干预", "", "差值为 Ours 减干预方法。NLL 越小越好。", "",
             "|队列|干预|AURC|R(100)|R_UU(100)|碰撞簇召回率@100|NLL@20|AURC 胜/平/负|最差任务及差值|",
             "|---|---|---|---|---|---|---|---|---|"]
    for cohort, title in cohorts.items():
        for arm, label in labels.items():
            values = data["f1"][cohort][arm]
            lines.append("|" + "|".join([title, label, *contrast_cells(values)]) + "|")
    lines.extend(["", "### RQ4 范式错配下的负迁移", "",
                  "AURC 差为各方法减严格无历史。负迁移比例按任务计，分子为 AURC 低于严格无历史的任务数。", "",
                  "|错配层|方法|AURC 差|负迁移比例|", "|---|---|---|---|"])
    for cohort, title in mismatch.items():
        for arm, label in {"manifold": "Ours", **labels}.items():
            s = data["f1"][cohort]["vs_strict"][arm]
            lines.append(f"|{title}|{label}|{interval(s)}|{s['loss_rate']:.2%}（{s['wtl'][2]}/{s['tasks']}）|")
    lines.extend(["", "## 四源配比", "", "配比按非学习源与学习源的顺序列示。每类先在同一任务和种子内平均三组。"])
    for name, title in (("positive", "主队列"), ("sparse", "真稀疏层"), ("low", "低率四场景"),
                        ("planning", "非学习目标"), ("learning", "学习目标")):
        group = data["f2"][name]
        lines.extend(["", f"### {title}（{group['tasks']} 项）", "",
                      "|子集或配比|AURC|R(100)|NLL@20|", "|---|---|---|---|"])
        for key, row in group["means"].items():
            lines.append("|" + key + "|" + "|".join(f"{row[k]:.5f}" for k in F2_KEYS) + "|")
        for key, row in group["contrasts"].items():
            lines.append("|" + key + "|" + "|".join(interval(row[k]) for k in F2_KEYS) + "|")
        lines.extend(["", "|配比|子集 AURC 范围 [min, max]|", "|---|---|"])
        for key in (*RATIOS, "all"):
            lo, hi = group["ranges"][key]["aurc"]
            label = "all（9 组）" if key == "all" else key
            lines.append(f"|{label}|[{lo:.5f}, {hi:.5f}]|")
    lines.extend(["", "## 固定前缀概率校准", "", "每条轨迹使用相同的 1,100 例留出集。两种 ECE 均使用 10 箱。", "",
                  "|方法|已查询|NLL|Brier|等宽 ECE|等频 ECE|", "|---|---|---|---|---|---|"])
    for a, steps in data["f3a"].items():
        for k, v in steps.items():
            lines.append(f"|{published.METHOD[a]}|{k}|{v['nll']:.5f}|{v['brier']:.5f}|"
                         f"{v['ece_width']:.5f}|{v['ece_frequency']:.5f}|")
    b = data["f3b"]
    lines.extend(["", "## 整块敏感性与终步准则", "", "|队列|对照|AURC 差|任务等权|剔除后最小值|剔除后最大值|",
                  "|---|---|---|---|---|---|"])
    for group, title in (("wide", "宽域"), ("low", "低碰撞率"), ("positive", "主队列"), ("sparse", "真稀疏层")):
        for a, s in b["robustness"][group].items():
            label = published.METHOD.get(a, "在线安全裕度秩")
            lines.append(f"|{title}|{label}|{interval(s)}|{s['task_delta']:+.5f}|"
                         f"{s['minimum']:+.5f}（{s['omit_min']}）|{s['maximum']:+.5f}（{s['omit_max']}）|")
    boxes_data = b["boxes"]
    lines.extend(["", "### 自然支撑分位盒", "", "占比以各方法的总命中次数为分母。", "",
                  "|方法|总命中|95%盒内命中（占比）|99%盒内命中（占比）|", "|---|---|---|---|"])
    for a, hits in boxes_data["counts"].items():
        lines.append(f"|{published.METHOD[a]}|{hits['hits']}|{hits['box95']}（{hits['fraction95']:.2%}）|"
                     f"{hits['box99']}（{hits['fraction99']:.2%}）|")
    lines.extend(["", f"在 {boxes_data['tasks']} 项共同有效任务上，差值为 Ours 减对照。", "",
                  "|对照|原 AURC 差|95%盒内 AURC 差|99%盒内 AURC 差|", "|---|---|---|---|"])
    for a, stats in boxes_data["contrasts"].items():
        cells = [interval(stats[k]) for k in ("aurc", "box95", "box99")]
        lines.append("|" + "|".join([published.METHOD[a], *cells]) + "|")
    t = b["terminal"]["positive"]
    lines.extend(["", "### 终步准则", "",
                  f"将终步从潜均值改为预测概率，{t['n']} 条轨迹中有 {t['different']} 条改变选点，"
                  f"{t['wins']} 条增加一次命中，{t['losses']} 条减少一次命中。"
                  f"AURC 差为 {interval(t['aurc'])}，终态命中差为 {interval(t['hits'])}。", ""])
    if "family_only_gate" in data:
        lines.extend(family_tables(data["family_only_gate"], cohorts, mismatch))
    return safe("\n".join(lines))


def publish(data):
    path = OUT / "mechanism_calibration.json.gz"
    text = markdown(data)
    safe(json.dumps(data, ensure_ascii=False, allow_nan=False))
    if not path.exists():
        write_json(path, data)
    else:
        assert read_json(path) == data
    md = report_path("mechanism_calibration")
    if not md.exists():
        write_json_text(md, text)
    else:
        assert md.read_text(encoding="utf-8") == text
