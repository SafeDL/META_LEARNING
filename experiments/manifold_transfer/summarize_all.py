"""Build RQ1–RQ4 from sealed studies and the verified expansion, without selecting or training."""
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.storage import read_json, sha256_file, write_json

from . import expansion_report as tables
from . import platform_b_expand as physical
from . import report, study_report
from .banks import controls
from .evaluate import frozen
from .folds import BANKS, OUT
from .ledger import costs
from .study_replay import ABLATIONS, COLD

WINDOWS = tables.WINDOWS
RISK = ("strict", "gp50")
NAMES = tables.NAMES
ROOT = physical.ROOT


def clean_tables(data):
    """Restrict this check to publication tables, excluding maintenance paths."""
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False)
    if "joint" in raw.lower() or "坐标" in raw:
        raise ValueError("Invalid publication label")


def load():
    assert frozen()[0] == physical.FROZEN
    studies = {k.split(".")[0]:tables.source(k) for k in tables.SOURCES}
    path = OUT/"platform_b_expansion.json.gz"
    ext = read_json(path)
    assert ext["calibration"] == physical.FROZEN and ext["sources"] == tables.SOURCES
    assert ext["new_physical_calls"] == 0 and 0 <= ext["max_error"] < 1e-12
    assert ext["admission_sha256"] == sha256_file(physical.OUT/"admission_audit.json")
    assert len(ext["receipts"]) == len(ext["native"])*5*27
    for filename, digest in ext["receipts"].items():
        assert sha256_file(physical.OUT/filename) == digest
    assert [len(studies[k]["rows"]) for k in ("evaluation", "ablations", "cold_start", "mismatch",
                                             "controlled_timing")] == [378, 358, 340, 340, 4]
    for k in ("evaluation", "cold_start", "mismatch", "ablations"):
        studies[k]["rows"] = list(tables.paper(studies[k]["rows"]))
    for k in ("discovery", "cold_start", "mismatch"):
        ext["rows"][k] = list(tables.paper(ext["rows"][k]))
    original = studies["evaluation"]["rows"]
    groups = tables.cohorts(original, ext["rows"]["discovery"])
    assert tables.sign_tests(groups, studies["paired"]) == ext["tests"]
    assert len(groups["B8"]) == 130
    return studies, ext


def paired_layers(studies, ext):
    original = studies["evaluation"]["rows"]
    prev = studies["paired"]["groups"]
    main = dict(ext["main"])
    for label, data in prev.items():
        if label not in ("A", "B 合并", "真实换权", "换权且有新增"):
            main[label] = {tables.REMAP.get(k,k):v for k,v in data.items()}
    cold = dict(ext["cold"])
    for label, data in studies["cold_start"]["groups"].items():
        if label not in ("A", "B 合并"):
            cold[label] = {k.split(" vs ")[1]:v for k,v in data.items()}
    for key, result, metrics, source in (
        ("discovery", main, tables.METRICS, original),
        ("cold_start", cold, study_report.COLD_KEYS, studies["cold_start"]["rows"]),
    ):
        layers = tables.cohorts(source, ext["rows"][key])
        for tag in ("B6", "B8"):
            combined = layers["A+"+tag]
            for saturated, label in ((False, "未饱和"), (True, "饱和")):
                group = [r for r in combined if r["saturated"] == saturated]
                result["A+"+tag+" "+label] = tables.paired_table(group, metrics)
            if tag == "B8":
                result["扩充低碰撞率合并"] = result["A+B8 未饱和"]
                for sat, label in ((False, "未饱和"), (True, "饱和")):
                    rows = [r for r in layers[tag] if r["saturated"] == sat]
                    if rows:
                        result[tag+" "+label] = tables.paired_table(rows, metrics)
    reg = {k:prev[k] for k in ("真实换权", "换权且有新增")}
    assert reg["真实换权"]["detour"]["paid"]["tasks"] == 18
    assert reg["换权且有新增"]["detour"]["paid"]["tasks"] == 15
    ablation = studies["ablations"]["groups"]
    assert {k.split(" vs ")[1] for k in ablation["B 合并"]} == {*ABLATIONS, "lse_straddle"}
    rq4 = dict(ext["rq4"])
    for k, v in studies["mismatch"]["groups"].items():
        if k not in ("A", "B 合并", "B 规划型", "B 学习型"):
            rq4[k] = v
    data = dict(rq1=main, cold_start=cold, rq2=reg, rq3=ablation, rq4=rq4)
    clean_tables(data)
    return data


def timing(study):
    assert (study["workers"], study["threads"], study["device"]) == (1, 1, "cpu")
    assert all(m["new_physical_calls"] == 0 for r in study["rows"] for m in r["methods"].values())
    assert all(set(r["methods"]) == {*COLD, "gp50"} for r in study["rows"])
    # Reconstruct all five common windows from the serial per-query clocks.
    from .ledger import windows
    for row in study["rows"]:
        methods = {k:{} for k in row["methods"]}
        ts = {k:np.asarray(m["times"]) for k,m in row["methods"].items()}
        curves = {k:m["curve"] for k,m in row["methods"].items()}
        windows(methods, ts, curves)
        for k, expected in methods.items():
            assert all(row["methods"][k][n] == v for n,v in expected.items())
    return {k:v for k,v in study.items() if k != "rows"}


def mechanisms(diag):
    data = dict(low_rate={}, rss={}, weights={}, definitions=diag["definitions"])
    for key, v in diag["low_rate"].items():
        a, b = [v["curves"][m] for m in ("manifold", "no_offline_rss")]
        data["low_rate"][key] = dict(pairs=v["pairs"], prefix_gain=v["cumulative_gain_nats"][19],
            nll=[a["holdout_nll"], b["holdout_nll"]], brier=[a["holdout_brier"], b["holdout_brier"]])
    for scene, profile in diag["rss"].items():
        for ads, entry in profile["controllers"].items():
            q = entry["quantile_values"]
            rec = dict(q05_median_q95=[q[profile["quantiles"].index(i)] for i in (.05,.5,.95)],
                       rate=entry["collision_rate"])
            for arm in ("online_rss_gate", "online_rank_rss"):
                traces = [v[arm] for v in entry["gate"].values()]
                rec[arm] = {k:float(np.mean([t[k] for t in traces]))
                            for k in ("binary_gap", "rss_gap", "extra_worst_weight")}
            data["rss"][scene+"/"+ads] = rec
    for label, v in diag["weights"].items():
        data["weights"][label] = {a:[curve[i] for i in (0,20,99,-1)] for a,curve in v.items()}
    return data


def resource_stats(rows):
    data = {}
    for key, group in rows.items():
        rec = dict(runs=len(group), paid=sum(x["paid"] for x in group))
        for field in report.RESOURCES:
            v = [x[field] for x in group if x.get(field) is not None]
            op = max if field in ("cpu_mb", "gpu_mb") else sum if field == "equivalent_s" else mean
            rec[field] = op(v) if v else None
            if len(v) != len(group):
                rec[field+"_observed"] = len(v)
        data[key] = rec
    return data


def archived_predictions(original):
    manifest = read_json(OUT/"inputs.json.gz")
    assert manifest["calibration"] == physical.FROZEN
    durations = {}
    for r in original:
        if r["library"] not in ("A", "B"):
            continue
        task = dict(r)
        if r["library"] == "B":
            task["root"] = next(b for b in BANKS if b.name == r["scene"])
            path = task["root"]/"target/trials.json.gz"
        else:
            path = OUT/"measurements"/(r["digest"]+".json.gz")
        if path not in durations:
            assert sha256_file(path) == manifest["files"][str(path)]
            records = read_json(path)
            if r["library"] == "A":
                records = {r["ads"]:records}
            durations[path] = {a:np.asarray([m["seconds"] for m in rows]) for a,rows in records.items()}
        seconds = durations[path][r["ads"]]
        for name, path, _ in controls(task, r["seed"], "prediction"):
            if name == "joint":
                continue
            assert sha256_file(path) == manifest["files"][str(path)]
            result = read_json(path)["result"]
            idx = result["selected_indices"]
            assert idx[:20] == r["initial"]
            metrics, _ = costs(result, seconds)
            yield r["library"], tables.REMAP.get(name, name), dict(metrics, paid=len(idx))


def offline_resources(study):
    groups = defaultdict(list)
    for path in (OUT/"history").glob("*/*/*/training.json"):
        entry = read_json(path)
        assert sha256_file(path.parent/"target_kernel.pt") == entry["kernel"]
        groups["历史留一训练"].append(entry["resources"])
    for arm in ("hyperbo", "atslg"):
        for path in (OUT/"baselines"/arm).glob("*.json"):
            entry = read_json(path)
            assert sha256_file(path.with_suffix(".pt")) == entry["model"]
            groups["完整历史 "+tables.title(arm)].append(entry["resources"])
    assert len(study["models"]) == 24
    for item in study["models"]:
        assert item["new_physical_calls"] == 0
        spec = item["specification"]
        folder = OUT/"mismatch/models"/spec["scene"]/spec["removed"]
        for arm, resources in item["resources"].items():
            assert sha256_file(folder/(arm+".pt")) == item["models"][arm]
            groups["错配 "+tables.title(arm)].append(resources)
    return {k:dict(models=len(v), mean_wall_s=mean(r["wall_s"] for r in v),
                   peak_cpu_mb=max(r["sampled_peak_cpu_bytes"] for r in v)/2**20,
                   peak_gpu_mb=max(r["peak_cuda_allocated_bytes"] for r in v)/2**20)
            for k,v in groups.items()}


def resources(studies, ext):
    groups = defaultdict(lambda:defaultdict(list))
    original = studies["evaluation"]["rows"]
    for r in original:
        for name, metric in r["methods"].items():
            groups["原主评估 "+r["library"]][name].append(metric)
    for lib, name, metrics in archived_predictions(original):
        groups["原固定预测 "+lib][name].append(metrics)
    for key in ("ablations", "cold_start", "mismatch"):
        for r in studies[key]["rows"]:
            for name in r["paid_feedback_hash"]:
                groups["原 "+key][name].append(r["methods"][name])
    for study, rows in ext["rows"].items():
        for r in rows:
            for name in r["paid_feedback_hash"]:
                groups["扩充 "+study][name].append(r["methods"][name])
            for name, metric in r.get("prediction_resources", {}).items():
                groups["扩充 prediction"][name].append(metric)
    for r in studies["controlled_timing"]["rows"]:
        for name, v in r["methods"].items():
            groups["受控 CPU"][name].append(dict(v, paid=len(v["indices"])))
    batches = {"原主评估":[{k:studies["evaluation"][k] for k in ("wall_s","workers")}],
               "历史留一训练":[dict(wall_s=read_json(OUT/"history/training.json")["wall_s"],
                                     workers=read_json(OUT/"history/protocol.json")["workers"])],
               "受控 CPU":[dict(wall_s=studies["controlled_timing"]["wall_s"], workers=1)],
               "新增选例":[ext["batch"]]}
    for name in ("ablations", "mismatch", "cold_start"):
        batches[name] = studies[name]["batches"]
    gate = read_json(physical.OUT/"admission_audit.json")
    parts = {}
    for label, names in (("第一轮", physical.ROUND1), ("第二轮", physical.ROUND2)):
        items = [gate["candidates"][n] for n in names if "skipped" not in gate["candidates"][n]]
        parts[label+"能力"] = [r["isolated"] for r in items]
        parts[label+"盲筛"] = [s for r in items for s in r["screens"].values()]
    parts["正式采集"] = list(ext["native"].values())
    native = {k:dict(executions=sum(r["executions"] for r in rows),
              simulation_s=sum(r["simulation_s"] for r in rows), bytes=sum(r["bytes"] for r in rows),
              peak_worker_bytes=max(r["peak_worker_bytes"] for r in rows),
              max_error=max(r["max_error"] for r in rows)) for k,rows in parts.items()}
    tables_by_stage = {k:resource_stats(v) for k,v in groups.items()}
    assert sum(r["runs"] for k,v in tables_by_stage.items() if k.startswith("扩充 ")
               for r in v.values()) == len(ext["receipts"])
    return dict(native=native, stages=tables_by_stage, batches=batches, offline=offline_resources(studies["mismatch"]),
                new_physical_calls_in_selection=0,
                interrupted=studies["controlled_timing"]["interrupted"])


def fmt(value):
    return "—" if value is None else f"{value:.4f}"


def full_tables(lines, data, heading):
    lines.extend(["", "### "+heading, ""])
    for group, comparisons in data.items():
        lines.extend(["", "<details>", f"<summary>{group} · {len(comparisons)} 组配对</summary>", "",
            "|归属|对比|指标|任务/配对/块|左|右|差值|95% 区间|胜/平/负|",
            "|---|---|---|---:|---:|---:|---:|---:|---:|"])
        for pair, measures in comparisons.items():
            right = pair.split(" vs ")[-1]
            family = tables.FAMILY.get(right.removesuffix("_full").removesuffix("_mismatch"), "工程对照或消融")
            for k, m in measures.items():
                ci = m["interval"]
                interval = "—" if not ci else f"[{ci[0]:+.6f}, {ci[1]:+.6f}]"
                lines.append(f"|{family}|{tables.title(pair)}|{tables.metric(k)}|"
                             f"{m['tasks']}/{m['pairs']}/{m['n_ads']}|{m['ours']:.6f}|{m['reference']:.6f}|"
                             f"{m['estimate']:+.6f}|{interval}|{'/'.join(map(str,m['wtl']))}|")
        lines.extend(["", "</details>", ""])


def overview(lines, data, groups, keys, ref):
    lines.extend(["", "|分层|配对|任务/块|"+"|".join(map(tables.metric, keys))+"|",
                  "|---|---|---:|"+"---:|"*len(keys)])
    for group in groups:
        for name in ref:
            measures = data[group][name]
            anchor = measures[keys[0]]
            parts = []
            for key in keys:
                m = measures.get(key)
                parts.append(f"{m['ours']:.5f} ({m['estimate']:+.5f})" if m else "—")
            lines.append(f"|{group}|{tables.title(name)}|{anchor['tasks']}/{anchor['n_ads']}|"+"|".join(parts)+"|")


def ledger_lines(lines, resources):
    lines.extend(["", "## 资源账本", "",
        "各批单列墙钟，存在并发或嵌套的批次不相加。第一阶段历史留一、错配子集训练及新增回放分别计时。"
        "冷启动首批完成查询后因留出排序校验中断，第二段只读复核。受控计时另有一条中断轨迹，"
        "付费 200 次，命令约 24.5 秒，未计入受控均值。", "",
        "|阶段|工作槽|批次墙钟 s|", "|---|---:|---:|"])
    for label, batches in resources["batches"].items():
        for j, batch in enumerate(batches):
            name = {"ablations":["回归消融", "发现消融"], "mismatch":["错配离线训练", "错配回放"],
                    "cold_start":["冷启动回放", "冷启动复核"]}.get(label, [label])[j]
            lines.append(f"|{name}|{batch['workers']}|{batch['wall_s']:.2f}|")
    lines.extend(["", "以下为封存离线训练的单模型均值与单进程峰值，扩充时复用这些资产，没有重训。", "",
                  "|封存模型|个数|平均墙钟 s|主存 MiB|显存 MiB|", "|---|---:|---:|---:|---:|"])
    for name, v in resources["offline"].items():
        lines.append(f"|{name}|{v['models']}|{v['mean_wall_s']:.3f}|{v['peak_cpu_mb']:.2f}|{v['peak_gpu_mb']:.2f}|")
    lines.extend(["", "原生执行按唯一收据计数。下列存储量只计压缩轨迹文件，峰值为单进程工作集。", "",
                  "|阶段|执行|仿真 s|轨迹 MiB|工作集 MiB|最大误差|","|---|---:|---:|---:|---:|---:|"])
    for name, v in resources["native"].items():
        lines.append(f"|{name}|{v['executions']}|{v['simulation_s']:.1f}|{v['bytes']/2**20:.1f}|"
                     f"{v['peak_worker_bytes']/2**20:.1f}|{v['max_error']:.3g}|")
    lines.extend(["", "下表含封存对照的逻辑回放开销。原主评估与新增行互斥，复用参照不在冷启动、错配或消融重复入账。"
                  "查询和等效仿真秒为合计，执行、适配、选例和墙钟均为单轨迹均值，墙钟含反馈等待。"
                  "主存和显存为所见单进程峰值，未记录处留空。固定预测不重复计入主动发现，单独列出。", "",
                  "|批次|方法|轨迹|查询|等效仿真 s|执行 s|适配 s|选例 s|墙钟 s|主存 MiB|显存 MiB|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for stage, arms in resources["stages"].items():
        for name, v in arms.items():
            fields = ("equivalent_s", "execution_s", "adaptation_s", "selection_s", "wall_s", "cpu_mb", "gpu_mb")
            lines.append(f"|{stage}|{tables.title(name)}|{v['runs']}|{v['paid']}|"+"|".join(fmt(v[k]) for k in fields)+"|")


def diagnostic_lines(lines, data):
    diag = data["mechanisms"]
    lines.extend(["", "## RQ3 机制与消融", "",
        "原平台 A、B 的七项共同消融覆盖移除离线 RSS、在线绝对裕度门控、在线秩门控、平坦均匀权重、"
        "潜空间贪心、完整方差与概率上置信界。平台 B 另有 lse_straddle。两项回归消融沿用真实换权任务。"
        "本轮新增 ADS 未做这组消融。", "",
        "低碰撞率合并层中，online_rank_rss 的 AURC 点估计比冻结方法高 0.00470，NLL 低 0.00562，"
        "簇召回高 0.03270。秩变换后仍有可见收益，无法据此断言在线 RSS 总会损害发现能力。"
        "flat_uniform 的 AURC 低 0.00065，NLL 低 0.00613，簇召回高 0.05402。"
        "冻结方案在发现速度上的微小优势伴随校准和覆盖损失。上述方向按点估计描述，区间见配对表。"])
    overview(lines, data["rq3"], ("A", "B 合并", "低碰撞率合并"),
             ("aurc", "nll", "cluster100"), ["manifold vs "+a for a in ABLATIONS])
    lines.extend(["", "### 离线裕度信息与稀疏性", "",
        "前 20 次累计增益为纯碰撞预训练减联合预训练的对数损失。正值有利于联合预训练。"
        "M≤50 层仅有 20 对，前缀损失反而增加，留出 NLL 略降，Brier 略升。后续选例路径不同。", "",
        "|碰撞数|配对|前缀增益 nat|联合 / 纯碰撞 NLL|联合 / 纯碰撞 Brier|",
        "|---|---:|---:|---:|---:|"])
    for k, v in diag["low_rate"].items():
        lines.append(f"|{k}|{v['pairs']}|{v['prefix_gain']:+.6f}|{v['nll'][0]:.6f} / {v['nll'][1]:.6f}|"
                     f"{v['brier'][0]:.6f} / {v['brier'][1]:.6f}|")
    lines.extend(["", "### 跨控制器 RSS 风格差异", "",
        "以冻结轨迹上的二值似然事后选出最差与最佳来源。差值为最差减最佳，裕度项已乘 0.1。"
        "末列为同一步加入裕度项后最差源的额外权重。数据按步和种子平均，分布差异不能单独识别因果效应。", "",
        "|功能场景 / ADS|碰撞率|RSS 5% / 50% / 95%|门控|二值差|裕度差|额外权重|",
        "|---|---:|---:|---|---:|---:|---:|"])
    for key, v in diag["rss"].items():
        for arm in ("online_rss_gate", "online_rank_rss"):
            q = " / ".join(map(fmt, v["q05_median_q95"]))
            m = v[arm]
            lines.append(f"|{key}|{v['rate']:.2%}|{q}|{arm}|{m['binary_gap']:+.6f}|"
                         f"{m['rss_gap']:+.6f}|{m['extra_worst_weight']:+.6f}|")
    full_tables(lines, data["rq3"], "消融全表")


def timing_lines(lines, data):
    timing = data["controlled"]
    lines.extend(["", "### 受控单槽 CPU 计时", "",
        "i9-14900K，单进程单线程，种子 11。四项任务各七臂，共 28 条轨迹。"
        "首列时间含等待，决策时间为适配与选例之和。末五列为窗内命中均值。"
        "受控样本中本文方法墙钟长于 HyperBO、ATSLG 和 RGPE-Mean，短于严格无历史和 GP50。"
        "多批次并行回放的时间差不代表同负载加速比。", "",
        "|方法|墙钟 s|决策 s|适配 s|选例 s|执行 s|全预算|实测|0.5 s|5 s|15 s|30 s|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for arm, v in timing["mean"].items():
        keys = ("wall_s","decision_s","adaptation_s","selection_s","execution_s","hits",
                *("hits_"+w for w in WINDOWS))
        lines.append("|"+tables.title(arm)+"|"+"|".join(fmt(v[k]) for k in keys)+"|")
    full_tables(lines, {"受控 CPU":timing["comparisons"]}, "受控计时配对表")


def tradeoffs(lines, groups):
    lines.extend(["", "### 共同时间窗内的命中差", "",
        "表中为本文方法减对照。由负转正只能把盈亏转折限定在相邻假设档位之间，实测列按各自回执执行时间计算。", "",
        "|分层|对照|实测|0.5 s|5 s|15 s|30 s|", "|---|---|---:|---:|---:|---:|---:|"])
    for label, arms in groups.items():
        for a, v in arms.items():
            if "hits_measured" in v:
                lines.append(f"|{label}|{tables.title(a)}|"+"|".join(f"{v['hits_'+k]['estimate']:+.3f}"
                                                                      for k in WINDOWS)+"|")


def cleanup_lines():
    """Live inventory only. Neither the candidates nor their sizes go in the JSON."""
    inputs = read_json(OUT/"inputs.json.gz")
    assert inputs["calibration"] == physical.FROZEN
    locked = {Path(k).resolve() for k in (*inputs["files"], *inputs["banks"])}
    docs = {}
    for directory in ("docs", "results", "experiments", "testing_methods", "tests"):
        base = ROOT/directory
        if directory == "results":
            paths = [base/"README.md", base/"unified_ablation/completion.json", base/"low_rate/completion.json",
                     base/"low_rate/audit/index.json"]
        else:
            paths = [p for p in base.rglob("*") if p.suffix in (".md",".py")]
        for path in paths:
            if path.is_file() and path.resolve() != Path(__file__).resolve():
                docs[path] = path.read_text(encoding="utf-8", errors="replace").replace("\\","/").lower()

    def inventory(path, pattern):
        files, links = [], []
        if path.is_file():
            return [path], []
        for base, dirs, names in os.walk(path, followlinks=False):
            filenames = set(names)
            for name in dirs.copy()+names:
                p = Path(base)/name
                if p.is_symlink() or getattr(p.lstat(), "st_file_attributes", 0) & 1024:
                    links.append(p.resolve())
                    if name in dirs:
                        dirs.remove(name)
                elif name in filenames and p.match(pattern):
                    files.append(p)
        return files, links

    lines = ["", "## 待确认的清理候选与保留范围", "",
             "仅列核验结果，未删除文件。按 CLEAN.md 递归统计逻辑文件大小，检查重解析点、现行 inputs.json.gz "
             "文件与库引用、代码及文档、发布与核验清单。文本命中按路径或模块名检索，不能排除动态拼接。"
             "大小含受保护内容，不等于可释放容量。所有处置均待确认。", "",
             "### 旧 Risk-UCB 实现与回放", ""]
    entries = [
        ("testing_methods/history_transfer/joint_selection.py", "*", "joint_selection",
         "严格无历史仍调用此入口，仅可在拆分共用逻辑并复验后考虑退役旧采集分支。"),
        ("testing_methods/history_transfer/joint_likelihood.py", "*", "joint_likelihood",
         "离线核、历史先验与工程对照共用，保留。"),
        ("experiments/joint_likelihood/evaluation.py", "*", "joint_likelihood.evaluation",
         "旧评测编排候选，现行对照路径解析和旧发布核验仍有依赖。"),
        ("experiments/diagnostics", "*.py", "experiments.diagnostics",
         "旧计时与机制绘图入口需逐项退役，反应式交通及核验代码保留。"),
        ("results/lifelong_transfer/joint_likelihood/paid", "joint*.json.gz", "lifelong_transfer",
         "旧选择收据仍用于账本复核。"),
        *[("results/unified_ablation/"+k+"/highway", "joint*.json.gz", k,
           "旧读数与对照共存，先解除封存输入与历史发布依赖。")
          for k in ("single_seed_probe", "blind_validation", "five_seed_confirmation", "comparative_evaluation")],
        ("results/unified_ablation/supplement/reactive_traffic", "joint*.json.gz", "reactive_traffic",
         "反应式敏感性复核仍读取此目录，保留。"),
        ("results/low_rate", "joint*.json.gz", "low_rate", "只读，保留原平台 B 的审计回放。"),
    ]
    retired = [
        ("results/low_rate/pilot/highway_merge", "HW-S2 先导"),
        *[("results/low_rate/confirmation/banks/"+k, "HW-S"+str(i)+" 确认")
          for i,k in enumerate(("wide_weaving_gap_negotiation", "wide_reactive_double_cutin",
                                "wide_cutout_emergency_evasion"), 3)],
        ("results/metadrive_transfer", "早期 MetaDrive 物理库、场景排重和准入证据"),
        ("results/unified_ablation/metadrive_extension", "早期 MetaDrive 扩建与模型"),
        *[("results/unified_ablation/"+k+"/metadrive", "早期 MetaDrive 配对与核验")
          for k in ("comparative_evaluation", "five_seed_confirmation", "single_seed_probe", "rgpe")],
        ("results/atbd/interactive/pilot", "ATBD 初筛与排重黑名单"),
        ("results/atbd/cross_paradigm", "ATBD 跨范式诊断"),
        ("results/atbd/sparse_island", "W1 开发库及宽域候选筛查，含排重黑名单"),
        ("results/ds_jrt", "W1 停机与机制诊断"),
        ("results/low_rate/development/w1_joint", "W1 复核"),
    ]
    for i, (rel, pattern, token, note) in enumerate(entries+[
            (rel, "*", Path(rel).name, label+"。保留停机、排重和溯源证据。") for rel,label in retired]):
        if i == len(entries):
            lines.extend(["", "### 第 1.4 节退出库", "",
                          "下列目录退出主评测。low_rate 全部只读。早期 MetaDrive 原生库与 ATBD 黑名单还承担排重，"
                          "须核对共享来源与过往发布清单，不能整库清退。", ""])
        path = ROOT/rel
        if not path.exists():
            continue
        files, links = inventory(path, pattern)
        total = sum(p.stat().st_size for p in files)
        refs = sum(p in locked for p in files)
        hits = sum(any(q.lower() in text for q in (rel, token)) for p,text in docs.items()
                   if p != path and path not in p.parents)
        displayed = rel if pattern=="*" else rel+"/**/"+pattern
        lines.append(f"- `{displayed}` 约 {total/2**20:,.3f} MiB，{len(files):,} 个文件，"
                     f"主清单直接命中 {refs}，文本线索 {hits}，重解析点 {len(links)}。{note}")
    probes = [Path(base)/name for base, dirs, _ in os.walk(ROOT/"results") for name in dirs
              if name.lower().replace("-","").replace("_","") in {"pearl","fbrt","cgbrt"}]
    if not probes:
        lines.append("- PEARL、FBRT、CG-BRT 在实验记录中有记载，未找到同名独立结果目录，"
                     "无法可靠估计其单独容量。保留原始记录。")
    else:
        for p in probes:
            files, _ = inventory(p, "*")
            lines.append(f"- `{p.relative_to(ROOT).as_posix()}` 约 {sum(f.stat().st_size for f in files)/2**20:.3f} MiB，"
                         "保留开发与停机证据。")
    return lines


def markdown(data):
    main = data["rq1"]
    ext = main["B8"]["gp50"]
    combined = main["A+B8"]["gp50"]["aurc"]
    plan, learning = (data["rq4"]["B8 "+label]["manifold_mismatch vs gp50"]["aurc"]
                      for label in tables.PARADIGMS)
    low = data["cold_start"]["扩充低碰撞率合并"]["strict"]
    reg = data["rq2"]["真实换权"]["sdc_scissor"]
    lines = ["# RQ1–RQ4 多源历史响应迁移测试", "",
        f"平台 B 从 6 个 ADS、20 项任务扩充到 8 个 ADS、26 项任务。新增的 coptidice 通过全部四项，"
        "md_idm_policy 通过无信号交叉口与无保护左转。两套 ADS 通过后即停止盲筛。"
        "原队列与扩充队列共享既有观测，扩充结果属于事后扩样。", "",
        f"- 扩充平台 B 的 AURC 为 {ext['aurc']['ours']:.5f}，相对 GP50 变化 {ext['aurc']['estimate']:+.5f}，"
        f"Oracle 归一化效率为 {ext['efficiency']['ours']:.2%}。跨平台 20 块的 AURC 为 {combined['ours']:.5f}，"
        f"相对 GP50 提高 {100*combined['estimate']:.2f} 个百分点。",
        f"- 真实换权的 Q90 为 {reg['q90']['ours']:.2f}，比 SDC-Scissor 少 {-reg['q90']['estimate']:.2f} 次查询，"
        f"但前 100 次的新增碰撞命中少 {-reg['new100']['estimate']:.3f} 个。",
        "- 低碰撞率任务中，秩门控的发现速度、NLL 和簇召回点估计均优于冻结方案。"
        "完整消融只覆盖原队列。",
        f"- 扩充平台 B 移除同范式来源后，规划型相对 GP50 的 AURC 高 {100*plan['estimate']:.2f} 个百分点，"
        f"学习型低 {-100*learning['estimate']:.2f} 个百分点。学习型区间跨零。",
        f"- 冻结校准 SHA-256 `{physical.FROZEN}`。全部选例新增物理执行 0，"
        f"各研究最大复算误差 {data['max_error']:.3g}。", "",
        "## 阅读口径", "", tables.PROTOCOL, "",
        "主表分为自动驾驶文献、通用方法移植和工程对照。消融与错配为本文干预。"
        "A+B6 与 A+B8 分别包含 18 与 20 个 ADS。M 为目标库碰撞总数，T 为发现预算。"
        "低碰撞率合并按各平台主预算取 M < T，冷启动沿用主评估分层。"
        "原 B 的先导、确认与剔除 S2 的敏感性分析均保留。对照缺少留出快照时不补值。"
        "摘要表按左臂均值（左减右）列示，完整表的胜平负按任务统计，容差 1e-12。"
        "所有场景来自登记压力分布，结果不能用于估计道路事故率。", "",
        "## RQ1 有限预算碰撞发现", "", *tables.sign_lines(data["tests"], level=3)]
    overview(lines, main, ("A", "A 饱和", "A 未饱和", "B6", "B8", "A+B6", "A+B8",
                           "低碰撞率合并", "扩充低碰撞率合并"),
             ("aurc", "efficiency", "r100", "uu100", "cluster100", "nll", "brier", "top20"), RISK)
    tradeoffs(lines, {k:main[k] for k in ("A","B6","B8","A+B6","A+B8")})
    timing_lines(lines, data)
    full_tables(lines, main, "主评估、分层及反应式交通全表")
    lines.extend(["", "### 极短冷启动 t₀=5", "",
        "同一种子前五次随机查询，预算 100，AURC@100 和 Oracle 分母从第六次算起。"
        "首撞未达到时按 100 删失，共同首撞仅配对两臂均命中的轨迹。"
        "固定留出集再剔除六臂付费查询并集，NLL、Brier 和 Top20 只反映共同未测部分。"
        f"扩充低碰撞率层的 AURC@100 为 {low['aurc']['ours']:.5f}。"])
    overview(lines, data["cold_start"], ("A","B6","B8","A+B8","低碰撞率合并","扩充低碰撞率合并"),
             ("aurc","first_censored","hits20","hits50","r50","r100"), COLD[1:])
    full_tables(lines, data["cold_start"], "冷启动全表")
    lines.extend(["", "## RQ2 真实权重变化下的回归测试", "",
        "保留 18 个相邻权重确有变化的任务，其中 15 个出现新增碰撞。新增指相同测试用例由安全转为碰撞。"
        "先平均各功能场景内的换权轮次，再平均功能场景与策略族。只有三个策略族，区间仅描述该队列。"
        "按 max(500, Q90) 停止，未达标时按登记规则处理删失。"
        "单次仿真只需 0.5 秒时，精确求解随样本增长的三次方开销使四组等时命中差均为负。"
        "5、15、30 秒三档均转正。部分静态排序仅记录总耗时，统一计于首笔。"])
    overview(lines, data["rq2"], data["rq2"], ("q90", "new100", "hits100", "auc500"), data["rq2"]["真实换权"])
    tradeoffs(lines, data["rq2"])
    full_tables(lines, data["rq2"], "换权与新增子集全表")
    diagnostic_lines(lines, data)
    lines.extend(["", "## RQ4 同范式历史缺失", "",
        "平台 A 依次移除目标所属的规则、优化、搜索或学习来源，前三类汇总为非学习型。"
        "平台 B 移除规划来源时剩三个学习源，移除学习来源时只剩一个规划源。"
        "B6 的规划型和学习型分别为 2 块和 4 块，B8 分别为 3 块和 5 块。"
        "MD-S1 与 MD-S3 的单一规划源历史碰撞仅 1 与 3 例，单列原队列退化读数。"
        "全历史参照与错配方法使用相同支持域和失效簇。负值表示左臂在该正向指标上退化。", "",
        f"扩充平台 B 的规划型相对 GP50 在 {plan['tasks']} 项任务中为 7 胜 1 平，"
        f"学习型在 {learning['tasks']} 项中为 9 胜 9 负。两层的 AURC 差值区间分别为 "
        f"[{plan['interval'][0]:+.5f}, {plan['interval'][1]:+.5f}] 和 "
        f"[{learning['interval'][0]:+.5f}, {learning['interval'][1]:+.5f}]。"
        "学习型仅保留一个规划源，历史来源数量与范式同时变化，不能将差异完全归因于范式。"])
    strata = [k+suffix for k in ("A", "B6", "B8", "A+B6", "A+B8")
              for suffix in ("", " "+tables.PARADIGMS[0], " "+tables.PARADIGMS[1])]
    overview(lines, data["rq4"], strata, ("aurc", "r100", "cluster100", "efficiency"),
             ["manifold_mismatch vs "+r for r in ("strict","gp50","manifold_full")])
    full_tables(lines, data["rq4"], "范式错配与完整历史全表")
    ledger_lines(lines, data["resources"])
    assert "joint" not in "\n".join(lines).lower()
    lines.extend(cleanup_lines())
    text = "\n".join(lines)+"\n"
    assert "坐标" not in text
    return text


def main():
    physical.runtime()
    studies, ext = load()
    data = paired_layers(studies, ext)
    data.update(calibration=physical.FROZEN,
                sources=dict(tables.SOURCES, **{"platform_b_expansion.json.gz":sha256_file(OUT/"platform_b_expansion.json.gz")}),
                tests=ext["tests"], mechanisms=mechanisms(studies["mechanism_diagnostics"]),
                controlled=timing(studies["controlled_timing"]), resources=resources(studies, ext),
                max_error=max(ext["max_error"], *(v.get("max_error",0) for v in studies.values())),
                new_physical_calls=0)
    clean_tables(data)
    text = markdown(data)
    assert frozen()[0] == physical.FROZEN
    write_json(OUT/"summary_rq1_to_rq4.json", data)
    (OUT/"summary_rq1_to_rq4.md").write_text(text, encoding="utf-8")
    print("Verified", data["max_error"], len(text), flush=True)


if __name__ == "__main__":
    main()
