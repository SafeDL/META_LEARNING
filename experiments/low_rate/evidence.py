"""Summarize completed audits and explicitly account for the optional GP score recorder."""

import hashlib
from collections import Counter

from experiments.storage import read_json, sha256_file, write_json, write_json_text

from .design import OUT, ROOT

AUDIT = OUT/"audit"
GP = "testing_methods/baselines/response_baselines/standardized_gp.py"


def gp_bridge():
    change = read_json(ROOT/"results/provenance/source_changes.json")["source_changes"][GP]
    source = (ROOT/GP).read_text(encoding="utf-8")
    signature = ", record_scores=False"
    recorder = '        if record_scores and prescribed is None:\n            rows[-1]["pool_scores"] = probability\n'
    if source.count(signature)!=1 or source.count(recorder)!=1 or source.count("record_scores")!=2:
        raise ValueError("Unreviewed score path")
    previous = source.replace(signature,"").replace(recorder,"")
    if hashlib.sha256(previous.encode()).hexdigest()!=change["after_sha256"]:
        raise ValueError("Removing the optional recorder did not recover the maintenance digest")
    return dict(original=change["before_sha256"],maintenance=change["after_sha256"],
                current=sha256_file(ROOT/GP),maintenance_reason=change["reason"])


def build():
    bridge = gp_bridge()
    counts, tasks, physical = Counter(), Counter(), Counter()
    drifts = Counter()
    index = {}
    for platform in ("highway","metadrive"):
        reports = list((AUDIT/platform).glob("*.json.gz"))
        if len(reports)!=4:
            raise ValueError(platform)
        for path in reports:
            r = read_json(path)
            index[path.relative_to(AUDIT).as_posix()] = sha256_file(path)
            counts[platform] += sum(r["counts"].values())
            tasks[platform] += len(r["native"])
            physical[platform] += sum(t["count"] for t in r["native"].values())
            for key,diff in r["source_differences"].items():
                if set(diff)!={"implementation"}:
                    raise ValueError(key)
                old,new = (diff["implementation"][k] for k in ("archived","current"))
                if (old["standardized_gp.py"]!=bridge["original"]
                    or new["standardized_gp.py"]!=bridge["current"]
                    or old["grouped_gp.py"]!=new["grouped_gp.py"]):
                    raise ValueError(key)
                drifts[r["receipts"][key]["method"]] += 1
    if counts!={"highway":5040,"metadrive":1560} or tasks!={"highway":48,"metadrive":24}:
        raise ValueError("Cohort coverage changed")
    fixed = read_json(AUDIT/"fixed_suite.json")
    index["fixed_suite.json"] = sha256_file(AUDIT/"fixed_suite.json")
    if fixed["receipt_count"]!=348 or len(fixed["rows"])!=48:
        raise ValueError("Missing RQ4 receipts")
    write_json(AUDIT/"index.json",dict(tasks=tasks,receipts=counts,physical=physical,
               code_differences=drifts,score_recording=bridge,artifacts=index))
    lines = ["# 封存证据复核", "",
        "[核验文件及摘要](index.json) · [复现命令](../../../experiments/low_rate/README.md)", "",
        "## 发现与固定预测", "",
        "| 平台 | 任务 | 核对的原生候选 | 回执及账本 |", "|---|---:|---:|---:|"]
    for p in tasks:
        lines.append(f"| {p} | {tasks[p]} | {physical[p]} | {counts[p]} |")
    lines += ["", "逐目标核对原生标签、全库碰撞数、模型历史指纹、种子前缀、付费顺序、"
        "回执摘要和资源记录，复算发现曲线、终态、发现 AUC 及固定留出预测表。"
        "本次未重训模型，未逐帧重算全部旧库 RSS。", "",
        f"GP50 和标准化合池 GP 共 {sum(drifts.values())} 份回执对应的 standardized_gp.py "
        "存在版本差异。原始摘要到维护摘要的导入整理见"
        "[已登记变更](../../provenance/source_changes.json)。从当前源码精确移除默认关闭的 "
        "record_scores 参数与写入 pool_scores 的两行语句后，SHA-256 与维护摘要相同。"
        "该记录发生在付费选例之后，未改动默认路径的预测或选择。保留历史摘要。", "",
        "HRT-JF 的 JointPrior 按每个坐标的完整双通道构造交错矩阵。"
        "component_predictions 在联合预测完成后才提取碰撞通道。"
        "旧 W1 的不完整通道掩码错误发生在另一条只取部分行的 SourcePrior 路径。"
        "W1 的停机裁决和 U2 的计时裁决均保留。", "",
        "## 同谱系固定套件", "",
        "[逐任务账本索引和复算指标](fixed_suite.json)。逐版本核对权重文件、共同前缀、"
        "当前及前代封存标签、历史坐标互斥、348 份回执和查询终点。"
        "另核对 G4 的 48 个文件摘要。前代标签只供计分。", "",
        "| 组别 | 对照 | 配对任务 | ΔQ90 | ΔAUC@500 | Δ新增命中@100 |", "|---|---|---:|---:|---:|---:|"]
    for tag,label in (("updated","真实换权"),("updated_with_new","换权且有新增"),("fixed","固定权重")):
        methods = fixed["groups"][tag]["methods"]
        for m,record in methods.items():
            if m=="unified":
                continue
            values = record["summary"]["metrics"]
            cells = [values[k]["mean_delta"] for k in ("q90","auc_500","new_in_first_100")]
            lines.append(f"| {label} | {m} | {record['n']} | "+" | ".join(
                "未定义" if x is None else f"{x:+.4f}" for x in cells)+" |")
    lines += ["","差值为 HRT-JF 减对照。先平均同场景下的轮次，再平均场景和策略。"
              "Q90 越小越好，另两项越大越好。实际查询至少 500 次。", "",
              "| 组别 | 方法 | 任务 | 实际查询均值 | 召回@500 | 新增总数的策略等权均值 |",
              "|---|---|---:|---:|---:|---:|"]
    for tag,label in (("updated","真实换权"),("updated_with_new","换权且有新增"),("fixed","固定权重")):
        for m,record in fixed["groups"][tag]["methods"].items():
            name = "HRT-JF" if m=="unified" else m
            cells = [record["absolute"][k]["mean"] for k in ("logical_queries","recall_500","new_collisions")]
            lines.append(f"| {label} | {name} | {record['n']} | "+" | ".join(
                "未定义" if x is None else f"{x:.4f}" for x in cells)+" |")
    write_json_text(AUDIT/"summary.md","\n".join(lines)+"\n")


if __name__=="__main__":
    build()
