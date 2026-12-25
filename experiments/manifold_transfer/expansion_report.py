"""Paired Platform B readouts before and after the blind extension."""
import json
from itertools import product

from experiments.low_rate.paired import holm
from experiments.manifold_transfer.reports import report_path
from experiments.storage import freeze, read_json, sha256_file

from . import expansion_replay as replay
from . import platform_b_expand as physical
from . import report, study_report
from .folds import OUT, SEEDS
from .statistics import paired

# Pin the original readouts used for both the extension and the consolidated report.
SOURCES = {
    "evaluation.json.gz": "9312b9ddf9e09413ecd767cd7da92a5ab73932b7bca6610c91b6eae99021849f",
    "paired.json.gz": "239841833fd902a6fc2636f7c65c666c483b99e8081946ced05fe45c5e10433c",
    "ablations.json.gz": "ab0399dfb51c977862871f8d1bd2d9889acd4451d079f0b0cab88fe22dac7654",
    "cold_start.json.gz": "02ba3221a407c6aa740b08f075f89478105ed7fe298a2a89545a314d39b65498",
    "mismatch.json.gz": "42491234b4c7ed5bbe826db9f1d492095f389484a3afd90af2742ad16d1b312b",
    "controlled_timing.json": "6504d4a6540d4dce5043a86262afec23e7e64a0a7eca13df413c9c2773f9ca7c",
    "mechanism_diagnostics.json": "629936a599a23039acd1ecb27d60c20f7214f91f48942e562ad0fb970f944ec6",
}
NAMES = {**study_report.NAMES, "full_var_lq_mismatch":"完整方差错配", "target_only_fair":"纯目标联合反馈"}
FAMILY = {("target_only_fair" if k == "target_only_fair_joint" else k):v for k,v in report.FAMILY.items()}
LABELS = {**study_report.LABELS, "auc":"AUC", "q50":"Q50", "completed":"完成查询"}
METRICS = report.METRICS + report.PREDICTION + report.TIME
PARADIGMS = ("规划及非学习型", "学习型")
WINDOWS = ("measured", "0.5", "5", "15", "30")
REMAP = {"target_only_fair_joint":"target_only_fair", "static_prior":"static"}


def source(name):
    path = OUT/name
    assert sha256_file(path) == SOURCES[name], path
    data = read_json(path)
    assert data.get("calibration", physical.FROZEN) == physical.FROZEN
    assert data.get("evaluation_sha256", SOURCES["evaluation.json.gz"]) == SOURCES["evaluation.json.gz"]
    assert data.get("new_physical_calls", data.get("native_calls", 0)) == 0
    assert 0 <= data.get("max_error", 0) < 1e-12
    return data


def paper(rows):
    for r in rows:
        assert r["calibration"] == physical.FROZEN and 0 <= r["error"] < 1e-12
        assert r.get("new_physical_calls", 0) == 0
        methods = {REMAP.get(a, a):v for a,v in r["methods"].items() if a != "joint"}
        assert len(methods) == len(r["methods"]) - int("joint" in r["methods"])
        yield dict(r, methods=methods)


def cohorts(original, extra):
    a, b = [[r for r in original if r["library"] == key] for key in ("A", "B")]
    assert len(a) == 240 and len(b) == 100
    assert {r["ads"] for r in b} == set(physical.EXISTING)
    assert not {r["ads"] for r in a}.intersection(r["ads"] for r in b + extra)
    assert len({r["ads"] for r in b + extra}) == 8
    assert all(r["library"] == "B" and r["ads"] in physical.ROUND2 for r in extra)
    groups = {"A":a, "B6":b, "B8":b+extra, "A+B6":a+b, "A+B8":a+b+extra}
    for group in (a, b, extra):
        ids = {(r["ads"], r["scene"], r["seed"]) for r in group}
        assert len(ids) == len(group)
        assert ids == {(ad, s, seed) for ad,s,_ in ids for seed in SEEDS}
    return groups


def paired_table(rows, keys=METRICS):
    arms = set.union(*(set(r["methods"]) for r in rows)) - {"manifold"}
    assert arms <= FAMILY.keys(), arms - FAMILY.keys()
    return {a:study_report.contrast(rows, "manifold", a, keys) for a in FAMILY if a in arms}


def mismatch_table(rows):
    arms = ("manifold_mismatch", "full_var_lq_mismatch", "hyperbo_mismatch", "atslg_mismatch")
    pairs = dict.fromkeys([*product(arms, ("strict", "gp50", "manifold_full")),
                           *study_report.comparisons("mismatch", rows)])
    return {
        f"{left} vs {right}": study_report.contrast(rows, left, right, study_report.DISCOVERY)
        for left, right in pairs
    }


def by_paradigm(groups):
    for key, rows in groups.items():
        yield key, rows
        for learning, label in enumerate(PARADIGMS):
            subset = [r for r in rows if (r["removed"] == "learning") == bool(learning)]
            assert subset and all(r["removed"] in ("rule", "optimization", "search", "planning", "learning")
                                  for r in subset)
            yield key+" "+label, subset


def sign_tests(groups, original):
    families = {}
    for n in (6, 8):
        raw, effects = {}, {}
        for platform, arm in product(("A", "B"), ("strict", "gp50")):
            key = platform+"/"+arm
            rows = groups["A" if platform=="A" else "B"+str(n)]
            v = paired(rows, arm, "aurc", inference=True)
            assert v["n_ads"] == (12 if platform=="A" else n)
            effects[key], raw[key] = v, v["p"]
        adj = holm(raw)
        if n == 6:
            for k in raw:
                old = k.replace("B/", "B 合并/")
                assert (raw[k], adj[k]) == (original["raw"][old], original["holm"][old])
                g, arm = old.split("/")
                assert effects[k] == original["groups"][g][arm]["aurc"]
        families["B"+str(n)] = dict(raw=raw, holm=adj, effects=effects)
    return families


def sign_lines(tests, level=2):
    lines = ["#"*level+" AURC 主比较", "",
             "对每个版本的四个对比单独组成一个检验族。双侧精确检验穷举全部 ADS 整块符号翻转，"
             "随后做 Holm 校正。原队列四项均与 paired.json.gz 一致。", "",
             "|对比|原队列差值|原始 p|Holm p|扩充后差值|原始 p|Holm p|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key in tests["B6"]["raw"]:
        parts = []
        for family in tests.values():
            parts.append(f"{family['effects'][key]['estimate']:+.6f}|{family['raw'][key]:.10g}|{family['holm'][key]:.10g}")
        lines.append("|"+key+"|"+"|".join(parts)+"|")
    return lines


def metric(k):
    for prefix, name in (("hits_", "命中"), ("completed_", "完成")):
        if k.startswith(prefix):
            win = k[len(prefix):]
            return name+" · "+("实测" if win=="measured" else win+" s")
    return LABELS.get(k, k)


def title(pair):
    names = pair.split(" vs ")
    return " 对 ".join(NAMES.get(k, k) for k in names)


def cell(v):
    if not v:
        return "—"
    ci = v["interval"]
    interval = f"[{ci[0]:+.5f}, {ci[1]:+.5f}]" if ci else "—"
    return (f"{v['tasks']}/{v['n_ads']} | {v['ours']:.5f} / {v['reference']:.5f} | "
            f"{v['estimate']:+.5f} {interval}")


def side_by_side(lines, left, right):
    lines.extend(["", "|类别|对照或配对|指标|原任务/块|原左 / 右|原差值 [95% 区间]|扩充任务/块|扩充左 / 右|扩充差值 [95% 区间]|",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|"])
    for pair in dict.fromkeys([*left, *right]):
        a, b = left.get(pair, {}), right.get(pair, {})
        for k in dict.fromkeys([*a, *b]):
            v = cell(a.get(k)) if k in a else "—|—|—"
            w = cell(b.get(k)) if k in b else "—|—|—"
            lines.append(f"|{FAMILY.get(pair, '错配')}|{title(pair)}|{metric(k)}|{v}|{w}|")


PROTOCOL = (
    "每个功能场景沿用冻结逻辑场景，历史与待测具体场景（测试用例）互斥。平台 A 预算 200，B 预算 180。"
    "同一任务先平均配对种子，再对功能场景、ADS 逐层等权。区间按 ADS 整块配对重抽样 10,000 次，种子 202。"
    "左减右，单列对照时左臂为本文方法。NLL、Brier 和达到召回阈值所需查询数越小越好。"
    "无共同观测的指标省略，单块区间未定义。跨平台按可配对 ADS 等权，单平台独有对照仅代表该平台。"
    "AURC 从第 21 次计至预算末。Oracle 归一化效率以同窗 min(t,M)/M 均值为分母。"
    "支撑半径取去重历史碰撞用例最近邻距离的中位数。R_UU(100) 限于历史支撑外碰撞用例，"
    "Cluster Recall@100 按 1.5 倍支撑半径单链接、至少两个用例成簇。"
    "第 21 次查询前预测在 A 的 1,800 和 B 的 1,100 个留出用例上计分。"
    "共同时间窗取同任务同种子参与方法中最短的全程时间，计适配、选例和实测或假设单次执行时间。"
)


def markdown(data):
    labels = dict(zip((b.name for b in physical.BANKS), ("MD-S1 匝道合流", "MD-S2 无信号交叉口",
                      "MD-S3 高速织入", "MD-S4 无保护左转"), strict=True))
    lines = ["# 平台 B 扩充与跨平台配对结果", "",
             "原平台 B 为 6 个 ADS、20 项任务。盲筛后扩至 8 个 ADS、26 项任务。"
             "扩充属于事后扩样，两个版本共享原队列。两平台合并分别为 18 和 20 个 ADS。", "",
             "第一轮三套候选均未准入。第二轮按登记顺序完成四套候选的独立验收与每场景 200 例盲筛。"
             "bcql 仅通过一项，bearl 空路提前驶离四次。录取第二套 ADS 后即停止，后三套未测试。"
             "下表仅计通过盲筛的组合。每项的 800 个历史用例和 1,200 个目标用例均不重复，背景车互撞为零。", "",
             "|新增 ADS|功能场景登记槽位|碰撞 / 1,200|安全轨迹质量有效数|最大复算误差|",
             "|---|---|---:|---:|---:|"]
    for key, v in data["native"].items():
        scene, ads = key.split("/")
        lines.append(f"|{ads}|{labels[scene]}|{v['collisions']}|{v['safe_quality']}|{v['max_error']:.3g}|")
    lines.extend(["", f"冻结摘要 `{physical.FROZEN}`。共 {len(data['receipts'])} 份回执，选例新增原生执行 0，"
                  f"最大复算误差 {data['max_error']:.3g}。MD-S3 的登记目录沿用 T 型合流名，实际为高速织入。", "",
                  PROTOCOL, "", *sign_lines(data["tests"])])
    for key, label in (("B", "平台 B"), ("A+B", "跨平台")):
        lines.extend(["", "## "+label+" 主评估"])
        side_by_side(lines, data["main"][key+"6"], data["main"][key+"8"])
        lines.extend(["", "## "+label+" 极短冷启动", "", "前缀 5，预算 100，移除固定前 100 次和六臂已查并集后评估留出预测。"])
        side_by_side(lines, data["cold"][key+"6"], data["cold"][key+"8"])
    lines.extend(["", "## RQ4 同范式历史缺失", "",
                  "学习型移除学习来源。平台 B 非学习型移除规划来源，平台 A 分别移除规则、优化或搜索来源。"
                  "平台 B 新增的 coptidice 属学习型，md_idm_policy 属规划型。各臂均复用第一阶段封存先验。"])
    for key, label in (("B", "平台 B"), ("A+B", "跨平台")):
        for suffix in ("", *(" "+p for p in PARADIGMS)):
            lines.extend(["", "### "+label+suffix])
            side_by_side(lines, data["rq4"][key+"6"+suffix], data["rq4"][key+"8"+suffix])
    return "\n".join(lines)+"\n"


def statistics(studies, rows):
    groups = cohorts(studies["evaluation"]["rows"], rows["discovery"])
    cold = cohorts(studies["cold_start"]["rows"], rows["cold_start"])
    mismatch = cohorts(studies["mismatch"]["rows"], rows["mismatch"])
    return dict(tests=sign_tests(groups, studies["paired"]),
                main={k:paired_table(v) for k,v in groups.items()},
                cold={k:paired_table(v, study_report.COLD_KEYS) for k,v in cold.items()},
                rq4={k:mismatch_table(v) for k,v in by_paradigm(mismatch)})


def main():
    physical.runtime()
    data = replay.verified()
    studies = {name: {"rows": list(paper(source(name + ".json.gz")["rows"]))}
               for name in ("evaluation", "cold_start", "mismatch")}
    studies["paired"] = source("paired.json.gz")
    data.update(statistics(studies, data["rows"]), sources=SOURCES)
    text = markdown(data)
    assert "坐标" not in text and "joint" not in text.lower()
    json.dumps(data, allow_nan=False)
    freeze(OUT/"platform_b_expansion.json.gz", data)
    report_path("platform_b_expansion").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
