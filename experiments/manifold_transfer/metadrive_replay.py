"""History-only prior fitting and isolated replay of the admitted native revisions."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch

from experiments.initialization import initial_indices
from experiments.manifold_transfer.reports import report_path
from experiments.parallel import initialize_worker
from experiments.rss import measurement_contract
from experiments.storage import read_json, sha256_file, write_json
from testing_methods.baselines import recent
from testing_methods.common.response import ResponseArchive, archive_fingerprints
from testing_methods.history_transfer.joint_learning import load, source_subset, train_target
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources
from testing_methods.history_transfer.training import DEFAULT

from . import lazy_nystrom_scaling as fixed
from . import metadrive_regression as md
from .folds import OUT, SEEDS
from .robustness_reports import matrix, publish

CACHE = OUT / "paid/metadrive_regression"
ROOT = md.OUT
NAME = "metadrive_regression"


def demand(domain):
    bounds = domain.bounds
    ramp = "merge_speed_mps" in bounds
    speed, offset = ("merge_speed_mps", "arrival_delta_s") if ramp else ("first_speed_mps", "first_offset_s")
    return [("ego_distance_m", "<=", float(np.mean(bounds["ego_distance_m"]))),
            ("ego_speed_mps", ">=", float(np.mean(bounds["ego_speed_mps"]))),
            (speed, ">=", float(np.mean(bounds[speed]))),
            (offset, "abs<=", float(np.mean(np.abs(bounds[offset]))))]


def rank(oracle, candidates, domain, method, initial_indices, history):
    # Each invocation runs in its own spawned process. Only replace the platform-specific geometry.
    from experiments.comparisons.regression.fixed_replay import fixed_selector
    from testing_methods.baselines.birchler_greedy import method as birchler
    from testing_methods.baselines.detour import method as detour
    from testing_methods.baselines.sdc_scissor import method as scissor
    from testing_methods.baselines.spectre import method as spectre

    initialize_worker()
    for module in (birchler, detour, scissor, spectre):
        module.parameter_features = lambda s: domain.features([s])[0]
    spectre.DEMAND_RULES[candidates[0].kind] = demand(domain)
    if method in ("detour", "sdc_scissor"):
        history = [(s, bool(y)) for h in history for s, y in zip(h.scenarios, h.collision, strict=True)]
    return fixed_selector(candidates, oracle, method=method, initial_indices=initial_indices, history=history)


def read_bank(task, version, split):
    key = f'{task["scene"]}/{task["ads"]}/v{version}/{split}'
    path = ROOT / key / "trials.json.gz"
    assert sha256_file(path) == task["hashes"][key]
    return read_json(path)


def public_history(task):
    a, scene = task["ads"], task["scene"]
    domain, old, candidates = md.pools(md.platform.BANKS[int(scene[-1])-1])
    archives = []
    for i in range(int(task["version"][1:]) + 1):
        rows = read_bank(task, i, "history")
        assert len(rows) == len(old) and all(r["version"] == i and r["ads"] == a for r in rows)
        archives.append(ResponseArchive(
            f"v{i}", a, a, "history", old, np.array([r["collision"] for r in rows]),
            np.array([[r["clearance"], np.inf] for r in rows]),
            provenance=dict(contract=dict(actor=task["weights"][i], scene=scene),
                            record_ids=[r["file_sha256"] for r in rows]), domain=domain,
            rss_margin=np.array([r["rss"] for r in rows]), rss_contract=measurement_contract()))
    return domain, candidates, archives


def prepare(task):
    domain, cases, archives = public_history(task)
    folder = ROOT / "models" / task["scene"] / task["ads"]
    kernel = folder / "kernel.pt"
    halves = np.split(np.random.default_rng(81001).permutation(800), 2)
    train = [replace(source_subset(archives[0], idx), source_id=f"h0_training_fold_{i}")
             for i, idx in enumerate(halves)]
    if not kernel.with_suffix(".json").exists():
        start = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        train_target(train, kernel, lambda_r=.1, config=replace(DEFAULT, device="cuda"))
        torch.cuda.synchronize()
        write_json(kernel.with_suffix(".json"), dict(wall_s=perf_counter()-start, sha256=sha256_file(kernel),
                                                     peak_gpu_bytes=torch.cuda.max_memory_allocated()))
    base, meta = load(kernel)
    assert meta["history_fingerprints"] == archive_fingerprints(train)
    kernel_info = read_json(kernel.with_suffix(".json"))
    assert kernel_info["sha256"] == sha256_file(kernel)
    offline = {"kernel": kernel_info}
    fingerprints = archive_fingerprints(archives)
    for method in ("hyperbo", "atslg"):
        path = folder / task["version"] / (method + ".pt")
        if not path.with_suffix(".json").exists():
            start = perf_counter()
            prior = recent.train(archives, method)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(prior, path)
            write_json(path.with_suffix(".json"), dict(wall_s=perf_counter()-start,
                       history=fingerprints, sha256=sha256_file(path)))
        receipt = offline[method] = read_json(path.with_suffix(".json"))
        assert receipt["history"] == fingerprints and receipt["sha256"] == sha256_file(path)
        if method == "hyperbo":
            task[method] = torch.load(path, weights_only=True, map_location="cpu")
    sources = build_sources(base, archives, cases, MarginScale(**meta["margin_scale"]))
    task.update(base=base, history=archives, cases=cases, domain=domain, sources=sources,
                x=domain.features(cases), offline=offline)
    print("prepared", task["scene"], task["ads"], task["version"], flush=True)


def reveal_current(task):
    v = int(task["version"][1:]) + 1
    rows = read_bank(task, v, "target")
    digest = task["hashes"][f'{task["scene"]}/{task["ads"]}/v{v}/target']
    task.update(labels=np.array([r["collision"] for r in rows]), rows=rows, digest=digest,
                durations=np.array([r["seconds"] for r in rows]),
                inputs=dict(digest=digest, history=archive_fingerprints(task["history"]),
                            models={k: r["sha256"] for k, r in task["offline"].items()}))


def path_for(task, seed, arm, serial):
    return (CACHE / ("serial" if serial else "parallel") / task["scene"] / task["ads"] /
            task["version"] / str(seed) / (arm + ".json.gz"))


def replay(task, seed, arm, serial=False):
    path = path_for(task, seed, arm, serial)
    fixed.execute(task, arm, seed, initial_indices(len(task["cases"]), 20, seed), path)


def score(task, seed, serial=False):
    paths = {a: path_for(task, seed, a, serial) for a in fixed.ARMS}
    previous = read_bank(task, int(task["version"][1:]), "target")
    results = {a: read_json(p)["result"] for a, p in paths.items()}
    row = dict(library="B", scene=task["scene"], ads=task["ads"], seed=seed, version=task["version"],
               methods={}, receipts={a: sha256_file(p) for a, p in paths.items()}, digest=task["digest"],
               new_physical_calls=0, error=task["error"])
    return fixed.measure(row, dict(task, previous=[r["collision"] for r in previous]), results)


def run():
    initialize_worker()
    audit = read_json(ROOT / "admission_audit.json")
    assert sha256_file(ROOT / "protocol.json") == audit["protocol"]
    protocol = read_json(ROOT / "protocol.json")
    if audit["stop"]:
        return report(audit, [], [], [])
    tasks = []
    for item in audit["rows"]:
        if item["admitted"]:
            task = dict(ads=item["ads"], scene=item["scene"], version=item["version"], error=audit["error"],
                        hashes={k: v["sha256"] for k, v in audit["banks"].items()},
                        weights=protocol["weights"][item["ads"]])
            prepare(task)
            tasks.append(task)
    for t in tasks:
        reveal_current(t)
    examples = []
    for a in md.FAMILIES:
        matching = [t for t in tasks if t["ads"] == a]
        if matching:
            examples.append(matching[0])
    examples = examples[:3]
    for t in examples:
        for a in fixed.ARMS:
            replay(t, SEEDS[0], a, True)
    with ThreadPoolExecutor(14) as pool:
        jobs = [pool.submit(replay, t, s, a) for t in tasks for s in SEEDS for a in fixed.ARMS]
        for j in as_completed(jobs):
            j.result()
    rows = [score(t, s) for t in tasks for s in SEEDS]
    serial = [score(t, SEEDS[0], True) for t in examples]
    report(audit, tasks, rows, serial)


def report(audit, tasks, rows, serial):
    fresh = [v for v in audit["banks"].values() if not v["reused"]]
    seconds = sum(r["execution_wall_sum_s"] for r in fresh)
    lines = [fixed.NOTES, "", "仅以空路通过、历史至少 5 次碰撞、本轮至少 15 次碰撞、两版至少 10 例标签改变准入。"
             "PPO-TS2C 为迭代检查点，SB3-PPO 从原包连续训练两轮各 20,000 步，"
             "CCPPO、CL-PPO、IPPO 为跨域版本修订。所有版本均以单个谱系为统计块。",
             "", f'原生新采集 {audit["fresh"]} 例，逐例耗时合计 {seconds:.2f} 秒，'
             f'只读复用 {audit["reused"]} 例，另做空路 {audit["isolated"]} 次。'
             "下文新增物理调用为选例阶段口径。每个功能场景使用互斥的 800 例历史与 1,200 例测试用例。",
             "", "|谱系|轮次|功能场景|历史|前代|本轮|标签改变|新增|准入|", "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for r in audit["rows"]:
        lines.append(f'|{r["ads"]}|{r["version"]}|{r["scene"]}|{r["history"]}|{r["previous"]}|'
                     f'{r["current"]}|{r["hamming"]}|{r["added"]}|{"、".join(r["reasons"]) or "通过"}|')
    meta = dict(native=audit["native_calls"], reused=audit["reused"], training=audit["training"]["updates"],
                audit_sha256=sha256_file(ROOT / "admission_audit.json"), admission=audit["rows"],
                native_wall_sum_s=seconds, native_error=audit["error"])
    if audit["stop"]:
        lines += ["", "准入不足 8 项或 3 个 ADS 块，按协议停止，不报告方法读数。"]
        from .paired_reports import ANCHOR, PROTOCOL
        write_json(OUT / (NAME+".json.gz"), dict(**meta, rows=[], groups={}, calibration=ANCHOR,
                   new_physical_calls=0, max_error=audit["error"], nonfinite=0))
        report_path(NAME).write_text("\n".join(["# 原生换权盲准入", PROTOCOL, *lines]), encoding="utf8")
        return
    offline = [{k: t[k] for k in ("ads", "scene", "version", "offline")} for t in tasks]
    total = sum(v["wall_s"] for t in tasks for v in t["offline"].values() if "history" in v)
    total += sum({t["offline"]["kernel"]["sha256"]: t["offline"]["kernel"]["wall_s"] for t in tasks}.values())
    assert len(rows) == 5*len(tasks) and len(serial) == 3
    subset = [r for r in rows if r["methods"]["manifold"]["new"] >= 5]
    pairs = [(a, b) for a in fixed.FITS for b in fixed.ARMS if a != b]
    full = matrix(rows, pairs, fixed.KEYS)
    bench = matrix(serial, pairs, fixed.KEYS)
    groups = {"全部准入任务": full, "新增至少 5 例": matrix(subset, pairs, ["new100"]),
              "受控串行三轨迹": bench}
    lines += ["", f'准入 {len(tasks)} 项 / {audit["blocks"]} 块，新增至少 5 例的有 {len(subset)//5} 项。'
              "种子 11、23、37、53、71。停止于 min(1200, max(500, Q90))。"
              "核沿用平台 A 单源协议，以初代历史随机两半训练并冻结，再逐轮追加已执行的独立历史档案。"
              f"串行离线训练共 {total:.2f} 秒，含 HyperBO 和未参与十臂回放的 ATSLG。"
              "前代在待测池的标签仅在评估端用于准入与新增碰撞计分。", "",
              "四个回归对照沿用原选择器，按登记范围与路线独热编码移植特征。SPECTRE 需求规则采用近自车距离、"
              "高自车速度、高首车速度与小到达时差，阈值为登记区间两端的均值，时差两端先取绝对值。"
              "NLL 取共同前缀后 1,180 例，未提供预测快照的排序臂记为未定义。"
              "四个推断后端前 201 次决策逐项一致。受控计时取登记顺序前三个合格谱系各首项、种子 11。",
              "", *fixed.timing_lines(full, bench, serial)]
    publish(NAME, "MetaDrive 同谱系真实换权回归", lines, rows, groups, **meta, offline=offline,
            offline_s=total, controlled=serial)


if __name__ == "__main__":
    run()
