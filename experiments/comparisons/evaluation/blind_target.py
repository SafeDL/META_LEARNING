"""Replay the registered Continuous SAC holdout and publish the 12-ADS paired table."""

from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from filelock import FileLock

from experiments.comparisons.evaluation import confirmation as confirm
from experiments.comparisons.evaluation.cohort_scoring import score_platform
from experiments.comparisons.evaluation.replay import (
    EXPERIMENTS,
    OUTPUT,
    cohort,
    load_base_models,
    model_registry,
    paid_directory,
)
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.comparisons.joint_likelihood.calibration import highway_history
from experiments.comparisons.joint_likelihood.highway import NEW_TARGET, TARGETS
from experiments.history import model_version
from experiments.parallel import METHOD_WORKERS, initialize_worker
from experiments.storage import read_json, write_json
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources

OUT = OUTPUT / "blind_validation"
MODES = ("joint", "collision_only")


def directory(platform, scene, target, seed, experiment, mode):
    if target != NEW_TARGET:
        return paid_directory(platform, scene, target, seed, experiment, mode)
    if platform != "highway":
        raise ValueError("The Continuous SAC holdout belongs to HighwayEnv")
    return OUT / platform / "paid" / experiment / scene / target / f"seed_{seed}"


def preflight():
    if NEW_TARGET != "continuous_sac" or TARGETS != (*cohort("highway"), NEW_TARGET):
        raise ValueError("Unexpected blind target or retrospective roster")
    gate = read_json(OUTPUT / "five_seed_confirmation/gate.json")
    if gate["decision"] != "No-Go" or gate["blind_target_accessed"]:
        raise ValueError("Unexpected Phase 2 decision or holdout history")
    weights = read_json(ev.OUTPUT / "evidence_weights.json")
    if (weights["lambda_r"], weights["lambda_w"]) != (0.1, 0.1):
        raise ValueError("Unexpected calibration")
    models = {scene: list(load_base_models("highway", scene, model_registry(), MODES))
              for scene in ev.SCENES["highway"]}
    for scene in models:
        for experiment in EXPERIMENTS:
            for seed in ev.SEEDS:
                sealed = ev.OUTPUT / "paid" / experiment / scene / NEW_TARGET / f"seed_{seed}"
                for mode in ("joint", confirm.TARGET_ONLY, confirm.POOLED):
                    for suffix in ("", "_ledger"):
                        path = sealed / f"{mode}{suffix}.json.gz"
                        if not path.is_file():
                            raise FileNotFoundError(path)
    return weights, models


def report(models):
    versions = {(scene, mode): model_version(model)
                for scene, checkpoints in models.items() for mode, model, _ in checkpoints}
    data = score_platform("highway", ev.SEEDS, confirm.CONFIRMATION_METHODS, targets=TARGETS,
                          model_versions=versions, unified_directory=directory)
    confirm.validate_task_report("highway", data, targets=TARGETS)
    write_json(OUT / "highway.json", data)
    metrics = np.asarray(data["task_metrics"], dtype=float)[TARGETS.index(NEW_TARGET), ..., :3]
    lines = ["# Continuous SAC 前瞻盲测与 HighwayEnv 12 ADS 配对结果", "",
             "每项差值为 HRT-JF 减对照。发现数和 AUC 越高越好，少反馈 NLL 越低越好。",
             "每项任务按五种子平均，每个 ADS 再按四场景等权平均。全队列区间为 ADS 整块 bootstrap 95% 区间。",
             "", "| 范围 | 对照 | ΔC(200) ↑ | ΔAUC ↑ | Δ少反馈 NLL ↓ |",
             "|---|---|---:|---:|---:|"]
    checks = {}
    for method, label in ((confirm.TARGET_ONLY, "Target-only GP (Fair Joint)"), (confirm.POOLED, "Pooled GP")):
        diff = metrics[:, :, 0] - metrics[:, :, data["methods"].index(method)]
        delta = diff.mean(axis=1).mean(axis=0)
        checks[method] = {"delta": dict(zip(confirm.PRIMARY, delta.tolist())),
                          "gain_by_scene": {scene: dict(zip(confirm.PRIMARY, row.tolist()))
                                            for scene, row in zip(data["scenes"], diff.mean(axis=1) * [1, 1, -1])},
                          "positive_on_all_three": bool(np.all(delta * [1, 1, -1] > 0))}
        lines.append(f"| Continuous SAC | {label} | {delta[0]:+.2f} | {delta[1]:+.2f} | {delta[2]:+.4f} |")
        row = data["strata"]["all"][method]
        cells = [confirm.interval(row, metric) for metric in confirm.PRIMARY]
        lines.append(f"| 全部 12 ADS | {label} | " + " | ".join(cells) + " |")
    passed = all(c["positive_on_all_three"] for c in checks.values())
    conclusion = "通过" if passed else "未通过"
    lines.extend(["", f"Continuous SAC 相对两项 GP 的三项主要指标正增益验收{conclusion}。",
                  "", "[五种子任务矩阵](highway.json) · [逐场景增益与裁决](blind_target.json)", ""])
    (OUT / "blind_target.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(OUT / "blind_target.json", {"target": NEW_TARGET, "passed": passed,
               "comparisons": checks, "registered_replays": len(models)*len(MODES)*len(ev.SEEDS)*len(EXPERIMENTS),
               "new_physical_calls": 0, "models_retrained": 0})
    print("Continuous SAC holdout pass:", passed, flush=True)


def main():
    initialize_worker()
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUT / "blind_target.lock", timeout=0):
        weights, models = preflight()
        with ThreadPoolExecutor(METHOD_WORKERS) as pool:
            for scene, checkpoints in models.items():
                bank = ev.make_bank("highway", scene, NEW_TARGET)
                archives = highway_history(scene)
                jobs = {}
                for mode, model, spec in checkpoints:
                    scale = MarginScale(**spec["margin_scale"]) if mode == "joint" else None
                    sources = build_sources(model, archives, bank[0], scale)
                    sources["encoder_version"] = model_version(model)
                    context = {mode: (model, sources, scale)}
                    for seed in ev.SEEDS:
                        for experiment in EXPERIMENTS:
                            task = "highway", scene, NEW_TARGET, seed, mode, experiment
                            output = directory("highway", scene, NEW_TARGET, seed, experiment, mode)
                            jobs[pool.submit(ev.evaluate_mode, *task, bank, context, weights,
                                             destination=output)] = task
                for job in as_completed(jobs):
                    job.result()
                    print(*jobs[job], "complete", flush=True)
        report(models)


if __name__ == "__main__":
    main()
