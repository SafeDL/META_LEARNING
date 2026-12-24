"""Replay RGPE-EI and RGPE-Mean on the frozen five-seed HighwayEnv and MetaDrive cohorts."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from filelock import FileLock

from experiments.comparisons.evaluation import ablation_replay
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.paired_statistics import json_ready, paired_summary
from experiments.parallel import METHOD_WORKERS, initialize_worker
from experiments.prediction_metrics import prediction_metrics, split_candidates
from experiments.protocol import ROOT
from experiments.query import QueryLedger, run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback, compact_result, read_json, sha256_file, write_json
from testing_methods.baselines import rgpe

OUTPUT = ablation_replay.OUTPUT / "rgpe"
DISCOVERY = ("unified_base", "joint_greedy", "rgpe_ei", "rgpe_mean")
PREDICTION = ("unified_base", "rgpe")
DISCOVERY_METRICS = ("c_budget", "discovery_auc")
PREDICTION_METRICS = ("nll", "brier")
CHECKPOINTS = (0, 5, 10, 20)


def run_selector(bank, implementation, options, *, budget, native_rss):
    candidates, domain, _, reveal, _ = bank
    ledger = QueryLedger(candidates, budget, reveal, domain=domain,
                         joint_feedback=native_rss, allow_registration=False)
    result = run_isolated(
        implementation, {"candidates": candidates, "domain": domain, "budget": budget, **options},
        ledger, wall_limit_s=ev.LIMITS["wall_s"], memory_limit_bytes=ev.LIMITS["child_memory_bytes"],
    )
    if result["selected_indices"][:len(options["initial_indices"])] != options["initial_indices"]:
        raise ValueError("Replayed selection does not start with the registered prefix")
    return result, paid_feedback_hash([row["feedback"] for row in compact_feedback(ledger.records)])


def metrics_discovery(result, labels):
    curve = np.cumsum(labels[result["selected_indices"]])
    return {"c_budget": int(curve[-1]), "discovery_auc": float(curve.mean()),
            "curve": curve.tolist()}


def metrics_prediction(result, split, labels):
    if result["selected_indices"] != split["query_order"][:CHECKPOINTS[-1]]:
        raise ValueError("RGPE received a different few-shot query order")
    snapshots = result["prediction_snapshots"]
    if tuple(s["paid_queries"] for s in snapshots) != CHECKPOINTS:
        raise ValueError("Incomplete RGPE few-shot predictions")
    stats = {}
    for snapshot in snapshots:
        count = snapshot["paid_queries"]
        if snapshot["observed_indices"] != split["query_order"][:count]:
            raise ValueError("RGPE snapshot observes an unregistered prefix")
        values, bins = prediction_metrics(snapshot["probabilities"], labels, split["candidate_ids"],
                                          split["evaluation_indices"], top=(50, 100))
        stats[str(count)] = {**values, "calibration": bins}
    return stats


def validate_cache(data, specification, path):
    result = data["result"]
    selected = result["selected_indices"]
    rows = result["queries"]
    prefix = specification["initial_indices"]
    if (data["specification"] != specification or data["new_physical_calls"] != 0
            or selected[:len(prefix)] != prefix or len(selected) != specification["budget"]
            or len(set(selected)) != len(selected) or selected != [q["index"] for q in rows]
            or data["paid_feedback_hash"] != paid_feedback_hash([row["feedback"] for row in rows])):
        raise ValueError(f"RGPE receipt differs from its registered paid task at {path}")


def registered_prefix(path, bank, budget):
    saved = read_json(path)
    spec = saved["specification"]
    prefix = spec["initial"]
    if spec["budget"] != budget or len(prefix) != ev.INIT or spec["bank"] != bank[2] or (
        prefix != saved["result"]["selected_indices"][:ev.INIT]
    ):
        raise ValueError(f"Replay differs from its sealed reference at {path}")
    return prefix, saved


def run_task(platform, scene, target, seed, bank, fitted, report_metrics, methods, implementation):
    root = OUTPUT / platform / "paid" / scene / target / f"seed_{seed}"
    budget = ev.BUDGET[platform]
    paths = {k: ablation_replay.reference_path(platform, scene, target, seed, k)
             for k in ("discovery", "prediction")}
    discovery_prefix, reference = registered_prefix(paths["discovery"], bank, budget)
    if [reference["metrics"][metric] for metric in DISCOVERY_METRICS] != (
        report_metrics[methods.index("joint")][:2]
    ):
        raise ValueError(f"Published discovery metrics differ for {platform}/{scene}/{target}/{seed}")
    prediction_prefix, sealed_prediction = registered_prefix(paths["prediction"], bank, budget)
    split = split_candidates(bank[0], seed, budget=budget)
    if sealed_prediction["specification"]["query_order"] != split["query_order"]:
        raise ValueError("The sealed prediction order differs from its evaluation split")
    truth = bank[4]
    shared = {"platform": platform, "scene": scene, "target": target, "seed": seed,
              "bank": bank[2], "implementation": implementation}
    pair = {
        method: dict(zip(DISCOVERY_METRICS, report_metrics[methods.index(sealed)][:2]))
        for method, sealed in zip(DISCOVERY[:2], ("joint", "joint_greedy"), strict=True)
    }
    predictions = {"unified_base": {str(k): sealed_prediction["metrics"]["predictions"][str(k)]
                                    for k in CHECKPOINTS}}
    receipts = {}
    for arm in (*DISCOVERY[2:], "rgpe_prediction"):
        predict = arm == "rgpe_prediction"
        experiment = "prediction" if predict else "discovery"
        acquisition = "mean" if predict or arm == "rgpe_mean" else "ei"
        count = CHECKPOINTS[-1] if predict else budget
        order = split["query_order"][:count] if predict else None
        prefix = prediction_prefix if predict else discovery_prefix
        specification = {
            **shared, "arm": arm, "initial_indices": prefix, "query_order": order,
            "budget": count, "reference": sha256_file(paths[experiment]),
        }
        path = root / f"{arm}.json.gz"
        if path.is_file():
            data = read_json(path)
            validate_cache(data, specification, path)
        else:
            options = {"fitted_history": fitted, "initial_indices": prefix, "seed": seed,
                       "acquisition": acquisition, "query_order": order,
                       "snapshot_counts": CHECKPOINTS if predict else ()}
            result, feedback_hash = run_selector(
                bank, rgpe.select, options, budget=count, native_rss=platform == "highway"
            )
            data = {
                "specification": specification, "result": compact_result(result),
                "paid_feedback_hash": feedback_hash, "new_physical_calls": 0,
                "metrics": (metrics_prediction(result, split, truth()) if predict
                            else metrics_discovery(result, truth())),
            }
            validate_cache(data, specification, path)
            write_json(path, data)
        result = data["result"]
        receipts[arm] = {"file": path.relative_to(ROOT).as_posix(), "sha256": sha256_file(path),
                         "resources": result["resources"], "model_inference_s": result["model_inference_s"],
                         "adaptation_s": sum(q["adaptation_s"] for q in result["queries"]),
                         "selection_s": sum(q["selection_s"] for q in result["queries"])}
        if predict:
            predictions["rgpe"] = data["metrics"]
        else:
            pair[arm] = data["metrics"]
    return {"discovery": pair, "prediction": predictions, "receipts": receipts}


def summarize(matrix, targets, methods, baseline, lower):
    return paired_summary(np.asarray(matrix), ads_ids=targets, ads_families=targets,
                          methods=methods, baseline=baseline, lower_better=lower)


def publish(platform, saved, targets, scenes, seeds, rows, fits):
    discovery = [[[[[rows[t, s, seed]["discovery"][m][metric] for metric in DISCOVERY_METRICS]
                    for m in DISCOVERY] for seed in seeds] for s in scenes] for t in targets]
    calibration = {}
    for k in CHECKPOINTS:
        metrics = [[[[[rows[t, s, seed]["prediction"][m][str(k)][metric]
                       for metric in PREDICTION_METRICS] for m in PREDICTION]
                     for seed in seeds] for s in scenes] for t in targets]
        calibration[str(k)] = {"task_metrics": metrics, "summary": summarize(
            metrics, targets, PREDICTION, "rgpe", (True, True)
        )}
    results = {
        "platform": platform, "targets": targets, "scenes": scenes, "seeds": seeds,
        "budget": ev.BUDGET[platform], "discovery_methods": DISCOVERY,
        "discovery_metrics": DISCOVERY_METRICS, "discovery_task_metrics": discovery,
        "paired_discovery": {
            arm: summarize(discovery, targets, DISCOVERY, arm, (False, False))
            for arm in DISCOVERY[2:]
        },
        "prediction_methods": PREDICTION, "prediction_metrics": PREDICTION_METRICS,
        "fixed_feedback_prediction": calibration, "history_fits": fits,
        "receipts": [dict(target=t, scene=s, seed=seed, **rows[t, s, seed]["receipts"])
                     for t in targets for s in scenes for seed in seeds],
        "comparison_report_sha256": sha256_file(saved), "new_physical_calls": 0, "models_retrained": 0,
    }
    lines = [
        f"# RGPE on {platform}", "",
        f"{len(targets) * len(scenes)} tasks across {len(targets)} ADSs and {len(seeds)} seeds. "
        "The two acquisition functions share fitted historical GPs. Few-shot prediction uses the "
        "same paid feedback order and untouched holdout as Unified-Base.", "",
        "## Discovery", "", "| Method | Collisions at budget | Discovery AUC |",
        "|:---|---:|---:|",
    ]
    for method, values in zip(DISCOVERY, np.asarray(discovery).mean(axis=(0, 1, 2)), strict=True):
        lines.append(f"| {method} | {values[0]:.3f} | {values[1]:.3f} |")
    lines.extend(["", "| Comparison | Paired collision gain [95% CI] | Paired AUC gain [95% CI] |",
                  "|:---|---:|---:|"])
    for arm, summary in results["paired_discovery"].items():
        stats = summary["paired"]
        for j, method in enumerate(DISCOVERY):
            if method != arm:
                values = [f"{stats['gain'][j][i]:+.3f} [{stats['gain_ci_low'][j][i]:+.3f}, "
                          f"{stats['gain_ci_high'][j][i]:+.3f}]" for i in range(2)]
                lines.append(f"| {method} relative to {arm} | {values[0]} | {values[1]} |")
    lines.extend(["", "## Fixed-feedback calibration", "",
                  "| Paid queries | Unified-Base NLL | RGPE NLL | Unified-Base Brier | RGPE Brier |",
                  "|---:|---:|---:|---:|---:|"])
    for count, row in calibration.items():
        values = np.asarray(row["task_metrics"]).mean(axis=(0, 1, 2))
        lines.append(f"| {count} | {values[0, 0]:.4f} | {values[1, 0]:.4f} | "
                     f"{values[0, 1]:.4f} | {values[1, 1]:.4f} |")
    write_json(OUTPUT / f"{platform}.json", json_ready(results))
    (OUTPUT / f"{platform}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(platform, workers):
    if not (OUTPUT.parent / "supplement/resource_summary.json").is_file():
        raise ValueError("Run the supplemental regression and resource gate first")
    source = ablation_replay.OUT / platform / "paired_results.json"
    published = read_json(source)
    targets, scenes, seeds = published["targets"], published["scenes"], published["seeds"]
    if scenes != list(ablation_replay.SCENES[platform]) or seeds != list(ev.SEEDS) or (
        len(targets) != {"highway": 12, "metadrive": 6}[platform]
    ):
        raise ValueError(f"Unexpected registered {platform} discovery cohort")
    results, fits = {}, {}
    implementation = {"selector": sha256_file(Path(rgpe.__file__)),
                      "replay": sha256_file(Path(__file__))}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j, scene in enumerate(scenes):
            print(platform, scene, "verifying native banks", flush=True)
            history, banks, _ = ablation_replay.scene_inputs(platform, scene)
            if set(banks) != set(targets):
                raise ValueError(f"Unexpected registered targets for {platform}/{scene}")
            started = perf_counter()
            fitted = rgpe.fit_history(history)
            fits[scene] = {
                "wall_s": perf_counter() - started, "rss_center": fitted[0], "rss_scale": fitted[1],
                "parameters": {archive.source_id: np.exp(model.parameters).tolist()
                               for archive, model in zip(history, fitted[2], strict=True)},
            }
            jobs = {
                pool.submit(run_task, platform, scene, target, seed, banks[target], fitted,
                            published["task_metrics"][i][j][k], published["methods"],
                            implementation): (target, scene, seed)
                for i, target in enumerate(targets) for k, seed in enumerate(seeds)
            }
            for number, future in enumerate(as_completed(jobs), 1):
                key = jobs[future]
                results[key] = future.result()
                print(platform, *key, f"{number}/{len(jobs)} verified", flush=True)
    publish(platform, source, targets, scenes, seeds, results, fits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=ablation_replay.SCENES)
    parser.add_argument("--workers", type=int, choices=range(1, METHOD_WORKERS + 1), default=METHOD_WORKERS)
    args = parser.parse_args()
    initialize_worker()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUTPUT / f"{args.platform}.lock", timeout=0):
        run(args.platform, args.workers)
