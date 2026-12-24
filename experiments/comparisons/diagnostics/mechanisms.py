"""Evaluate historical coverage and online transfer mechanisms on frozen target banks."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from filelock import FileLock
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from experiments.comparisons.diagnostics.resources import SUPPLEMENT
from experiments.comparisons.evaluation import ablation_replay
from experiments.comparisons.evaluation.rgpe import (
    CHECKPOINTS,
    DISCOVERY_METRICS,
    metrics_discovery,
    metrics_prediction,
    registered_prefix,
    run_selector,
    validate_cache,
)
from experiments.comparisons.evaluation.rgpe import (
    OUTPUT as RGPE_OUTPUT,
)
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.comparisons.joint_likelihood.highway import CROSS_ARCHITECTURE, IN_FAMILY
from experiments.history import model_version
from experiments.paired_statistics import json_ready, paired_summary
from experiments.parallel import COLLECTION_WORKERS, initialize_worker
from experiments.prediction_metrics import split_candidates
from experiments.protocol import ROOT
from experiments.query import PaidExecution
from experiments.rss import measurement_contract, trajectory_margin
from experiments.scenarios import features
from experiments.source_registration import specification_matches
from experiments.storage import compact_result, read_json, sha256_file, write_json
from testing_methods.baselines import joint_selection, supplemental_selection
from testing_methods.common.response import shared_domain
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources

OUTPUT = SUPPLEMENT / "diagnostics"
FREEDOM = {
    "noise": ("raw_margin_noise",),
    "private_lengths": ("log_collision_lengthscale", "log_rss_lengthscale"),
    "noise_and_private_lengths": supplemental_selection.EXTRA_PARAMETERS,
}
FOCUS_META = {"roundabout_yield": "target_linear_mpc", "curve_following": "di_drive_macro_dqn"}
FOR_PLATFORM = {
    "coverage_exploration": ("unified_base", "adaptive", "quota"),
    "implicit_evidence": ("explicit", "implicit"),
    "online_parameters": ("unified_base", *FREEDOM),
    "source_count": ("sources_8", "sources_2", "sources_4", "sources_6"),
}
TABLES = ("coverage_attribution", *FOR_PLATFORM)


def compact_highway_bank(bank):
    candidates, domain, fingerprint, reveal, truth = bank
    by_id = {case.scenario_id: case for case in candidates}

    @lru_cache(maxsize=len(candidates))
    def paid(scenario_id):
        run = reveal(by_id[scenario_id])
        margin = trajectory_margin(run.trajectory)["minimum_margin"]
        if not np.isfinite(margin):
            raise FloatingPointError(f"Nonfinite RSS in the sealed execution {scenario_id}")
        feedback = replace(run.feedback, safety=replace(run.feedback.safety, rss_margin=margin),
                           rss_contract=measurement_contract())
        return PaidExecution(feedback, [])

    def compact(case):
        return paid(case.scenario_id)

    return candidates, domain, fingerprint, compact, truth


def historical_distances(history, candidates, domain):
    query = features(candidates, domain=domain if domain is not None else shared_domain(history))
    recorded = np.unique(np.concatenate([a.x for a in history]), axis=0)
    spacing = cKDTree(recorded).query(recorded, k=2)[0][:, 1]
    radius = float(np.quantile(spacing, 0.9))
    source_distances = {}
    for archive in history:
        collisions = archive.x[archive.collision]
        if len(collisions):
            source_distances[archive.source_id] = cKDTree(collisions).query(query)[0]
    if not source_distances:
        return radius, np.ones(len(query)), np.ones(len(query), dtype=bool), source_distances
    nearest = np.min(list(source_distances.values()), axis=0)
    support = nearest <= radius
    exploration = -np.expm1(-0.5 * (nearest / radius) ** 2)
    return radius, exploration, ~support, source_distances


def coverage_row(scene, target, labels, outside, source_distances, radius, report, target_index,
                 scene_index):
    support = ~outside
    overlap = (labels & support).sum()
    union = (labels | support).sum()
    methods = report["methods"]
    values = np.asarray(report["task_metrics"][target_index][scene_index], dtype=float)
    joint = values[:, methods.index("joint")].mean(axis=0)
    frozen = values[:, methods.index("joint_frozen")].mean(axis=0)
    target_only = values[:, methods.index("target_only_unfrozen_50")].mean(axis=0)
    nearest = np.min(list(source_distances.values()), axis=0)[labels] if source_distances else []
    means = {source: float(distance[labels].mean()) if labels.any() else None
             for source, distance in source_distances.items()}
    return {
        "scene": scene, "target": target, "history_radius": radius, "exact_coordinate_overlap": 0,
        "candidate_collisions": int(labels.sum()), "historical_support_count": int(support.sum()),
        "covered_collisions": int(overlap), "coverage": float(overlap / labels.sum()) if labels.any() else None,
        "jaccard_on_candidate_grid": float(overlap / union) if union else None,
        "mean_nearest_historical_collision": float(np.mean(nearest)) if len(nearest) else None,
        "mean_distance_per_source": means,
        "nearest_single_source": min(means, key=means.get) if means and labels.any() else None,
        "gain_over_target_only": joint[0] - target_only[0],
        "dynamic_weight_discovery_gain": joint[0] - frozen[0],
        "dynamic_weight_nll_gain": frozen[3] - joint[3],
    }


def correlation(rows, left, right):
    pairs = [(r[left], r[right]) for r in rows if r[left] is not None and r[right] is not None
             and np.isfinite([r[left], r[right]]).all()]
    values = np.asarray(pairs)
    if len(pairs) < 3 or np.any(values.std(axis=0) == 0):
        return {"rho": None, "tasks": len(pairs)}
    return {"rho": float(np.corrcoef(rankdata(values, axis=0), rowvar=False)[0, 1]), "tasks": len(pairs)}


def evaluate_arm(platform, scene, target, seed, bank, experiment, arm, options, reference, split,
                 reference_digest, model_id, qualification, outside, family_mask):
    prediction = experiment == "prediction"
    budget = CHECKPOINTS[-1] if prediction else ev.BUDGET[platform]
    prefix = reference["specification"]["initial"]
    order = split["query_order"][:budget] if prediction else None
    path = OUTPUT / "paid" / platform / scene / target / f"seed_{seed}" / f"{arm}_{experiment}.json.gz"
    spec = {
        "platform": platform, "scene": scene, "target": target, "seed": seed, "arm": arm,
        "experiment": experiment, "initial_indices": prefix, "query_order": order,
        "budget": budget, "bank": bank[2], "reference": reference_digest, "model": model_id,
        "intervention": qualification,
    }
    if path.exists():
        data = read_json(path)
        recorded = data["specification"]["intervention"]
        if not specification_matches(recorded, qualification, source_fields={
            **ev.SELECTOR_SOURCE,
            "supplemental_selector_sha256": "testing_methods/baselines/supplemental_selection.py",
        }):
            raise ValueError(f"Diagnostic intervention differs at {path}")
        spec["intervention"] = recorded
    else:
        task = {**options, "initial_indices": prefix, "query_order": order,
                "snapshot_counts": CHECKPOINTS if prediction else (0,)}
        selector = (supplemental_selection.select if {"coverage_policy", "extra_parameters"} & options.keys()
                    else joint_selection.select)
        result, feedback_hash = run_selector(bank, selector, task, budget=budget, native_rss=False)
        labels = bank[4]()
        results = (metrics_prediction(result, split, labels) if prediction
                   else discovery(result, labels, outside, family_mask))
        data = {"specification": spec, "result": compact_result(result), "metrics": results,
                "paid_feedback_hash": feedback_hash, "new_physical_calls": 0}
        validate_cache(data, spec, path)
        write_json(path, data)
    validate_cache(data, spec, path)
    return data["metrics"], {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256_file(path)}


def discovery(result, labels, outside, family_mask):
    indices = result["selected_indices"]
    queries = result["queries"]
    p = np.clip(np.asarray([q["prequery_probability"] for q in queries]), 1e-12, 1 - 1e-12)
    y = labels[indices]
    return {
        **metrics_discovery(result, labels),
        "outside_historical_support_collisions": int((y & outside[indices]).sum()),
        "none_in_family_collisions": None if family_mask is None else int((y & family_mask[indices]).sum()),
        "adaptation_s": sum(q["adaptation_s"] for q in queries),
        "selection_s": sum(q["selection_s"] for q in queries),
        "selection": indices, "prequery_nll": float(np.where(y, -np.log(p), -np.log1p(-p)).mean()),
        "resources": result["resources"],
    }


def selected_arms(platform, scene, target, timing_target):
    yield "coverage_exploration"
    if target == timing_target:
        yield "implicit_evidence"
    if (platform == "highway" and target in CROSS_ARCHITECTURE) or target == FOCUS_META.get(scene):
        yield "online_parameters"
    if platform == "highway":
        yield "source_count"


def run_case(platform, scene, target, seed, bank, variants, model_id, outside, family_mask, timing_target,
             implementation):
    labels = bank[4]()
    budget = ev.BUDGET[platform]
    split = split_candidates(bank[0], seed, budget=budget)
    refs, digests = {}, {}
    for experiment in ("discovery", "prediction"):
        path = ablation_replay.reference_path(platform, scene, target, seed, experiment)
        _, refs[experiment] = registered_prefix(path, bank, budget)
        digests[experiment] = sha256_file(path)
    if refs["prediction"]["specification"]["query_order"] != split["query_order"]:
        raise ValueError("Diagnostics require the sealed holdout and common prediction sequence")
    baseline = {
        "discovery": discovery(refs["discovery"]["result"], labels, outside, family_mask),
        "prediction": {str(k): refs["prediction"]["metrics"]["predictions"][str(k)] for k in CHECKPOINTS},
    }
    cells = {}
    for study in selected_arms(platform, scene, target, timing_target):
        cells[study] = {}
        for arm in FOR_PLATFORM[study]:
            if arm in ("unified_base", "sources_8"):
                cells[study][arm] = baseline
                continue
            options, intervention = variants(arm, seed)
            record = {"receipts": {}}
            experiments = ("discovery",) if study == "coverage_exploration" else ("discovery", "prediction")
            for experiment in experiments:
                record[experiment], record["receipts"][experiment] = evaluate_arm(
                    platform, scene, target, seed, bank, experiment, arm, options, refs[experiment], split,
                    digests[experiment], model_id, {**implementation, **intervention}, outside, family_mask,
                )
            cells[study][arm] = record
    return cells


def run_scene(pool, platform, scene, published, coverage_rows, studies, *, task_targets=None):
    history, banks, _ = ablation_replay.scene_inputs(platform, scene)
    targets = published["targets"]
    if set(targets) != set(banks):
        raise ValueError(f"Wrong diagnostic roster at {platform}/{scene}")
    replay_targets = targets if task_targets is None else task_targets
    if set(replay_targets) - set(targets):
        raise ValueError(f"Unknown diagnostic target at {platform}/{scene}")
    if platform == "highway":
        banks = {target: compact_highway_bank(bank) for target, bank in banks.items()}
    candidates, domain, *_ = banks[targets[0]]
    radius, coverage, outside, distances = historical_distances(history, candidates, domain)
    history_coords = {case.coordinate() for a in history for case in a.scenarios}
    if any(case.coordinate() in history_coords for case in candidates):
        raise ValueError("The registered historical and target coordinates overlap")
    observations = {target: banks[target][4]() for target in targets}
    family_mask = (~np.any([observations[t] for t in IN_FAMILY], axis=0)
                   if platform == "highway" else None)
    meta_focus = FOCUS_META.get(scene)
    if meta_focus is not None and meta_focus not in targets:
        raise ValueError(f"Unexpected MetaDrive negative-unit identifier at {scene}: {meta_focus}")
    timing_target = ("online_mc_ppo" if platform == "highway" else meta_focus or targets[0])
    index = published["scenes"].index(scene)
    for t, target in enumerate(targets):
        coverage_rows.append(coverage_row(scene, target, observations[target], outside, distances,
                                          radius, published, t, index))

    base, registered = ablation_replay.joint_model(platform, scene, history)
    scale = MarginScale(**registered["margin_scale"])
    sources = build_sources(base, history, candidates, scale)
    version = model_version(base)
    weights = read_json(ev.OUTPUT / "evidence_weights.json")
    common = {"pretrained": base, "sources": sources, "margin_scale": scale, "joint_online": True,
              "lambda_r": weights["lambda_r"], "lambda_w": weights["lambda_w"]}
    # Use a nested, seeded permutation of source IDs. The base embedding and historical scale
    # are frozen across S, so this estimates the effect of the available transfer branches.
    subset_orders = {seed: np.random.default_rng(seed).permutation(len(history)) for seed in ev.SEEDS}

    def variants(arm, seed):
        if arm in ("adaptive", "quota"):
            return {**common, "coverage": coverage, "coverage_policy": arm}, {
                "coverage_policy": arm, "coverage_values_sha256": sha256(coverage.tobytes()).hexdigest(),
            }
        if arm in ("explicit", "implicit"):
            return {**common, "implicit_evidence": arm == "implicit"}, {"implicit_evidence": arm == "implicit"}
        if arm in FREEDOM:
            return {**common, "extra_parameters": FREEDOM[arm]}, {"extra_parameters": list(FREEDOM[arm])}
        selected = subset_orders[seed][:int(arm.split("_")[-1])]
        subset = {
            "names": [sources["names"][i] for i in selected], "means": sources["means"][selected],
            "blocks": sources["blocks"][selected], "weights": np.ones(len(selected)) / len(selected),
        }
        return {**common, "sources": subset}, {"sources": subset["names"]}

    implementation = {
        "selector_sha256": sha256_file(Path(joint_selection.__file__)),
        "supplemental_selector_sha256": sha256_file(Path(supplemental_selection.__file__)),
        "evidence_weights_sha256": sha256_file(ev.OUTPUT / "evidence_weights.json"),
    }
    jobs = {
        pool.submit(run_case, platform, scene, target, seed, banks[target], variants, version, outside,
                    family_mask, timing_target, implementation): (target, seed)
        for target in replay_targets for seed in ev.SEEDS
    }
    for i, job in enumerate(as_completed(jobs), 1):
        target, seed = jobs[job]
        for study, cells in job.result().items():
            studies[study].append({"platform": platform, "scene": scene, "target": target,
                                   "seed": seed, "arms": cells})
        print(platform, scene, target, seed, f"{i}/{len(jobs)} diagnostics verified", flush=True)


def study_summary(rows, study, platform, roster, scenes):
    methods = FOR_PLATFORM[study]
    metrics = (*DISCOVERY_METRICS, "outside_historical_support_collisions",
               "none_in_family_collisions", "adaptation_s", "selection_s", "prequery_nll",
               "nll_5", "nll_10", "nll_20")
    scoped = [row for row in rows if row["platform"] == platform]
    used = [target for target in roster if any(row["target"] == target for row in scoped)]
    if not used:
        return None
    values = np.full((len(used), len(scenes), len(ev.SEEDS), len(methods), len(metrics)), np.nan)
    for row in scoped:
        i, j, k = used.index(row["target"]), scenes.index(row["scene"]), ev.SEEDS.index(row["seed"])
        for m, method in enumerate(methods):
            arm = row["arms"][method]
            values[i, j, k, m] = [
                arm["discovery"].get(metric) if not metric.startswith("nll_") else
                arm.get("prediction", {}).get(metric.removeprefix("nll_"), {}).get("nll")
                for metric in metrics
            ]
    return {
        "targets": used, "scenes": scenes, "methods": methods, "metrics": metrics,
        "task_metrics": values,
        "summary": paired_summary(values, ads_ids=used, ads_families=used, methods=methods,
                                  baseline=methods[0], lower_better=(False,) * 4 + (True,) * 6),
    }


def publish(study, payload, lines):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / f"{study}.json", json_ready(payload))
    (OUTPUT / f"{study}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report_studies(studies, coverage, registered):
    attribution = {}
    lines = ["# Historical collision coverage", "",
             "Source and target coordinates are disjoint. Coverage projects the historical collision "
             "union onto the candidate grid using the 90th percentile of historical nearest-neighbor "
             "spacing in normalized physical features.", ""]
    for platform, rows in coverage.items():
        left = ("coverage", "jaccard_on_candidate_grid", "mean_nearest_historical_collision")
        right = ("gain_over_target_only", "dynamic_weight_discovery_gain", "dynamic_weight_nll_gain")
        attribution[platform] = {"tasks": rows, "spearman": {
            a: {b: correlation(rows, a, b) for b in right} for a in left
        }}
        lines.extend([f"## {platform}", "",
                      "| ADS / scene | Coverage | Jaccard | ΔC(B) vs target GP | Weighting ΔC(B) |",
                      "|:---|---:|---:|---:|---:|"])
        for row in rows:
            c = "—" if row["coverage"] is None else f"{row['coverage']:.3f}"
            j = "—" if row["jaccard_on_candidate_grid"] is None else f"{row['jaccard_on_candidate_grid']:.3f}"
            lines.append(f"| {row['target']} / {row['scene']} | {c} | {j} | "
                         f"{row['gain_over_target_only']:+.2f} | {row['dynamic_weight_discovery_gain']:+.2f} |")
        lines.append("")
        for a, against in attribution[platform]["spearman"].items():
            for b, result in against.items():
                if result["rho"] is not None:
                    lines.append(f"- {a} and {b}, Spearman ρ {result['rho']:+.3f} over "
                                 f"{result['tasks']} tasks.")
        lines.append("")
    publish("coverage_attribution", {"platforms": attribution, "new_physical_calls": 0}, lines)

    expectations = {"coverage_exploration": 360, "implicit_evidence": 40,
                    "online_parameters": 90, "source_count": 240}
    for study, rows in studies.items():
        rows.sort(key=lambda r: (r["platform"], r["scene"], r["target"], r["seed"]))
        if len(rows) != expectations[study] or len({(r["platform"], r["scene"], r["target"], r["seed"])
                                                    for r in rows}) != len(rows):
            raise ValueError(f"Incomplete diagnostic pairing for {study}")
        lines = [f"# {study.replace('_', ' ').title()}", "", f"{len(rows)} paired seed-task cells.", ""]
        summaries = {p: study_summary(rows, study, p, r["targets"], r["scenes"])
                     for p, r in registered.items()}
        for platform, result in summaries.items():
            if result is None:
                continue
            lines.extend([f"## {platform}", "",
                          "| Method | C(B) | AUC | Outside support | None in family | "
                          "Adaptation s | Selection s | 20-shot NLL |", "|:---|---:|---:|---:|---:|---:|---:|---:|"])
            for method, row in zip(result["methods"], result["summary"]["unpaired"]["mean"], strict=True):
                values = " | ".join(f"{v:.4f}" if np.isfinite(v) else "—" for v in row[[0, 1, 2, 3, 4, 5, 9]])
                lines.append(f"| {method} | {values} |")
            lines.append("")
        extra = {}
        if study == "coverage_exploration":
            selected = [r for r in rows if r["target"] == "online_mc_ppo"]
            extra["online_mc_ppo_none_in_family"] = {
                arm: float(np.mean([r["arms"][arm]["discovery"]["none_in_family_collisions"] for r in selected]))
                for arm in FOR_PLATFORM[study]
            }
            lines.append("OnlineMC PPO mean discoveries in the registered none-in-family region")
            lines.append("")
            lines.extend(f"- {arm} {value:.3f}" for arm, value in extra["online_mc_ppo_none_in_family"].items())
            extra["pareto_frontier"] = {}
            for platform, result in summaries.items():
                scores = result["summary"]["unpaired"]["mean"][:, [0, 2]]
                frontier = [method for method, score in zip(result["methods"], scores, strict=True)
                            if not np.any(np.all(scores >= score, axis=1) & np.any(scores > score, axis=1))]
                extra["pareto_frontier"][platform] = frontier
                lines.extend(["", f"{platform} frontier for overall and outside-support discoveries "
                              f"{', '.join(frontier)}."])
        if study == "implicit_evidence":
            differences, timing, agreement = [], [], []
            for row in rows:
                a, b = (row["arms"][m] for m in ("explicit", "implicit"))
                reference, new = a["discovery"], b["discovery"]
                timing.append((new["adaptation_s"] / reference["adaptation_s"],
                               (new["adaptation_s"] + new["selection_s"])
                               / (reference["adaptation_s"] + reference["selection_s"])))
                agreement.append(reference["selection"] == new["selection"])
                differences.append([abs(a["prediction"][str(k)]["nll"] - b["prediction"][str(k)]["nll"])
                                    for k in CHECKPOINTS])
            extra["comparison"] = {
                "median_adaptation_and_total_ratio": np.median(timing, axis=0),
                "exact_discovery_sequences": int(sum(agreement)),
                "maximum_absolute_fixed_feedback_nll_difference": np.max(differences, axis=0),
            }
            lines.extend(["", f"Exact active query sequences {sum(agreement)}/{len(rows)}.",
                          f"Maximum absolute fixed-feedback NLL difference {np.max(differences):.3g}.",
                          f"Median paired adaptation ratio {np.median(timing, axis=0)[0]:.3f}.",
                          f"Median paired total decision ratio {np.median(timing, axis=0)[1]:.3f}."])
        if study == "online_parameters":
            lines.extend(["", "| ADS / scene | Released parameters | ΔC(B) | Δ20-shot NLL |",
                          "|:---|:---|---:|---:|"])
            cells = sorted({(r["platform"], r["target"], r["scene"]) for r in rows})
            for platform, target, scene in cells:
                batch = [r for r in rows if (r["platform"], r["target"], r["scene"]) == (platform, target, scene)]
                for method in FREEDOM:
                    dc, dnll = [], []
                    for row in batch:
                        base, modified = (row["arms"][arm] for arm in ("unified_base", method))
                        dc.append(modified["discovery"]["c_budget"] - base["discovery"]["c_budget"])
                        dnll.append(modified["prediction"]["20"]["nll"] - base["prediction"]["20"]["nll"])
                    lines.append(f"| {target} / {scene} | {method} | {np.mean(dc):+.2f} | {np.mean(dnll):+.4f} |")
        if study == "source_count":
            result = summaries["highway"]
            means = result["summary"]["unpaired"]["mean"]
            values = {m: means[i, [0, 9]] for i, m in enumerate(result["methods"])}
            extra["marginal_changes"] = {}
            lines.extend(["", "| Sources added | ΔC(B) | Δ20-shot NLL |", "|:---|---:|---:|"])
            for before, after in ((2, 4), (4, 6), (6, 8)):
                diff = values[f"sources_{after}"] - values[f"sources_{before}"]
                extra["marginal_changes"][f"{before}_to_{after}"] = {"c_budget": diff[0], "nll_20": diff[1]}
                lines.append(f"| {before} to {after} | {diff[0]:+.2f} | {diff[1]:+.4f} |")
        publish(study, {"platforms": summaries, "paired_seed_cells": len(rows), "rows": rows,
                        "new_physical_calls": 0, "models_retrained": 0, **extra}, lines)


def run(workers):
    registered = {}
    for platform in ablation_replay.SCENES:
        if not (RGPE_OUTPUT / f"{platform}.json").is_file():
            raise ValueError(f"RGPE cohort has not completed for {platform}")
        registered[platform] = read_json(ablation_replay.OUT / platform / "paired_results.json")
    coverage = {p: [] for p in registered}
    studies = {study: [] for study in FOR_PLATFORM}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for platform, published in registered.items():
            for scene in published["scenes"]:
                print(platform, scene, "starting supplemental diagnostics", flush=True)
                run_scene(pool, platform, scene, published, coverage[platform], studies)
    report_studies(studies, coverage, registered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, COLLECTION_WORKERS + 1),
                        default=COLLECTION_WORKERS)
    args = parser.parse_args()
    initialize_worker()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUTPUT / "diagnostics.lock", timeout=0):
        run(args.workers)
