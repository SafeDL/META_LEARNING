"""Audit regional collision discoveries against the sealed HighwayEnv truth."""

import numpy as np

from experiments.joint_likelihood.decision import selected_method
from experiments.joint_likelihood.evaluation import BUDGET, CHECKPOINTS, FAIR, SEEDS
from experiments.lifelong.iteration_calibration import OUTPUT
from experiments.lifelong.report import read_task
from experiments.lifelong_transfer import IN_FAMILY, TARGETS
from experiments.paired_statistics import json_ready, paired_summary
from experiments.scenarios import FORMAL_SCENARIOS
from experiments.storage import read_json, write_json

REGIONS = ("all_eight_in_family", "mixed_in_family", "none_in_family")
ONLINE_MC = "online_mc_ppo"


def online_mc_calibration(scene, labels, masks, methods, fingerprint):
    rows = []
    for seed in SEEDS:
        folder = OUTPUT / "paid/prediction" / scene / ONLINE_MC / f"seed_{seed}"
        query_order = None
        for method in methods:
            saved = read_json(folder / f"{method}.json.gz")
            specification = saved["specification"]
            if query_order is None:
                query_order = specification["query_order"]
                if len(query_order) != BUDGET["highway"] or len(set(query_order)) != len(query_order):
                    raise ValueError("Regional calibration requires the fixed 200-point feedback split")
                holdout = np.ones(len(labels), dtype=bool)
                holdout[query_order] = False
                subsets = [holdout & mask for mask in masks]
            if specification["query_order"] != query_order or specification["bank"] != fingerprint:
                raise ValueError("Regional calibration requires paired feedback on the same candidate library")
            snapshots = {s["paid_queries"]: s for s in saved["result"]["prediction_snapshots"]}
            for k in CHECKPOINTS:
                snapshot = snapshots[k]
                if snapshot["observed_indices"] != query_order[:k]:
                    raise ValueError("Regional calibration snapshot does not match the common paid prefix")
                probabilities = np.asarray(snapshot["probabilities"])
                for region, use in zip(REGIONS, subsets, strict=True):
                    observed, predicted = labels[use], probabilities[use]
                    bounded = np.clip(predicted, 1e-12, 1 - 1e-12)
                    nll = -np.where(observed, np.log(bounded), np.log1p(-bounded))
                    rows.append({
                        "scene": scene, "seed": seed, "method": method, "paid_queries": k,
                        "region": region, "holdout_count": len(observed), "holdout_collisions": int(observed.sum()),
                        "nll": nll.mean() if len(observed) else None,
                        "mean_probability": predicted.mean() if len(observed) else None,
                        "mean_probability_on_collisions": predicted[observed].mean() if observed.any() else None,
                    })
    return rows


def run():
    method = selected_method(read_json(OUTPUT / "rss_gate_replication.json"))
    methods = (method, "legacy_localrel", "global_weighting", FAIR[0], "pooled_history")
    frozen = "joint_frozen" if method == "joint" else "collision_frozen"
    values = np.empty((len(TARGETS), len(FORMAL_SCENARIOS), len(SEEDS), len(methods), len(REGIONS)))
    calibration = []
    for s, scene in enumerate(FORMAL_SCENARIOS):
        legacy = [read_task("budget", scene, target, "lifelong_full") for target in TARGETS]
        labels = np.asarray([r["evaluation"]["candidate_collisions"] for r in legacy], dtype=bool)
        if labels.shape != (len(TARGETS), 2000):
            raise ValueError("Regional scoring requires all frozen outcomes on the 2,000-point library")
        agreement = labels[:len(IN_FAMILY)].sum(axis=0)
        masks = (agreement == len(IN_FAMILY), (agreement > 0) & (agreement < len(IN_FAMILY)), agreement == 0)
        for a, target in enumerate(TARGETS):
            legacy_spec = legacy[a]["specification"]
            fingerprint = legacy_spec.get("bank_snapshot", legacy_spec.get("task_snapshot", {}).get("bank_snapshot"))
            if target == ONLINE_MC:
                calibration.extend(online_mc_calibration(scene, labels[a], masks, (*methods, frozen), fingerprint))
            for k, seed in enumerate(SEEDS):
                directory = OUTPUT / "paid/discovery" / scene / target / f"seed_{seed}"
                for m, configuration in enumerate(methods):
                    saved = read_json(directory / f"{configuration}.json.gz")
                    if fingerprint is not None and saved["specification"]["bank"] != fingerprint:
                        raise ValueError("Legacy and iteration region scores use different physical libraries")
                    order = saved["result"]["selected_indices"]
                    hits = labels[a, order]
                    counts = np.asarray([int(np.sum(hits & mask[order])) for mask in masks])
                    if counts.sum() != saved["metrics"]["c_budget"]:
                        raise ValueError("Regional hit counts do not reproduce the audited budget result")
                    values[a, s, k, m] = counts
    valid = slice(len(IN_FAMILY), len(TARGETS))
    models = TARGETS[valid]
    comparisons = {reference: paired_summary(values[valid], ads_ids=models, ads_families=models,
                                             methods=methods, baseline=reference, lower_better=False)
                   for reference in methods[1:]}
    path = OUTPUT / "discovery_regions.json"
    online_mc = TARGETS.index(ONLINE_MC)
    write_json(path, json_ready({"regions": REGIONS, "targets": TARGETS, "scenes": FORMAL_SCENARIOS,
                                 "seeds": SEEDS, "methods": methods, "collisions_found": values,
                                 "cross_architecture": comparisons,
                                 "online_mc_ppo_mean_per_scene_and_method": values[online_mc].mean(axis=1),
                                 "online_mc_ppo_holdout_calibration": calibration}))
    return path
