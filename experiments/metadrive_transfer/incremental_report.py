"""Recompute the MetaDrive ablations, sensitivity tables and same-MPC comparison."""

import numpy as np
import torch
from scipy.special import logsumexp, softmax

from experiments.k_shot import prediction_metrics, split_candidates
from experiments.metadrive_transfer.diagnostic_selector import FACTORS
from experiments.metadrive_transfer.evaluate import (
    BUDGET, COLLISION_METHODS, DISCOVERY, FACTOR_METHODS, INITIAL, PREDICTION, RELIABILITY_PREDICTION, SEED,
    run_protocol, scene_context,
)
from experiments.metadrive_transfer.idm_extension import AUDIT, PROFILE, digest, seal_baseline, tally
from experiments.metadrive_transfer.incremental import admitted_profiles, collision_context
from experiments.metadrive_transfer.physical import DESIGN
from experiments.metadrive_transfer.qualification import ROOT
from experiments.metadrive_transfer.report import (
    DISCOVERY_METRICS, PREDICTION_METRICS, SUMMARY, comparisons, evaluate_discovery,
    evaluate_prediction, paired, prediction_average, report, verify_ledger,
)
from experiments.metadrive_transfer.scene_design import validate_design
from experiments.metadrive_transfer.scenes import MAPS
from experiments.parallel import prepare_processes
from experiments.storage import read_json, write_json
from testing_methods.history_transfer.lifelong_reliability import (
    BETA, DISCOUNT, MISMATCH_MULTIPLIER, TARGET_FLOOR, TEMPERATURE,
)

OUTPUT = ROOT / "reports/feedback_and_reliability.json"
ABLATION_PAIRS = (
    ("target_only", "target_only_collision"),
    ("global_weighting", "global_weighting_collision"),
    ("ours", "ours_collision"),
    ("ours", "target_only_collision"),
    ("ours", "target_only"),
    ("ours", "global_weighting_collision"),
)
FACTOR_PAIRS = (
    *((method, "global_weighting") for method in (*FACTOR_METHODS, "local_reliability", "ours")),
    ("spatial_and_floor", "spatial_only"),
    ("local_reliability", "spatial_and_floor"),
    ("ours", "local_reliability"),
)
REGION_METHODS = ("target_only", "pooled_history", "global_weighting", "spatial_and_floor", "ours")


def verify_factors(result, model, domain, candidates, factors):
    """Independently recompute the likelihood, spatial correction, floor and UCB."""
    discount = DISCOUNT if "discount" in factors else 1.0
    spatial = "spatial" in factors
    floor = "floor" in factors
    with torch.no_grad():
        locations = model.features(domain.features(candidates)).numpy()
        bandwidth = max(float(model.log_lengthscale.exp()), 0.01)
    paid, likelihoods = [], []
    prior = np.array(result["group_prior_weights"])
    if not np.allclose(prior, [0.16875] * 4 + [0.225, 0.1], atol=1e-12, rtol=0):
        raise ValueError("Historical diagnostic prior weights differ from the frozen mixture")
    scores = np.log(prior)

    def weights(logits):
        if not floor:
            return softmax(logits, axis=0)
        logits = logits / TEMPERATURE
        history, target = logits[:-2], logits[-2:]
        target_mass = np.maximum(softmax(
            np.stack((logsumexp(history, axis=0), logsumexp(target, axis=0))), axis=0,
        )[1], TARGET_FLOOR)
        return np.concatenate((softmax(history, axis=0) * (1 - target_mass),
                               softmax(target, axis=0) * target_mass), axis=0)

    def local_weights(indices):
        if not spatial:
            return weights(scores)
        distances = locations[indices, None, :] - locations[None, paid, :]
        kernel = np.exp(-0.5 * np.square(distances / bandwidth).sum(axis=2))
        if paid:
            residuals = np.array(likelihoods) - np.mean(likelihoods, axis=0)
            adjustment = len(paid) * (kernel @ residuals) / (kernel.sum(axis=1) + 20)[:, None]
        else:
            adjustment = np.zeros((len(indices), len(scores)))
        return weights(scores[:, None] + adjustment.T)

    snapshots = {s["paid_queries"]: s for s in result["prediction_snapshots"]}

    def audit_snapshot(count):
        if count in snapshots and not np.allclose(
            local_weights(list(range(len(candidates)))), snapshots[count]["component_weights"],
            rtol=0, atol=1e-10,
        ):
            raise ValueError(f"Factor snapshot weights disagree at query {count}")

    for step, query in enumerate(result["queries"], start=1):
        audit_snapshot(step - 1)
        index = query["index"]
        expected_weights = local_weights([index])
        history_mass = float(weights(scores)[:-2].sum())
        beta = BETA * (BUDGET - step) / (BUDGET - INITIAL) * (1 + MISMATCH_MULTIPLIER * (1 - history_mass))
        beta = beta if "ucb" in factors and step > INITIAL else 0.0
        p = np.array(query["prequery_component_probabilities"])
        likelihood = np.log(np.maximum(p if query["feedback"]["collision"] else 1 - p, 1e-15))
        scores = discount * scores + likelihood
        scores -= logsumexp(scores)
        checks = [
            (expected_weights.reshape(-1), query["prequery_component_weights"]),
            (history_mass, query["prequery_historical_weight"]),
            (beta, query["risk_beta"]),
            (likelihood, query["prequery_log_likelihood"]),
            (weights(scores), query["component_weights_after_query"]),
        ]
        if query["conditioning_queries"] != step - 1 or any(
            not np.allclose(a, b, atol=1e-10, rtol=0) for a, b in checks
        ):
            raise ValueError(f"Reliability factors disagree at query {step}, active factors {sorted(factors)}")
        paid.append(index)
        likelihoods.append(likelihood)
    audit_snapshot(BUDGET)


def region_masks(history, labels):
    high_sources = history >= np.quantile(history, 0.75, axis=1)[:, None]
    votes = high_sources.sum(axis=0)
    average = history.mean(axis=0)
    cutoff = float(np.quantile(average, 0.75))
    high = average >= cutoff
    return {
        "unanimous": {"common_historical_high": votes == 4,
                      "historical_disagreement": (votes > 0) & (votes < 4),
                      "common_historical_low": votes == 0},
        "majority": {"high": votes >= 3, "disagreement": (votes > 0) & (votes < 3), "low": votes == 0},
        "prior_error": {"overestimated_safe": high & ~labels, "correctly_high_collision": high & labels,
                        "underestimated_collision": ~high & labels},
    }, cutoff


def region_statistics(masks, labels, discovered, historical_weight):
    regions = {}
    for name, mask in masks.items():
        found = mask[discovered] & labels[discovered]
        active = discovered[INITIAL:]
        available = int(labels[mask].sum())
        selected = int(mask[discovered].sum())
        regions[name] = {
            "population": int(mask.sum()), "candidate_collisions": available,
            "queries": selected, "query_fraction": selected / BUDGET,
            "active_queries": int(mask[active].sum()),
            "active_query_fraction": float(mask[active].mean()),
            "discoveries": int(found.sum()), "active_discoveries": int(found[INITIAL:].sum()),
            "collision_recall": float(found.sum() / available) if available else None,
            "mean_history_mass_at_50": float(historical_weight[mask].mean())
            if historical_weight is not None and mask.any() else None,
        }
    return regions


def task_row(scene, profile, context, collision, history):
    candidates, records, digests = context["banks"][profile]
    physical = tally(records)
    if profile == PROFILE:
        registered = read_json(AUDIT)["topologies"][scene]
        if any(registered[name] != value for name, value in physical.items()) or digests != [
            registered["block_sha256"][name] for name in sorted(registered["block_sha256"])
        ]:
            raise ValueError("IDM accounting does not match the collected blocks")
    labels = np.array([r["crash_vehicle"] for r in records], dtype=bool)
    split = split_candidates(candidates, SEED, budget=BUDGET)
    masks, cutoff = region_masks(history, labels)
    row = {"scene": scene, "profile": profile, "physical": physical, "prediction": {},
           "discovery": {}, "regions": {}, "prior_mean_upper_quartile": cutoff,
           "historical_weight_at_50": {"prediction": {}, "discovery": {}}, "ledger_sha256": {}}
    for experiment, core, variants in (
        ("prediction", PREDICTION, RELIABILITY_PREDICTION),
        ("discovery", DISCOVERY, FACTOR_METHODS),
    ):
        row["ledger_sha256"][experiment] = hashes = {}
        for method in (*core, *variants, *COLLISION_METHODS):
            selected_context = collision if method in COLLISION_METHODS else context
            protocol = run_protocol(method, experiment, selected_context["model_sha256"])
            path = ROOT / "reports/paid" / experiment / scene / profile / f"{method}.json.gz"
            result = verify_ledger(read_json(path), candidates, records, digests, context["fingerprint"],
                                   split["query_order"][:INITIAL], protocol)
            hashes[method] = digest(path)
            if method in FACTOR_METHODS or method in ("ours_collision", "ours", "local_reliability"):
                factors = {"local_reliability": {"discount", "spatial", "floor"}}.get(
                    method, FACTORS.get(method, FACTORS["lifelong_full"]),
                )
                verify_factors(result, selected_context["models"][0], context["domain"], candidates, factors)
            history_weight = None
            if method not in ("random", "static_prior", "pooled_history", "target_only", "target_only_collision"):
                weights = np.asarray(next(s["component_weights"] for s in result["prediction_snapshots"]
                                          if s["paid_queries"] == 50))
                mass = weights[:-2].sum(axis=0)
                history_weight = np.broadcast_to(mass, labels.shape)
                row["historical_weight_at_50"][experiment][method] = float(history_weight.mean())
            if experiment == "prediction":
                row[experiment][method] = evaluate_prediction(result, split, labels)
                continue
            row[experiment][method] = evaluate_discovery(result, labels, masks["unanimous"])
            indices = np.asarray(result["selected_indices"])
            row["regions"][method] = {
                name: region_statistics(regions, labels, indices, history_weight)
                for name, regions in masks.items()
            }
    return row


def pair_table(rows, pairs, prediction_metrics_list=PREDICTION_METRICS):
    def stratified(experiment, metric, reference, method):
        result = paired(rows, experiment, metric, reference, method)
        for key in ("profile", "scene"):
            means = {}
            for value in dict.fromkeys(task[key] for task in result["tasks"]):
                gains = [task["gain"] for task in result["tasks"] if task[key] == value and task["gain"] is not None]
                means[value] = float(np.mean(gains)) if gains else None
            result[f"mean_gain_by_{key}"] = means
        return result

    return {
        f"{method}_vs_{reference}": {
            experiment: {metric: stratified(experiment, metric, reference, method) for metric in metrics}
            for experiment, metrics in (("prediction", prediction_metrics_list), ("discovery", DISCOVERY_METRICS))
        } for method, reference in pairs
    }


def sensitivity(rows):
    scopes = {
        "all": rows,
        "with_collisions": [r for r in rows if r["physical"]["collisions"]],
        "with_collisions_excluding_high_offroad": [
            r for r in rows if r["physical"]["collisions"]
            and (r["scene"], r["profile"]) != ("roundabout_yield", "di_drive_macro_dqn")
        ],
    }
    return {
        name: {"count": len(subset), "target_ads": len({r["profile"] for r in subset}),
               "tasks": [[r["scene"], r["profile"]] for r in subset],
               "paired_comparisons": comparisons(subset)}
        for name, subset in scopes.items()
    }


def scope_summary(rows):
    sparse = [r for r in rows if r["scene"] in ("ramp_merge", "roundabout_yield")
              and r["physical"]["collisions"] / r["physical"]["records"] < 0.10]
    return {
        "tasks": len(rows), "target_ads": len({r["profile"] for r in rows}),
        "paired_comparisons": comparisons(rows),
        "by_target_architecture": {
            profile: comparisons([r for r in rows if r["profile"] == profile])
            for profile in dict.fromkeys(r["profile"] for r in rows)
        },
        "joint_feedback": pair_table(rows, ABLATION_PAIRS, ("nll", "recall_50")),
        "sparse_joint_feedback": {
            "rule": "merge or roundabout with fewer than 10% candidate collisions",
            "tasks": [[r["scene"], r["profile"]] for r in sparse],
            "comparisons": pair_table(sparse, ABLATION_PAIRS, ("nll", "recall_50")),
        },
        "reliability_factors": pair_table(rows, FACTOR_PAIRS, ("nll", "recall_50")),
        "sensitivity": sensitivity(rows), "regions": aggregate_regions(rows),
    }


def aggregate_regions(rows):
    totals = {}
    for definition, regions in rows[0]["regions"]["ours"].items():
        totals[definition] = {}
        for name in regions:
            methods = {}
            for method in REGION_METHODS:
                samples = [row["regions"][method][definition][name] for row in rows]
                counts = {key: sum(row[key] for row in samples) for key in (
                    "population", "candidate_collisions", "queries", "active_queries",
                    "discoveries", "active_discoveries",
                )}
                means = {}
                for key in ("query_fraction", "active_query_fraction", "collision_recall", "mean_history_mass_at_50"):
                    values = [row[key] for row in samples if row[key] is not None]
                    means[f"mean_task_{key}"] = float(np.mean(values)) if values else None
                methods[method] = {**counts, **means}
            totals[definition][name] = methods
    return totals


def mpc_comparison(rows):
    from experiments.lifelong.report import read_task
    from experiments.lifelong_transfer import bank_for

    profile = "target_linear_mpc"
    highway_summary = ROOT.parent / "lifelong_transfer/reports/summary.json"
    stored = read_json(highway_summary)
    mpc = stored["targets"].index(profile)
    paired_runs = ROOT / "qualification/architecture_replays.json"
    replays = read_json(paired_runs)
    if replays["planner"] != profile:
        raise ValueError("The straight road pairing used a different planner")
    controlled = {}
    for name, platform in (("highway_mpc", "HighwayEnv"), ("mpc", "MetaDrive")):
        controlled[platform] = {}
        for road in ("straight_60m", "straight_parked"):
            runs = replays["runs"][name][road]
            if len(runs) != 2 or runs[0] != runs[1]:
                raise ValueError("A paired linear MPC trajectory did not reproduce")
            controlled[platform][road] = runs[0]
    highway = []
    for position, scene in enumerate(stored["scenarios"]):
        bank = bank_for(scene, profile)
        labels = np.array([bank(candidate).feedback.collision for candidate in bank.candidates], dtype=bool)
        if len(labels) != 2000:
            raise ValueError("The HighwayEnv comparison requires the full frozen MPC candidate bank")
        ids = [case.scenario_id for case in bank.candidates]
        methods = {}
        prefix = None
        for tag, original in (("ours", "lifelong_full"), ("target_only", "target_only"),
                              ("pooled_history", "pooled_history")):
            pred = read_task("prediction", scene, profile, original)
            paid = read_task("budget", scene, profile, original)
            if paid["evaluation"]["candidate_collisions"] != labels.tolist():
                raise ValueError("HighwayEnv paid truth does not match the frozen MPC physical bank")
            indices = paid["result"]["selected_indices"]
            if prefix is None:
                prefix = indices[:INITIAL]
            if prefix != indices[:INITIAL]:
                raise ValueError("HighwayEnv MPC methods differ in their paid initialization")
            curve = np.cumsum(labels[indices])
            spec = pred["specification"]["split"]
            little_feedback = [
                prediction_metrics(snapshot["probabilities"], labels, ids, spec["evaluation_indices"], top=(100,))[0]["nll"]
                for snapshot in pred["result"]["prediction_snapshots"] if snapshot["paid_queries"] in (5, 10, 20, 50)
            ]
            registered_prediction = stored["prediction"]
            values = registered_prediction["values"][mpc][position][registered_prediction["methods"].index(original)]
            expected_nll = [values[registered_prediction["checkpoints"].index(k)][0] for k in (5, 10, 20, 50)]
            registered_discovery = stored["budget"]
            expected_discovery = registered_discovery["values"][mpc][position][registered_discovery["methods"].index(original)]
            if (len(little_feedback) != 4 or not np.allclose(little_feedback, expected_nll, rtol=0, atol=1e-12)
                    or curve.tolist() != paid["metrics"]["discovery_curve"]
                    or not np.allclose([curve[-1], curve.mean()], expected_discovery, rtol=0, atol=1e-12)):
                raise ValueError(f"Recomputed HighwayEnv MPC metrics differ for {scene}/{tag}")
            methods[tag] = {"few_feedback_nll": float(np.mean(little_feedback)),
                            "c10pct": int(curve[-1]), "discovery_auc": float(curve.mean())}
        highway.append({"scene": scene, "candidates": len(labels), "collisions": int(labels.sum()),
                        "budget": 200, "methods": methods,
                        "physical_manifest_sha256": digest(bank.root / "manifest.json")})
    metadrive = [
        {"scene": row["scene"], "candidates": row["physical"]["records"], "budget": BUDGET,
         "collisions": row["physical"]["collisions"], "methods": {
             method: {"few_feedback_nll": prediction_average(row["prediction"][method], "nll"),
                      "c10pct": row["discovery"][method]["c100"],
                      "discovery_auc": row["discovery"][method]["discovery_auc"]}
             for method in ("ours", "target_only", "pooled_history")
         }} for row in rows if row["profile"] == profile
    ]
    for tasks in (highway, metadrive):
        for task in tasks:
            task["base_rate"] = task["collisions"] / task["candidates"]
            for method in task["methods"].values():
                method["discovery_auc_over_budget"] = method["discovery_auc"] / task["budget"]
            ours = task["methods"]["ours"]
            task["paired_gains"] = {
                comparator: {metric: (value - ours[metric] if metric == "few_feedback_nll" else ours[metric] - value)
                             for metric, value in task["methods"][comparator].items()}
                for comparator in ("target_only", "pooled_history")
            }
    return {
        "profile": profile, "highway_summary_sha256": digest(highway_summary),
        "straight_replays_sha256": digest(paired_runs), "controlled_straight_replays": controlled,
        "formal": {"HighwayEnv": highway, "MetaDrive": metadrive},
        "platform_physics_hz": {"HighwayEnv": 20, "MetaDrive": 50},
        "platform_control_hz": {"HighwayEnv": 5, "MetaDrive": 10},
    }


def publish():
    prepare_processes()
    torch.set_num_threads(1)
    design = read_json(DESIGN)
    validate_design(design)
    baseline_files = seal_baseline(design)
    fingerprint = digest(DESIGN)
    profiles = admitted_profiles(design, fingerprint)
    base = report(publish=False)
    if base != read_json(SUMMARY):
        raise ValueError("The independently recomputed baseline report differs from the sealed report")
    tasks = []
    for scene in MAPS:
        context = scene_context(scene, design, fingerprint, profiles=profiles, publish_prior=False)
        collision = collision_context(scene, design, context)
        history = np.asarray(read_json(ROOT / "reports" / f"{scene}_prior.json")["probabilities"])
        for profile in profiles:
            tasks.append(task_row(scene, profile, context, collision, history))
            print("Audited", scene, profile, flush=True)
    baseline = [row for row in tasks if row["profile"] != PROFILE]
    if len(baseline) != 12 or len(tasks) != 15 or comparisons(baseline) != base["paired_comparisons"]:
        raise ValueError("Expanded reporting changed the sealed 12-task comparison")
    extension = read_json(AUDIT)
    baseline_scope, expanded_scope = scope_summary(baseline), scope_summary(tasks)
    mpc = mpc_comparison(tasks)
    output = {
        "design_sha256": fingerprint, "baseline_summary_sha256": digest(SUMMARY),
        "baseline_input_files_verified": len(baseline_files),
        "idm_physical_audit_sha256": digest(AUDIT), "extension": extension,
        "physical_count": base["physical_count"] + sum(r["records"] for r in extension["topologies"].values()),
        "tasks": tasks, "roster": {**design["roster"], "target": list(profiles)},
        "baseline": baseline_scope, "expanded": expanded_scope, "same_mpc": mpc,
        "settings": {"budget": BUDGET, "shared_initial_count": INITIAL, "seed": SEED,
                     "collision_only_shared_loading": 0, "bootstrap_replicates": 10000,
                     "bootstrap_unit": "paired ADS-by-topology task", "bootstrap_seed": 1301,
                     "prior_error_partition": "historical mean upper quartile vs lower 75%, intersected with truth",
                     "sensitivity_exclusion": "no collision, then BEV Macro DQN in roundabout (57.6% off-road)"},
    }
    seal_baseline(design)
    write_json(OUTPUT, output)
    print("Audited 12 baseline and 15 expanded tasks", flush=True)


if __name__ == "__main__":
    publish()
