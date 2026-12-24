"""Shared MetaDrive discovery-control configuration and metrics."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import sklearn

from experiments.costs import measure_resources
from experiments.comparisons.joint_likelihood.evaluation import BUDGET as DISCOVERY_BUDGET
from experiments.comparisons.joint_likelihood.evaluation import INIT, ROOTS, SEEDS, digest
from testing_methods.baselines.response_baselines import tree_response
from testing_methods.baselines.scenario_fuzz import model as fuzz
from testing_methods.baselines.scenario_fuzz import pool
from testing_methods.baselines.scenario_fuzz.driving_quality import penalties

OUTPUT = ROOTS["metadrive"]
BUDGET = DISCOVERY_BUDGET["metadrive"]
METHODS = ("scenario_fuzz", "gbdt", "random_forest", "source_mean_ensemble")
SEALED_PROTOCOL_SOURCES = {
    "external_baselines.py": "5a84c137342c373194e82b6ca80f91de3db06fffd4f163502bbd29cf185cff07",
    "fuzz_graphs.py": "bbcdcbb9d3abbe8fda7f8236fe528719c07afb40d0aa315b7e08595f43d84824",
    "tree_response.py": "611964280e83c8e019d23053fbe2c8300041b0d626e7bbd713ddc39c6c1630e6",
}


def quality(record):
    if record["crash_vehicle"] or record["steps"] <= 10:
        return None
    ego = np.asarray(record["trajectory"])[:, 0]
    native = np.arange(len(ego)) / 10
    sampled = np.arange(2 * len(ego) - 1) / 20
    vx, vy = (np.interp(sampled, native, values) for values in ego[:, 2:4].T)
    heading = np.interp(sampled, native, np.unwrap(ego[:, 4]))
    longitudinal = np.abs(vx * np.cos(heading) + vy * np.sin(heading))
    lateral = np.abs(-vx * np.sin(heading) + vy * np.cos(heading))
    steering = 40 * np.asarray(record["actions"])[:, 0]  # fixed MetaDrive vehicle configuration
    steering = np.r_[steering[0], np.repeat(steering, 2)]
    yaw = np.r_[0, np.degrees(np.diff(heading)) * 20]
    score, _ = penalties(3.6 * np.hypot(vx, vy), 3.6 * longitudinal, 3.6 * lateral, steering, yaw,
                         record["minimum_center_distance_m"])
    return score


@measure_resources
def fuzz_select(**options):
    return pool.run(**options)


def protocol(design_sha, family, weights):
    return {
        "design_sha256": design_sha, "methods": list(METHODS), "selected_method": family,
        "lambda_r": weights["lambda_r"], "lambda_w": weights["lambda_w"],
        "seeds": list(SEEDS), "budget": BUDGET, "initial_count": INIT,
        "scenario_fuzz": {"selection": asdict(pool.DEFAULT), "training": asdict(fuzz.DEFAULT),
                          "driving_quality": "DriveFuzz penalties from paid 10 Hz trajectories at 20 Hz by interpolation",
                          "steering_max_deg": 40},
        "tree_sources": "equal-sized pooled historical and resampled target feedback",
        "random_forest": tree_response.FOREST, "gbdt": {**tree_response.BOOSTING, "members": tree_response.BOOTSTRAPS},
        "tree_score": f"mean + {tree_response.UNCERTAINTY} * member_stdev",
        "source_mean_ensemble": {"source_model": "one random forest per source, equal mean probability",
                                 "online_update": "ridge logistic residual above the logit of the clipped mean",
                                 "max_prior_probability": 0.99, "l2": tree_response.RESIDUAL_PENALTY},
        "scikit_learn": sklearn.__version__, "new_physical_calls": 0,
        "sources": {**SEALED_PROTOCOL_SOURCES, **{
            p.name: digest(p) for p in (Path(pool.__file__), Path(fuzz.__file__))
        }},
        "gate_sha256": digest(ROOTS["highway"] / "rss_gate_replication.json"),
    }


def metrics(result, selected_labels, recorded_cost=None):
    if [row["feedback"]["collision"] for row in result["queries"]] != selected_labels.tolist():
        raise ValueError("Discovery outcomes differ from the sealed responses")
    curve = selected_labels.cumsum()
    decision = (sum(q.get("selection_s", 0) + q.get("adaptation_s", 0) for q in result["queries"])
                + result.get("model_inference_s", 0))
    return {"c50": int(curve[49]), "c100": int(curve[99]), "discovery_auc": float(curve.mean()),
            "decision_s": decision if recorded_cost is None else recorded_cost, "curve": curve.tolist(),
            "resources": result["resources"],
            "equivalent_execution_s": sum(q["feedback"]["execution_s"] for q in result["queries"])}
