"""Read the registered five-seed RSS decision for downstream replays."""

from experiments.comparisons.joint_likelihood.calibration import OUTPUT
from experiments.comparisons.joint_likelihood.evaluation import SEEDS
from experiments.storage import read_json


def selected_method(gate):
    if gate["seeds"] != list(SEEDS):
        raise ValueError("The RSS decision requires all five paired seeds")
    return {"retain_joint": "joint", "collision_only_fallback": "collision_only"}[gate["decision"]]


def replay_settings():
    method = selected_method(read_json(OUTPUT / "rss_gate_replication.json"))
    frozen = read_json(OUTPUT / "evidence_weights.json")
    weights = {key: frozen[key] if method == "joint" else 0.0 for key in ("lambda_r", "lambda_w")}
    return method, weights
