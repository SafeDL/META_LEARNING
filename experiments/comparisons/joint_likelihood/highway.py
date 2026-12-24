"""Registered HighwayEnv cohort and evaluator-owned execution banks."""

from experiments.collection.public_ads.continuous_sac import selected_target
from experiments.executions import ExecutionBank
from experiments.protocol import RESULTS_ROOT
from experiments.storage import read_json

IN_FAMILY = (
    "target_idm_mobil", "target_fvdm_lane", "target_linear_mpc",
    "target_nonlinear_trajectory", "target_uct", "target_beam", "target_ppo", "target_dqn",
)
NEW_TARGET = selected_target()
PUBLIC_ADS = ("online_mc_ppo", "social_attention_ddqn", "decision_transformer")
CROSS_ARCHITECTURE = (*PUBLIC_ADS, NEW_TARGET)
TARGETS = (*IN_FAMILY, *CROSS_ARCHITECTURE)


def bank_for(scene, target):
    if target == NEW_TARGET:
        return ExecutionBank(RESULTS_ROOT / "public_ads/physical/target" / scene / target)
    if target in PUBLIC_ADS:
        study = "public_ads"
    elif target == "target_dqn":
        study = "dqn_continual_learning/base"
    elif target in IN_FAMILY:
        study = "k_shot_adaptation"
    else:
        raise ValueError(f"Unregistered HighwayEnv target {target}")
    return ExecutionBank(RESULTS_ROOT / study / "physical/target" / scene / target)


def collision_labels(bank):
    return [bank(case).feedback.collision for case in bank.candidates]


def registered_discovery(scene, target):
    stage = "blind_validation" if target == NEW_TARGET else "single_seed_probe"
    directory = RESULTS_ROOT / "unified_ablation" / stage / "highway/paid/discovery"
    return read_json(directory / scene / target / "seed_11/joint.json.gz")
