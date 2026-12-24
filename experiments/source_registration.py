"""Match recorded driving-system provenance across the reviewed directory reorganization."""

import json
from pathlib import Path

from .protocol import RESULTS_ROOT, ROOT
from .storage import sha256_file

SOURCE_REORGANIZATION = Path(__file__).with_name("source_reorganization.json")
ARTIFACT_MAINTENANCE = RESULTS_ROOT / "provenance/reorganization.json"
CODE_MAINTENANCE = RESULTS_ROOT / "provenance/source_changes.json"

# These paths occur in frozen manifests and source contracts. New writers use
# the current layout directly; the recorded bytes remain unchanged.
ARTIFACT_RELOCATIONS = (
    ("figures/scene_replays/public_qualification/continuous_sac",
     "results/lifelong_transfer/qualification/continuous_sac/development"),
    ("results/scene_design", "results/k_shot_adaptation/qualification/development"),
    ("results/dqn_continual_learning/physical_action_rehearsal", "results/dqn_continual_learning/policy_regression"),
    *(
        (f"results/dqn_continual_learning/{scene}/reference",
         f"results/dqn_continual_learning/policy_regression/{scene}/reference")
        for scene in ("car_following_braking_onset", "cut_out_rear_gap")
    ),
    ("test_records", "results/data"),
    (
        "experiment_outputs/benchmark/collision/qualification",
        "results/k_shot_adaptation/qualification",
    ),
    (
        "artifacts/runs/qualification/reports",
        "results/k_shot_adaptation/qualification",
    ),
    (
        "experiment_outputs/benchmark/collision/interface.json",
        "results/provenance/interface.json",
    ),
    (
        "artifacts/runs/preparation/reports/interface.json",
        "results/provenance/interface.json",
    ),
    (
        "experiment_outputs/gcrt/collision/joint_response_models",
        "results/joint_response/models",
    ),
    ("experiment_outputs/gcrt/collision/joint_response", "results/joint_response"),
    ("experiment_outputs/metadrive", "results/metadrive"),
    ("artifacts/runs/highway_learning_ads", "results/public_ads/qualification"),
    ("artifacts/runs/braking_scene_design", "results/k_shot_adaptation/qualification/development/braking"),
    ("artifacts/runs/interaction_scene_design", "results/k_shot_adaptation/qualification/development/interaction"),
    ("artifacts/runs/safe_scene_replay", "results/scene_replays/safe"),
    ("artifacts/runs/collision_scene_replay", "results/scene_replays/collision"),
    ("artifacts/runs", "results"),
)


def maintained_path(name):
    name = str(name).replace("\\", "/")
    if name.startswith(("results/benchmark/", "results/gcrt/", "results/metadrive/")):
        name = "experiment_outputs/" + name[len("results/") :]
    for old, new in ARTIFACT_RELOCATIONS:
        if name == old or name.startswith(old + "/"):
            return new + name[len(old) :]
    for old, new in (
        ("benchmark/", "experiments/"),
        ("simulation/", "driving_envs/"),
        ("simulator/", "driving_envs/"),
        ("experiments/atbd/interactive/", "experiments/collection/interactive/"),
        ("experiments/metadrive_transfer/", "experiments/collection/metadrive/"),
        ("experiments/public_ads/", "experiments/collection/public_ads/"),
        ("experiments/joint_likelihood/", "experiments/comparisons/joint_likelihood/"),
        ("experiments/diagnostics/", "experiments/comparisons/diagnostics/"),
        ("experiments/evaluation/", "experiments/comparisons/evaluation/"),
        ("experiments/regression/", "experiments/comparisons/regression/"),
        ("testing_methods/history_transfer/joint_selection.py", "testing_methods/baselines/joint_selection.py"),
        ("testing_methods/history_transfer/supplemental_selection.py", "testing_methods/baselines/supplemental_selection.py"),
        ("testing_methods/history_transfer/rank_prior.py", "testing_methods/baselines/rank_prior.py"),
        ("methods/gcrt/", "testing_methods/history_transfer/"),
        ("methods/", "testing_methods/"),
        ("experiments/unified_ablation/sac_regression.py", "experiments/comparisons/regression/sac_regression.py"),
        ("experiments/unified_ablation/sac_repair.py", "experiments/comparisons/regression/sac_repair.py"),
        ("experiments/unified_ablation/curve_collection.py", "experiments/collection/metadrive/curve_collection.py"),
        ("experiments/unified_ablation/reactive_traffic.py", "experiments/comparisons/diagnostics/reactive_traffic.py"),
        ("experiments/unified_ablation/timing_diagnosis.py", "experiments/comparisons/diagnostics/timing_diagnosis.py"),
    ):
        if name == old or name.startswith(old) and old.endswith("/"):
            return new + name[len(old) :]
    return name


def source_contract_matches(recorded, current):
    """Require one current file per recorded file and exact, reviewed digest changes."""
    if recorded == current:
        return True
    paths = {name: maintained_path(name) for name in recorded}
    if len(paths) != len(current) or set(paths.values()) != set(current):
        return False

    moved = json.loads(SOURCE_REORGANIZATION.read_text(encoding="utf-8"))["relocated_source_files"]
    pending = {}
    for name, expected in recorded.items():
        actual = current[paths[name]]
        if name == paths[name] and expected == actual:
            continue
        entry = moved.get(name)
        if entry and entry["after_sha256"] == actual:
            if expected in (entry["before_sha256"], *entry.get("reviewed_sha256", ())):
                continue
            actual = entry["before_sha256"]
        elif name != paths[name]:
            return False
        pending[name] = actual

    # Earlier maintenance can concern other files in the same execution contract.
    for path in (CODE_MAINTENANCE, ARTIFACT_MAINTENANCE):
        if not pending:
            return True
        changes = json.loads(path.read_text(encoding="utf-8"))["source_changes"]
        for name, actual in list(pending.items()):
            entry = changes.get(name)
            if entry and entry["after_sha256"] == actual:
                if recorded[name] in (entry["before_sha256"], *entry.get("reviewed_sha256", ())):
                    del pending[name]
                else:
                    pending[name] = entry["before_sha256"]
    return not pending


def verify_sources(recorded):
    """Check every registered source against its current on-disk bytes."""
    current = {maintained_path(k): sha256_file(ROOT / maintained_path(k)) for k in recorded}
    return source_contract_matches(recorded, current)


def specification_matches(recorded, current, *, source_fields=None):
    if recorded.keys() != current.keys():
        return False
    source_fields = {} if source_fields is None else source_fields
    if source_fields and not source_contract_matches(
        {path: recorded[key] for key, path in source_fields.items()},
        {path: current[key] for key, path in source_fields.items()},
    ):
        return False
    return all(
        source_contract_matches(recorded[name], value)
        if name
        in ("training_contract", "source_files", "policy_training_source", "source_contract")
        else specification_matches(recorded[name], value)
        if name == "runtime_contract"
        else recorded[name] == value
        for name, value in current.items()
        if name not in source_fields
    )
