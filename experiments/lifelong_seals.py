"""Hash the pre-existing source and result artifacts without loading their outcomes."""

import argparse
import hashlib

from experiments.protocol import ROOT
from experiments.storage import read_json

RECEIPT = ROOT / "results/lifelong_transfer/provenance/sealed_inputs.json"
NEW_SOURCES = {
    "controllers/highway/continuous_sac.py",
    "controllers/highway/interval_robust_planner.py",
    "experiments/accumulation/lifelong.py",
    "experiments/accumulation/joint_replay.py",
    "experiments/budget/joint_regions.py",
    "experiments/joint_likelihood/__main__.py",
    "experiments/joint_likelihood/decision.py",
    "experiments/joint_likelihood/evaluation.py",
    "experiments/lifelong/__init__.py",
    "experiments/lifelong/__main__.py",
    "experiments/lifelong/iteration_baselines.py",
    "experiments/lifelong/iteration_calibration.py",
    "experiments/lifelong/report.py",
    "experiments/lifelong_seals.py",
    "experiments/lifelong_transfer.py",
    "experiments/plotting/lifelong.py",
    "experiments/plotting/joint_likelihood.py",
    "experiments/plotting/mechanism_diagrams.py",
    "experiments/plotting/method_schematic.py",
    "experiments/public_ads/collect_continuous_sac.py",
    "experiments/public_ads/continuous_sac.py",
    "experiments/public_ads/evaluate_continuous_sac.py",
    "experiments/regression/lifelong_replay.py",
    "experiments/regression/joint_replay.py",
    "simulator/highway/continuous_env.py",
    "testing_methods/history_transfer/lifelong_archive.py",
    "testing_methods/history_transfer/lifelong_reliability.py",
    "testing_methods/history_transfer/lifelong_selection.py",
    "testing_methods/history_transfer/lifelong_training.py",
    "testing_methods/history_transfer/joint_evolution.py",
    "testing_methods/history_transfer/joint_learning.py",
    "testing_methods/history_transfer/joint_likelihood.py",
    "testing_methods/history_transfer/joint_selection.py",
}
NEW_TARGETS = {"continuous_sac", "interval_robust_planner", "metadrive_transfer"}
METADRIVE_PREFIXES = (
    "controllers/metadrive/",
    "simulator/metadrive/",
    "experiments/metadrive_transfer/",
)


def _is_metadrive_source(relative: str) -> bool:
    return relative.startswith(METADRIVE_PREFIXES)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree(base):
    digest = hashlib.sha256()
    count = 0
    paths = sorted(
        path for path in base.rglob("*")
        if path.is_file() and not ({"lifelong_transfer", *NEW_TARGETS} & set(path.relative_to(base).parts))
    )
    for path in paths:
        relative = path.relative_to(base).as_posix()
        digest.update(f"{relative}\0{sha(path)}\n".encode())
        count += 1
    return {"files": count, "sha256": digest.hexdigest()}


def snapshot():
    sources = [
        path for name in ("controllers", "experiments", "simulator", "testing_methods")
        for path in (ROOT / name).rglob("*.py")
        if path.relative_to(ROOT).as_posix() not in NEW_SOURCES
        and not _is_metadrive_source(path.relative_to(ROOT).as_posix())
    ]
    results = {
        path.relative_to(ROOT).as_posix(): _tree(path)
        for path in sorted((ROOT / "results").iterdir())
        if path.is_dir() and path.name not in {"lifelong_transfer", "metadrive_transfer"}
    }
    for name in ("figures", "controllers/highway/checkpoints"):
        results[name] = _tree(ROOT / name)
    return {
        "source_files": {path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(sources)},
        "artifact_trees": results,
    }


def verify():
    previous = read_json(RECEIPT)
    previous_filtered = {
        "source_files": {
            key: value for key, value in previous["source_files"].items()
            if not _is_metadrive_source(key)
        },
        "artifact_trees": previous["artifact_trees"],
    }
    current = snapshot()
    if previous_filtered != current:
        changed = [
            key for category in current
            for key in sorted(set(previous_filtered[category]) | set(current[category]))
            if previous_filtered[category].get(key) != current[category].get(key)
        ]
        raise ValueError(f"Frozen sources or artifact trees changed: {', '.join(changed)}")
    return previous_filtered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("record", "verify"))
    args = parser.parse_args()
    if args.action == "record":
        from experiments.history_transfer_experiment import freeze

        result = freeze(RECEIPT, snapshot())
    else:
        result = verify()
    print(len(result["source_files"]), "source files;", sum(
        tree["files"] for tree in result["artifact_trees"].values()
    ), "sealed artifacts")


if __name__ == "__main__":
    main()
