"""Seal each SAC release on the fixed suite, reusing identical physical responses."""

import argparse

from filelock import FileLock

from experiments.comparisons.regression import sac_regression as sac
from experiments.comparisons.regression import sac_repair
from experiments.parallel import initialize_worker
from experiments.scenarios import FORMAL_SCENARIOS
from experiments.storage import freeze, read_json
from experiments.storage import sha256_file as sha


def seal_releases(kind, workers):
    directory = sac.OUTPUT / kind
    with FileLock(directory / ".pipeline.lock"):
        registry = read_json(directory / "registration.json")
        if (set(registry["checkpoints"]) != set(sac.VERSIONS)
                or registry["environment_seed"] != sac.ENVIRONMENT_SEED
                or registry["duration_s"] != sac.episode_duration(kind)):
            raise ValueError("SAC fixed suite requires all registered releases and the frozen rollout settings")
        original = {}
        parent = sac.CHECKPOINT
        for version in sac.VERSIONS:
            name = sac.VERSION_DIRECTORIES[version]
            identity = registry["checkpoints"][version]
            digest = identity["sha256"]
            path = directory / "truth" / name / "sealed.json"
            if digest not in original:
                sac.seal_suite(kind, version, workers)
                original[digest] = (path, read_json(path))
            elif path.is_file() and read_json(path)["new_physical_executions"]:
                # A previously sealed independent execution retains its original accounting.
                sac.seal_suite(kind, version, workers)
            else:
                release = sac_repair.check_round(directory / "reference" / name, parent)
                if identity != {"path": release["path"], "sha256": release["checkpoint_sha256"]}:
                    raise ValueError("SAC fixed-suite reuse requires the registered qualified policy")
                if any(path.parent.glob("*.json.gz")) or any(path.parent.glob("*.attempt.json")):
                    raise ValueError("SAC fixed-suite reuse would hide already scheduled physical work")
                source, seal = original[digest]
                reused = {**seal, "version": version, "reused_physical_executions": len(seal["feedback"]),
                          "new_physical_executions": 0, "reuse_reason": "same_checkpoint_same_fixed_suite",
                          "reuse_source_sha256": sha(source)}
                if path.is_file():
                    recorded = read_json(path)
                    # The digest binds the source even when the publication directory moves.
                    recorded.pop("reuse_source")
                    if recorded != reused:
                        raise ValueError(f"Reused SAC truth differs from its source at {path}")
                else:
                    freeze(path, {**reused, "reuse_source": source.relative_to(sac.ROOT).as_posix()})
            parent = sac.ROOT / identity["path"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=FORMAL_SCENARIOS, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    initialize_worker()
    seal_releases(args.kind, args.workers)
