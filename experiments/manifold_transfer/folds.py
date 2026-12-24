"""Cross-fit the shared representation without validation coordinates or held policies."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.comparisons.joint_likelihood.calibration import highway_history
from experiments.costs import PeakMemory
from experiments.low_rate import confirmation_models, ramp_models
from experiments.parallel import initialize_worker
from experiments.scenarios import FORMAL_SCENARIOS
from experiments.storage import freeze, read_json, sha256_file, write_json
from testing_methods.history_transfer.joint_learning import source_subset, train_target
from testing_methods.history_transfer.training import DEFAULT

OUT = Path("results/manifold_transfer")
LOW = Path("results/low_rate")
BANKS = [LOW / "pilot/ramp_arrival_strata", *[
    LOW / "confirmation/banks" / ("two_vehicle_" + name)
    for name in ("unsignalized_intersection", "t_junction_merge", "unprotected_left_turn")
]]
SEEDS = [11, 23, 37, 53, 71]
WORKERS = 16


def histories(scene):
    if scene in FORMAL_SCENARIOS:
        history = highway_history(scene)
        folds = np.split(np.random.default_rng(DEFAULT.seed).permutation(500), 2)
    else:
        root = next(p for p in BANKS if p.name == scene)
        spec = read_json(root / "registration.json")
        history = (ramp_models.archives(spec) if root == BANKS[0]
                   else confirmation_models.archives(root, spec))
        folds = spec["history_folds"]
    coords = [s.coordinate() for s in history[0].scenarios]
    assert all([s.coordinate() for s in a.scenarios] == coords for a in history)
    assert sorted(np.concatenate(folds)) == list(range(len(coords)))
    return history, folds


def split(history, folds, j, direction):
    validation = source_subset(history[j], folds[direction])
    train = [source_subset(a, folds[1 - direction]) for i, a in enumerate(history) if i != j]
    blocked = {s.coordinate() for s in validation.scenarios}
    assert all(not blocked.intersection(s.coordinate() for s in a.scenarios) for a in train)
    return train, validation


def fit(args):
    scene, j, direction, train, held = args
    folder = OUT / "history" / scene / held.source_id / str(direction)
    path = folder / "target_kernel.pt"
    cfg = replace(DEFAULT, budget=200 if scene in FORMAL_SCENARIOS else 180)
    if not (folder / "training.json").exists():
        with PeakMemory() as memory:
            train_target(train, path, lambda_r=.1, config=cfg)
        freeze(folder / "training.json", dict(kernel=sha256_file(path), resources=memory.result,
               validation=[s.scenario_id for s in held.scenarios], hits=int(held.collision.sum())))
    assert read_json(folder / "training.json")["kernel"] == sha256_file(path)
    return scene, j, direction


def jobs():
    for scene in [*FORMAL_SCENARIOS, *(root.name for root in BANKS)]:
        history, folds = histories(scene)
        print(scene, len(history), flush=True)
        for j in range(len(history)):
            for direction in range(2):
                yield scene, j, direction, *split(history, folds, j, direction)


if __name__ == "__main__":
    initialize_worker()
    start = perf_counter()
    with ProcessPoolExecutor(WORKERS, initializer=initialize_worker) as pool:
        results = list(pool.map(fit, jobs()))
    assert len(results) == 96
    write_json(OUT / "history/training.json", dict(wall_s=perf_counter()-start, folds=results))
