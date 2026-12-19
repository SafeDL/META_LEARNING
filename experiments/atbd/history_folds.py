"""History-only folds for calibration of a Stage A base candidate."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HistoryFold:
    held_source: str
    coordinate_half: int
    candidate_indices: tuple[int, ...]
    training_indices: tuple[tuple[str, tuple[int, ...]], ...]


def history_folds(archives, *, seed=1301):
    """Hold out a controller lineage and one coordinate half at the same time."""
    archives = tuple(archives)
    if not archives or any(a.role != "history" or not a.scenarios for a in archives):
        raise ValueError("Calibration folds require nonempty historical archives")
    by_source = {a.source_id: a for a in archives}
    if (len(by_source) != len(archives) or any(not a.source_id or not a.lineage for a in archives)
            or len({a.lineage for a in archives}) < 2):
        raise ValueError("Calibration needs unique sources from at least two lineages")
    if len({case.kind for a in archives for case in a.scenarios}) != 1:
        raise ValueError("Construct calibration folds within one functional scene")

    coordinates = {a.source_id: tuple(case.coordinate() for case in a.scenarios) for a in archives}
    if any(len(group) != len(set(group)) for group in coordinates.values()):
        raise ValueError("Calibration requires a single response per source and coordinate")
    universe = sorted(set().union(*coordinates.values()))
    shuffled = np.random.default_rng(seed).permutation(len(universe)).tolist()
    first_half = {universe[i] for i in shuffled[:len(universe) // 2]}
    validation_coordinates = (first_half, set(universe) - first_half)

    folds = []
    for half, excluded in enumerate(validation_coordinates):
        train = {source: tuple(i for i, key in enumerate(keys) if key not in excluded)
                 for source, keys in coordinates.items()}
        for source, keys in sorted(coordinates.items()):
            candidates = tuple(i for i, key in enumerate(keys) if key in excluded)
            lineage = by_source[source].lineage
            training = tuple((other, indices) for other, indices in sorted(train.items())
                             if by_source[other].lineage != lineage)
            if not candidates or not training or any(not indices for _, indices in training):
                raise ValueError(f"Empty candidate or training half for {source}/{half}")
            folds.append(HistoryFold(source, half, candidates, training))
    return tuple(folds)
