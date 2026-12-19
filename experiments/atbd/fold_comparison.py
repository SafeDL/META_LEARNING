"""Compare paired historical calibration replays without changing the Stage A gate."""

from collections import defaultdict
from itertools import product

import numpy as np

from experiments.paired_statistics import json_ready, paired_summary
from experiments.prediction_metrics import finite_mean

METRICS = ("cold_top_50_hits", "cold_auroc", "few_shot_nll", "few_shot_brier", "sparse_nll", "c_budget")
LOWER_IS_BETTER = (False, False, True, True, True, False)
PAIR_FIELDS = ("scene", "held_lineage", "fold", "coordinate_seed", "feedback_seed", "training_archives",
               "held_archive", "candidate_ids", "initial_indices", "selector_settings", "checkpoints")


def replay_identity(record):
    fold = record["fold"]
    return record["scene"], fold["held_source"], fold["coordinate_half"], record["feedback_seed"]


def replay_metrics(record):
    prediction, discovery = record["prediction"], record["discovery"]
    snapshots, checkpoints = prediction["metrics"], record["checkpoints"]
    pool, initial = record["candidate_ids"], record["initial_indices"]
    order, evaluation = prediction["order"], prediction["evaluation_indices"]
    selected, curve = discovery["order"], discovery["curve"]
    population_collisions = discovery["candidate_collisions"]
    if (record["new_physical_calls"] != 0 or len(pool) != len(set(pool)) or not initial
            or not checkpoints or checkpoints != sorted(set(checkpoints)) or checkpoints[0] != 0
            or len(checkpoints) < 2 or checkpoints[-1] > len(order)
            or set(snapshots) != {str(count) for count in checkpoints}):
        raise ValueError("Historical replay differs from the registered scoring protocol")
    if (len(order) + len(evaluation) != len(pool) or set(order + evaluation) != set(range(len(pool)))
            or not evaluation or order[:len(initial)] != initial or selected[:len(initial)] != initial
            or len(selected) != len(order) or len(set(selected)) != len(selected)
            or not set(selected) <= set(range(len(pool))) or len(curve) != len(selected)
            or any(delta not in (0, 1) for delta in np.diff([0, *curve]))
            or not 0 <= population_collisions <= len(pool)
            or discovery["c_budget"] != curve[-1] or curve[-1] > population_collisions):
        raise ValueError("Historical replay differs from the registered pool or paid budget")
    cold = snapshots["0"]
    n, positives = cold["evaluation_count"], cold["evaluation_collisions"]
    if (not 0 <= positives <= min(n, population_collisions) or n != len(evaluation)
            or population_collisions - positives > len(order)):
        raise ValueError("Invalid prediction evaluation population")
    for score in snapshots.values():
        if (score["evaluation_count"], score["evaluation_collisions"]) != (n, positives):
            raise ValueError("Prediction checkpoints must use one untouched subset")
        if not all(np.isfinite(score[name]) and score[name] >= 0 for name in ("nll", "brier")):
            raise ValueError("A prediction checkpoint has invalid calibration scores")
    two_classes = 0 < positives < n
    informative = two_classes and n > 50
    if (prediction["two_class_evaluation"] != two_classes or prediction["top_50_informative"] != informative
            or cold["top_50_count"] != min(50, n)
            or not max(0, positives - (n - cold["top_50_count"])) <= cold["top_50_hits"] <= min(50, positives)
            or (two_classes and (cold["auroc"] is None or not 0 <= cold["auroc"] <= 1))
            or (not two_classes and cold["auroc"] is not None)):
        raise ValueError("Cold ranking scores do not match the fixed evaluation population")
    nll = np.mean([snapshots[str(count)]["nll"] for count in checkpoints[1:]])
    brier = np.mean([snapshots[str(count)]["brier"] for count in checkpoints[1:]])
    scores = [cold["top_50_hits"] if informative else np.nan, cold["auroc"] if two_classes else np.nan,
              nll, brier, nll if population_collisions / len(pool) < 0.1 else np.nan, discovery["c_budget"]]
    pairing = tuple(record[key] for key in PAIR_FIELDS) + (
        order, evaluation, positives, population_collisions, curve[:len(initial)],
    )
    return pairing, scores


def _summary(cells, scenes, methods, baseline, replicates):
    lineages = sorted({lineage for lineage, scene in cells if scene in scenes})
    values = np.full((len(lineages), len(scenes), 1, len(methods), len(METRICS)), np.nan)
    for i, j in product(range(len(lineages)), range(len(scenes))):
        sources = cells.get((lineages[i], scenes[j]))
        if sources:
            source_means = [finite_mean(np.asarray(rows), axis=0) for rows in sources.values()]
            values[i, j, 0] = finite_mean(np.asarray(source_means), axis=0)
    stats = paired_summary(values, ads_ids=lineages, ads_families=lineages, methods=methods, baseline=baseline,
                           lower_better=LOWER_IS_BETTER, replicates=replicates)["paired"]
    return {
        method: {metric: {"gain": stats["gain"][i, j], "ci_low": stats["gain_ci_low"][i, j],
                          "ci_high": stats["gain_ci_high"][i, j], "valid_lineages": stats["valid_ads"][i, j]}
                 for j, metric in enumerate(METRICS)}
        for i, method in enumerate(methods) if method != baseline
    }


def compare_fold_replays(replays, expected_cases, baseline, *, replicates=10000):
    """Summarize a registered platform roster, with paired coordinate halves and seeds."""
    roster = tuple(expected_cases)
    expected = set(roster)
    if not expected or len(expected) != len(roster) or baseline not in replays or len(replays) < 2:
        raise ValueError("Comparison requires a unique nonempty roster and a baseline plus candidate")
    methods = tuple(replays)
    by_method = {}
    for method, rows in replays.items():
        indexed = {}
        for record in rows:
            key = replay_identity(record)
            if key in indexed:
                raise ValueError(f"Duplicate historical replay for {method}/{key}")
            indexed[key] = replay_metrics(record)
        if indexed.keys() != expected:
            raise ValueError(f"Incomplete or unexpected historical replay roster for {method}")
        by_method[method] = indexed
    cells = defaultdict(lambda: defaultdict(list))
    for key in sorted(expected):
        scene, source, _, _ = key
        pairing = by_method[baseline][key][0]
        scores = []
        for method in methods:
            identity, metrics = by_method[method][key]
            if identity != pairing:
                raise ValueError(f"Unpaired historical replay for {method}/{key}")
            scores.append(metrics)
        lineage = pairing[1]
        cells[lineage, scene][source].append(scores)
    scenes = sorted({scene for scene, _, _, _ in expected})
    return json_ready({
        "baseline": baseline, "paired_cases": len(roster), "bootstrap_unit": "held_controller_lineage",
        "by_scene": {scene: _summary(cells, [scene], methods, baseline, replicates) for scene in scenes},
        "platform": _summary(cells, scenes, methods, baseline, replicates),
    })
