"""Tree surrogates and source-averaged predictions for fixed-library discovery."""

from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from experiments.costs import measure_resources
from experiments.scenarios import features
from testing_methods.selection import greedy_index, validate_initial_indices

FOREST = {"n_estimators": 32, "max_depth": 6, "min_samples_leaf": 5, "n_jobs": 1}
BOOSTING = {"max_iter": 24, "max_depth": 3, "min_samples_leaf": 10, "l2_regularization": 1.0,
            "early_stopping": False}
BOOTSTRAPS = 4
UNCERTAINTY = 0.35
RESIDUAL_PENALTY = 1.0


def source_prior(sources, x, seed):
    def predict(i, historical_x, labels):
        model = RandomForestClassifier(**FOREST, random_state=seed + i).fit(historical_x, labels)
        return (model.predict_proba(x) @ model.classes_.astype(float))

    return np.mean([predict(i, x_hist, labels) for i, (x_hist, labels) in enumerate(sources)], axis=0)


def update_prior(offset, x, paid, labels):
    data = x[paid]
    base = offset[paid]

    def loss(weights):
        z = base + data @ weights
        value = np.sum(np.logaddexp(0, z) - labels * z) + RESIDUAL_PENALTY * (weights @ weights) / 2
        gradient = data.T @ (expit(z) - labels) + RESIDUAL_PENALTY * weights
        return value, gradient

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"Source-mean residual fit failed: {fit.message}")
    return expit(offset + x @ fit.x)


def tree_predictions(mode, x, train_x, train_y, seed):
    if mode == "random_forest":
        forest = RandomForestClassifier(**FOREST, random_state=seed).fit(train_x, train_y)
        # Member trees encode the forest's labels as class indices.
        return np.asarray([tree.predict_proba(x) @ forest.classes_.astype(float)
                           for tree in forest.estimators_])
    generator = np.random.default_rng(seed)
    predictions = []
    for member in range(BOOTSTRAPS):
        sample = generator.integers(len(train_y), size=len(train_y))
        if np.unique(train_y[sample]).size == 1:
            predictions.append(np.full(len(x), train_y[sample[0]]))
            continue
        model = HistGradientBoostingClassifier(**BOOSTING, random_state=seed + member)
        model.fit(train_x[sample], train_y[sample])
        predictions.append(model.predict_proba(x)[:, 1])
    return np.asarray(predictions)


@measure_resources
def select(candidates, oracle, *, mode, sources, domain, initial_indices, budget, seed):
    validate_initial_indices(len(candidates), initial_indices, budget)
    started = perf_counter()
    x = features(candidates, domain=domain)
    ensemble = mode == "source_mean_ensemble"
    if ensemble:
        offset = logit(np.clip(source_prior(sources, x, seed), 0.01, 0.99))
        residual_x = np.column_stack((np.ones(len(x)), x - 0.5))
    else:
        history_x = np.concatenate([items[0] for items in sources])
        history_y = np.concatenate([items[1] for items in sources])
    initialization_s = perf_counter() - started
    selected, labels, queries = [], [], []
    remaining = set(range(len(x)))
    for step in range(budget):
        started = perf_counter()
        initial = step < len(initial_indices)
        probability = deviation = None
        if not initial:
            if ensemble:
                probability = update_prior(offset, residual_x, selected, np.asarray(labels, dtype=float))
                deviation = np.zeros(len(x))
            else:
                # Equal history and paid-feedback mass, while preserving within-group frequencies.
                generator = np.random.default_rng(seed * budget + step)
                past = generator.choice(len(labels), size=len(history_y), replace=True)
                train_x = np.concatenate((history_x, x[np.asarray(selected)[past]]))
                train_y = np.concatenate((history_y, np.asarray(labels)[past]))
                members = tree_predictions(mode, x, train_x, train_y, seed * budget + step)
                probability, deviation = members.mean(axis=0), members.std(axis=0)
        adaptation_s = perf_counter() - started
        started = perf_counter()
        index = initial_indices[step] if initial else greedy_index(
            candidates, probability + UNCERTAINTY * deviation, remaining,
        )
        selection_s = perf_counter() - started
        feedback = oracle.query(index, purpose="initial" if initial else "target")
        remaining.remove(index)
        selected.append(index)
        labels.append(feedback.collision)
        queries.append({"query": step + 1, "index": index, "feedback": feedback.to_dict(),
                        "adaptation_s": adaptation_s, "selection_s": selection_s,
                        "prequery_probability": None if initial else float(probability[index]),
                        "prequery_member_std": None if initial else float(deviation[index])})
    return {"selected_indices": selected, "queries": queries, "model_inference_s": initialization_s}
