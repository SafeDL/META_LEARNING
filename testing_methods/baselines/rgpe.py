"""Ranking-weighted Matérn GP ensemble for a collision-first RSS objective."""

from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit, ndtr

from experiments.costs import measure_resources
from experiments.rss import measurement_contract
from experiments.scenarios import features
from testing_methods.selection import validate_initial_indices

INITIAL = np.log([0.3, 0.25, 0.0025])
BOUNDS = tuple(map(tuple, np.log([[0.025, 4.0], [0.005, 4.0], [1e-4, 1.0]])))
RANK_DRAWS = 64
REFIT_INTERVAL = 10
COLLISION_THRESHOLD = 0.625
JITTER = 1e-10


def objective(collision, margin):
    return np.asarray(collision, dtype=float) + 0.25 * expit(-np.asarray(margin, dtype=float))


def kernel(distance, parameters):
    length, variance, _ = np.exp(parameters)
    r = np.sqrt(5) * distance / length
    return variance * (1 + r + r**2 / 3) * np.exp(-r)


def factorize(distance, y, parameters):
    latent = kernel(distance, parameters)
    covariance = latent.copy()
    covariance.flat[::len(y) + 1] += np.exp(parameters[2])
    factor = cho_factor(covariance, lower=True, check_finite=False)
    alpha = cho_solve(factor, y - COLLISION_THRESHOLD, check_finite=False)
    return latent, factor, alpha


def fit_parameters(distance, y, initial):
    identity = np.eye(len(y))
    centered = y - COLLISION_THRESHOLD

    def evidence(parameters):
        latent, factor, alpha = factorize(distance, y, parameters)
        length, variance, noise = np.exp(parameters)
        inverse = cho_solve(factor, identity, check_finite=False)
        gradient = (inverse - np.outer(alpha, alpha)) / 2
        r = np.sqrt(5) * distance / length
        length_derivative = variance * np.exp(-r) * r**2 * (1 + r) / 3
        loss = 0.5 * centered @ alpha + np.log(np.diag(factor[0])).sum()
        derivatives = np.array([np.sum(gradient * length_derivative),
                                np.sum(gradient * latent), np.trace(gradient) * noise])
        if not np.isfinite(loss) or not np.isfinite(derivatives).all():
            raise FloatingPointError("Nonfinite RGPE marginal likelihood")
        return loss, derivatives

    return minimize(evidence, initial, jac=True, method="L-BFGS-B", bounds=BOUNDS,
                    options={"maxiter": 30, "ftol": 1e-8}).x


class GaussianProcess:
    def __init__(self, x, y, *, parameters=None, initial=INITIAL):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        if not np.isfinite(self.x).all() or not np.isfinite(self.y).all():
            raise FloatingPointError("Nonfinite RGPE training data")
        distance = cdist(self.x, self.x)
        self.parameters = fit_parameters(distance, self.y, initial) if parameters is None else parameters
        self.latent, self.factor, self.alpha = factorize(distance, self.y, self.parameters)
        _, self.variance, self.noise = np.exp(self.parameters)

    def predictions(self, x):
        cross = kernel(cdist(x, self.x), self.parameters)
        projected = solve_triangular(self.factor[0], cross.T, lower=True, check_finite=False)
        return COLLISION_THRESHOLD + cross @ self.alpha, projected

    def leave_one_out(self):
        precision = cho_solve(self.factor, np.eye(len(self.y)), check_finite=False)
        conditional_variance = 1 / np.diag(precision)
        return (self.y - self.alpha * conditional_variance,
                conditional_variance - self.noise, precision)


def fit_history(history):
    margins = np.concatenate([archive.continuous_margin for archive in history])
    center, scale = float(margins.mean()), max(float(margins.std()), 1e-8)
    models = [GaussianProcess(archive.x, objective(
        archive.collision, (archive.continuous_margin - center) / scale
    )) for archive in history]
    return center, scale, models


def posterior_draws(covariance, mean, rng):
    covariance.flat[::len(mean) + 1] += JITTER
    factor = cholesky(covariance, lower=True, check_finite=False)
    return mean + rng.standard_normal((RANK_DRAWS, len(mean))) @ factor.T


def rank_weights(target, sources, predictions, paid, rng):
    truth = target.y[:, None] < target.y[None, :]
    distance = cdist(target.x, target.x)
    losses = []
    for source, (mean, projection) in zip(sources, predictions, strict=True):
        observed = projection[:, paid]
        covariance = kernel(distance, source.parameters) - observed.T @ observed
        sample = posterior_draws(covariance, mean[paid], rng)
        losses.append(np.count_nonzero((sample[:, :, None] < sample[:, None, :]) != truth,
                                       axis=(1, 2)))

    loo_mean, loo_variance, precision = target.leave_one_out()
    # Draw f | all labels, then replace each y_i by a draw from y_i | y_-i.
    # Cov(f, y_i | y_-i) / Var(y_i | y_-i) is row i of I - noise * precision.
    gain = np.eye(len(paid)) - target.noise * precision
    draw = posterior_draws(target.noise * gain, target.y - target.noise * target.alpha, rng)
    delta = (loo_mean - target.y
             + rng.standard_normal(draw.shape) * np.sqrt(loo_variance + target.noise))
    loo = draw[:, None, :] + delta[:, :, None] * gain
    held_out = np.diagonal(loo, axis1=1, axis2=2)
    losses.append(np.count_nonzero((held_out[:, :, None] < loo) != truth, axis=(1, 2)))
    losses = np.asarray(losses)
    wins = losses == losses.min(axis=0)
    wins[:-1, wins[-1]] = False
    return (wins / wins.sum(axis=0)).mean(axis=1)


def expected_improvement(mean, variance, best):
    spread = np.sqrt(np.maximum(variance, JITTER))
    gain = mean - best
    z = gain / spread
    return gain * ndtr(z) + spread * np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)


@measure_resources
def select(candidates, oracle, *, history=None, fitted_history=None, domain, initial_indices,
           budget, seed, acquisition="ei", query_order=None, snapshot_counts=()):
    validate_initial_indices(len(candidates), initial_indices, budget, minimum=2)
    if acquisition not in ("ei", "mean"):
        raise ValueError(f"Unknown RGPE acquisition {acquisition}")
    if query_order is not None:
        validate_initial_indices(len(candidates), query_order, budget)
        if len(query_order) != budget or list(query_order[:len(initial_indices)]) != list(initial_indices):
            raise ValueError("RGPE prediction must use the registered feedback prefix")
    x = features(candidates, domain=domain)
    started = perf_counter()
    center, scale, sources = fit_history(history) if fitted_history is None else fitted_history
    predictions = [model.predictions(x) for model in sources]
    source_mean = np.stack([mean for mean, _ in predictions])
    source_var = np.stack([gp.variance - np.einsum("ij,ij->j", projection, projection)
                           for gp, (_, projection) in zip(sources, predictions, strict=True)])
    source_noise = np.array([gp.noise for gp in sources])
    initialization_s = perf_counter() - started
    rng = np.random.default_rng(seed)
    remaining = set(range(len(candidates)))
    paid, scores, rows, snapshots = [], [], [], []
    parameters = INITIAL
    fitted_at = 0

    def forecast():
        nonlocal parameters, fitted_at
        weights = np.full(len(sources), 1 / len(sources))
        means, variances, noise = source_mean, source_var, source_noise
        if len(paid) >= 2:
            refit = fitted_at == 0 or len(paid) - fitted_at >= REFIT_INTERVAL
            target = GaussianProcess(x[paid], scores, parameters=None if refit else parameters,
                                     initial=parameters)
            if refit:
                parameters, fitted_at = target.parameters, len(paid)
            weights = rank_weights(target, sources, predictions, paid, rng)
            mean, projection = target.predictions(x)
            target_var = target.variance - np.einsum("ij,ij->j", projection, projection)
            means = np.vstack((means, mean))
            variances = np.vstack((variances, target_var))
            noise = np.append(noise, target.noise)
        mean = weights @ means
        variance = weights**2 @ np.maximum(variances, 0)
        observation_variance = variance + weights**2 @ noise
        probability = ndtr((mean - COLLISION_THRESHOLD) / np.sqrt(observation_variance))
        if not np.isfinite(probability).all() or not np.isfinite(mean).all():
            raise FloatingPointError("Nonfinite RGPE ensemble forecast")
        return weights, mean, variance, probability

    def snapshot(probability):
        snapshots.append({
            "paid_queries": len(paid), "observed_indices": paid.copy(),
            "probabilities": probability.tolist(),
            "target_parameters": dict(zip(("length", "variance", "noise"), np.exp(parameters))),
        })

    for step in range(budget):
        started = perf_counter()
        initial = step < len(initial_indices)
        index = query_order[step] if query_order is not None else initial_indices[step] if initial else None
        weights = scores_by_case = probability = None
        if index is None or step in snapshot_counts:
            weights, mean, variance, probability = forecast()
            if step in snapshot_counts:
                snapshot(probability)
            if index is None:
                scores_by_case = (mean if acquisition == "mean"
                                  else expected_improvement(mean, variance, max(scores)))
        adaptation_s = perf_counter() - started
        started = perf_counter()
        if index is None:
            index = min(remaining, key=lambda i: (-scores_by_case[i], candidates[i].scenario_id))
        selection_s = perf_counter() - started
        feedback = oracle.query(index, purpose="initial" if initial else "target")
        if feedback.scenario_id != candidates[index].scenario_id or (
            feedback.rss_contract != measurement_contract() or feedback.safety.rss_margin is None
        ):
            raise ValueError("RGPE requires the paid collision label and registered RSS margin")
        margin = (feedback.safety.rss_margin - center) / scale
        if not np.isfinite(margin):
            raise FloatingPointError("Nonfinite paid standardized RSS in RGPE")
        paid.append(index)
        remaining.remove(index)
        scores.append(float(objective(feedback.collision, margin)))
        selected_score = None if scores_by_case is None else float(scores_by_case[index])
        rows.append({
            "query": step + 1, "index": index, "feedback": feedback.to_dict(),
            "rank_weights": None if weights is None else weights.tolist(),
            "acquisition": selected_score,
            "expected_improvement": selected_score if acquisition == "ei" else None,
            "prequery_probability": None if probability is None else float(probability[index]),
            "adaptation_s": adaptation_s, "selection_s": selection_s,
        })
    if budget in snapshot_counts:
        snapshot(forecast()[3])
    return {"selected_indices": paid, "queries": rows, "model_inference_s": initialization_s,
            "prediction_snapshots": snapshots}
