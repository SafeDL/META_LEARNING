"""Online coverage and residual-kernel interventions for the supplemental study."""

import copy
from time import perf_counter

import numpy as np
import torch

from experiments.costs import measure_resources
from experiments.rss import measurement_contract
from experiments.scenarios import features
from testing_methods.selection import validate_initial_indices

from testing_methods.history_transfer.inference import TARGET_PARAMETERS
from testing_methods.history_transfer.joint_learning import adapt
from testing_methods.history_transfer.joint_likelihood import (
    components,
    evidence,
    mixture_components,
    raw_kernel,
    response_log_likelihood,
    risk_beta,
    starting_mixture,
)

EXTRA_PARAMETERS = ("raw_margin_noise", "log_collision_lengthscale", "log_rss_lengthscale")
COVERAGE_FRACTION = 0.125
COVERAGE_BONUS = 0.15


def adapt_unfrozen(base, encoded, labels, margins, lambda_r, *, learning_rate, extra_parameters):
    model = copy.deepcopy(base, {id(base.embedding): base.embedding})
    names = (*TARGET_PARAMETERS, *extra_parameters)
    optimizer = torch.optim.Adam([getattr(model, n).requires_grad_(True) for n in names], lr=learning_rate)
    with torch.enable_grad():
        for _ in range(10):
            optimizer.zero_grad(set_to_none=True)
            loss = evidence(model, encoded, labels, margins, lambda_r)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite supplemental response evidence")
            loss.backward()
            for group in model.adaptation_groups():
                torch.nn.utils.clip_grad_norm_(group, 5, error_if_nonfinite=True)
            optimizer.step()
    return model.eval().requires_grad_(False)


@measure_resources
def select(candidates, oracle, *, pretrained, sources, domain, initial_indices, budget,
           margin_scale, lambda_r, lambda_w, joint_online, query_order=None, snapshot_counts=(),
           extra_parameters=(), coverage=None, coverage_policy=None):
    torch.set_num_threads(1)
    validate_initial_indices(len(candidates), initial_indices, budget)
    if (not joint_online or set(extra_parameters) - set(EXTRA_PARAMETERS)
            or len(set(extra_parameters)) != len(extra_parameters)):
        raise ValueError("Invalid supplemental joint adaptation configuration")
    if query_order is not None:
        validate_initial_indices(len(candidates), query_order, budget)
        if len(query_order) != budget or query_order[:len(initial_indices)] != initial_indices:
            raise ValueError("Prediction order must begin with the common prefix")
    if coverage_policy is not None:
        coverage = np.asarray(coverage, dtype=float)
        if (coverage_policy not in ("adaptive", "quota") or coverage.shape != (len(candidates),)
                or not np.isfinite(coverage).all() or np.any((coverage < 0) | (coverage > 1))):
            raise ValueError("Coverage requires a normalized history-only distance per candidate")
        low_density = coverage >= np.quantile(coverage, 0.75)
    x = features(candidates, domain=domain)
    base = pretrained.eval().requires_grad_(False)
    raw_base = raw_kernel(base, joint=True)
    encoded, encoded_raw = base.features(x).detach(), raw_base.features(x).detach()
    reference, tensors, weights = starting_mixture(sources, base)
    log_weights = weights.log()
    model, raw = base, raw_base
    ids = [case.scenario_id for case in candidates]
    remaining = set(range(len(candidates)))
    paid, labels, margins, queries, snapshots = [], [], [], [], []

    @torch.no_grad()
    def forecast(indices):
        moments = components(model, raw, x, tensors, reference, encoded, encoded_raw,
                             paid, labels, margins, indices)
        probability, within, between = mixture_components(log_weights.softmax(0)[:, None], moments)
        return moments, probability, (within + between).sqrt()

    def snapshot(probability):
        snapshots.append({
            "paid_queries": len(paid), "observed_indices": paid.copy(),
            "probabilities": probability.tolist(),
            "target_parameters": {n: float(getattr(model, n)) for n in (*TARGET_PARAMETERS, *extra_parameters)},
        })

    for step in range(budget):
        started = perf_counter()
        initial = step < len(initial_indices)
        prescribed = query_order[step] if query_order is not None else initial_indices[step] if initial else None
        if step in snapshot_counts:
            indices = list(range(len(candidates)))
        else:
            indices = sorted(remaining) if prescribed is None else [prescribed]
        moments, probability, spread = forecast(indices)
        if step in snapshot_counts:
            snapshot(probability)
        forced = False
        if prescribed is None:
            mass = float(log_weights.softmax(0)[:-2].sum().clamp(0, 1))
            beta = risk_beta(step + 1, budget, len(initial_indices), mass)
            acquisition = (probability + beta * spread).numpy()
            if coverage_policy == "adaptive":
                acquisition += COVERAGE_BONUS * coverage[indices] * spread.numpy()
            if not np.isfinite(acquisition).all():
                raise FloatingPointError("Nonfinite supplemental acquisition")
            options = [(j, i) for j, i in enumerate(indices) if i in remaining]
            active = step - len(initial_indices)
            if coverage_policy == "quota" and (
                int((active + 1) * COVERAGE_FRACTION) > int(active * COVERAGE_FRACTION)
            ):
                eligible = [option for option in options if low_density[option[1]]]
                if eligible:
                    options, forced = eligible, True
            best = max(acquisition[j] for j, _ in options)
            column, index = min(((j, i) for j, i in options if acquisition[j] >= best - 1e-12),
                                key=lambda pair: ids[pair[1]])
        else:
            index = prescribed
            column = indices.index(index)
        selection_s = perf_counter() - started
        feedback = oracle.query(index, purpose="initial" if initial else "target")
        if (feedback.scenario_id != ids[index] or feedback.rss_contract != measurement_contract()
                or feedback.safety.rss_margin is None):
            raise ValueError("Supplemental replay requires the registered native collision and RSS feedback")
        started = perf_counter()
        margin = float(margin_scale.transform(feedback.safety.rss_margin))
        if not np.isfinite(margin):
            raise FloatingPointError("Nonfinite supplemental RSS")
        binary, gaussian = response_log_likelihood(moments[:, :, column], feedback.collision, margin)
        log_weights = torch.log_softmax(log_weights + binary + lambda_w * gaussian, dim=0)
        paid.append(index)
        labels.append(feedback.collision)
        margins.append(margin)
        remaining.remove(index)
        if step + 1 < budget or step + 1 in snapshot_counts:
            fit = adapt_unfrozen if extra_parameters else adapt
            kwargs = {"extra_parameters": extra_parameters} if extra_parameters else {}
            raw = fit(raw_base, encoded_raw[paid], labels, margins, lambda_r, learning_rate=0.01, **kwargs)
            model = fit(base, encoded[paid], labels, margins, lambda_r, learning_rate=0.003, **kwargs)
        queries.append({"query": step + 1, "index": index, "feedback": feedback.to_dict(),
                        "prequery_probability": float(probability[column]), "forced_coverage": forced,
                        "selection_s": selection_s, "adaptation_s": perf_counter() - started})
    if budget in snapshot_counts:
        snapshot(forecast(list(range(len(candidates))))[1])
    return {"selected_indices": paid, "queries": queries, "prediction_snapshots": snapshots}
