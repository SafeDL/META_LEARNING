"""Paid selection using prequery joint reliability and Risk-UCB."""

import copy
import math

import numpy as np
import torch

from experiments.costs import measure_resources, synchronized_time
from experiments.rss import measurement_contract
from experiments.scenarios import features
from testing_methods.selection import validate_initial_indices

from testing_methods.history_transfer.inference import TARGET_PARAMETERS, JointPosterior
from testing_methods.history_transfer.joint_learning import adapt
from testing_methods.history_transfer.joint_likelihood import (
    CollisionKernel,
    components,
    mixture_components,
    raw_kernel,
    response_log_likelihood,
    risk_beta,
    starting_mixture,
)
from testing_methods.history_transfer.model import MARGIN_NOISE


def adapt_implicit(base, encoded, labels, margins, lambda_r, *, learning_rate, steps=10):
    """Differentiate the converged mode implicitly for large fixed suites."""
    model = copy.deepcopy(base, {id(base.embedding): base.embedding})
    parameters = [getattr(model, name).requires_grad_(True) for name in TARGET_PARAMETERS]
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    with torch.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            covariance = model.kernel_from_features(encoded)
            mean = model.point_mean(len(encoded))
            if margins is not None:
                diagonal = mean.new_tensor([0.0, 1.0]).repeat(len(labels))
                covariance = covariance + torch.diag(diagonal * (model.margin_noise.square() - MARGIN_NOISE**2))
            state = JointPosterior(mean, covariance, labels, margins, implicit_evidence=True)
            loss = (state.nll + (lambda_r - 1) * state.r_nll) / len(labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite implicit standardized response evidence")
            loss.backward()
            for group in model.adaptation_groups():
                torch.nn.utils.clip_grad_norm_(group, 5, error_if_nonfinite=True)
            optimizer.step()
    return model.eval().requires_grad_(False)


@measure_resources
def select(candidates, oracle, *, pretrained, sources, domain, initial_indices, budget,
           margin_scale, lambda_r, lambda_w, joint_online, query_order=None, snapshot_counts=(),
           update_source_weights=True, ucb=True, raw_only=False, raw_steps=10, device="cpu",
           implicit_evidence=False):
    initial = list(initial_indices)
    validate_initial_indices(len(candidates), initial, budget)
    if query_order is not None:
        validate_initial_indices(len(candidates), query_order, budget)
        if len(query_order) != budget or list(query_order[:len(initial)]) != initial:
            raise ValueError("Fixed prediction order must start with the registered prefix")
    if joint_online and margin_scale is None:
        raise ValueError("Joint forecasts require a history-only standardizer")

    torch.set_num_threads(1)
    x = features(candidates, domain=domain)
    base = pretrained.to(device).eval().requires_grad_(False)
    if not joint_online and not isinstance(base, CollisionKernel):
        collision_base = CollisionKernel(base.dimension).to(device).double()
        collision_base.load_state_dict(base.state_dict())
        base = collision_base.eval().requires_grad_(False)
    raw_base = raw_kernel(base, joint=joint_online)
    encoded, encoded_raw = base.features(x).detach(), raw_base.features(x).detach()
    reference, tensors, initial_weights = starting_mixture(sources, base, raw_only=raw_only)
    scores = initial_weights.log()
    fit = adapt_implicit if implicit_evidence else adapt
    model, raw = base, raw_base
    paid, labels, margins, queries, snapshots = [], [], [], [], []
    remaining = set(range(len(candidates)))
    ids = [candidate.scenario_id for candidate in candidates]

    @torch.no_grad()
    def forecast(indices):
        moments = components(model, raw, x, tensors, reference, encoded, encoded_raw,
                             paid, labels, margins if joint_online else None, indices,
                             raw_only=raw_only)
        weights = scores.softmax(0)
        mean, within, disagreement = mixture_components(weights[:, None], moments)
        return moments, weights, mean, within, disagreement

    def snapshot(values):
        _, weights, mean, within, disagreement = values
        snapshots.append({"paid_queries": len(paid), "observed_indices": list(paid),
                          "probabilities": mean.cpu().tolist(),
                          "within_variance": within.cpu().tolist(),
                          "disagreement_variance": disagreement.cpu().tolist(),
                          "component_weights": weights.cpu().tolist(),
                          "target_parameters": {n: float(getattr(raw if raw_only else model, n))
                                                for n in TARGET_PARAMETERS}})

    for step in range(budget):
        started = synchronized_time(device)
        prescribed = (query_order[step] if query_order is not None else
                      initial[step] if step < len(initial) else None)
        if step in snapshot_counts:
            indices = list(range(len(candidates)))
        else:
            indices = sorted(remaining) if prescribed is None else [prescribed]
        values = forecast(indices)
        moments, weights, mean, within, disagreement = values
        if step in snapshot_counts:
            snapshot(values)
        historical_mass = float(weights[:-2].sum().clamp(0, 1))
        beta = risk_beta(step + 1, budget, len(initial), historical_mass) if (
            ucb and not raw_only and step >= len(initial)
        ) else 0.0
        acquisition = (mean + beta * (within + disagreement).sqrt()).cpu().numpy()
        if not np.isfinite(acquisition).all():
            raise FloatingPointError("Nonfinite joint-likelihood acquisition")
        if prescribed is None:
            options = [(j, i) for j, i in enumerate(indices) if i in remaining]
            best = max(acquisition[j] for j, _ in options)
            column, index = min(((j, i) for j, i in options if acquisition[j] >= best - 1e-12),
                                key=lambda pair: ids[pair[1]])
        else:
            index = prescribed
            column = indices.index(index)
        selection_s = synchronized_time(device) - started
        feedback = oracle.query(index, purpose="initial" if step < len(initial) else "target")
        if feedback.scenario_id != ids[index]:
            raise ValueError("Paid feedback differs from the chosen candidate")
        started = synchronized_time(device)
        if joint_online:
            if feedback.rss_contract != measurement_contract() or feedback.safety.rss_margin is None:
                raise ValueError("Paid RSS must match the registered observation contract")
            margin = float(margin_scale.transform(feedback.safety.rss_margin))
            if not math.isfinite(margin):
                raise FloatingPointError("Nonfinite standardized RSS feedback")
            margins.append(margin)
        else:
            margin = None
        selected_moments = moments[:, :, column]
        binary, gaussian = response_log_likelihood(selected_moments, feedback.collision, margin)
        likelihood = binary if gaussian is None else binary + lambda_w * gaussian
        if update_source_weights and not raw_only:
            scores = torch.log_softmax(scores + likelihood, dim=0)
        paid.append(index)
        labels.append(feedback.collision)
        remaining.remove(index)
        stopped = getattr(oracle, "stopped", False)
        if not stopped and (step + 1 < budget or step + 1 in snapshot_counts):
            response_margins = margins if joint_online else None
            raw = fit(raw_base, encoded_raw[paid], labels, response_margins, lambda_r,
                      learning_rate=0.01, steps=raw_steps)
            if not raw_only:
                model = fit(base, encoded[paid], labels, response_margins, lambda_r,
                            learning_rate=0.003)
        queries.append({
            "query": step + 1, "index": index, "feedback": feedback.to_dict(),
            "prequery_probability": float(mean[column]),
            "prequery_component_weights": weights.cpu().tolist(),
            "prequery_component_probabilities": selected_moments[:, 0].cpu().tolist(),
            "prequery_component_epistemic_variances": selected_moments[:, 1].cpu().tolist(),
            "prequery_rss_means": selected_moments[:, 2].cpu().tolist() if joint_online else None,
            "prequery_rss_variances": selected_moments[:, 3].cpu().tolist() if joint_online else None,
            "prequery_within_variance": float(within[column]),
            "prequery_disagreement_variance": float(disagreement[column]),
            "prequery_acquisition": float(acquisition[column]), "risk_beta": beta,
            "prequery_epistemic_standard_deviation": float((within[column] + disagreement[column]).sqrt()),
            "prequery_log_likelihood": likelihood.cpu().tolist(),
            "component_weights_after_query": scores.softmax(0).cpu().tolist(),
            "conditioning_queries": step, "selection_s": selection_s,
            "adaptation_s": synchronized_time(device) - started,
        })
        if stopped:
            break
    if not stopped and len(paid) in snapshot_counts:
        indices = list(range(len(candidates)))
        snapshot(forecast(indices))
    return {"queries": queries, "selected_indices": paid, "actual_queries": len(paid),
            "maximum_queries": budget, "prediction_snapshots": snapshots,
            "termination": "evaluator_stop" if stopped else "budget_exhausted",
            "feedback_used": "joint" if joint_online else "collision_only",
            "source_weight_updates": update_source_weights and not raw_only,
            "component_names": (["physical_target"] if raw_only else
                                [*sources["names"], "independent_target", "physical_target"])}
