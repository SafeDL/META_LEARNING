"""MetaDrive factor switches and collision-only evaluation over frozen joint-GP primitives."""

import copy

import numpy as np
import torch

from experiments.costs import measure_resources, synchronized_time
from experiments.domain import Domain
from experiments.rss import measurement_contract
from testing_methods.history_transfer.adaptation import adapted_online
from testing_methods.history_transfer.inference import JointPrior, initial_weights, source_tensors
from testing_methods.history_transfer.lifelong_reliability import (
    TEMPERATURE, effective_weights, mixture_moments, risk_beta, target_floor, update_scores,
)
from testing_methods.history_transfer.lifelong_selection import predict_moments
from testing_methods.selection import validate_initial_indices

FACTORS = {
    "discount_only": frozenset(("discount",)),
    "spatial_only": frozenset(("spatial",)),
    "floor_only": frozenset(("floor",)),
    "spatial_and_floor": frozenset(("spatial", "floor")),
    "risk_ucb_only": frozenset(("ucb",)),
    "lifelong_full": frozenset(("discount", "spatial", "floor", "ucb")),
}


def component_weights(scores, locations, paid_locations, likelihoods, bandwidth, *, spatial, floor, batch_size):
    if floor and spatial:
        return effective_weights(scores, locations, paid_locations, likelihoods, bandwidth,
                                 spatial=True, batch_size=batch_size)
    if not spatial or not len(paid_locations):
        weights = target_floor(scores / TEMPERATURE) if floor else scores.softmax(0)
        return weights[:, None].expand(-1, len(locations))
    likelihood = torch.stack(likelihoods)
    residuals = likelihood - likelihood.mean(0)
    weights = []
    for batch in locations.split(batch_size):
        kernel = (-0.5 * (torch.cdist(batch, paid_locations) / bandwidth).square()).exp()
        adjustment = len(paid_locations) * (kernel @ residuals) / (kernel.sum(1) + 20)[:, None]
        weights.append(((scores[:, None] + adjustment.T) / TEMPERATURE).softmax(0))
    return torch.cat(weights, dim=1)


@measure_resources
def select(candidates, oracle, *, pretrained, sources, initial_indices, online_settings, configuration,
           budget, snapshot_counts, query_order, feedback_mode="joint", device="cpu", batch_size=128):
    factors = FACTORS[configuration]
    discount, spatial, floor, ucb = (name in factors for name in ("discount", "spatial", "floor", "ucb"))
    joint = feedback_mode == "joint"
    if feedback_mode not in ("joint", "collision"):
        raise ValueError("Unknown feedback mode")
    initial = list(initial_indices)
    validate_initial_indices(len(candidates), initial, budget)
    if query_order is not None:
        validate_initial_indices(len(candidates), query_order, budget)
        if len(query_order) != budget or query_order[:len(initial)] != initial:
            raise ValueError("Shared prediction sequence differs from the paid initialization")
    definition = pretrained.construction_specification["parameter_definition"]
    if definition != sources["specification"]["parameter_definition"]:
        raise ValueError("Source and target coordinate definitions differ")
    torch.set_num_threads(1)
    x = Domain.from_dict(definition).features(candidates)
    base = copy.deepcopy(pretrained).to(device).double().eval().requires_grad_(False)
    raw_base = type(base)(base.dimension, deep=False).to(device).double().eval().requires_grad_(False)
    with torch.no_grad():
        raw_base.mean.fill_(online_settings.raw_initial_mean)
    embedded, raw_embedded = base.features(x).detach(), raw_base.features(x).detach()
    reference = base.point_mean(1)[0].detach().clone()
    historical = source_tensors(sources, base)
    original = initial_weights(sources, reference)
    scores = original.log()
    bandwidth = base.log_lengthscale.exp().clamp_min(0.01).detach()
    model, raw = base, raw_base
    paid, labels, likelihoods, queries, snapshots = [], [], [], [], []
    margins = [] if joint else None
    full_indices = list(range(len(candidates)))
    remaining = set(full_indices)

    def global_weights():
        return target_floor(scores / TEMPERATURE) if floor else scores.softmax(0)

    @torch.no_grad()
    def forecast(indices):
        priors = [JointPrior(model, x, reference, source) for source in historical]
        priors.extend((JointPrior(model, x, reference), JointPrior(raw, x, reference)))
        means, variances, modes = predict_moments(
            priors, ((model, embedded), (raw, raw_embedded)), paid, labels, margins, indices, batch_size,
        )
        weights = component_weights(scores, embedded[indices], embedded[paid], likelihoods, bandwidth,
                                    spatial=spatial, floor=floor, batch_size=batch_size)
        probability, epistemic = mixture_moments(weights, means, variances)
        return probability, epistemic, means, variances, weights, modes

    def snapshot(step, prediction):
        probability, epistemic, _, _, weights, _ = prediction
        snapshots.append({
            "paid_queries": step, "observed_indices": list(paid),
            "probabilities": probability.tolist(), "epistemic_standard_deviations": epistemic.tolist(),
            "component_weights": (weights if spatial else weights[:, 0]).tolist(),
            "target_parameters": {name: float(getattr(model, name)) for name in online_settings.learned.parameters},
            "physical_parameters": {name: float(getattr(raw, name)) for name in online_settings.raw.parameters},
        })

    for step in range(budget):
        started = synchronized_time(device)
        prescribed = query_order[step] if query_order is not None else (
            initial[step] if step < len(initial) else None
        )
        full_prediction = prescribed is None or step in snapshot_counts
        prediction = forecast(full_indices if full_prediction else [prescribed])
        probability, epistemic, means, variances, weights, modes = prediction
        if step in snapshot_counts:
            snapshot(step, prediction)
        history_mass = float(global_weights()[:-2].sum().clamp(0, 1))
        beta = risk_beta(step + 1, budget, len(initial), history_mass) if ucb and step >= len(initial) else 0.0
        acquisition = (probability + beta * epistemic).numpy()
        if not np.isfinite(acquisition).all():
            raise FloatingPointError("Nonfinite diagnostic acquisition")
        index = prescribed
        if index is None:
            maximum = max(acquisition[i] for i in remaining)
            index = min((i for i in remaining if acquisition[i] >= maximum - 1e-12),
                        key=lambda i: candidates[i].scenario_id)
        column = index if full_prediction else 0
        selection_s = synchronized_time(device) - started
        feedback = oracle.query(index, purpose="initial" if step < len(initial) else "target")
        if (feedback.scenario_id != candidates[index].scenario_id
                or joint != (feedback.rss_contract == measurement_contract())
                or joint != (feedback.safety.rss_margin is not None)):
            raise ValueError("Paid feedback differs from the declared output channels")
        started = synchronized_time(device)
        paid.append(index)
        remaining.remove(index)
        labels.append(feedback.collision)
        if joint:
            margins.append(feedback.safety.rss_margin)
        scores, likelihood = update_scores(scores, means[:, column], feedback.collision, tempered=discount)
        if spatial:
            likelihoods.append(likelihood)
        model = adapted_online(base, x[paid], labels, margins, online_settings.learned, encoded=embedded[paid])
        raw = adapted_online(raw_base, x[paid], labels, margins, online_settings.raw, encoded=raw_embedded[paid])
        queries.append({
            "query": step + 1, "index": index, "feedback": feedback.to_dict(),
            "prequery_probability": float(probability[column]),
            "prequery_component_probabilities": means[:, column].tolist(),
            "prequery_component_weights": weights[:, column].tolist(),
            "prequery_component_epistemic_variances": variances[:, column].tolist(),
            "prequery_epistemic_standard_deviation": float(epistemic[column]),
            "prequery_historical_weight": history_mass, "risk_beta": beta,
            "prequery_acquisition": float(acquisition[column]),
            "prequery_log_likelihood": likelihood.tolist(),
            "component_weights_after_query": global_weights().tolist(),
            "conditional_modes": modes[:-1], "physical_mode": modes[-1],
            "conditioning_queries": step, "selection_s": selection_s,
            "adaptation_s": synchronized_time(device) - started,
            "reason": "common_initialization" if step < len(initial) else configuration,
        })
    if len(paid) in snapshot_counts:
        snapshot(len(paid), forecast(full_indices))
    return {
        "method": configuration, "response_kernel": type(base).__name__, "queries": queries,
        "selected_indices": paid, "actual_queries": len(paid), "maximum_queries": budget,
        "termination": "budget_exhausted", "group_prior_weights": original.tolist(),
        "component_names": [*sources["names"], "independent_target", "physical_target"],
        "prediction_snapshots": snapshots, "feedback_used": feedback_mode,
        "local_reliability": spatial, "uncertainty_acquisition": ucb,
        "target_feedback_updates": True, "source_weight_updates": True,
        "conditional_inference_device": device, "online_settings": online_settings.to_dict(),
    }
