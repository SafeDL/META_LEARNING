"""Fair pooled and fully adapted target-only GPs for standardized RSS feedback."""

import copy

import numpy as np
import torch

from experiments.costs import measure_resources, synchronized_time
from experiments.rss import measurement_contract
from experiments.scenarios import features
from testing_methods.history_transfer.inference import TARGET_PARAMETERS
from testing_methods.history_transfer.joint_likelihood import logistic_moments, posterior
from testing_methods.selection import greedy_index

from .grouped_gp import GroupedJointPosterior, group_responses

POOLED = "standardized_pooled_gp"
TARGET = "target_only_unfrozen_50"


def forecast(base, x, labels, margins, query_x, *, pooled, lambda_r):
    model = copy.deepcopy(base, {id(base.embedding): base.embedding})
    if pooled:
        grouped = group_responses(x, labels, margins)
        encoded = model.features(grouped.x).detach()
        noise = float(model.margin_noise.detach())

        def make_state():
            return GroupedJointPosterior(model.point_mean(len(encoded)),
                                         model.kernel_from_features(encoded), grouped, margin_noise=noise)
    else:
        encoded = model.features(x).detach()

        def make_state():
            return posterior(model, model.point_mean(len(encoded)), model.kernel_from_features(encoded),
                             labels, margins)

    trainable = {}
    for name, parameter in model.named_parameters():
        active = name in TARGET_PARAMETERS if pooled else not name.startswith("embedding.")
        parameter.requires_grad_(active)
        if active:
            trainable[name] = parameter
    if len(labels):
        optimizer = torch.optim.Adam(trainable.values(), lr=0.003 if pooled else 0.01)
        for _ in range(10 if pooled else 50):
            optimizer.zero_grad(set_to_none=True)
            state = make_state()
            loss = (state.state.nll + lambda_r * state.r_nll) / len(labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite standardized GP evidence")
            loss.backward()
            for group in model.adaptation_groups():
                torch.nn.utils.clip_grad_norm_(group, 5, error_if_nonfinite=True)
            optimizer.step()
    with torch.no_grad():
        state = make_state()
        probabilities = []
        for batch in model.features(query_x).split(128):
            mean, blocks = state.predict(model.point_mean(len(batch)), model.kernel_from_features(batch, encoded),
                                         model.point_covariance(len(batch)))
            probabilities.extend(logistic_moments(mean[:, 0], blocks[:, 0, 0])[0].cpu().tolist())
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("Nonfinite standardized GP forecast")
    return probabilities, {name: float(p.detach()) for name, p in trainable.items()}


@measure_resources
def select(candidates, oracle, *, pretrained, domain, initial_indices, budget, margin_scale,
           history, query_order, snapshot_counts, device, lambda_r, record_scores=False):
    torch.set_num_threads(1)
    pooled = history is not None
    model = pretrained.double().to(device).eval().requires_grad_(False)
    if pooled != (device == "cuda") or model.deep != pooled:
        raise ValueError("Pooled GP needs the frozen deep CUDA model; target-only needs raw CPU features")
    x = features(candidates, domain=domain)
    hx, hy, hr = ((np.empty((0, x.shape[1])), [], []) if history is None else history)
    remaining = set(range(len(x)))
    paid, labels, margins, rows, snapshots = [], [], [], [], []
    for step in range(budget + 1):
        prescribed = (query_order[step] if query_order is not None and step < budget else
                      initial_indices[step] if step < len(initial_indices) else None)
        snapshot = step in snapshot_counts
        fitted = snapshot or (step < budget and query_order is None)
        started = synchronized_time(device)
        if fitted:
            all_candidates = snapshot or prescribed is None
            probability, parameters = forecast(
                model, np.concatenate((hx, x[paid])), np.r_[hy, labels], np.r_[hr, margins],
                x if all_candidates else x[[prescribed]], pooled=pooled, lambda_r=lambda_r,
            )
            if snapshot:
                snapshots.append({"paid_queries": step, "observed_indices": paid.copy(),
                                  "probabilities": probability, "target_parameters": parameters})
        if step == budget:
            break
        adaptation_s = synchronized_time(device) - started
        started = synchronized_time(device)
        index = greedy_index(candidates, probability, remaining) if prescribed is None else prescribed
        selection_s = synchronized_time(device) - started
        feedback = oracle.query(index, purpose="initial" if step < len(initial_indices) else "target")
        if feedback.scenario_id != candidates[index].scenario_id or feedback.rss_contract != measurement_contract():
            raise ValueError("Incompatible paid feedback")
        paid.append(index)
        remaining.remove(index)
        labels.append(feedback.collision)
        margins.append(float(margin_scale.transform(feedback.safety.rss_margin)))
        rows.append({"query": step + 1, "index": index, "feedback": feedback.to_dict(),
                     "prequery_probability": probability[index if all_candidates else 0] if fitted else None,
                     "conditioning_queries": step, "selection_s": selection_s, "adaptation_s": adaptation_s})
        if record_scores and prescribed is None:
            rows[-1]["pool_scores"] = probability
    return {"selected_indices": paid, "queries": rows, "prediction_snapshots": snapshots}
