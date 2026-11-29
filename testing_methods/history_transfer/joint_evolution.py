"""Risk-weighted priors and LOSO-gated updates for the RSS-gated model."""

import copy

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy

from experiments.scenarios import features
from testing_methods.common.response import shared_domain, source_weights

from .inference import JointPosterior
from .joint_learning import adapt
from .joint_likelihood import (
    components, evidence, prior_moments, raw_kernel, response_log_likelihood, starting_mixture,
)
from .lifelong_archive import (
    WeightedJointPosterior, point_mean, source_weights as ess_weights, weighted_laplace,
)
from .lifelong_training import (
    CONTEXT_COUNT, INITIAL_COUNT, LEARNING_RATE, STEPS, VALIDATION_SEED,
    _context, anchor_penalty, gate_decision, round_robin, validation_folds,
)
from .model import MARGIN_NOISE


def weighted_state(model, mean, covariance, labels, margins, weights):
    weight = torch.as_tensor(weights, dtype=mean.dtype, device=mean.device)
    if margins is not None:
        difference = (model.margin_noise.square() - MARGIN_NOISE**2) / weight
        diagonal = torch.stack((torch.zeros_like(difference), difference), dim=1).flatten()
        return WeightedJointPosterior(mean, covariance + torch.diag(diagonal), labels, margins, weight)
    state = JointPosterior(mean, covariance, labels, None)
    state.state = weighted_laplace(mean[:, 0], covariance[::2, ::2], labels, weight)
    return state


def weighted_moments(model, archive, query, scale, weights, anchor):
    history = model.features(archive.x)
    margins = None if scale is None else scale.transform(archive.continuous_margin)
    state = weighted_state(model, point_mean(model, len(history), anchor),
                           model.kernel_from_features(history), archive.collision, margins, weights)
    moments = [state.predict(point_mean(model, len(batch), anchor),
                             model.kernel_from_features(batch, history), model.point_covariance(len(batch)))
               for batch in query.split(128)]
    return tuple(torch.cat(values) for values in zip(*moments, strict=True))


@torch.no_grad()
def archived_sources(model, archives, candidates, scale, weighting, *, reweighted):
    coordinates = {case.coordinate() for case in candidates}
    if any(coordinates.intersection(s.coordinate() for s in a.scenarios) for a in archives):
        raise ValueError("A completed archive overlaps a future candidate block")
    query = model.features(features(candidates, domain=shared_domain(archives)))
    means, blocks, weights = [], [], []
    for archive in archives:
        item = weighting.get(archive.source_id)
        moments = (prior_moments(model, archive, query, scale) if item is None else
                   weighted_moments(model, archive, query, scale, *item))
        means.append(moments[0].cpu().numpy())
        blocks.append(moments[1].cpu().numpy())
        weights.append(np.ones(len(archive.scenarios)) if item is None else item[0])
    return {"names": [a.source_id for a in archives], "means": np.stack(means), "blocks": np.stack(blocks),
            "weights": ess_weights(weights) if reweighted else source_weights(archives)}


def next_probability(models, archive, indices, contexts, weights, anchors, scale, lambda_r, lambda_w):
    target, encoder = models
    x = archive.x[indices]
    z = encoder.features(x)
    priors = [prior_moments(encoder, context, z, scale) if anchors[i] is None else
              weighted_moments(encoder, context, z, scale, weights[i][selected], anchors[i])
              for i, selected, context in contexts]
    means, blocks = [torch.stack(items) for items in zip(*priors, strict=True)]
    names = [context.source_id for _, _, context in contexts]
    mixture = {"names": names, "means": means, "blocks": blocks,
               "weights": ess_weights([weights[i] for i, _, _ in contexts])}
    reference, tensors, initial = starting_mixture(mixture, target)
    target = copy.deepcopy(target).requires_grad_(False) if target.mean.requires_grad else target
    raw = raw_kernel(target, joint=scale is not None)
    embedded, raw_embedded = target.features(x).detach(), raw.features(x).detach()
    collision = archive.collision[indices]
    margins = None if scale is None else scale.transform(archive.continuous_margin[indices])
    scores = initial.log()
    for n in range(INITIAL_COUNT + 1):
        labels = collision[:n]
        values = None if margins is None else margins[:n]
        learned = adapt(target, embedded[:n], labels, values, lambda_r, learning_rate=0.003)
        physical = adapt(raw, raw_embedded[:n], labels, values, lambda_r, learning_rate=0.01)
        current = [n] if n < INITIAL_COUNT else list(range(n, len(x)))
        moments = components(learned, physical, x, tensors, reference, embedded, raw_embedded,
                             list(range(n)), labels, values, current)
        if n == INITIAL_COUNT:
            return (scores.softmax(0)[:, None] * moments[:, 0]).sum(0)
        binary, gaussian = response_log_likelihood(moments[:, :, 0], collision[n],
                                                    None if margins is None else margins[n])
        scores = torch.log_softmax(scores + (binary if gaussian is None else binary + lambda_w * gaussian), dim=0)


def update_shared(parents, archives, weighting, scale, lambda_r, lambda_w):
    folds = validation_folds(archives)
    weights, anchors = zip(*(weighting.get(a.source_id, (np.ones(len(a.scenarios)), None))
                             for a in archives), strict=True)
    frozen = tuple(copy.deepcopy(model).eval().requires_grad_(False) for model in parents)
    candidate = tuple(copy.deepcopy(model).requires_grad_(True) for model in parents)
    parameters = [parameter for model in candidate for parameter in model.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=LEARNING_RATE)
    rng = np.random.default_rng(1301)
    visits = np.zeros(len(archives), dtype=int)

    def validation(models):
        generator = np.random.default_rng(VALIDATION_SEED)
        losses = []
        with torch.no_grad():
            for i, archive in enumerate(archives):
                train, evaluation = folds[i]
                indices = np.concatenate((train[:INITIAL_COUNT], evaluation))
                contexts = _context(archives, folds, i, indices, generator)
                p = next_probability(models, archive, indices, contexts, weights, anchors,
                                     scale, lambda_r, lambda_w)
                truth = p.new_tensor(archive.collision[evaluation])
                losses.append(float(binary_cross_entropy(p.clamp(1e-8, 1 - 1e-8), truth)))
        return float(np.mean(losses))

    status = "finite"
    try:
        for i in round_robin(weights, STEPS):
            archive = archives[i]
            visits[i] += 1
            order = rng.permutation(folds[i][0])
            observed = order[:CONTEXT_COUNT]
            episode = order[:INITIAL_COUNT + 1]
            contexts = _context(archives, folds, i, episode, rng)
            base = candidate[0]
            z = base.features(archive.x[observed])
            margins = None if scale is None else scale.transform(archive.continuous_margin[observed])
            labels = archive.collision[observed]
            optimizer.zero_grad(set_to_none=True)
            if anchors[i] is None:
                loss = evidence(base, z, labels, margins, lambda_r)
            else:
                state = weighted_state(base, point_mean(base, len(z), anchors[i]), base.kernel_from_features(z),
                                       labels, margins, weights[i][observed])
                loss = (state.state.nll + lambda_r * state.r_nll) / len(z)
            p = next_probability(candidate, archive, episode, contexts, weights, anchors,
                                 scale, lambda_r, lambda_w)
            truth = p.new_tensor(archive.collision[episode[-1:]])
            loss = loss + binary_cross_entropy(p.clamp(1e-8, 1 - 1e-8), truth) * weights[i][episode[-1]]
            loss = loss + anchor_penalty(candidate, frozen)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite anchored objective")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 5)
            if not norm.isfinite():
                raise FloatingPointError("Nonfinite anchored gradient")
            optimizer.step()
        if not all(parameter.isfinite().all() for parameter in parameters):
            raise FloatingPointError("Nonfinite anchored parameters")
        proposed = validation(candidate)
        if not np.isfinite(proposed):
            raise FloatingPointError("Nonfinite anchored validation")
    except (FloatingPointError, torch.linalg.LinAlgError) as error:
        status, proposed = repr(error), None
    previous = validation(frozen)
    if not np.isfinite(previous):
        raise FloatingPointError("Nonfinite parent validation")
    accepted = proposed is not None and gate_decision(candidate, previous, proposed)
    return (tuple(model.eval().requires_grad_(False) for model in candidate) if accepted else parents), {
        "decision": "gate_accepted" if accepted else "gate_rejected_retained_parent",
        "validation_old_nll": previous, "validation_new_nll": proposed, "training_status": status,
        "training_visits": {a.source_id: int(count) for a, count in zip(archives, visits, strict=True)},
        "validation_count_by_source": [len(evaluation) for _, evaluation in folds],
        "validation_seed": VALIDATION_SEED,
    }
