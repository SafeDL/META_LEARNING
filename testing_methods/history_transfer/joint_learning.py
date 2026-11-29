"""Registered learning for the standardized collision and RSS model."""

import copy
import hashlib
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from experiments.protocol import ROOT
from experiments.storage import read_json, write_json
from testing_methods.common.response import source_weights

from .inference import TARGET_PARAMETERS
from .joint_likelihood import (
    CollisionKernel, MarginScale, StandardizedJointKernel, components, evidence, prior_moments,
    raw_kernel, response_log_likelihood, starting_mixture,
)
from .training import (
    DEFAULT, contexts_for_episode, episode_layout, optimize, selected_indices, specification,
    training_contract, validate_model,
)


def contract(kernel=StandardizedJointKernel):
    paths = (
        "testing_methods/history_transfer/joint_learning.py",
        "testing_methods/history_transfer/shared_private.py",
        "testing_methods/history_transfer/lifelong_reliability.py",
    )
    return {**training_contract(kernel), **{
        p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths
    }}


def adapt(base, encoded, labels, margins, lambda_r, *, learning_rate, steps=10):
    if not len(labels):
        return base
    model = copy.deepcopy(base, {id(base.embedding): base.embedding})
    parameters = []
    for name in TARGET_PARAMETERS:
        parameters.append(getattr(model, name).requires_grad_(True))
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    with torch.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = evidence(model, encoded, labels, margins, lambda_r)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite standardized response evidence")
            loss.backward()
            for group in model.adaptation_groups():
                torch.nn.utils.clip_grad_norm_(group, 5, error_if_nonfinite=True)
            optimizer.step()
    return model.eval().requires_grad_(False)


def source_subset(archive, indices):
    indices = np.asarray(indices, dtype=int)
    provenance = dict(archive.provenance)
    if "record_ids" in provenance:
        provenance["record_ids"] = [provenance["record_ids"][i] for i in indices]
    return replace(archive, scenarios=[archive.scenarios[i] for i in indices],
                   collision=archive.collision[indices], safety=archive.safety[indices],
                   rss_margin=archive.continuous_margin[indices], provenance=provenance)


def model_specification(history, config, *, joint, scale, lambda_r, lambda_w):
    kernel = StandardizedJointKernel if joint else CollisionKernel
    spec = specification(history, None, config, kernel)
    return {**spec, "training_contract": contract(kernel), "response_kernel": kernel.__name__,
            "margin_scale": None if scale is None else asdict(scale),
            "lambda_r": lambda_r, "lambda_w": lambda_w,
            "target_feedback": "paid collision and standardized RSS" if joint else "paid collision"}


def save(path, model, spec, curve):
    validate_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"dimension": model.dimension, "specification": spec, "diagnostics": curve,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, temporary)
    temporary.replace(path)


def load(path, *, device="cpu", expected=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    spec = checkpoint["specification"]
    kernel = {"StandardizedJointKernel": StandardizedJointKernel,
              "CollisionKernel": CollisionKernel}[spec["response_kernel"]]
    if spec["training_contract"] != contract(kernel) or (expected is not None and spec != expected):
        raise ValueError(f"Model differs from its registered training contract: {path}")
    model = kernel(checkpoint["dimension"]).to(device).double()
    model.load_state_dict(checkpoint["state_dict"])
    validate_model(model)
    return model.eval().requires_grad_(False), spec


def train_target(history, path, *, lambda_r, joint=True, scale=None, config=DEFAULT):
    config = replace(config, historical_rss=joint)
    scale = (scale or MarginScale.historical(history)) if joint else None
    spec = model_specification(history, config, joint=joint, scale=scale, lambda_r=lambda_r,
                               lambda_w=None)
    if path.exists():
        return load(path, device=config.device, expected=spec)[0], scale
    torch.manual_seed(config.seed)
    kernel = StandardizedJointKernel if joint else CollisionKernel
    model = kernel(history[0].x.shape[1]).to(config.device).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    curve, losses = [], []
    margins = [None if scale is None else scale.transform(a.continuous_margin) for a in history]
    for step in range(config.steps):
        visit, source = divmod(step, len(history))
        archive = history[source]
        index = selected_indices(archive, config, config.seed + source, visit)
        optimizer.zero_grad(set_to_none=True)
        loss = evidence(model, model.features(archive.x[index]), archive.collision[index],
                        None if scale is None else margins[source][index], lambda_r)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite historical response evidence")
        optimize(model, optimizer, loss)
        losses.append(float(loss.detach()))
        if (step + 1) % config.diagnostic_interval == 0 or step + 1 == config.steps:
            curve.append({"step": step + 1, "training_evidence": float(np.mean(losses))})
            losses.clear()
    save(path, model, spec, curve)
    return model.eval().requires_grad_(False), scale


def episode(base, archive, indices, scale):
    x = archive.x[indices]
    raw = raw_kernel(base, joint=scale is not None)
    return {"target": archive, "indices": indices, "length": len(indices), "x": x,
            "labels": archive.collision[indices],
            "margins": None if scale is None else scale.transform(archive.continuous_margin[indices]),
            "encoded": base.features(x).detach(), "encoded_raw": raw.features(x).detach(),
            "states": [(base, raw)]}


def prefix_states(rollout, count, lambda_r):
    states = rollout["states"]
    base, raw = states[0]
    margins = rollout["margins"]
    for n in range(len(states), count + 1):
        labels = rollout["labels"][:n]
        values = None if margins is None else margins[:n]
        states.append((
            adapt(base, rollout["encoded"][:n], labels, values, lambda_r, learning_rate=0.003),
            adapt(raw, rollout["encoded_raw"][:n], labels, values, lambda_r, learning_rate=0.01),
        ))
    return states


def forecasts(encoder, contexts, rollout, count, scale, lambda_r):
    states = prefix_states(rollout, count, lambda_r)
    x, labels, margins = (rollout[k] for k in ("x", "labels", "margins"))
    encoded, encoded_raw = (rollout[k] for k in ("encoded", "encoded_raw"))
    query = encoder.features(x[:count + 1])
    means, blocks = zip(*(prior_moments(encoder, a, query, scale) for a in contexts), strict=True)
    sources = {"names": [a.source_id for a in contexts], "means": torch.stack(means),
               "blocks": torch.stack(blocks), "weights": source_weights(contexts)}
    reference, tensors, initial = starting_mixture(sources, states[0][0])
    forecasts = torch.stack([
        components(model, raw, x, tensors, reference, encoded, encoded_raw, list(range(n)),
                   labels[:n], None if margins is None else margins[:n], [n])[:, :, 0]
        for n, (model, raw) in enumerate(states[:count + 1])
    ])
    collisions = initial.new_tensor(labels[:count], dtype=torch.bool)
    values = forecasts[:-1, :, 0]
    binary = torch.where(collisions[:, None], values, 1 - values).clamp_min(1e-15).log()
    if margins is None:
        gaussian = torch.zeros_like(binary)
    else:
        _, gaussian = response_log_likelihood(forecasts[:-1].permute(1, 2, 0),
                                              True, initial.new_tensor(margins[:count]))
        gaussian = gaussian.T
    return initial, forecasts[:, :, 0], binary, gaussian


def sequential_probabilities(initial, probability, binary, gaussian, lambda_w):
    information = binary + lambda_w * gaussian
    zero = information.new_zeros((1, len(initial)))
    scores = initial.log() + torch.cat((zero, information.cumsum(0)))
    return (scores.softmax(dim=1) * probability).sum(1)


def train(history, directory, *, lambda_r, lambda_w, joint=True, config=DEFAULT):
    config = replace(config, historical_rss=joint)
    target_path = directory / "target_kernel.pt"
    encoder_path = directory / "historical_encoder.pt"
    base, scale = train_target(history, target_path, joint=joint, lambda_r=lambda_r, config=config)
    spec = model_specification(history, config, joint=joint, scale=scale, lambda_r=lambda_r,
                               lambda_w=lambda_w)
    if encoder_path.exists():
        return base, load(encoder_path, device=config.device, expected=spec)[0], scale
    encoder = copy.deepcopy(base).requires_grad_(True)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=config.learning_rate)
    rng = np.random.default_rng(config.seed)
    episodes, losses, curve = {}, [], []
    for step in range(config.steps):
        visit, source = divmod(step, len(history))
        archive = history[source]
        initial, length = episode_layout(archive, config)
        segment = visit % ((len(archive.scenarios) + length - 1) // length)
        key = source, segment
        if key not in episodes:
            order = selected_indices(archive, config, config.seed + source, segment)
            episodes[key] = episode(base, archive, order, scale)
        rollout = episodes[key]
        count = int(rng.integers(initial, length))
        contexts = contexts_for_episode(history, rollout, rng, config)
        optimizer.zero_grad(set_to_none=True)
        values = forecasts(encoder, contexts, rollout, count, scale, lambda_r)
        prediction = sequential_probabilities(*values, lambda_w)[-1]
        expected = prediction.new_tensor(float(rollout["labels"][count]))
        loss = torch.nn.functional.binary_cross_entropy(prediction.clamp(1e-8, 1 - 1e-8), expected)
        optimize(encoder, optimizer, loss)
        losses.append(float(loss.detach()))
        if (step + 1) % config.diagnostic_interval == 0 or step + 1 == config.steps:
            curve.append({"step": step + 1, "training_nll": float(np.mean(losses))})
            losses.clear()
            print(directory, "historical_encoder", step + 1, "/", config.steps, flush=True)
    save(encoder_path, encoder, spec, curve)
    return base, encoder.eval().requires_grad_(False), scale
