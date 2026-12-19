"""Data and optimization contracts for historical response learning."""

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch

from experiments.parallel import TRAINING_DEVICE
from experiments.protocol import ROOT
from experiments.rss import measurement_contract
from testing_methods.common.response import archive_fingerprints, shared_domain

from .model import JointResponseKernel


@dataclass(frozen=True)
class Config:
    steps: int = 1500
    learning_rate: float = 0.001
    initial_count: int = 20
    budget: int = 200
    historical_context: int = 64
    diagnostic_interval: int = 100
    seed: int = 1301
    device: str = TRAINING_DEVICE
    historical_rss: bool = True

    def __post_init__(self):
        if self.steps < 1 or self.learning_rate <= 0 or not 0 < self.initial_count < self.budget:
            raise ValueError("Training needs positive steps/rate and initialization below budget")
        if self.historical_context < 1 or self.diagnostic_interval < 1:
            raise ValueError("Training context and diagnostic interval must be positive")
        if torch.device(self.device).type not in ("cpu", "cuda"):
            raise ValueError("Training supports CPU or CUDA")


DEFAULT = Config()
COVARIANCE_MODE = "point_joint_blocks"


def training_contract(kernel_type=JointResponseKernel):
    contract = {
        p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
        for p in (
            "testing_methods/history_transfer/training.py",
            "testing_methods/history_transfer/inference.py",
            "testing_methods/history_transfer/model.py",
            "testing_methods/common/gp_classifier.py",
            "testing_methods/common/gp_laplace.py",
            "testing_methods/common/classification.py",
            "testing_methods/common/response.py",
            "experiments/domain.py",
            "experiments/scenarios.py",
            "experiments/rss.py",
            "experiments/schema.py",
        )
    }
    if kernel_type is not JointResponseKernel:
        path = kernel_type.source_path
        contract[path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    return contract


def specification(history, held_family, config, kernel_type=JointResponseKernel):
    if (
        len(history) < 2
        or any(
            a.role != "history" and not (a.role == "target" and a.provenance.get("completed_task"))
            for a in history
        )
        or len({a.source_id for a in history}) != len(history)
    ):
        raise ValueError("Construction requires distinct historical or admitted completed systems")
    if held_family is not None and any(a.family == held_family for a in history):
        raise ValueError("Held family entered historical construction")
    if len({a.scenarios[0].kind for a in history}) != 1:
        raise ValueError("Construct one functional scenario at a time")
    if not any(len(a.scenarios) >= 2 for a in history):
        raise ValueError("Supervised training needs a task with at least two executed records")
    for archive in history:
        archive.continuous_margin
    domain = shared_domain(history)
    domain_record = {} if domain is None else {"parameter_definition": domain.to_dict()}
    return json.loads(
        json.dumps(
            {
                **domain_record,
                "scenario": history[0].scenarios[0].kind,
                "history_fingerprints": archive_fingerprints(history),
                "held_family": held_family,
                "config": asdict(config),
                "covariance_mode": COVARIANCE_MODE,
                "training_contract": training_contract(kernel_type),
                "online_features": "float64",
                "training_device": config.device,
                "training_threads": 1,
                "target_feedback": "paid collision and RSS",
                "historical_feedback": (
                    "collision and ego-normalized RSS margin"
                    if config.historical_rss
                    else "collision only"
                ),
                "continuous_response": measurement_contract(),
                "supervision": "uniform next-response time after initialization; all preceding feedback",
                "source_context": "other ADSs; exclude every coordinate in the simulated target episode",
                "checkpoint": "final fixed step, no development data",
            }
        )
    )


def episode_layout(archive, config):
    length = min(len(archive.scenarios), config.budget)
    if length < 2:
        raise ValueError("Supervised episodes require at least two executed records")
    return min(config.initial_count, length - 1), length


def selected_indices(archive, config, seed, segment=0):
    """Cycle full-length windows over one fixed historical permutation."""
    _, length = episode_layout(archive, config)
    if archive.provenance.get("completed_task"):
        return np.arange(length)
    order = np.random.default_rng(seed).permutation(len(archive.scenarios))
    return np.take(order, np.arange(segment * length, (segment + 1) * length), mode="wrap")


def validate_model(model):
    values = [*model.state_dict().values(), model.point_covariance(1), model.point_mean(1)]
    if any(not torch.isfinite(value).all() for value in values):
        raise FloatingPointError("Shared model contains nonfinite parameters or joint moments")


def optimize(model, optimizer, loss):
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
    if not torch.isfinite(norm):
        raise FloatingPointError("Shared model training produced nonfinite gradients")
    optimizer.step()
