"""Deterministic inference from published MetaDrive actor checkpoints."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np

MANIFEST = Path(__file__).with_name("sources.json")
CACHE = MANIFEST.parents[2] / "cache" / "metadrive_agents"


def retained_manifest():
    catalog = json.loads(MANIFEST.read_text())
    algorithms = catalog["retained"]
    if not algorithms or len(algorithms) % 2 or len(set(algorithms.values())) != len(algorithms):
        raise ValueError("Retained ADS must have an even size and distinct algorithms")
    records = catalog["profiles"] | catalog["candidates"]
    profiles = {name: records[name] for name in algorithms}
    sources = {"metadrive"}
    for profile in profiles.values():
        sources.update(profile["sources"])
    return {
        "repositories": {name: catalog["repositories"][name] for name in sorted(sources)},
        "profiles": profiles,
    }


def checked_file(artifact: dict) -> Path:
    path = CACHE / artifact["path"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != artifact["sha256"]:
        raise ValueError(f"Checkpoint or configuration digest mismatch: {path}")
    return path


def legacy_navigation(observation):
    # The official 0.4.3 expert reverses both normalized checkpoint lateral offsets.
    observation = observation.copy()
    observation[[10, 15]] = 1 - observation[[10, 15]]
    return observation


class LegacyObservation:
    """Reconstruct the action timing and ray order of the 259-element legacy vector."""

    def __init__(self):
        self.previous = np.full(2, 0.5, dtype=np.float32)

    def __call__(self, observation):
        x = legacy_navigation(observation)
        x[5:7] = self.previous
        self.previous = observation[5:7].copy()
        # Both lidar arrays start straight ahead. The old Panda coordinate conversion
        # negated world y, so its positive sensor angles sweep in the opposite direction.
        x[20:] = observation[:19:-1]
        return x


def npz_actor(path, sac):
    stem = "default_policy/"
    layers = ("fc_1", "fc_2", "fc_out")
    if sac:
        stem += "sequential/"
        layers = ("action_1", "action_2", "action_out")
    with np.load(path, allow_pickle=False) as weights:
        params = [
            (weights[stem + name + "/kernel"], weights[stem + name + "/bias"]) for name in layers
        ]
    transform = LegacyObservation() if sac else legacy_navigation

    def act(observation):
        x = transform(observation)[None, :]
        for kernel, bias in params[:-1]:
            x = x @ kernel + bias
            x = np.maximum(x, 0) if sac else np.tanh(x)
        x = x @ params[-1][0] + params[-1][1]
        return (np.tanh(x) if sac else x)[0, :2]

    return act


def ppo_history_actor(path):
    import torch
    from gymnasium.spaces import Box
    from stable_baselines3.common.policies import ActorCriticPolicy

    actor = ActorCriticPolicy(
        Box(0, 1, (259,), np.float32), Box(-1, 1, (2,), np.float32), lambda _: 0
    )
    with ZipFile(path) as checkpoint:
        params = torch.load(
            io.BytesIO(checkpoint.read("policy.pth")), map_location="cpu", weights_only=True
        )
    actor.load_state_dict(params, strict=True)
    actor.set_training_mode(False)
    return lambda observation: actor.predict(observation, deterministic=True)[0]


def cpq_actor(path, cfg):
    import torch
    import yaml

    # Import the pinned upstream network without bringing training loggers into the policy.
    spec = importlib.util.spec_from_file_location("osrl_net", CACHE / "OSRL/osrl/common/net.py")
    net = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(net)
    actor = net.SquashedGaussianMLPActor(
        259, 2, yaml.safe_load(cfg.read_text())["a_hidden_sizes"], torch.nn.ReLU
    )
    state = torch.load(path, map_location="cpu", weights_only=True)["model_state"]
    actor.load_state_dict(
        {k.removeprefix("actor."): v for k, v in state.items() if k.startswith("actor.")}
    )
    actor.eval()
    transform = LegacyObservation()

    @torch.inference_mode()
    def act(observation):
        x = torch.from_numpy(transform(observation))[None, :]
        action, _ = actor(x, deterministic=True, with_logprob=False)
        return action[0].numpy()

    return act


@lru_cache(maxsize=1)
def load_cdt():
    """Load the published sequence model and its matching evaluation configuration."""
    import torch
    import yaml
    from osrl.algorithms.cdt import CDT

    profile = json.loads(MANIFEST.read_text())["profiles"]["md_cdt"]
    cfg = yaml.full_load(checked_file(profile["config"]).read_text())
    fields = (
        "embedding_dim",
        "seq_len",
        "episode_len",
        "num_layers",
        "num_heads",
        "attention_dropout",
        "residual_dropout",
        "embedding_dropout",
        "time_emb",
        "use_rew",
        "use_cost",
        "cost_transform",
        "add_cost_feat",
        "mul_cost_feat",
        "cat_cost_feat",
        "action_head_layers",
        "cost_prefix",
        "stochastic",
        "init_temperature",
    )
    model = CDT(
        state_dim=259,
        action_dim=2,
        max_action=1,
        target_entropy=-2,
        **{field: cfg[field] for field in fields},
    )
    weights = torch.load(checked_file(profile["checkpoint"]), weights_only=True, map_location="cpu")
    model.load_state_dict(weights["model_state"])
    model.eval()
    return model, cfg


class CDTPolicy:
    """Published evaluation recurrence using past own rewards and costs."""

    def __init__(self):
        import torch

        self.model, self.config = load_cdt()
        self.transform = LegacyObservation()
        target, budget = self.config["target_returns"][0]
        self.returns = [target * self.config["reward_scale"]]
        self.costs = [budget * self.config["cost_scale"]]
        self.initial_cost = torch.tensor([self.costs[0]], dtype=torch.float32)
        self.observations = []
        self.actions = []

    def act(self, observation):
        import torch

        self.observations.append(self.transform(observation))
        tick = len(self.observations) - 1
        start = max(0, tick + 1 - self.model.seq_len)
        with torch.inference_mode():
            output, _, _ = self.model(
                torch.from_numpy(np.asarray(self.observations[start:]))[None],
                torch.from_numpy(np.asarray([*self.actions[start:], [0, 0]], dtype=np.float32))[None],
                torch.tensor([self.returns[start:]], dtype=torch.float32),
                torch.tensor([self.costs[start:]], dtype=torch.float32),
                torch.arange(start, tick + 1)[None],
                None,
                self.initial_cost,
            )
        if self.model.stochastic:
            output = output.mean
        action = output[0, -1].clamp(-1, 1).numpy()
        self.actions.append(action)
        return action

    def feedback(self, observation, ego_speed_km_h, reward, native_cost):
        cost = native_cost + max(0.0, 0.01 * (ego_speed_km_h - 10.0))
        cost += 0.01 * max(0.0, 0.1 - float(np.min(observation[-240:]))) ** 2
        if self.config["cost_reverse"]:
            cost = 1.0 - cost
        self.costs.append(self.costs[-1] - cost * self.config["cost_scale"])
        self.returns.append(self.returns[-1] - reward * self.config["reward_scale"])


def cdt_initial_action(observation):
    """Check the first CDT action, before any realized reward or cost is available."""
    import torch

    model, cfg = load_cdt()
    target_return, target_cost = cfg["target_returns"][0]
    cost = torch.tensor([[float(target_cost * cfg["cost_scale"])]])
    with torch.inference_mode():
        distribution, _, _ = model(
            torch.from_numpy(LegacyObservation()(observation))[None, None, :],
            torch.zeros(1, 1, 2),
            torch.tensor([[target_return * cfg["reward_scale"]]]),
            cost,
            torch.zeros(1, 1, dtype=torch.long),
            None,
            cost[:, 0],
        )
        return distribution.mean[0, 0].clamp(-1, 1).numpy()


def bc_teacher_actor(path):
    with np.load(path, allow_pickle=False) as weights:
        layers = []
        for layer in ("action_0", "action_1", "action_out"):
            stem = f"action_model.{layer}._model.0"
            layers.append((weights[f"{stem}.weight"].T, weights[f"{stem}.bias"]))
    transform = LegacyObservation()

    def act(observation):
        x = transform(observation)[None, :]
        # Keep the arithmetic used in the TS2C deterministic BC expert.
        for kernel, bias in layers[:-1]:
            x = x @ kernel + bias
            x = (np.abs(x) + x) / 2
        kernel, bias = layers[-1]
        return np.tanh(x @ kernel + bias)[0, :2]

    return act


def copo_benchmark_actor(path):
    source = path.parents[1] / "eval/get_policy_function.py"
    spec = importlib.util.spec_from_file_location("copo_numpy", source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    with np.load(path, allow_pickle=False) as weights:
        params = {key: weights[key] for key in weights.files}
    transform = LegacyObservation()
    # Pick the nearest of the 240 visible rays for each training angle (at most 0.5 degrees).
    ray_indices = 19 + np.rint(np.arange(72) * 240 / 72).astype(int)
    coordinated = path.stem.startswith("copo_")
    if coordinated:
        svo_mean, _ = upstream.meta_svo_lookup_table[path.stem]
        social_preference = (1 + svo_mean) / 2

    def act(observation):
        legacy = transform(observation)
        ranges = np.minimum(1, legacy[ray_indices] * 50 / 40)
        inputs = np.concatenate((legacy[:19], ranges))
        if coordinated:
            inputs = np.append(inputs, social_preference)
            return upstream._compute_actions_for_tf_policy(
                params, inputs[None], deterministic=True, policy_name="default", layer_name_suffix="_1"
            )[0]
        return upstream._compute_actions_for_torch_policy(params, inputs[None], deterministic=True)[0]

    return act


def load_profile_for_audit(profile_id):
    catalog = json.loads(MANIFEST.read_text())
    profile = (catalog["profiles"] | catalog["candidates"])[profile_id]
    if profile["checkpoint"] is None:
        raise FileNotFoundError(f"No frozen checkpoint recorded for {profile_id}")
    path = checked_file(profile["checkpoint"])
    if profile_id in ("md_ppo_expert", "md_sac_hist"):
        act = npz_actor(path, sac=profile_id == "md_sac_hist")
    elif profile_id == "md_ppo_hist":
        act = ppo_history_actor(path)
    elif profile_id == "md_cpq_hist":
        act = cpq_actor(path, checked_file(profile["config"]))
    elif profile_id == "ts2c_bc_teacher":
        act = bc_teacher_actor(path)
    elif profile_id in ("copo_inter", "ccppo_round"):
        act = copo_benchmark_actor(path)
    else:
        raise ValueError(f"No observation-only adapter registered for {profile_id}")
    size = 275 if profile_id == "md_ppo_expert" else 259

    def policy(observation):
        if not isinstance(observation, np.ndarray) or observation.shape != (size,):
            raise ValueError(f"{profile_id} requires one visible vector of length {size}")
        if observation.dtype != np.float32 or not np.isfinite(observation).all():
            raise ValueError("Expected a finite float32 sensor observation")
        action = np.asarray(act(observation))
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Invalid policy action")
        # Apply the same Box limits as the upstream environment.
        return np.clip(action, -1, 1)

    return policy


def load_visible_policy(profile_id):
    if profile_id not in retained_manifest()["profiles"]:
        raise ValueError(f"ADS is outside the retained driving roster: {profile_id}")
    return load_profile_for_audit(profile_id)
