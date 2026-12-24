"""Replay published MetaDrive policies outside the registered ADS roster."""

import argparse
import inspect
import json
from functools import lru_cache

import numpy as np

from controllers.metadrive.published import (
    MANIFEST,
    LegacyObservation,
    checked_file,
    load_profile_for_audit,
)
from experiments.collection.metadrive.gate_zero import (
    REPORT,
    episode,
    independent_run,
    source_revision,
)
from experiments.collection.metadrive.prepare_sources import fetch_artifact

CATALOG = MANIFEST.with_name("osrl_candidates.json")


def load_candidate(name):
    if name == "ts2c_bc_teacher":
        return load_profile_for_audit(name)
    return load_osrl(name)


@lru_cache(maxsize=3)
def osrl_model(name):
    import torch
    import yaml
    from osrl.algorithms import BCQL, BEARL, COptiDICE

    row = json.loads(CATALOG.read_text())[name]
    cfg = yaml.safe_load(checked_file(row["config"]).read_text())
    if (cfg["task"], cfg["seed"], cfg["cost_limit"]) != ("OfflineMetadrive-easysparse-v0", 0, 10):
        raise ValueError("Unexpected training task, seed or cost limit")
    cls = {"bcql": BCQL, "bearl": BEARL, "coptidice": COptiDICE}[name]
    kwargs = {key: cfg[key] for key in inspect.signature(cls).parameters if key in cfg}
    kwargs.update(state_dim=259, action_dim=2, max_action=1.0, device="cpu")
    if cls is COptiDICE:
        kwargs.update(
            init_state_propotion=1.0, observations_std=np.array([0]), actions_std=np.array([0])
        )
    model = cls(**kwargs)
    state = torch.load(checked_file(row["checkpoint"]), map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()
    return model


def load_osrl(name):
    import torch

    model = osrl_model(name)
    transform = LegacyObservation()

    @torch.inference_mode()
    def act(observation):
        if (
            observation.shape != (259,)
            or observation.dtype != np.float32
            or not np.isfinite(observation).all()
        ):
            raise ValueError("Invalid native MetaDrive sensor vector")
        x = transform(observation)
        # Match the call in each official OSRL trainer's rollout.
        action, _ = model.act(x) if name == "bcql" else model.act(x, True, True)
        return action

    return act


def audit():
    manifest = json.loads(MANIFEST.read_text())
    catalog = json.loads(CATALOG.read_text()) | manifest["candidates"]
    pins = manifest["repositories"]
    results = {
        "map": "SC",
        "seed": 19,
        "traffic_density": 0,
        "sources": {
            name: source_revision(name, pins[name]["commit"])
            for name in ("metadrive", "OSRL", "DSRL", "metadrive_clean", "TS2C")
        },
        "policies": {},
    }
    for name, row in catalog.items():
        if "config" in row:
            fetch_artifact(row["config"])
        fetch_artifact(row["checkpoint"])
        runs = [
            independent_run(name, "experiments.collection.metadrive.verify_candidates")
            for _ in range(2)
        ]
        if runs[0] != runs[1]:
            raise ValueError(f"Replay mismatch for {name}")
        results["policies"][name] = {"checkpoint": row["checkpoint"], "runs": runs}
    output = REPORT.with_name("candidate_replays.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", choices=("bcql", "bearl", "coptidice", "ts2c_bc_teacher"))
    args = parser.parse_args()
    if args.episode:
        print(json.dumps(episode(args.episode, load_candidate)))
    else:
        audit()
