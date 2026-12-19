"""Fit on retained historical archives in a separate, file-restricted process."""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from experiments.costs import PeakMemory
from experiments.parallel import initialize_worker
from experiments.storage import freeze, read_json, sha256_file, write_json
from testing_methods.baselines import recent
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer import joint_learning as learning
from testing_methods.history_transfer.joint_likelihood import MarginScale, StandardizedJointKernel, evidence
from testing_methods.history_transfer.training import DEFAULT, optimize, selected_indices

from .folds import BANKS, FORMAL_SCENARIOS, OUT, histories

MODELS = OUT / "mismatch/models"
SOURCES = {
    "A": dict(rule=("history_idm_mobil", "history_fvdm_lane"),
              optimization=("history_linear_mpc", "history_nonlinear_trajectory"),
              search=("history_uct", "history_beam"), learning=("history_ppo", "history_dqn_native")),
    "B": dict(planning=("target_linear_mpc",), learning=("md_ppo_expert", "copo_inter", "md_sac_hist")),
}
TARGETS = {
    "A": dict(rule=("target_idm_mobil", "target_fvdm_lane"),
              optimization=("target_linear_mpc", "target_nonlinear_trajectory"),
              search=("target_uct", "target_beam"),
              learning=("target_ppo", "target_dqn", "continuous_sac", "decision_transformer",
                        "online_mc_ppo", "social_attention_ddqn")),
    "B": dict(planning=("cbf_qp", "frenet_lattice"),
              learning=("ccppo_round", "cl_inter", "di_drive_macro_dqn", "md_ppo_hist")),
}
ROOT = Path.cwd().resolve()
INPUTS = {(p/"registration.json").resolve() for p in BANKS} | {
    (p/"models/safety.json.gz").resolve() for p in BANKS[1:]}
HISTORY = [(p/"history").resolve() for p in BANKS] + [
    (ROOT/"results/k_shot_adaptation"/part/"history").resolve() for part in ("data", "physical")]


def historical_io(event, args):
    if event != "open" or isinstance(args[0], int):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    parts = [p.lower() for p in path.parts]
    if ("physical", "target") in zip(parts, parts[1:]) or (
            path.name.lower() == "trials.json.gz" and path.parent.name.lower() != "history"):
        raise PermissionError(path)
    if path.is_relative_to(ROOT/"results") and not path.is_relative_to(ROOT/MODELS):
        if args[1] in ("r", "rb") and (path in INPUTS or any(path.is_relative_to(p) for p in HISTORY)):
            return
        raise PermissionError(path)


def isolate():
    initialize_worker()
    sys.addaudithook(historical_io)


def group(library, ads):
    key, = [k for k, ids in TARGETS[library].items() if ads in ids]
    return key


def subset(scene, removed, history):
    table = SOURCES["A" if scene in FORMAL_SCENARIOS else "B"]
    assert {a.source_id for a in history} == set().union(*table.values())
    assert all(a.role == "history" for a in history)
    return [a for a in history if a.source_id not in table[removed]]


def singleton(history, path, cfg):
    """Same 1,500-step objective as train_target. Its metadata builder requires >=2 ADS."""
    a, = history
    assert a.role == "history" and a.source_id == "target_linear_mpc"
    scale = MarginScale.historical(history)
    spec = dict(scenario=a.scenarios[0].kind, config=asdict(cfg), history_fingerprints=archive_fingerprints(history),
                training_contract=learning.contract(), response_kernel="StandardizedJointKernel",
                margin_scale=asdict(scale), lambda_r=.1, lambda_w=None, single_source=True)
    if path.exists():
        return learning.load(path, expected=spec)[0], scale
    torch.manual_seed(cfg.seed)
    model = StandardizedJointKernel(a.x.shape[1]).to(cfg.device).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    margins = scale.transform(a.continuous_margin)
    curve, losses = [], []
    for step in range(cfg.steps):
        ix = selected_indices(a, cfg, cfg.seed, step)
        optimizer.zero_grad(set_to_none=True)
        loss = evidence(model, model.features(a.x[ix]), a.collision[ix], margins[ix], .1)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite single-source evidence")
        optimize(model, optimizer, loss)
        losses.append(float(loss.detach()))
        if (step+1) % cfg.diagnostic_interval == 0 or step+1 == cfg.steps:
            curve.append(dict(step=step+1, training_evidence=float(np.mean(losses))))
            losses.clear()
    learning.save(path, model, spec, curve)
    return model.eval().requires_grad_(False), scale


def specification(scene, removed, train, cfg):
    return dict(scene=scene, removed=removed, sources=[a.source_id for a in train],
                history=archive_fingerprints(train), collisions=[int(a.collision.sum()) for a in train],
                config=asdict(cfg), lambda_r=.1, contract=learning.contract(),
                code=sha256_file(Path(__file__)), recent=sha256_file(Path(recent.__file__)))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checked(folder, spec):
    record = read_json(folder/"receipt.json")
    assert record["specification"] == spec and record["sha256"] == digest(spec)
    assert set(record["models"]) == {"target_kernel", "atslg", "hyperbo"}
    for name, expected in record["models"].items():
        assert sha256_file(folder/(name+".pt")) == expected
    return record


def config(scene):
    return replace(DEFAULT, budget=200 if scene in FORMAL_SCENARIOS else 180)


def fit(scene, removed, train):
    folder = MODELS/scene/removed
    cfg = config(scene)
    spec = specification(scene, removed, train, cfg)
    freeze(folder/"specification.json", spec)
    if not (folder/"receipt.json").exists():
        models, resources = {}, {}
        for name in ("target_kernel", "hyperbo", "atslg"):
            path = folder/(name+".pt")
            with PeakMemory() as memory:
                if name == "target_kernel":
                    if len(train) == 1:
                        singleton(train, path, cfg)
                    else:
                        learning.train_target(train, path, lambda_r=.1, config=cfg)
                    _, meta = learning.load(path)
                    assert meta["history_fingerprints"] == spec["history"]
                    assert meta["margin_scale"] == asdict(MarginScale.historical(train))
                else:
                    prior = recent.train(train, name)
                    tmp = path.with_suffix(".tmp")
                    torch.save(prior, tmp)
                    tmp.replace(path)
                models[name] = sha256_file(path)
            resources[name] = memory.result
        freeze(folder/"receipt.json", dict(specification=spec, sha256=digest(spec),
                                          models=models, resources=resources, new_physical_calls=0))
    return scene, removed, checked(folder, spec)["sha256"]


def main():
    isolate()
    start = perf_counter()
    with ProcessPoolExecutor(8, initializer=isolate) as pool:
        jobs = []
        for scene in [*FORMAL_SCENARIOS, *(p.name for p in BANKS)]:
            history, _ = histories(scene)
            for removed in SOURCES["A" if scene in FORMAL_SCENARIOS else "B"]:
                jobs.append(pool.submit(fit, scene, removed, subset(scene, removed, history)))
        assert len(jobs) == 24
        for i, job in enumerate(as_completed(jobs), 1):
            print(i, job.result(), perf_counter()-start, flush=True)
    if not (MODELS/"batch.json").exists():
        write_json(MODELS/"batch.json", dict(workers=8, wall_s=perf_counter()-start, subsets=len(jobs)))


if __name__ == "__main__":
    main()
