"""Select one pair of evidence weights using only HighwayEnv history."""

import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from experiments.history import load_training_archives
from experiments.parallel import METHOD_WORKERS, initialize_worker, prepare_processes
from experiments.protocol import ROOT
from experiments.scenarios import FORMAL_SCENARIOS
from experiments.storage import read_json, write_json
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer.joint_learning import (
    contract,
    episode,
    forecasts,
    sequential_probabilities,
    source_subset,
    train_target,
)
from testing_methods.history_transfer.training import DEFAULT

OUTPUT = ROOT / "results/lifelong_transfer/joint_likelihood"
SEALED_CALIBRATION_SHA256 = "91a8e4adb79a2fbf517cde769b7f6b8dddae31d4f3a95cf312e650e0b37759e7"
HISTORY = ROOT / "results/k_shot_adaptation/data/history"
R_WEIGHTS = (0.1, 0.25, 0.5)
W_WEIGHTS = (0.05, 0.1, 0.25)
CHECKPOINTS = (5, 10, 20, 50)


def highway_history(scene):
    archives = load_training_archives(HISTORY / scene / "manifest.json", scene)
    if len(archives) != 8 or any(len(a.scenarios) != 500 for a in archives):
        raise ValueError("A HighwayEnv history scene must contain eight 500-record sources")
    return archives


def held_fold(history, source):
    held = history[source]
    order = np.random.default_rng(DEFAULT.seed).permutation(len(held.scenarios))[:max(CHECKPOINTS) + 1]
    blocked = {held.scenarios[i].coordinate() for i in order}
    training = [source_subset(archive, [i for i, case in enumerate(archive.scenarios)
                                       if case.coordinate() not in blocked])
                for j, archive in enumerate(history) if j != source]
    return held, order, training


def fit_fold(job):
    destination, scene, source, lambda_r = job
    history = highway_history(scene)
    held, order, training = held_fold(history, source)
    directory = destination / "history_validation" / scene / held.source_id / f"rss_weight_{lambda_r}"
    receipt = directory / "scores.json"
    if receipt.exists():
        return read_json(receipt)
    base, scale = train_target(training, directory / "target_kernel.pt", lambda_r=lambda_r)
    with torch.no_grad():
        rollout = episode(base, held, order, scale)
        values = forecasts(base, training, rollout, max(CHECKPOINTS), scale, lambda_r)
        truth = rollout["labels"][list(CHECKPOINTS)]
        losses = []
        for lambda_w in W_WEIGHTS:
            p = sequential_probabilities(*values, lambda_w)[list(CHECKPOINTS)].cpu().numpy()
            p = np.clip(p, 1e-12, 1 - 1e-12)
            losses.append((np.where(truth, -np.log(p), -np.log1p(-p))).tolist())
    saved = {"scene": scene, "held_source": held.source_id, "lambda_r": lambda_r,
             "held_cases": [held.scenarios[i].scenario_id for i in order],
             "training_histories": archive_fingerprints(training), "losses": losses}
    write_json(receipt, saved)
    return saved


def calibration_specification():
    return {"training_contract": contract(),
            "calibration_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "scenes": list(FORMAL_SCENARIOS), "seeds": [DEFAULT.seed],
            "lambda_r_candidates": list(R_WEIGHTS), "lambda_w_candidates": list(W_WEIGHTS),
            "checkpoints": list(CHECKPOINTS),
            "folds": "exclude held ADS and all 51 validation coordinates from every source",
            "criterion": "minimum mean next-collision NLL across scenes, held ADSs and checkpoints",
            "calibration_model": "fold-trained stage-one kernel for both target and source prior",
            "tie_break": "increasing lambda_r, then increasing lambda_w",
            "formal_target_access": False}


def calibrate(workers=METHOD_WORKERS, *, destination=OUTPUT):
    registration = destination / "calibration_protocol.json"
    completed = destination / "evidence_weights.json"
    spec = calibration_specification()
    if destination.resolve() == OUTPUT:
        sealed = {**spec, "training_contract": contract(sealed=True),
                  "calibration_sha256": SEALED_CALIBRATION_SHA256}
        result = read_json(completed)
        if read_json(registration) != sealed or result["protocol"] != sealed:
            raise ValueError("Sealed historical calibration differs from its registered protocol")
        return result
    destination.mkdir(parents=True, exist_ok=True)
    with FileLock(destination / "calibration.lock", timeout=0):
        if registration.exists() and read_json(registration) != spec:
            raise ValueError("Historical calibration contract has changed")
        if not registration.exists():
            write_json(registration, spec)
        if completed.exists():
            return read_json(completed)
        prepare_processes()
        jobs = [(destination, scene, source, weight) for scene in FORMAL_SCENARIOS for source in range(8)
                for weight in R_WEIGHTS]
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=initialize_worker) as pool:
            scheduled = {pool.submit(fit_fold, job): i for i, job in enumerate(jobs)}
            rows = [None] * len(jobs)
            for index, future in enumerate(as_completed(scheduled), 1):
                row = future.result()
                rows[scheduled[future]] = row
                print(index, "/", len(jobs), row["scene"], row["held_source"], row["lambda_r"], flush=True)
        losses = np.asarray([row["losses"] for row in rows]).reshape(
            len(FORMAL_SCENARIOS) * 8, len(R_WEIGHTS), len(W_WEIGHTS), len(CHECKPOINTS)
        ).mean(axis=(0, 3))
        i, j = np.unravel_index(int(losses.argmin()), losses.shape)
        result = {"lambda_r": R_WEIGHTS[i], "lambda_w": W_WEIGHTS[j], "mean_nll": losses.tolist(),
                  "folds": rows, "protocol": spec}
        write_json(completed, result)
        return result


if __name__ == "__main__":
    result = calibrate()
    print("Frozen weights", result["lambda_r"], result["lambda_w"], flush=True)
