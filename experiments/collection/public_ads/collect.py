"""Isolated formal E01 extension for three admitted public-source ADSs."""

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import torch

from controllers.highway.public_agents import create, runtime_contract
from experiments.execution_events import analyze_events
from experiments.executions import ExecutionBank
from experiments.highway_collection import OUTPUT as ORIGINAL
from experiments.highway_collection import registered_populations
from experiments.comparisons.joint_likelihood.highway import registered_discovery
from experiments.protocol import ROOT, episode_duration
from experiments.collection.public_ads.qualify import verify_admitted
from experiments.scenarios import FORMAL_SCENARIOS
from experiments.source_registration import maintained_path, specification_matches
from experiments.storage import read_json, write_json
from driving_envs.highway.collision_env import execute

OUTPUT = ROOT / "results/public_ads"
TARGETS = ("online_mc_ppo", "social_attention_ddqn", "decision_transformer")
ENVIRONMENT_SEED = 81001


def _initialize():
    torch.set_num_threads(1)


def _execute_one(sut_id, scenario, index, destination):
    started = time.perf_counter()
    policy = create(sut_id)
    result = execute(
        policy, scenario, environment_seed=ENVIRONMENT_SEED,
        duration_s=episode_duration(scenario.kind),
    )
    payload = {
        "call": index + 1,
        "scenario": asdict(scenario),
        "feedback": result.feedback.to_dict(),
        "trajectory": result.trajectory,
        "events": analyze_events(scenario, result.trajectory),
    }
    path = Path(destination) / "executions" / f"{index:06d}.json.gz"
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False)
    temporary.replace(path)
    return {"index": index, "wall_s": time.perf_counter() - started,
            "execution_s": result.feedback.execution_s,
            "collision": bool(result.feedback.collision)}


def _specification(sut_id, scenarios):
    acceptance = verify_admitted(sut_id)
    return {
        "format": "collision-execution-bank",
        "sut_id": sut_id,
        "environment_seed": ENVIRONMENT_SEED,
        "qualification": f"results/public_ads/qualification/{sut_id}/acceptance.json",
        "contract": {
            "public_ads": runtime_contract(sut_id),
            "acceptance_sha256": hashlib.sha256(json.dumps(
                acceptance, sort_keys=True, allow_nan=False
            ).encode()).hexdigest(),
            "scenario_kind": scenarios[0].kind,
            "episode_duration_s": episode_duration(scenarios[0].kind),
        },
        "scenarios": [asdict(s) for s in scenarios],
    }


def collect_bank(sut_id, scenarios, destination, *, workers=8):
    if sut_id not in TARGETS or len(scenarios) != 2000:
        raise ValueError("Public extension requires a registered ADS and 2,000 target points")
    destination = Path(destination)
    (destination / "executions").mkdir(parents=True, exist_ok=True)
    specification = _specification(sut_id, scenarios)
    manifest_path = destination / "manifest.json"
    pending = [i for i in range(len(scenarios)) if not (
        destination / "executions" / f"{i:06d}.json.gz"
    ).exists()]
    if manifest_path.exists():
        saved = read_json(manifest_path)
        matches = all(saved.get(key) == value for key, value in specification.items())
        if saved["status"] == "complete" and not pending:
            bank = ExecutionBank(destination)
            if matches:
                return bank
            scene = scenarios[0].kind
            published = OUTPUT / "physical/target" / scene / sut_id
            if (destination.resolve() == published and saved["scenarios"] == specification["scenarios"]
                    and maintained_path(saved["qualification"]) == specification["qualification"]
                    and specification_matches(saved["contract"]["public_ads"],
                                              specification["contract"]["public_ads"])
                    and bank.snapshot_fingerprint == registered_discovery(scene, sut_id)["specification"]["bank"]):
                return bank
        if not matches:
            raise ValueError("Existing public ADS bank has a different frozen identity")
    write_json(manifest_path, {**specification, "status": "running"})
    ledger = destination / "calls.jsonl"
    started = time.perf_counter()
    with ledger.open("a", encoding="utf-8", buffering=1) as stream:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_initialize
        ) as pool:
            tasks = {
                pool.submit(_execute_one, sut_id, scenarios[i], i, destination): i
                for i in pending
            }
            errors = []
            for completed, future in enumerate(as_completed(tasks), 1):
                index = tasks[future]
                try:
                    row = future.result()
                    stream.write(json.dumps({"status": "complete", **row}) + "\n")
                except Exception as error:
                    errors.append({"index": index, "error": repr(error)})
                    stream.write(json.dumps({"status": "failed", **errors[-1]}) + "\n")
                if completed % 100 == 0 or completed == len(pending):
                    print(sut_id, scenarios[0].kind, completed, "/", len(pending), flush=True)
    if errors:
        write_json(manifest_path, {**specification, "status": "failed", "errors": errors})
        raise RuntimeError(f"{len(errors)} public ADS physical executions failed")
    write_json(manifest_path, {
        **specification, "status": "complete", "candidate_count": len(scenarios),
        "last_collection_wall_s": time.perf_counter() - started,
    })
    return ExecutionBank(destination)


def collect(*, targets=TARGETS, kinds=FORMAL_SCENARIOS, workers=8):
    populations = registered_populations(ORIGINAL)
    if set(kinds) - set(FORMAL_SCENARIOS):
        raise ValueError("Unregistered public ADS scenario")
    for sut_id in targets:
        if sut_id not in TARGETS:
            raise ValueError(f"Unregistered public ADS: {sut_id}")
        verify_admitted(sut_id)
        for kind in kinds:
            scenarios = populations["target", kind]
            collect_bank(sut_id, scenarios, OUTPUT / "physical/target" / kind / sut_id,
                         workers=workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=TARGETS)
    parser.add_argument("--kinds", nargs="+", choices=FORMAL_SCENARIOS, default=FORMAL_SCENARIOS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    collect(targets=args.targets, kinds=args.kinds, workers=args.workers)


if __name__ == "__main__":
    main()
