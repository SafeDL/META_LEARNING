"""Replay the two registered fair GP controls on frozen HighwayEnv and MetaDrive tasks."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from filelock import FileLock

from experiments.comparisons.evaluation import metadrive_replay as md
from experiments.comparisons.evaluation.ablation_replay import SCENES, joint_model, scene_inputs
from experiments.comparisons.evaluation.blind_target import directory as unified_directory
from experiments.comparisons.evaluation.replay import OUTPUT
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.history import model_version
from experiments.parallel import METHOD_WORKERS, initialize_worker
from experiments.protocol import ROOT
from experiments.query import run_isolated
from experiments.resume import ResumableLedger, paid_feedback_hash
from experiments.source_registration import source_contract_matches
from experiments.storage import compact_feedback, compact_result, read_json, write_json
from testing_methods.baselines.response_baselines import grouped_gp
from testing_methods.baselines.response_baselines import standardized_gp as gp
from testing_methods.history_transfer.joint_likelihood import MarginScale, raw_kernel

HIGHWAY_OUT = OUTPUT / "comparative_evaluation/highway"


def control_identity(platform, scene, mode, model, spec):
    pooled = mode == gp.POOLED
    checkpoint = (md.curve_model_path("joint") if scene == md.CURVE else
                  ev.ROOTS[platform] / "models" / scene / "joint/target_kernel.pt")
    return {"kernel_sha256": ev.digest(checkpoint) if pooled else None, "initial_model": model_version(model),
            "margin_scale": spec["margin_scale"], "scale_history": spec["history_fingerprints"],
            "device": "cuda" if pooled else "cpu", "lambda_r": spec["lambda_r"],
            "steps": 10 if pooled else 50, "learning_rate": 0.003 if pooled else 0.01,
            "implementation": {p.name: ev.digest(p) for p in (Path(gp.__file__), Path(grouped_gp.__file__))},
            "training_contract": spec["training_contract"]}


def run_case(scene, target, seed, experiment, mode, bank, options, identity):
    candidates, domain, fingerprint, native, truth = bank
    highway = scene in ev.SCENES["highway"]
    platform = "highway" if highway else "metadrive"
    budget = ev.BUDGET[platform]
    split = ev.split_candidates(candidates, seed, budget=budget)
    prediction = experiment == "prediction"
    initial = (ev.initial_indices(len(candidates), ev.INIT, seed) if highway and not prediction
               else split["query_order"][:ev.INIT])
    order = split["query_order"] if prediction else None
    checkpoints = [*ev.CHECKPOINTS, 100, 200] if highway else [*ev.CHECKPOINTS, budget]
    if not prediction:
        checkpoints = [0]
    spec = {"platform": platform, "target": target, "scene": scene, "mode": mode, "seed": seed,
            "experiment": experiment, "bank": fingerprint, "budget": budget, "initial": initial,
            "query_order": order, "checkpoints": checkpoints, **identity}
    if highway:
        origin = unified_directory(platform, scene, target, seed, experiment, "joint")
        reference = read_json(origin / "joint_ledger.json.gz")["specification"]
        paired = ("platform", "target", "scene", "seed", "experiment", "bank", "budget", "initial",
                  "query_order", "checkpoints")
        if (not reference["joint_feedback"] or reference["task"]["mode"] != "joint"
                or any(reference["task"][key] != spec[key] for key in paired)):
            raise ValueError(f"GP task differs from its registered HighwayEnv comparison at {origin}")
        directory = HIGHWAY_OUT / "paid" / experiment / scene / target / f"seed_{seed}"
    else:
        directory = md.paid_directory(scene, target, seed, experiment)
    path = directory / f"{mode}.json.gz"
    ledger_path = directory / f"{mode}_ledger.json.gz"
    saved = read_json(path) if path.exists() else None
    registered = (saved["specification"] if saved is not None else
                  read_json(ledger_path)["specification"]["task"] if ledger_path.exists() else {})
    if registered:
        paths = {p.name: p.relative_to(ROOT).as_posix()
                 for p in (Path(gp.__file__), Path(grouped_gp.__file__))}
        if not source_contract_matches(
            {paths[name]: value for name, value in registered["implementation"].items()},
            {paths[name]: value for name, value in spec["implementation"].items()},
        ):
            raise ValueError(f"GP receipt belongs to another implementation: {path}")
        spec["implementation"] = registered["implementation"]
    ledger = ResumableLedger(candidates, budget, native, checkpoint_path=ledger_path,
                             specification=spec, paid_execution=lambda i: native(candidates[i]),
                             joint_feedback=highway, domain=domain, allow_registration=False)
    if saved is not None:
        if (saved["specification"] != spec or len(ledger.records) != budget
                or saved["paid_feedback_hash"] != paid_feedback_hash(compact_feedback(ledger.records))):
            raise ValueError(f"Saved GP receipt disagrees with {path}")
        ev.validate_ledger(saved["result"], ledger, initial, spec)
        return
    task = {"candidates": candidates, "domain": domain, "budget": budget, "initial_indices": initial,
            "query_order": order, "snapshot_counts": checkpoints, **options}
    result = run_isolated(gp.select, task, ledger, wall_limit_s=ev.LIMITS["wall_s"],
                          memory_limit_bytes=ev.LIMITS["child_memory_bytes"])
    ev.validate_ledger(result, ledger, initial, spec)
    ledger.finish()
    labels = truth()
    metrics = {"candidate_count": len(labels), "candidate_collisions": int(labels.sum()),
               "decision_s": sum(r["selection_s"] + r["adaptation_s"] for r in result["queries"]),
               "equivalent_execution_s": sum(r["feedback"]["execution_s"] for r in ledger.records),
               "resources": result["resources"]}
    if prediction:
        ev.validate_result(result, split, checkpoints=checkpoints)
        metrics["predictions"] = {str(row["paid_queries"]): ev.prediction_metrics(
            row["probabilities"], labels, split["candidate_ids"], split["evaluation_indices"],
            top=(50, 100))[0] for row in result["prediction_snapshots"]}
    else:
        curve = labels[result["selected_indices"]].cumsum()
        metrics.update(c_budget=int(curve[-1]), curve=curve.tolist(), discovery_auc=float(curve.mean()))
    write_json(path, {"specification": spec, "paid_feedback_hash": paid_feedback_hash(compact_feedback(ledger.records)),
                      "result": compact_result(result), "metrics": metrics, "new_physical_calls": 0})


def run_scene(scene, mode, workers):
    platform = "highway" if scene in SCENES["highway"] else "metadrive"
    history, banks, _ = scene_inputs(platform, scene)
    base, spec = joint_model(platform, scene, history)
    scale = MarginScale(**spec["margin_scale"])
    pooled = mode == gp.POOLED
    model = base if pooled else raw_kernel(base, joint=True)
    options = {"pretrained": model, "margin_scale": scale, "lambda_r": spec["lambda_r"],
               "device": "cuda" if pooled else "cpu", "history": None}
    if pooled:
        options["history"] = (np.concatenate([a.x for a in history]), np.concatenate([a.collision for a in history]),
                              scale.transform(np.concatenate([a.continuous_margin for a in history])))
    identity = control_identity(platform, scene, mode, model, spec)
    with ThreadPoolExecutor(max_workers=1 if pooled else workers) as pool:
        jobs = {pool.submit(run_case, scene, target, seed, experiment, mode, bank, options, identity):
                (target, seed, experiment) for target, bank in banks.items() for seed in ev.SEEDS
                for experiment in md.EXPERIMENTS}
        for job in as_completed(jobs):
            job.result()
            print(scene, mode, *jobs[job], "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(gp.POOLED, gp.TARGET))
    parser.add_argument("scenes", nargs="+", choices=(*SCENES["highway"], *SCENES["metadrive"]))
    parser.add_argument("--workers", type=int, choices=range(1, METHOD_WORKERS + 1), default=2)
    args = parser.parse_args()
    initialize_worker()
    # One scheduler per method, including across platforms on the same CUDA card.
    with FileLock(OUTPUT / f"{args.mode}.lock", timeout=0):
        for scene in args.scenes:
            run_scene(scene, args.mode, args.workers)
