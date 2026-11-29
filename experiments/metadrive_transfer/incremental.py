"""Run the MetaDrive feedback and reliability diagnostics on the frozen evaluation tasks."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch
from filelock import FileLock

from experiments.history import build_source
from experiments.metadrive_transfer.collision_only import (
    CONFIG, CollisionOnlyKernel, collision_histories, model_directory,
)
from experiments.metadrive_transfer.evaluate import (
    COLLISION_METHODS, DISCOVERY, FACTOR_METHODS, MODEL_NAMES, PREDICTION, RELIABILITY_PREDICTION,
    histories, public_candidates, run_case, scene_context,
)
from experiments.metadrive_transfer.gate_zero import CACHE
from experiments.metadrive_transfer.idm_extension import AUDIT, PROFILE, digest, seal_baseline
from experiments.metadrive_transfer.physical import DESIGN
from experiments.metadrive_transfer.scene_design import validate_design
from experiments.metadrive_transfer.scenes import MAPS
from experiments.parallel import prepare_processes
from experiments.storage import read_json
from testing_methods.history_transfer.training import load_model, specification


def collision_context(scene, design, context):
    fingerprint = context["fingerprint"]
    archives = collision_histories(histories(scene, design, fingerprint))
    directory = model_directory(scene)
    paths = [directory / name for name in MODEL_NAMES]
    models = tuple(load_model(path, kernel_type=CollisionOnlyKernel)[0] for path in paths)
    expected = specification(archives, None, CONFIG, CollisionOnlyKernel)
    expected.update(response_kernel=CollisionOnlyKernel.__name__, new_source_ids=[], parent_version=None)
    if any(model.construction_specification != expected or float(model.raw_correlation) != 0
           for model in models):
        raise ValueError("Collision-only models differ from the registered archives or have nonzero loading")
    candidates = public_candidates(scene, design["coordinates"][scene]["target"])
    sources = build_source(models[1], archives, candidates, cache_path=directory / "candidate_prior.npz",
                           use_rss=False)
    if np.any(sources["blocks"][:, :, 0, 1] != 0):
        raise ValueError("Collision-only historical prior contains cross-output covariance")
    return {**context, "models": models, "sources": sources,
            "model_sha256": {path.name: digest(path) for path in paths}}


def admitted_profiles(design, fingerprint):
    audit = read_json(AUDIT)
    if audit["profile"] != PROFILE or audit["design_sha256"] != fingerprint:
        raise ValueError("IDM bank does not follow the frozen target coordinates")
    flags = {}
    for scene in MAPS:
        row = audit["topologies"][scene]
        flags[scene] = (row["records"] == 1000 and 0 < row["collisions"] < 1000
                        and row["out_of_road"] == 0 and row["traffic_route_errors"] == 0
                        and row["rss_maximum_error"] <= 1e-12)
    if not all(flags.values()):
        raise ValueError(f"IDM bank did not meet the nondegenerate, zero-off-road profile: {flags}")
    return (*design["roster"]["target"], PROFILE)


def evaluate(phase, scenes, workers):
    prepare_processes()
    torch.set_num_threads(1)
    design = read_json(DESIGN)
    validate_design(design)
    seal_baseline(design)
    fingerprint = hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    profiles = admitted_profiles(design, fingerprint)
    with ThreadPoolExecutor(max_workers=workers) as cpu, ThreadPoolExecutor(max_workers=1) as cuda:
        for scene in scenes:
            context = scene_context(scene, design, fingerprint, profiles=profiles, publish_prior=False)
            if phase == "collision":
                context = collision_context(scene, design, context)
            for experiment, core, variants in (
                ("prediction", PREDICTION, RELIABILITY_PREDICTION),
                ("discovery", DISCOVERY, FACTOR_METHODS),
            ):
                jobs = {}
                for profile in profiles:
                    methods = tuple(COLLISION_METHODS) if phase == "collision" else variants
                    if phase == "joint" and profile == PROFILE:
                        methods = (*methods, *core)
                    for method in methods:
                        executor = cuda if method == "pooled_history" else cpu
                        future = executor.submit(run_case, scene, profile, method, experiment, context)
                        jobs[future] = profile, method
                for future in as_completed(jobs):
                    future.result()
                    print(scene, experiment, *jobs[future], "complete", flush=True)
    seal_baseline(design)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("joint", "collision"))
    parser.add_argument("--scene", choices=MAPS)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    lock = CACHE / "execution" / f"incremental_{args.phase}.lock"
    with FileLock(lock):
        evaluate(args.phase, [args.scene] if args.scene else MAPS, args.workers)
