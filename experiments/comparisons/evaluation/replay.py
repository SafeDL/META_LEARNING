"""Replay the single-checkpoint ablation against the registered retrospective cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

from filelock import FileLock

from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.comparisons.joint_likelihood.calibration import highway_history
from experiments.comparisons.joint_likelihood.highway import (
    CROSS_ARCHITECTURE,
    IN_FAMILY,
    NEW_TARGET,
)
from experiments.history import model_version
from experiments.parallel import METHOD_WORKERS, initialize_worker
from experiments.protocol import ROOT
from experiments.storage import read_json
from testing_methods.history_transfer.joint_learning import load
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources

OUTPUT = ROOT / "results/unified_ablation"
EXPERIMENTS = ("discovery", "prediction")
PHASE_DIRECTORIES = {1: "single_seed_probe", 2: "five_seed_confirmation"}


def cohort(platform):
    if platform == "highway":
        targets = (*IN_FAMILY, *(t for t in CROSS_ARCHITECTURE if t != NEW_TARGET))
        if len(targets) != 11:
            raise ValueError("Expected eleven retrospective HighwayEnv targets")
        return targets
    return ev.admitted_profiles(*ev.metadrive_design())


def paid_directory(platform, scene, target, seed, experiment, mode):
    # The joint seed-11 receipts are shared by both phases.
    phase = 1 if seed == 11 and mode == "joint" else 2
    return OUTPUT / PHASE_DIRECTORIES[phase] / platform / "paid" / experiment / scene / target / f"seed_{seed}"


def load_base_models(platform, scene, registry, modes):
    for mode in modes:
        path = ev.ROOTS[platform] / "models" / scene / mode / "target_kernel.pt"
        if ev.digest(path) != registry[platform, scene, mode]["model_sha256"][path.name]:
            raise ValueError(f"Unrecognized checkpoint {path}")
        model, spec = load(path)
        yield mode, model, spec


def model_registry():
    return {(r["platform"], r["scene"], r["mode"]): r for r in read_json(ev.OUTPUT / "models.json")}


def replay(phase):
    initialize_worker()
    weights = read_json(ev.OUTPUT / "evidence_weights.json")
    if (weights["lambda_r"], weights["lambda_w"]) != (0.1, 0.1):
        raise ValueError("Calibration differs from the registered weights")
    models = model_registry()
    modes = ("joint",) if phase == 1 else ("joint", "collision_only")
    if phase == 2 and read_json(OUTPUT / "single_seed_probe/gate.json")["decision"] != "advance":
        raise ValueError("Gate U1 has not advanced")
    seeds = ev.SEEDS[:1] if phase == 1 else ev.SEEDS
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUTPUT / "replay.lock", timeout=0), ThreadPoolExecutor(METHOD_WORKERS) as pool:
        for platform, scenes in ev.SCENES.items():
            targets = cohort(platform)
            design = ev.metadrive_design() if platform == "metadrive" else None
            for scene in scenes:
                print(platform, scene, "loading sealed inputs", flush=True)
                archives = highway_history(scene) if design is None else ev.md.histories(scene, *design)
                banks = {t: ev.make_bank(platform, scene, t, design) for t in targets}
                candidates = banks[targets[0]][0]
                if any(bank[0] != candidates for bank in banks.values()):
                    raise ValueError("Target libraries differ within the scene")
                for mode, model, spec in load_base_models(platform, scene, models, modes):
                    scale = MarginScale(**spec["margin_scale"]) if mode == "joint" else None
                    sources = build_sources(model, archives, candidates, scale)
                    sources["encoder_version"] = model_version(model)
                    context = {mode: (model, sources, scale)}
                    jobs = {}
                    for target, bank in banks.items():
                        for seed in seeds:
                            if phase == 2 and mode == "joint" and seed == 11:
                                continue
                            for experiment in EXPERIMENTS:
                                directory = paid_directory(platform, scene, target, seed, experiment, mode)
                                task = platform, scene, target, seed, mode, experiment
                                jobs[pool.submit(ev.evaluate_mode, *task, bank, context, weights,
                                                 destination=directory)] = task
                    for future in as_completed(jobs):
                        future.result()
                        print(*jobs[future], "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", type=int, choices=(1, 2))
    replay(parser.parse_args().phase)
