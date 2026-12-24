"""Replay the three registered HRT-JF ablations against the full paired cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

from filelock import FileLock

from experiments.collection.metadrive.idm_extension import admitted_profiles
from experiments.comparisons.evaluation import blind_target
from experiments.comparisons.evaluation import metadrive_replay as md
from experiments.comparisons.evaluation.cohort_scoring import PAIR_KEYS
from experiments.comparisons.evaluation.metadrive_summary import receipt_directory
from experiments.comparisons.evaluation.replay import (
    EXPERIMENTS,
    OUTPUT,
    load_base_models,
    model_registry,
)
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.comparisons.joint_likelihood.calibration import highway_history
from experiments.comparisons.joint_likelihood.highway import TARGETS
from experiments.history import model_version
from experiments.parallel import METHOD_WORKERS, initialize_worker
from experiments.storage import read_json
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer.joint_learning import load
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources

OUT = OUTPUT / "comparative_evaluation"
SCENES = {"highway": ev.SCENES["highway"], "metadrive": (*ev.SCENES["metadrive"], md.CURVE)}
MODES = ("joint_pretrained_collision_online", "joint_greedy", "joint_frozen")
PAIR_IDENTITY = (*PAIR_KEYS, "source_model", "target_model", "source_ancestry", "training_contract",
                 "selector_sha256", "margin_scale")


def scene_inputs(platform, scene):
    if scene not in SCENES[platform]:
        raise ValueError(f"Unexpected {platform} scene {scene}")
    if platform == "highway":
        return highway_history(scene), {t: ev.make_bank(platform, scene, t) for t in TARGETS}, None
    history, banks, fingerprint = md.scene_inputs(scene)
    if scene != md.CURVE:
        design = ev.metadrive_design()
        if design[1] != fingerprint:
            raise ValueError("AIM and retrospective targets require the same frozen coordinates")
        banks.update({t: ev.make_bank(platform, scene, t, design) for t in admitted_profiles(*design)})
    return history, banks, fingerprint


def joint_model(platform, scene, history):
    if scene == md.CURVE and platform == "metadrive":
        path = md.curve_model_path("joint")
        if ev.digest(path) != read_json(path.parents[1] / "models.json")["joint"]["file_sha256"]:
            raise ValueError(f"Unrecognized joint checkpoint at {path}")
        base, spec = load(path)
    else:
        _, base, spec = next(load_base_models(platform, scene, model_registry(), ("joint",)))
    if (spec["history_fingerprints"] != archive_fingerprints(history)
            or spec["scenario"] != scene or spec["lambda_r"] != 0.1):
        raise ValueError(f"Historical training data differ from the registered {platform}/{scene} model")
    return base, spec


def reference_path(platform, scene, target, seed, experiment):
    if platform == "highway":
        directory = blind_target.directory(platform, scene, target, seed, experiment, "joint")
    else:
        directory, _ = receipt_directory(scene, target, seed, experiment, "joint")
    return directory / "joint.json.gz"


def modes_for(experiment):
    return MODES if experiment == "discovery" else (MODES[0], MODES[2])


def paired_identity(reference, mode):
    settings = dict(reference["settings"])
    if mode == "joint_pretrained_collision_online":
        settings.update(joint_online=False, lambda_r=0.0, lambda_w=0.0)
    elif mode == "joint_greedy":
        settings["ucb"] = False
    elif mode == "joint_frozen":
        settings["update_source_weights"] = False
    return {**{key: reference[key] for key in PAIR_IDENTITY}, "settings": settings}


def paired_run(task, bank, context, weights, directory, reference):
    _, _, _, _, mode, _ = task
    ev.evaluate_mode(*task, bank, context, weights, destination=directory)
    saved = read_json(directory / f"{mode}.json.gz")
    actual = saved["specification"]
    expected = paired_identity(reference, mode)
    if any(actual[k] != expected[k] for k in PAIR_IDENTITY):
        raise ValueError(f"Ablation does not match the sealed joint task: {task}")
    if actual["settings"] != expected["settings"] or saved["new_physical_calls"] != 0:
        raise ValueError(f"Unexpected ablation intervention or physical execution: {task}")


def run_scene(platform, scene, workers):
    history, banks, _ = scene_inputs(platform, scene)
    candidates = next(iter(banks.values()))[0]
    if (len(banks) != (12 if platform == "highway" else 6)
            or any(bank[0] != candidates for bank in banks.values())):
        raise ValueError(f"Incomplete cohort or unpaired coordinates at {platform}/{scene}")
    weights = read_json(ev.OUTPUT / "evidence_weights.json")
    if (weights["lambda_r"], weights["lambda_w"]) != (0.1, 0.1):
        raise ValueError("Unexpected history-fold calibration")
    base, spec = joint_model(platform, scene, history)
    scale = MarginScale(**spec["margin_scale"])
    sources = build_sources(base, history, candidates, scale)
    version = model_version(base)
    sources["encoder_version"] = version
    context = {"joint": (base, sources, scale)}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for target, bank in banks.items():
            for seed in ev.SEEDS:
                for experiment in EXPERIMENTS:
                    reference = read_json(reference_path(platform, scene, target, seed, experiment))["specification"]
                    if (reference["bank"] != bank[2] or reference["source_model"] != version
                            or reference["target_model"] != version):
                        raise ValueError(f"Main method and ablations require the same bank and base: {reference['target']}")
                    directory = OUT / platform / "paid" / experiment / scene / target / f"seed_{seed}"
                    for mode in modes_for(experiment):
                        task = platform, scene, target, seed, mode, experiment
                        jobs[pool.submit(paired_run, task, bank, context, weights, directory, reference)] = task
        for future in as_completed(jobs):
            future.result()
            print(*jobs[future], "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=SCENES)
    parser.add_argument("--scene")
    parser.add_argument("--workers", type=int, choices=range(1, METHOD_WORKERS + 1), default=METHOD_WORKERS)
    args = parser.parse_args()
    if args.scene and args.scene not in SCENES[args.platform]:
        parser.error(f"unknown {args.platform} scene: {args.scene}")
    initialize_worker()
    OUT.mkdir(parents=True, exist_ok=True)
    for scene in ((args.scene,) if args.scene else SCENES[args.platform]):
        with FileLock(OUT / f"{args.platform}_{scene}_ablations.lock", timeout=0):
            run_scene(args.platform, scene, args.workers)
