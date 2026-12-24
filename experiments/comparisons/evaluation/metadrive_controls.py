"""Incremental discovery controls on new, physically audited MetaDrive target banks."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from filelock import FileLock

from experiments.collection.metadrive import external_baselines as ext
from experiments.collection.metadrive.fuzz_graphs import graph
from experiments.collection.metadrive.idm_extension import admitted_profiles
from experiments.collection.metadrive.physical import BLOCK_SIZE, check_block
from experiments.comparisons.evaluation.metadrive_replay import (
    CURVE,
    OUT,
    curve_design,
    curve_model_path,
    load_context,
    paid_directory,
    scene_inputs,
)
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.costs import measure_resources
from experiments.parallel import initialize_worker
from experiments.query import PaidExecution, run_isolated
from experiments.resume import ResumableLedger, paid_feedback_hash
from experiments.scenarios import features
from experiments.schema import QueryFeedback, SafetyMeasurements
from experiments.storage import compact_feedback, compact_result, freeze, read_json, write_json
from testing_methods.baselines.response_baselines import collision
from testing_methods.baselines.scenario_fuzz import model as fuzz
from testing_methods.baselines.static_prior import select_static
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer.joint_likelihood import (
    components,
    mixture_components,
    raw_kernel,
    starting_mixture,
)

METHODS = (*ext.METHODS, "random", "static_prior")


@measure_resources
def random_select(candidates, oracle, *, initial_indices, budget, seed):
    return collision.run(candidates, oracle, initial_indices=initial_indices, budget=budget, seed=seed)


def classifier(scene, archives, train_curve):
    root = OUT / "models/scenario_fuzz" if scene == CURVE else ext.OUTPUT / "models/scenario_fuzz"
    directory = root / scene
    route_path = directory / "public_routes.json"
    graph_digest = ext.SEALED_PROTOCOL_SOURCES["fuzz_graphs.py"]
    definition = f"MetaDrive public conflict routes: {ev.digest(route_path)}; graph: {graph_digest}"
    graph_fn = partial(graph, routes=read_json(route_path))
    path = directory / "classifier.pt"
    if train_curve and scene == CURVE and not path.exists():
        with TemporaryDirectory(dir=directory) as staging:
            trained = Path(staging) / path.name
            fuzz.train(archives, trained, graph_fn=graph_fn, graph_definition=definition)
            trained.replace(path)
    model, checkpoint = fuzz.load(path)
    if (checkpoint["graph_definition"] != definition
            or checkpoint["history_fingerprints"] != archive_fingerprints(archives)
            or checkpoint["config"] != asdict(fuzz.DEFAULT)
            or len(checkpoint["curve"]) != fuzz.DEFAULT.epochs):
        raise ValueError(f"ScenarioFuzz checkpoint differs from its historical training inputs for {scene}")
    fingerprint = ev.digest(path)
    if scene != CURVE and fingerprint != read_json(ext.OUTPUT / "external_baselines.json")["scenario_fuzz_checkpoints"][scene]:
        raise ValueError(f"The sealed ScenarioFuzz weights have changed for {scene}")
    return {"classifier": model, "graph_fn": graph_fn, "graph_definition": definition}, fingerprint


@torch.no_grad()
def prior_probabilities(scene, history, bank, weights):
    candidates, domain = bank[:2]
    base, sources, _ = load_context(scene, history, candidates, weights)["joint"]
    raw = raw_kernel(base, joint=True)
    x = features(candidates, domain=domain)
    reference, tensors, prior_weights = starting_mixture(sources, base)
    moments = components(base, raw, x, tensors, reference, base.features(x), raw.features(x),
                         [], [], [], list(range(len(x))))
    return mixture_components(prior_weights[:, None], moments)[0].numpy()


def paid_quality(scene, target, coordinates, bank):
    fingerprint = bank[2]
    root = OUT / CURVE if scene == CURVE else OUT

    @lru_cache(maxsize=20)
    def block(number):
        path = root / "physical/target" / scene / target / f"block_{number:02d}.json.gz"
        if ev.digest(path) != fingerprint["blocks"][number]:
            raise ValueError(f"ScenarioFuzz physical evidence changed at {path}")
        start = number * BLOCK_SIZE
        return check_block(scene, target, coordinates[start:start + BLOCK_SIZE], path, fingerprint["design"])["records"]

    @lru_cache(maxsize=None)
    def score(index):
        number, offset = divmod(index, BLOCK_SIZE)
        return ext.quality(block(number)[offset])

    return score


def run_control(scene, target, seed, mode, bank, context, quality, directory):
    path = directory / f"{mode}.json.gz"
    if (mode == "random" or (mode == "static_prior" and "probabilities" not in context)) and path.exists():
        identity = path.relative_to(ev.md.ROOT.parents[1]).as_posix()
        if context["published"].get(identity) != ev.digest(path):
            raise ValueError(f"Sealed discovery control differs from its published receipt: {path}")
        return
    if mode == "static_prior" and "probabilities" not in context:
        raise ValueError(f"The original MetaDrive static prior is available as a sealed run at {path}")
    candidates, domain, fingerprint, native, truth = bank
    initial = ev.split_candidates(candidates, seed, budget=ext.BUDGET)["query_order"][:ev.INIT]
    spec = {"platform": "metadrive", "scene": scene, "target": target, "seed": seed, "mode": mode,
            "experiment": "discovery", "bank": fingerprint, "budget": ext.BUDGET, "initial": initial,
            "protocol_sha256": context["protocol_sha256"], "history": context["history"],
            "classifier_sha256": context["classifier_sha256"] if mode == "scenario_fuzz" else None}
    if mode == "scenario_fuzz":
        implementation, extras = ext.fuzz_select, {"domain": domain, "seed": seed, **context["fuzz"]}
    elif mode == "random":
        implementation, extras = random_select, {"seed": seed}
    elif mode == "static_prior":
        spec.update(prior_identity="Unified-Base K=0", model_sha256=context["prior_sha256"])
        implementation, extras = select_static, {"probabilities": context["probabilities"]}
    else:
        implementation, extras = ext.tree_response.select, {"mode": mode, "sources": context["sources"],
                                                             "domain": domain, "seed": seed}
    by_id = {c.scenario_id: i for i, c in enumerate(candidates)}

    def reveal(case):
        feedback = native(case).feedback
        value = quality(by_id[case.scenario_id]) if mode == "scenario_fuzz" else None
        safety = SafetyMeasurements(float("inf"), float("inf"), driving_quality_score=value)
        return PaidExecution(QueryFeedback(case.scenario_id, feedback.collision, safety, feedback.execution_s), [])

    ledger = ResumableLedger(candidates, ext.BUDGET, reveal, checkpoint_path=path.with_name(f"{mode}_ledger.json.gz"),
                             specification=spec, paid_execution=lambda i: reveal(candidates[i]),
                             domain=domain, allow_registration=False)
    if path.exists():
        saved = read_json(path)
        if (saved["specification"] != spec or saved["new_physical_calls"] != 0
                or saved["paid_feedback_hash"] != paid_feedback_hash(compact_feedback(ledger.records))):
            raise ValueError(f"Unexpected result or paid task at {path}")
        ev.validate_ledger(saved["result"], ledger, initial, spec)
        return
    inputs = {"candidates": candidates, "initial_indices": initial, "budget": ext.BUDGET, **extras}
    result = run_isolated(implementation, inputs, ledger, wall_limit_s=ev.LIMITS["wall_s"],
                          memory_limit_bytes=ev.LIMITS["child_memory_bytes"])
    ev.validate_ledger(result, ledger, initial, spec)
    ledger.finish()
    labels = truth()
    metrics = ext.metrics(result, labels[result["selected_indices"]])
    metrics.update(c_budget=metrics["c100"], candidate_count=len(labels), candidate_collisions=int(labels.sum()))
    write_json(path, {"specification": spec, "result": compact_result(result), "metrics": metrics,
                      "new_physical_calls": 0, "paid_feedback_hash": paid_feedback_hash(compact_feedback(ledger.records))})


def run_scene(scene, modes, workers, train_curve, unified_static=False):
    history, banks, fingerprint = scene_inputs(scene)
    if unified_static:
        design = ev.metadrive_design()
        banks.update({t: ev.make_bank("metadrive", scene, t, design) for t in admitted_profiles(*design)})
    first_bank = next(iter(banks.values()))
    path = ext.OUTPUT / "external_baseline_protocol.json"
    sealed = read_json(path)
    protocol = ext.protocol(fingerprint, sealed["selected_method"], sealed)
    if scene == CURVE:
        design = curve_design()[0]
        path = OUT / "metadrive" / scene / "external_baseline_protocol.json"
        freeze(path, protocol)
    else:
        design = ev.metadrive_design()[0]
        if protocol != sealed:
            raise ValueError("The four non-GP methods differ from the sealed comparison")
    weights = read_json(ev.OUTPUT / "evidence_weights.json")
    published = {r["file"]: r["sha256"] for r in read_json(OUT / "paired_results.json")["receipts"]}
    context = {"protocol_sha256": ev.digest(path), "history": archive_fingerprints(history),
               "sources": [(a.x, a.collision) for a in history], "classifier_sha256": None,
               "published": published}
    if "scenario_fuzz" in modes:
        context["fuzz"], context["classifier_sha256"] = classifier(scene, history, train_curve)
    if "static_prior" in modes and (scene == CURVE or unified_static):
        if any(bank[0] != first_bank[0] for bank in banks.values()):
            raise ValueError(f"Cannot share a static prior across different coordinates in {scene}")
        model_path = (curve_model_path("joint") if scene == CURVE else
                      ev.ROOTS["metadrive"] / "models" / scene / "joint/target_kernel.pt")
        context["probabilities"] = prior_probabilities(scene, history, first_bank, weights)
        context["prior_sha256"] = ev.digest(model_path)
    coordinates = design["coordinates"][scene]["target"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for target, bank in banks.items():
            quality = paid_quality(scene, target, coordinates, bank)
            jobs = {}
            for seed in ev.SEEDS:
                directory = paid_directory(scene, target, seed, "discovery")
                if unified_static:
                    directory = OUT.parent / "comparative_evaluation" / directory.relative_to(OUT)
                for mode in modes:
                    jobs[pool.submit(run_control, scene, target, seed, mode, bank, context, quality, directory)] = seed, mode
            for job in as_completed(jobs):
                job.result()
                print(scene, target, *jobs[job], "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="+", choices=(*ev.SCENES["metadrive"], CURVE))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--train-curve-fuzz", action="store_true")
    parser.add_argument("--unified-static", action="store_true",
                        help="Stage 3: use the frozen joint prior on the original three topologies")
    args = parser.parse_args()
    if args.unified_static and (args.methods != ["static_prior"] or CURVE in args.scenes or args.train_curve_fuzz):
        parser.error("--unified-static requires --methods static_prior and original MetaDrive topologies")
    initialize_worker()
    for scene in args.scenes:
        root = OUT.parent / "comparative_evaluation" if args.unified_static else OUT
        root.mkdir(parents=True, exist_ok=True)
        with FileLock(root / f"{scene}_controls.lock", timeout=0):
            run_scene(scene, args.methods, args.workers, args.train_curve_fuzz, args.unified_static)
