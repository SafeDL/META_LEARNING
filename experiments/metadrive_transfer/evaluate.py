"""Train the unchanged history-transfer model and run paid M-E01/M-E02 tasks."""

import argparse
import hashlib
import math
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch
from filelock import FileLock

from experiments.budget.selectors import greedy_index, static_order
from experiments.costs import measure_resources, synchronized_time
from experiments.domain import Domain
from experiments.history import build_source
from experiments.k_shot import split_candidates
from experiments.metadrive_transfer.diagnostic_selector import FACTORS, select as diagnostic_select
from experiments.metadrive_transfer.gate_zero import CACHE
from experiments.metadrive_transfer.physical import DESIGN, BLOCK_SIZE, check_block
from experiments.metadrive_transfer.qualification import ROOT
from experiments.metadrive_transfer.scene_design import validate_design
from experiments.metadrive_transfer.scenes import DOMAIN, FIELDS, MAPS
from experiments.parallel import prepare_processes
from experiments.query import PaidExecution, QueryLedger, run_isolated
from experiments.rss import measurement_contract
from experiments.schema import QueryFeedback, SafetyMeasurements, Scenario
from experiments.storage import read_json, write_json
from experiments.transfer_settings import native_settings
from testing_methods.baselines.response_baselines.pooled_gp import predict_pooled
from testing_methods.common.response import ResponseArchive
from testing_methods.history_transfer.lifelong_reliability import logistic_moments
from testing_methods.history_transfer.lifelong_selection import select as lifelong_select
from testing_methods.history_transfer.selection import select as base_select
from testing_methods.history_transfer.shared_private import SharedPrivateKernel
from testing_methods.history_transfer.training import DEFAULT, load_model, specification, train

BUDGET = 100
INITIAL = 20
SEED = 11
CHECKPOINTS = (0, 5, 10, 20, 50, 100)
PREDICTION = ("target_only", "pooled_history", "frozen_weights", "global_weighting", "ours")
DISCOVERY = ("random", "target_only", "pooled_history", "static_prior", "global_weighting",
             "local_reliability", "ours")
READY_BASELINES = frozenset(("random", "target_only", "pooled_history"))
MODEL_NAMES = ("target_kernel.pt", "historical_encoder.pt")
SETTINGS = native_settings()
COLLISION_METHODS = {f"{method}_collision": method for method in ("target_only", "global_weighting", "ours")}
FACTOR_METHODS = tuple(name for name in FACTORS if name != "lifelong_full")
RELIABILITY_PREDICTION = (*FACTOR_METHODS, "local_reliability")
LIFELONG_METHODS = {"ours": "lifelong_full", "local_reliability": "local_reliability", "risk_ucb_only": "risk_ucb"}


def public_domain(scene):
    route, *ranges = DOMAIN[scene]
    return Domain({k: (r.start, r.stop - 1) for k, r in zip(FIELDS[1:], ranges, strict=True)},
                  dict.fromkeys(FIELDS[1:], 1), {FIELDS[0]: tuple(map(str, route))})


def public_candidates(scene, coordinates):
    return [Scenario(f"{scene}/{variant}/" + "/".join(map(str, values)), scene,
                     dict(zip(FIELDS[1:], values, strict=True)), {FIELDS[0]: str(variant)})
            for variant, *values in coordinates]


def physical_feedback(scene, profile, split, coordinates, fingerprint):
    candidates = public_candidates(scene, coordinates)
    records, block_digests, resources = [], [], []
    for start in range(0, len(coordinates), BLOCK_SIZE):
        path = ROOT / "physical" / split / scene / profile / f"block_{start // BLOCK_SIZE:02d}.json.gz"
        saved = check_block(scene, profile, coordinates[start:start + BLOCK_SIZE], path, fingerprint)
        block_digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
        resources.append(saved["resources"])
        records.extend({k: v for k, v in r.items() if k not in {"trajectory", "actions"}}
                       for r in saved["records"])
    return candidates, records, block_digests, resources


def histories(scene, design, fingerprint):
    coordinates = design["coordinates"][scene]["history"]
    domain = public_domain(scene)
    archives = []
    for profile in design["roster"]["history"]:
        cases, rows, digests, _ = physical_feedback(scene, profile, "history", coordinates, fingerprint)
        archives.append(ResponseArchive(
            profile, profile, profile, "history", cases,
            np.array([r["crash_vehicle"] for r in rows], dtype=bool),
            np.array([[r["minimum_envelope_clearance_m"], math.inf] for r in rows]),
            provenance={"contract": {"design_sha256": fingerprint, "block_sha256": digests,
                                     "geometry": "native MetaDrive ego-route Frenet axes"}},
            rss_margin=np.array([r["rss_margin"] for r in rows]), rss_contract=measurement_contract(),
            domain=domain,
        ))
    return archives


def bank_feedback(scenario, record, collision_only=False):
    if collision_only:
        return PaidExecution(QueryFeedback(scenario.scenario_id, record["crash_vehicle"],
                                          SafetyMeasurements(math.inf, math.inf), 0.0), [])
    safety = SafetyMeasurements(record["minimum_envelope_clearance_m"], math.inf,
                                tuple(record["events"]), rss_margin=record["rss_margin"])
    return PaidExecution(QueryFeedback(scenario.scenario_id, record["crash_vehicle"], safety,
                                      record["wall_s"], measurement_contract()), [])


@measure_resources
def pooled_selector(candidates, oracle, *, pretrained, history, domain, initial_indices,
                    query_order, device="cuda"):
    torch.set_num_threads(1)
    model = pretrained.to(device).double().eval().requires_grad_(False)
    x = domain.features(candidates)
    selected, queries, labels, margins, snapshots = [], [], [], [], []
    remaining = set(range(len(candidates)))
    fixed = query_order is not None
    for k in range(BUDGET + 1):
        started = synchronized_time(device)
        checkpoint = fixed and k in CHECKPOINTS
        fit = checkpoint or (not fixed and k < BUDGET)
        probabilities = None
        if fit:
            subset = [initial_indices[k]] if not fixed and k < len(initial_indices) else None
            p, parameters, diagnostic = predict_pooled(
                model, np.concatenate((history["x"], x[selected])),
                np.concatenate((history["collision"], labels)),
                np.concatenate((history["rss_margin"], margins)),
                x if subset is None else x[subset], inference_backend="grouped", fit_settings=SETTINGS.pooled,
            )
            probabilities = np.asarray(p)
            if checkpoint:
                snapshots.append({"paid_queries": k, "observed_indices": selected.copy(),
                                  "probabilities": p, "target_parameters": parameters,
                                  "conditional_mode": diagnostic})
        if k == BUDGET:
            break
        fit_s = synchronized_time(device) - started
        started = synchronized_time(device)
        if fixed:
            index = query_order[k]
        elif k < len(initial_indices):
            index = initial_indices[k]
        else:
            index = greedy_index(candidates, probabilities, remaining)
        selection_s = synchronized_time(device) - started
        feedback = oracle.query(index, purpose="initial" if k < INITIAL else "target")
        if feedback.scenario_id != candidates[index].scenario_id or feedback.rss_contract != measurement_contract():
            raise ValueError("Pooled GP received incompatible paid feedback")
        selected.append(index)
        labels.append(feedback.collision)
        margins.append(feedback.safety.rss_margin)
        remaining.remove(index)
        queries.append({"index": index, "query": k + 1, "feedback": feedback.to_dict(),
                        "adaptation_s": fit_s, "selection_s": selection_s})
    return {"selected_indices": selected, "queries": queries, "prediction_snapshots": snapshots,
            "fit_settings": SETTINGS.pooled.to_dict(), "inference_backend": "grouped",
            "historical_count": len(history["collision"])}


@measure_resources
def fixed_selector(candidates, oracle, *, initial_indices, query_order=None, probabilities=None):
    started = synchronized_time()
    order = query_order if probabilities is None else static_order(candidates, probabilities, initial_indices, BUDGET)
    order_s = synchronized_time() - started
    queries = []
    for k, index in enumerate(order):
        feedback = oracle.query(index, purpose="initial" if k < INITIAL else "target")
        queries.append({"index": index, "query": k + 1, "feedback": feedback.to_dict(),
                        "selection_s": order_s if k == 0 else 0.0, "adaptation_s": 0.0})
    return {"selected_indices": order, "queries": queries}


def model_dependencies(method, hashes):
    method = COLLISION_METHODS.get(method, method)
    if method in ("random", "target_only"):
        return {}
    names = MODEL_NAMES[:1] if method == "pooled_history" else MODEL_NAMES
    return {name: hashes[name] for name in names}


def run_protocol(method, experiment, hashes):
    protocol = {"experiment": experiment, "method": method, "budget": BUDGET, "initial": INITIAL,
                "model_sha256": model_dependencies(method, hashes), "settings": SETTINGS.to_dict()}
    if method in COLLISION_METHODS:
        protocol["feedback_mode"] = "collision"
        protocol["shared_loading"] = 0.0
    if method in FACTOR_METHODS:
        protocol["factors"] = sorted(FACTORS[method])
    return protocol


def run_case(scene, profile, method, experiment, context):
    candidates, records, digests = context["banks"][profile]
    domain = context["domain"]
    split = split_candidates(candidates, SEED, budget=BUDGET)
    sequence = split["query_order"]
    initial = sequence[:INITIAL]
    path = ROOT / "reports/paid" / experiment / scene / profile / f"{method}.json.gz"
    protocol = run_protocol(method, experiment, context["model_sha256"])
    collision_only = method in COLLISION_METHODS
    if path.exists():
        saved = read_json(path)
        if (saved["block_sha256"] != digests or saved["design_sha256"] != context["fingerprint"]
                or saved["seed"] != SEED or saved.get("protocol") != protocol):
            raise ValueError("Saved query ledger belongs to another bank, model or protocol")
        return saved["result"]
    ledger = QueryLedger(
        candidates, BUDGET, lambda s: bank_feedback(s, records[context["indexes"][s.scenario_id]], collision_only),
        domain=domain, allow_registration=False,
    )
    method = COLLISION_METHODS.get(method, method)
    fixed = experiment == "prediction"
    public = {"candidates": candidates, "initial_indices": initial}
    if method in ("random", "static_prior"):
        selector = fixed_selector
        if method == "random":
            public["query_order"] = sequence
        else:
            prior = read_json(ROOT / "reports/paid/prediction" / scene / profile / "ours.json.gz")
            public["probabilities"] = prior["result"]["prediction_snapshots"][0]["probabilities"]
    elif method == "pooled_history":
        selector = pooled_selector
        public.update(pretrained=context["models"][0], history=context["pooled"], domain=domain,
                      query_order=sequence if fixed else None, device="cuda")
    else:
        configuration = LIFELONG_METHODS.get(method)
        if (method in FACTOR_METHODS and configuration is None) or (method == "ours" and collision_only):
            selector = diagnostic_select
            configuration = configuration or method
        else:
            selector = lifelong_select if configuration else base_select
        public.update(online_settings=SETTINGS.online, budget=BUDGET,
                      query_order=sequence if fixed else None,
                      snapshot_counts=CHECKPOINTS if fixed else (0, INITIAL, 50, BUDGET))
        if method == "target_only":
            kernel_type = SharedPrivateKernel
            if collision_only:
                from experiments.metadrive_transfer.collision_only import CollisionOnlyKernel

                kernel_type = CollisionOnlyKernel
            public.update(raw_kernel_type=kernel_type, feature_fn=domain.features)
        else:
            public.update(pretrained=context["models"][0], sources=context["sources"])
        if method == "frozen_weights":
            public["update_source_weights"] = False
        elif configuration:
            public["configuration"] = configuration
        if collision_only:
            public["feedback_mode"] = "collision"
    result = run_isolated(selector, public, ledger)
    write_json(path, {"block_sha256": digests, "design_sha256": context["fingerprint"],
                      "result": result, "ledger": ledger.records, "seed": SEED, "protocol": protocol})
    return result


def construct_scene(scene, design, fingerprint):
    archives = histories(scene, design, fingerprint)
    model_dir = ROOT / "models" / scene
    train(archives, model_dir, kernel_type=SharedPrivateKernel)
    return tuple(load_model(model_dir / name, kernel_type=SharedPrivateKernel)[0]
                 for name in MODEL_NAMES)


def scene_context(scene, design, fingerprint, *, ready_only=False, profiles=None, publish_prior=True):
    archives = histories(scene, design, fingerprint)
    names = MODEL_NAMES[:1] if ready_only else MODEL_NAMES
    paths = [ROOT / "models" / scene / name for name in names]
    models = tuple(load_model(path, kernel_type=SharedPrivateKernel)[0] for path in paths)
    expected = specification(archives, None, DEFAULT, SharedPrivateKernel)
    expected.update(response_kernel=SharedPrivateKernel.__name__, new_source_ids=[], parent_version=None)
    if any(model.construction_specification != expected for model in models):
        raise ValueError("Shared models must use the current registered historical archives and settings")
    target_points = design["coordinates"][scene]["target"]
    common = public_candidates(scene, target_points)
    sources = None
    if not ready_only:
        sources = build_source(models[1], archives, common,
                               cache_path=ROOT / "models" / scene / "candidate_prior.npz")
        if publish_prior:
            with torch.no_grad():
                p, _ = logistic_moments(torch.as_tensor(sources["means"][:, :, 0]),
                                        torch.as_tensor(sources["blocks"][:, :, 0, 0]))
            write_json(ROOT / "reports" / f"{scene}_prior.json", {"source_ids": sources["names"],
                       "candidate_ids": [s.scenario_id for s in common], "probabilities": p.tolist()})
    banks = {p: physical_feedback(scene, p, "target", target_points, fingerprint)[:3]
             for p in (design["roster"]["target"] if profiles is None else profiles)}
    return {"banks": banks, "domain": archives[0].domain, "fingerprint": fingerprint,
            "indexes": {candidate.scenario_id: i for i, candidate in enumerate(common)},
            "models": models, "sources": sources,
            "model_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
            "pooled": {"x": np.concatenate([a.x for a in archives]),
                       "collision": np.concatenate([a.collision for a in archives]),
                       "rss_margin": np.concatenate([a.continuous_margin for a in archives])}}


def evaluate_scene(scene, design, fingerprint, workers, ready_only):
    context = scene_context(scene, design, fingerprint, ready_only=ready_only)
    profiles = design["roster"]["target"]
    with ThreadPoolExecutor(max_workers=workers) as cpu, ThreadPoolExecutor(max_workers=1) as cuda:
        for experiment, methods in (("prediction", PREDICTION), ("discovery", DISCOVERY)):
            pending = {}
            for method in methods:
                if ready_only and method not in READY_BASELINES:
                    continue
                for profile in profiles:
                    pool = cuda if method == "pooled_history" else cpu
                    pending[pool.submit(run_case, scene, profile, method, experiment, context)] = profile, method
            for future in as_completed(pending):
                future.result()
                print(scene, experiment, *pending[future], "complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("train", "evaluate", "evaluate-ready"))
    parser.add_argument("--scene", choices=MAPS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare_processes()
    torch.set_num_threads(1)
    design = read_json(DESIGN)
    validate_design(design)
    fingerprint = hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    scenes = [args.scene] if args.scene else MAPS
    if args.operation == "train":
        for scene in scenes:
            construct_scene(scene, design, fingerprint)
        return
    lock = CACHE / "execution/evaluation.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(lock):
        for scene in scenes:
            evaluate_scene(scene, design, fingerprint, args.workers, args.operation == "evaluate-ready")


if __name__ == "__main__":
    main()
