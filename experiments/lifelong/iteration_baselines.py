"""Frozen E01/E02 comparators on the iteration's paired query prefixes."""

import hashlib
import inspect
from pathlib import Path

import numpy as np
import torch

from experiments.baselines import baseline_selector
from experiments.budget import protocol
from experiments.budget.selectors import greedy_index, run as budget_selector
from experiments.costs import measure_resources, synchronized_time
from experiments.history import build_source, calculation_view, model_version
from experiments.history_transfer_experiment import pooled_history
from experiments.protocol import ROOT
from experiments.scenarios import features
from experiments.storage import read_json
from experiments.transfer_settings import native_settings
from testing_methods.baselines.response_baselines.pooled_gp import predict_pooled
from testing_methods.baselines.scenario_fuzz import model as fuzz_model
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer.inference import initial_weights, predict_components, source_tensors
from testing_methods.history_transfer.lifelong_selection import select as legacy_select
from testing_methods.history_transfer.selection import select as global_select
from testing_methods.history_transfer.shared_private import SharedPrivateKernel
from testing_methods.history_transfer.training import load_model, validate_model

SETTINGS = native_settings()
PREDICTION_METHODS = ("legacy_localrel", "global_weighting", "pooled_history")
DISCOVERY_METHODS = {"highway": (*PREDICTION_METHODS, "random", "static_prior", "scenario_fuzz",
                                 "paired_system_active_evaluation"),
                     "metadrive": (*PREDICTION_METHODS, "random", "static_prior")}


def historical_inputs(platform, scene, archives, candidates):
    root = ROOT / "results" / ("k_shot_adaptation" if platform == "highway" else "metadrive_transfer")
    directory = root / "models" / "adaptive_mixture" / scene if platform == "highway" else root / "models" / scene
    paths = [directory / f"{name}.pt" for name in ("target_kernel", "historical_encoder")]
    if platform == "highway":
        models = []
        for path, part in zip(paths, ("target", "historical_encoder"), strict=True):
            saved = torch.load(path, map_location="cpu", weights_only=True)
            spec = saved["specification"]
            receipt = read_json(path.with_suffix(".json"))
            if (saved["format"] != "sequential-joint-collision-rss" or saved["part"] != part or
                    saved["step"] != spec["config"]["steps"] or receipt["status"] != "complete" or
                    receipt["specification"] != spec):
                raise ValueError("Legacy HighwayEnv checkpoint differs from its original training receipt")
            model = SharedPrivateKernel(saved["dimension"]).double()
            model.load_state_dict(saved["state_dict"])
            model.construction_specification = spec
            validate_model(model)
            models.append(model.eval().requires_grad_(False))
    else:
        models = [load_model(path, kernel_type=SharedPrivateKernel)[0] for path in paths]
    fingerprints = archive_fingerprints(archives)
    if any(model.construction_specification["history_fingerprints"] != fingerprints for model in models):
        raise ValueError("Legacy models do not match the sealed historical archives")
    if platform == "highway":
        specification = read_json(root / "reports/history_views" / f"{scene}.json")
        ids = specification["selected_record_ids"]
        historical_views = [calculation_view(a, record_ids=ids[a.source_id]) for a in archives]
    else:
        specification, ids, historical_views = {}, None, archives
    sources = build_source(models[1], archives, candidates, view_record_ids=ids)
    context = {"base": models[0], "sources": sources, "pooled": pooled_history(historical_views, specification)
               if platform == "highway" else {
                   "x": np.concatenate([a.x for a in archives]),
                   "collision": np.concatenate([a.collision for a in archives]),
                   "rss_margin": np.concatenate([a.continuous_margin for a in archives]),
               }}
    context["models"] = [model_version(model) for model in models]
    context["candidates"] = candidates
    if platform == "highway":
        base = protocol.OUTPUT / "models" / scene
        receipt = read_json(base / "training_completion.json")
        fuzz_path = base / "scenario_fuzz/classifier.pt"
        proxy_path = base / "paired_proxy.json"
        for path, field in ((fuzz_path, "weights_sha256"), (proxy_path, "paired_proxy_sha256")):
            if hashlib.sha256(path.read_bytes()).hexdigest() != receipt[field]:
                raise ValueError(f"Sealed external baseline input changed: {path}")
        proxy = read_json(proxy_path)
        if proxy["candidate_ids"] != [s.scenario_id for s in candidates]:
            raise ValueError("Paired system proxy uses another public population")
        context.update(classifier=fuzz_model.load(fuzz_path)[0], proxy=np.asarray(proxy["values"]),
                       external_receipt=receipt)
    return context


@measure_resources
def pooled(candidates, oracle, *, initial_indices, history, pretrained, domain, budget,
           query_order, snapshot_counts, device="cuda"):
    torch.set_num_threads(1)
    x = features(candidates, domain=domain)
    model = pretrained.to(device).double().eval().requires_grad_(False)
    remaining = set(range(len(candidates)))
    indices, labels, margins, queries, snapshots = [], [], [], [], []
    for step in range(budget + 1):
        started = synchronized_time(device)
        initial = step < len(initial_indices)
        prescribed = (query_order[step] if query_order is not None and step < budget else
                      initial_indices[step] if initial else None)
        snapshot = step in snapshot_counts
        fit = snapshot or (query_order is None and step < budget)
        if fit:
            requested = [prescribed] if prescribed is not None and not snapshot else None
            probability, parameters, _ = predict_pooled(
                model, np.concatenate((history["x"], x[indices])),
                np.concatenate((history["collision"], labels)), np.concatenate((history["rss_margin"], margins)),
                x if requested is None else x[requested], inference_backend="grouped", fit_settings=SETTINGS.pooled,
            )
            if snapshot:
                snapshots.append({"paid_queries": step, "observed_indices": list(indices),
                                  "probabilities": list(probability), "target_parameters": parameters})
        if step == budget:
            break
        adaptation = synchronized_time(device) - started
        started = synchronized_time(device)
        index = greedy_index(candidates, probability, remaining) if prescribed is None else prescribed
        selection = synchronized_time(device) - started
        feedback = oracle.query(index, purpose="initial" if initial else "target")
        remaining.remove(index)
        indices.append(index)
        labels.append(feedback.collision)
        margins.append(feedback.safety.rss_margin)
        queries.append({"index": index, "query": step + 1, "feedback": feedback.to_dict(),
                        "adaptation_s": adaptation, "selection_s": selection,
                        "prequery_probability": None if not fit else float(probability[index if requested is None else 0])})
    return {"selected_indices": indices, "queries": queries, "prediction_snapshots": snapshots}


def selector(mode, context, domain, seed, order, checkpoints):
    common = {"pretrained": context["base"], "sources": context["sources"],
              "online_settings": SETTINGS.online, "query_order": order, "snapshot_counts": checkpoints}
    if mode == "legacy_localrel":
        return legacy_select, {**common, "configuration": "lifelong_full"}
    if mode == "global_weighting":
        return global_select, common
    if mode == "pooled_history":
        return pooled, {"pretrained": context["base"], "history": context["pooled"], "domain": domain,
                        "query_order": order, "snapshot_counts": checkpoints, "device": "cuda"}
    if mode == "static_prior":
        sources = context["sources"]
        base = context["base"]
        raw = type(base)(base.dimension, deep=False).double().eval()
        x = features(context["candidates"], domain=domain)
        with torch.no_grad():
            reference = base.point_mean(1)[0]
            p, _ = predict_components(base, raw, x, source_tensors(sources, base), reference, [], [], [])
            probability = (initial_weights(sources, reference)[:, None] * p).sum(0).numpy()
        return budget_selector, {"method": mode, "probabilities": probability}
    options = {"method": mode, "seed": seed, "domain": domain}
    if mode in ("scenario_fuzz", "paired_system_active_evaluation"):
        key = "classifier" if mode == "scenario_fuzz" else "proxy"
        options[key] = context[key]
    return baseline_selector, options


def identity(mode, context, implementation):
    spec = {"implementation": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "selector": f"{implementation.__module__}.{implementation.__name__}",
            "source_file": hashlib.sha256(Path(inspect.getsourcefile(inspect.unwrap(implementation))).read_bytes()).hexdigest()}
    if mode in (*PREDICTION_METHODS, "static_prior"):
        spec["models"] = context["models"]
    elif mode in ("scenario_fuzz", "paired_system_active_evaluation"):
        field = "weights_sha256" if mode == "scenario_fuzz" else "paired_proxy_sha256"
        spec["model"] = context["external_receipt"][field]
    return spec
