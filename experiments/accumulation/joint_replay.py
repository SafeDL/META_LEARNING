"""Replay E05 on disjoint candidate blocks with the RSS-gated algorithm."""

import argparse
import copy
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from experiments.accumulation.lifelong import REGIMES, RULE_HISTORY, _blocks, sequences
from experiments.accumulation.run import CandidateBlock
from experiments.history import model_version
from experiments.joint_likelihood.decision import replay_settings
from experiments.joint_likelihood.evaluation import BUDGET, cached_labels, digest, evaluate_mode
from experiments.lifelong.iteration_calibration import OUTPUT, highway_history
from experiments.lifelong_transfer import IN_FAMILY, bank_for
from experiments.paired_statistics import json_ready, paired_summary
from experiments.parallel import METHOD_WORKERS, initialize_worker, prepare_processes
from experiments.rss import measurement_contract, trajectory_margin
from experiments.scenarios import FORMAL_SCENARIOS
from experiments.storage import read_json, write_json
from testing_methods.common.response import ResponseArchive, archive_fingerprints
from testing_methods.history_transfer import joint_evolution
from testing_methods.history_transfer.joint_learning import source_subset, train
from testing_methods.history_transfer.lifelong_archive import archive_weights, effective_size
from testing_methods.history_transfer.lifelong_training import validation_folds

ROOT = OUTPUT / "knowledge_accumulation"
STUDY_POSITIONS = {"cold_start": 192, "cross_architecture": 160, "in_family": 256}
METRICS = ("k0_nll", "k0_recall_50", "init_nll", "all_nll", "c50", "auc100", "c200", "auc200")


def publish(directory, parents, archives, weighting, scale, lambda_r, lambda_w):
    key = {"parents": [model_version(m) for m in parents], "archive_fingerprints": archive_fingerprints(archives),
           "weighting": {name: [weights.tolist(), anchor] for name, (weights, anchor) in weighting.items()},
           "margin_scale": None if scale is None else asdict(scale), "lambda_r": lambda_r, "lambda_w": lambda_w,
           "update_source": digest(Path(joint_evolution.__file__))}
    declaration = directory / "shared_update.json"
    weights_path = directory / "shared_models.pt"
    if declaration.exists():
        record = read_json(declaration)
        if record["inputs"] != key:
            raise ValueError("E05 gate was registered with another set of inputs")
        if record["decision"] != "gate_accepted":
            return parents
        if digest(weights_path) != record["weights_sha256"]:
            raise ValueError("E05 gate checkpoint changed")
        models = tuple(copy.deepcopy(p) for p in parents)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        for model, values in zip(models, state, strict=True):
            model.load_state_dict(values)
        return models
    models, report = joint_evolution.update_shared(parents, archives, weighting, scale, lambda_r, lambda_w)
    if report["decision"] == "gate_accepted":
        tmp = weights_path.with_suffix(".tmp")
        torch.save([model.state_dict() for model in models], tmp)
        tmp.replace(weights_path)
        report["weights_sha256"] = digest(weights_path)
    write_json(declaration, {"inputs": key, **report})
    return models


def paid_archive(bank, destination, family, target, ordinal):
    result = read_json(destination / f"{family}.json.gz")["result"]
    ledger = read_json(destination / f"{family}_ledger.json.gz")
    if (ledger["status"] != "complete" or len(ledger["query_ledger"]) != 200 or
            result["selected_indices"] != [row["index"] for row in ledger["query_ledger"]]):
        raise ValueError("Only completed paid tasks can enter E05 history")
    scenarios = [bank.candidates[i] for i in result["selected_indices"]]
    executions = [bank(case) for case in scenarios]
    labels = np.asarray([row.feedback.collision for row in executions], dtype=bool)
    if labels.tolist() != [q["feedback"]["collision"] for q in ledger["query_ledger"]]:
        raise ValueError("Archived response differs from its paid execution")
    archive = ResponseArchive(
        f"paid_{target}", "target", target, "target", scenarios, labels,
        np.asarray([[r.feedback.safety.min_clearance_m, r.feedback.safety.min_ttc_s] for r in executions]),
        provenance={"completed_task": True, "completed_order": ordinal, "contract": bank.manifest["contract"],
                    "record_ids": [s.scenario_id for s in scenarios]},
        rss_margin=np.asarray([trajectory_margin(r.trajectory)["minimum_margin"] for r in executions]),
        rss_contract=measurement_contract(), domain=bank.domain,
    )
    probability = [row["prequery_probability"] for row in result["queries"]]
    return archive, archive_weights(labels, probability)


def run_branch(job):
    scene, sequence, regime, family, weights, history, models, scale = job
    archives = list(history)
    weighting = {}
    reweighted = regime in ("debiased_append", "full_lifelong")
    root = ROOT / sequence.study / scene / sequence.name / regime
    parents = [bank_for(scene, target) for target in sequence.target_ids]
    blocks = _blocks(parents, sequence.study)
    tasks = [CandidateBlock(bank, [bank.indices[sid] for sid in blocks[ix]])
             for bank, ix in zip(parents, sequence.block_ids, strict=True)]
    coordinates = [case.coordinate() for bank in tasks for case in bank.candidates]
    if len(coordinates) != len(set(coordinates)):
        raise ValueError("E05 sequence contains overlapping candidate blocks")
    rows = []
    for ordinal, (target, bank) in enumerate(zip(sequence.target_ids, tasks, strict=True), 1):
        destination = root / target
        sources = joint_evolution.archived_sources(models[1], archives, bank.candidates, scale,
                                                   weighting, reweighted=reweighted)
        sources["encoder_version"] = model_version(models[1])
        ancestry = {"archives": archive_fingerprints(archives), "regime": regime,
                    "weighting": {a: [w.tolist(), p] for a, (w, p) in weighting.items()}}
        task = (bank.candidates, bank.domain, bank.snapshot_fingerprint, bank, cached_labels(bank.candidates, bank))
        result = evaluate_mode("highway", scene, target, 11, family, "discovery", task,
                               {family: (models[0], sources, scale)}, weights,
                               destination=destination, ancestry=ancestry)
        curve = np.asarray(result["curve"], dtype=int)
        nll = result["prequery_nll"]
        gate = None
        if regime != "fixed" and ordinal < len(tasks):
            archive, item = paid_archive(bank, destination, family, target, ordinal)
            archives.append(archive)
            if reweighted:
                weighting[archive.source_id] = item
            weight, anchor = item if reweighted else (np.ones(200), None)
            write_json(destination / "archive.json", {"source_id": archive.source_id,
                       "fingerprints": archive_fingerprints([archive]), "completed_order": ordinal,
                       "weights": weight.tolist(), "ess": effective_size(weight), "collision_anchor": anchor})
            if regime == "full_lifelong":
                models = publish(destination, models, archives, weighting, scale,
                                 weights["lambda_r"], weights["lambda_w"])
                gate = read_json(destination / "shared_update.json")["decision"]
        values = (result["k0_nll"], result["k0_recall_50"], float(np.mean(nll[:20])), float(np.mean(nll)),
                  int(curve[49]), float(curve[:100].mean()), int(curve[-1]), float(curve.mean()))
        rows.append({"scene": scene, "sequence": sequence.name, "regime": regime, "ordinal": ordinal,
                     "target": target, "block_collisions": result["candidate_collisions"],
                     "block_size": result["candidate_count"], "gate": gate, **dict(zip(METRICS, values, strict=True))})
        print(scene, sequence.study, sequence.name, regime, ordinal, target, "complete", flush=True)
    return rows


def construct(job):
    scene, warm_start, family, weights = job
    history = highway_history(scene)
    if not warm_start:
        history = [a for a in history if a.source_id in RULE_HISTORY]
    held = validation_folds(history)
    training = [source_subset(a, fold[0]) for a, fold in zip(history, held, strict=True)]
    directory = ROOT / "models" / scene / ("full_history" if warm_start else "two_rules")
    base, encoder, scale = train(training, directory, joint=family == "joint", **weights)
    return scene, history, (base, encoder), scale


def summary(rows):
    by_target = tuple(dict.fromkeys(r["target"] for r in rows))
    strata = ["In-Family" if target in IN_FAMILY else "Cross-Architecture" for target in by_target]
    scopes = {"all": rows, "after_first": [r for r in rows if r["ordinal"] > 1]}
    for order in sorted({r["ordinal"] for r in rows}):
        scopes[f"order_{order}"] = [r for r in rows if r["ordinal"] == order]
    stats = {}
    for scope, data in scopes.items():
        positions = tuple(dict.fromkeys((r["scene"], r["sequence"], r["ordinal"]) for r in data))
        values = np.full((len(by_target), len(positions), 1, len(REGIMES), len(METRICS)), np.nan)
        for r in data:
            a, s, m = by_target.index(r["target"]), positions.index((r["scene"], r["sequence"], r["ordinal"])), REGIMES.index(r["regime"])
            values[a, s, 0, m] = [r[k] for k in METRICS]
        stats[scope] = {baseline: paired_summary(values, ads_ids=by_target, ads_families=strata,
                                                methods=REGIMES, baseline=baseline,
                                                lower_better=(True, False, True, True, False, False, False, False))
                        for baseline in REGIMES[:-1]}
    gates = [r["gate"] for r in rows if r["gate"] is not None]
    rejections = gates.count("gate_rejected_retained_parent")
    fixed = [r for r in rows if r["regime"] == "fixed"]
    saturation = {"all": block_saturation(fixed)}
    for scene in dict.fromkeys(r["scene"] for r in fixed):
        saturation[scene] = block_saturation([r for r in fixed if r["scene"] == scene])
    return json_ready({"positions": len(rows), "metrics": METRICS, "statistics": stats,
                       "gate_proposals": len(gates), "gate_rejections": rejections,
                       "gate_rejection_rate": rejections / len(gates) if gates else None,
                       "block_saturation": saturation,
                       "rows": rows})


def block_saturation(rows):
    budget = BUDGET["highway"]
    collisions = sum(row["block_collisions"] for row in rows)
    candidates = sum(row["block_size"] for row in rows)
    reachable = sum(min(budget, row["block_collisions"]) for row in rows)
    found = sum(row["c200"] for row in rows)
    return {"positions": len(rows), "candidate_collisions": collisions, "candidate_count": candidates,
            "candidate_collision_rate": collisions / candidates if candidates else None,
            "reachable_collisions": reachable, "fixed_collisions_found": found,
            "fraction_of_reachable_ceiling": found / reachable if reachable else None}


def run(study, workers):
    ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(ROOT / f"{study}.lock", timeout=0):
        family, weights = replay_settings()
        prepare_processes()
        init = [(scene, study != "cold_start", family, weights) for scene in FORMAL_SCENARIOS]
        with ProcessPoolExecutor(max_workers=min(workers, 4), mp_context=mp.get_context("spawn"),
                                 initializer=initialize_worker) as pool:
            context = list(pool.map(construct, init))
        jobs = [(scene, sequence, regime, family, weights, history, models, scale)
                for scene, history, models, scale in context for sequence in sequences(study) for regime in REGIMES]
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=initialize_worker) as pool:
            rows = [row for result in pool.map(run_branch, jobs) for row in result]
        expected = STUDY_POSITIONS[study]
        if len(rows) != expected:
            raise ValueError(f"E05 {study} has {len(rows)} positions, expected {expected}")
        write_json(ROOT / study / "summary.json", {"algorithm": family, "new_physical_calls": 0, **summary(rows)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=tuple(STUDY_POSITIONS))
    parser.add_argument("--workers", type=int, default=METHOD_WORKERS)
    args = parser.parse_args()
    run(args.study, args.workers)
