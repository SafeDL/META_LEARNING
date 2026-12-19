"""Extract manuscript figure data from the sealed HighwayEnv records."""

import gzip
import json
from itertools import product

import numpy as np

from experiments.protocol import ROOT
from experiments.storage import read_json, sha256_file, write_json

RELEASE = ROOT / "results/unified_ablation"
EVIDENCE = RELEASE / "manuscript_evidence"
HIGHWAY_CURVES = (
    "joint", "target_only_fair_joint", "target_only_unfrozen_50", "pooled_history",
    "standardized_pooled_gp", "scenario_fuzz", "static_prior",
    "paired_system_active_evaluation", "random",
)
REGIONAL_METHODS = ("joint", "target_only_fair_joint", "pooled_history", "target_only_unfrozen_50")


def highway_curves(report):
    order = [report["targets"], report["scenes"], list(HIGHWAY_CURVES), report["seeds"]]
    receipts = {}
    for row in report["receipts"]:
        if row["experiment"] != "discovery" or row["method"] not in HIGHWAY_CURVES:
            continue
        path = ROOT / row["file"]
        if sha256_file(path) != row["sha256"]:
            raise ValueError(f"Registered discovery ledger changed at {path}")
        run = read_json(path)
        spec = run["specification"]
        key = spec["target"], spec["scene"], row["method"], spec["seed"]
        queries = run["result"]["queries"]
        indices = run["result"]["selected_indices"]
        hits = np.asarray([q["feedback"]["collision"] for q in queries], dtype=bool)
        if (key in receipts or spec["mode"] != key[2] or spec["platform"] != "highway"
                or spec["experiment"] != "discovery" or len(set(indices)) != spec["budget"]
                or [q["index"] for q in queries] != indices or indices[:20] != spec["initial"]
                or np.cumsum(hits).tolist() != run["metrics"]["curve"]):
            raise ValueError(f"Invalid registered discovery trajectory at {path}")
        receipts[key] = (indices, hits)
    if set(receipts) != set(product(*order)):
        raise ValueError("Incomplete HighwayEnv figure cohort")
    for target, scene, seed in product(order[0], order[1], order[3]):
        prefix, hits = receipts[target, scene, "joint", seed]
        for mode in HIGHWAY_CURVES[1:]:
            indices, other_hits = receipts[target, scene, mode, seed]
            if indices[:20] != prefix[:20] or not np.array_equal(other_hits[:20], hits[:20]):
                raise ValueError(f"Unpaired discovery prefix for {target}/{scene}/{seed}")
    curves = [np.cumsum(receipts[key][1]).tolist() for key in product(*order)]
    return {"order": order, "values": [[0, *curve] for curve in curves]}, receipts


def highway_regions(report, receipts, case):
    from experiments.joint_likelihood.highway import (
        CROSS_ARCHITECTURE,
        IN_FAMILY,
        bank_for,
        collision_labels,
    )
    from experiments.evaluation.cohort_scoring import REGIONS, region_masks

    targets = list(CROSS_ARCHITECTURE)
    scenes, seeds = report["scenes"], report["seeds"]
    mask_by_scene = {scene: np.array(region_masks(scene)) for scene in scenes}
    order = [targets, scenes, list(REGIONAL_METHODS), seeds]
    counts = []
    for target, scene in product(targets, scenes):
        bank = bank_for(scene, target)
        if bank.candidates != bank_for(scene, IN_FAMILY[0]).candidates:
            raise ValueError(f"Candidate order differs for regional comparison at {scene}/{target}")
        labels = np.asarray(collision_labels(bank), dtype=bool)
        for method, seed in product(REGIONAL_METHODS, seeds):
            ids, hits = receipts[target, scene, method, seed]
            if not np.array_equal(labels[ids], hits):
                raise ValueError(f"Regional collisions disagree with the native bank at {scene}/{target}")
            counts.append((mask_by_scene[scene][:, ids] & hits).sum(axis=1).tolist())
    for method, expected in report["online_mc_ppo_none_in_family"].items():
        values = [value[-1] for key, value in zip(product(*order), counts, strict=True)
                  if key[0] == case["target"] and key[2] == method]
        if np.mean(values) != expected:
            raise ValueError("Recovered non-family collision counts differ from the released benchmark")

    bank = bank_for(case["scene"], case["target"])
    fixed = {key: case["parameters"][key] for key in ("ego_speed_mps", "lateral_duration_s")}
    index = case["case_index"]
    if (bank.candidates[index].scenario_id != case["candidate_id"]
            or bank.candidates[index].parameters != case["parameters"]
            or sha256_file(bank.execution_path(index)) != case["physical_sha256"]):
        raise ValueError("The native case record differs from the published trajectory")
    mask = mask_by_scene[case["scene"]]
    points = []
    for i, candidate in enumerate(bank.candidates):
        p = candidate.parameters
        if any(p[name] != value for name, value in fixed.items()):
            continue
        points.append([p["gap_m"], p["closing_speed_mps"], int(np.flatnonzero(mask[:, i])[0]),
                       bank(candidate).feedback.collision, i == index])
    if sum(point[-1] and point[-2] for point in points) != 1:
        raise ValueError("The spatial slice omits the recorded native collision")
    return {"order": order, "regions": REGIONS, "counts": counts, "case_slice": points, "fixed": fixed}


def run():
    report = read_json(RELEASE / "comparative_evaluation/highway/paired_results.json")
    source = EVIDENCE / "discovery_curves.json.gz"
    curves, receipts = highway_curves(report)
    regions = highway_regions(report, receipts, read_json(EVIDENCE / "online_mc_case_trajectory.json"))
    data = {**read_json(source), "highway": curves}
    temporary = source.with_suffix(".tmp")
    with temporary.open("wb") as stream, gzip.GzipFile(
            fileobj=stream, filename="", mode="wb", compresslevel=6, mtime=0) as packed:
        packed.write(json.dumps(data, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    temporary.replace(source)
    write_json(EVIDENCE / "highway_regions.json", regions)


if __name__ == "__main__":
    run()
