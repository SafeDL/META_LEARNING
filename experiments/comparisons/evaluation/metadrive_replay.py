"""Train the curve's two historical base kernels and replay newly admitted MetaDrive tasks."""

import argparse
import math
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from filelock import FileLock

from experiments.collection.metadrive import banks as md
from experiments.collection.metadrive.physical import BLOCK_SIZE, check_block
from experiments.comparisons.evaluation.replay import (
    EXPERIMENTS,
    OUTPUT,
    load_base_models,
    model_registry,
)
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.costs import PeakMemory
from experiments.domain import Domain
from experiments.history import model_version
from experiments.parallel import METHOD_WORKERS, initialize_worker
from experiments.rss import measurement_contract
from experiments.storage import freeze, read_json
from testing_methods.common.response import ResponseArchive, archive_fingerprints
from testing_methods.history_transfer.joint_learning import load, train_target
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources

OUT = OUTPUT / "metadrive_extension"
CURVE = "curve_following"
AIM = "aim_ppo_teacher"
MODES = ("joint", "collision_only")


def physical_rows(root, scene, profile, split, coordinates, design_hash, hashes):
    rows, digests = [], []
    directory = root / "physical" / split / scene / profile
    for start in range(0, len(coordinates), BLOCK_SIZE):
        path = directory / f"block_{start // BLOCK_SIZE:02d}.json.gz"
        digest = ev.digest(path)
        if hashes[path.relative_to(root).as_posix()] != digest:
            raise ValueError(f"Physical block differs from its audit at {path}")
        saved = check_block(scene, profile, coordinates[start:start + BLOCK_SIZE], path, design_hash)
        digests.append(digest)
        # Trajectories and native actions remain in the evaluator's physical archive.
        rows.extend({k: r[k] for k in ("crash_vehicle", "rss_margin", "minimum_envelope_clearance_m",
                                        "out_of_road", "events", "wall_s")} for r in saved["records"])
    return rows, digests


def target_bank(candidates, domain, rows, design_hash, digests):
    lookup = {c.scenario_id: (c, r) for c, r in zip(candidates, rows, strict=True)}

    def reveal(case):
        frozen, row = lookup[case.scenario_id]
        if case != frozen:
            raise ValueError("Paid coordinate differs from the frozen candidate")
        return md.bank_feedback(case, row)

    return (candidates, domain, {"design": design_hash, "blocks": digests},
            reveal, ev.cached_labels(candidates, reveal))


def curve_design():
    root = OUT / CURVE
    path = root / "frozen_coordinates.json"
    design, fingerprint = read_json(path), ev.digest(path)
    audit = read_json(root / "physical/audit.json")
    if (not design["gate_2_passed"] or not audit["passed"] or audit["design_sha256"] != fingerprint
            or design["development_audit_sha256"] != ev.digest(root / "development_audit.json")
            or audit["roster"] != design["roster"]
            or tuple(design["coordinate_fields"]) != md.FIELDS):
        raise ValueError("Curve physical audit does not certify this coordinate design and roster")
    coordinates = design["coordinates"][CURVE]
    splits = [list(map(tuple, coordinates[k])) for k in ("history", "target", "development")]
    if (len(splits[0]) != 300 or len(splits[1]) != 1000 or
            sum(len(s) for s in splits) != len(set().union(*splits))):
        raise ValueError("Curve history, target and development coordinates must be disjoint")
    routes, *ranges = design["domain"][CURVE]
    bounds = {name: (values[0], values[-1]) for name, values in zip(md.FIELDS[1:], ranges, strict=True)}
    domain = Domain(bounds, dict.fromkeys(bounds, 1), {md.FIELDS[0]: tuple(map(str, routes))})
    return design, fingerprint, audit, domain


def scene_inputs(scene):
    """Return source-only response archives, evaluator-owned incremental banks and design hash."""
    if scene != CURVE:
        design, fingerprint = ev.metadrive_design()
        domain = md.public_domain(scene)
        audit = read_json(OUT / "physical/aim_audit.json")
        if (audit["profile"] != AIM or audit["design_sha256"] != fingerprint
                or audit["freeze_sha256"] != ev.digest(OUT / "scene_design/aim_teacher.json")):
            raise ValueError("AIM audit is from a different frozen target design")
        row = audit["topologies"][scene]
        if row["records"] != 1000 or row["rss_maximum_error"] > 1e-12:
            raise ValueError("Incomplete AIM target bank")
        coordinates = design["coordinates"][scene]["target"]
        candidates = md.public_candidates(scene, coordinates)
        rows, hashes = physical_rows(OUT, scene, AIM, "target", coordinates, fingerprint, row["block_sha256"])
        bank = target_bank(candidates, domain, rows, fingerprint, hashes)
        return md.histories(scene, design, fingerprint), {AIM: bank}, fingerprint

    design, fingerprint, audit, domain = curve_design()
    roster = design["roster"]
    history, banks = [], {}
    for split in ("history", "target"):
        coordinates = design["coordinates"][scene][split]
        candidates = md.public_candidates(scene, coordinates)
        domain.features(candidates)
        for profile in roster[split]:
            rows, hashes = physical_rows(OUT / scene, scene, profile, split, coordinates,
                                         fingerprint, audit["block_sha256"])
            if split == "target":
                banks[profile] = target_bank(candidates, domain, rows, fingerprint, hashes)
            else:
                history.append(ResponseArchive(
                    profile, profile, profile, "history", candidates,
                    np.array([r["crash_vehicle"] for r in rows], dtype=bool),
                    np.array([[r["minimum_envelope_clearance_m"], math.inf] for r in rows]),
                    provenance={"contract": {"design_sha256": fingerprint, "block_sha256": hashes,
                                             "geometry": "native MetaDrive ego-route Frenet axes"}},
                    rss_margin=np.array([r["rss_margin"] for r in rows]),
                    rss_contract=measurement_contract(), domain=domain,
                ))
    if {a.source_id for a in history}.intersection(banks) or len(history) != 4 or not banks:
        raise ValueError("Curve training and target rosters are not distinct")
    return history, banks, fingerprint


def curve_model_path(mode):
    return OUT / "models" / CURVE / mode / "target_kernel.pt"


def train_curve(history, weights):
    initialize_worker()
    registration = OUT / "models" / CURVE / "models.json"
    saved = read_json(registration) if registration.is_file() else {}
    identities = {}
    for mode in MODES:
        joint = mode == "joint"
        path = curve_model_path(mode)
        existing = path.is_file()
        with PeakMemory() as cost:
            base, _ = train_target(history, path, joint=joint, lambda_r=weights["lambda_r"] if joint else 0.0)
        resources = saved.get(mode, {}).get("training_resources") if existing else cost.result
        identities[mode] = {"file_sha256": ev.digest(path), "model_version": model_version(base),
                            "training_resources": resources}
    freeze(registration, identities)


def load_context(scene, history, candidates, weights):
    """Build priors with the same frozen base that starts online adaptation."""
    if scene == CURVE:
        registry = read_json(OUT / "models" / CURVE / "models.json")
        models = []
        for mode in MODES:
            path = curve_model_path(mode)
            if ev.digest(path) != registry[mode]["file_sha256"]:
                raise ValueError(f"Curve model differs from the sealed registry at {path}")
            base, spec = load(path)
            models.append((mode, base, spec))
    else:
        models = load_base_models("metadrive", scene, model_registry(), MODES)
    context = {}
    fingerprints = archive_fingerprints(history)
    for mode, base, spec in models:
        if (spec["history_fingerprints"] != fingerprints or spec["scenario"] != scene
                or spec["lambda_r"] != (weights["lambda_r"] if mode == "joint" else 0.0)):
            raise ValueError(f"Historical archives or calibration differ for {scene}/{mode}")
        scale = MarginScale(**spec["margin_scale"]) if mode == "joint" else None
        sources = build_sources(base, history, candidates, scale)
        sources["encoder_version"] = model_version(base)
        context[mode] = base, sources, scale
    return context


def paid_directory(scene, target, seed, experiment):
    return OUT / "metadrive/paid" / experiment / scene / target / f"seed_{seed}"


def replay_scene(scene, workers):
    initialize_worker()
    weights = read_json(ev.OUTPUT / "evidence_weights.json")
    if (weights["lambda_r"], weights["lambda_w"]) != (0.1, 0.1):
        raise ValueError("Unexpected source-fold calibration")
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUT / f"{scene}_replay.lock", timeout=0):
        history, banks, _ = scene_inputs(scene)
        if scene == CURVE:
            train_curve(history, weights)
        candidates = next(iter(banks.values()))[0]
        if any(b[0] != candidates for b in banks.values()):
            raise ValueError("Incremental target profiles must share all candidate coordinates")
        context = load_context(scene, history, candidates, weights)
        with ThreadPoolExecutor(workers) as pool:
            tasks = {}
            for target, bank in banks.items():
                for seed in ev.SEEDS:
                    for experiment in EXPERIMENTS:
                        path = paid_directory(scene, target, seed, experiment)
                        for mode in MODES:
                            args = "metadrive", scene, target, seed, mode, experiment
                            tasks[pool.submit(ev.evaluate_mode, *args, bank, context, weights,
                                              destination=path)] = args
            for done in as_completed(tasks):
                done.result()
                print(*tasks[done], "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=(*md.MAPS, CURVE))
    parser.add_argument("--workers", type=int, choices=range(1, METHOD_WORKERS + 1), default=METHOD_WORKERS)
    args = parser.parse_args()
    replay_scene(args.scene, args.workers)
