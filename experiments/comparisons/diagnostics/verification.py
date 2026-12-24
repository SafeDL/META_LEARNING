"""Verify the complete supplemental experiment and publish its acceptance report."""

from os.path import relpath
from pathlib import Path

import numpy as np

from experiments.comparisons.diagnostics import mechanisms as diagnostics
from experiments.comparisons.diagnostics import reactive_traffic
from experiments.comparisons.diagnostics.resources import RELEASE, SUPPLEMENT
from experiments.comparisons.evaluation.rgpe import OUTPUT as RGPE_OUTPUT
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.comparisons.joint_likelihood.__main__ import MANIFEST, completion
from experiments.executions import ExecutionBank
from experiments.parallel import prepare_processes
from experiments.protocol import RESULTS_ROOT, ROOT
from experiments.storage import read_json, sha256_file, write_json
from testing_methods.history_transfer.joint_learning import contract, load

REGISTRY = RESULTS_ROOT / "lifelong_transfer/joint_likelihood/models.json"
LEGACY = RESULTS_ROOT / "lifelong_transfer/joint_likelihood/calibration_protocol.json"


def verified_checkpoints():
    paths = {}
    for row in read_json(REGISTRY):
        path = ev.ROOTS[row["platform"]] / "models" / row["scene"] / row["mode"] / "target_kernel.pt"
        paths[path] = row["model_sha256"]["target_kernel.pt"]
    curves = RELEASE / "metadrive_extension/models/curve_following"
    for mode, metadata in read_json(curves / "models.json").items():
        paths[curves / mode / "target_kernel.pt"] = metadata["file_sha256"]
    from experiments.comparisons.regression.matrix import ALL_POLICIES, scene_tasks

    for policy in ALL_POLICIES:
        for scene in ev.SCENES["highway"]:
            _, _, _, _, _, _, _, path, base, specification = next(scene_tasks(policy, scene))
            if specification["response_kernel"] != type(base).__name__:
                raise ValueError(f"Wrong sealed checkpoint class at {path}")
            paths[path] = sha256_file(path)
    if len(paths) != 32:
        raise ValueError(f"Wrong number of registered stage-one checkpoints: {len(paths)}")
    validated = {}
    legacy = read_json(LEGACY)["training_contract"]
    for path, expected in paths.items():
        if sha256_file(path) != expected:
            raise ValueError(f"Sealed stage-one checkpoint hash changed at {path}")
        _, spec = load(path)
        if spec["training_contract"] != legacy:
            raise ValueError(f"Sealed stage-one training contract differs at {path}")
        validated[path.relative_to(ROOT).as_posix()] = expected
    return validated


def verify_receipt(reference, files):
    path = reference["path"] if "path" in reference else reference["file"]
    previous = files.setdefault(path, reference["sha256"])
    if previous != reference["sha256"] or sha256_file(ROOT / path) != reference["sha256"]:
        raise ValueError(f"Supplemental receipt hash differs at {path}")


def validate_reports():
    files, reports = {}, {}
    resource = SUPPLEMENT / "resource_summary.json"
    resources = read_json(resource)
    for name, digest in resources["sources"].items():
        verify_receipt({"path": name, "sha256": digest}, files)
    if (not resources["offline_training"] or not resources["independent_timing"]
            or not resources["discovery"]["highway"]["standardized_pooled_gp"]["max_peak_cuda_allocated_bytes"]):
        raise ValueError("Malformed compute resource report")
    reports[resource.relative_to(ROOT).as_posix()] = {"discovery_runs": sum(
        row["runs"] for platform in resources["discovery"].values() for row in platform.values()
    )}
    for platform, tasks in (("highway", 48), ("metadrive", 24)):
        path = RGPE_OUTPUT / f"{platform}.json"
        data = read_json(path)
        matrix = np.asarray(data["discovery_task_metrics"])
        keys = {(r["target"], r["scene"], r["seed"]) for r in data["receipts"]}
        if (len(data["targets"]) * len(data["scenes"]) != tasks or tuple(data["seeds"]) != ev.SEEDS
                or len(data["receipts"]) != tasks * len(ev.SEEDS) or data["new_physical_calls"] != 0
                or keys != {(t, s, seed) for t in data["targets"] for s in data["scenes"] for seed in ev.SEEDS}
                or matrix.shape != (len(data["targets"]), 4, 5, 4, 2) or not np.isfinite(matrix).all()
                or set(data["fixed_feedback_prediction"]) != {"0", "5", "10", "20"}):
            raise ValueError(f"Incomplete frozen RGPE replay on {platform}")
        for row in data["receipts"]:
            for arm in ("rgpe_ei", "rgpe_mean", "rgpe_prediction"):
                verify_receipt(row[arm], files)
        reports[path.relative_to(ROOT).as_posix()] = {"paired_tasks": tasks,
                                                    "seed_tasks": len(data["receipts"])}
    expected_cells = {"coverage_exploration": 360, "implicit_evidence": 40,
                      "online_parameters": 90, "source_count": 240}
    for study in diagnostics.TABLES:
        path = diagnostics.OUTPUT / f"{study}.json"
        data = read_json(path)
        if data["new_physical_calls"] != 0:
            raise ValueError("Unexpected physical call in offline diagnostics")
        if study == "coverage_attribution":
            cells = [(platform, r) for platform, report in data["platforms"].items()
                     for r in report["tasks"]]
            if len(cells) != 72 or len({(platform, r["target"]) for platform, r in cells}) != 18:
                raise ValueError("Incomplete historical coverage attribution")
            reports[path.relative_to(ROOT).as_posix()] = {"attributed_tasks": len(cells)}
            continue
        cells = {(r["platform"], r["scene"], r["target"], r["seed"]) for r in data["rows"]}
        if len(cells) != len(data["rows"]) or len(cells) != expected_cells[study]:
            raise ValueError(f"Incomplete paired diagnostic cohort at {path}")
        for row in data["rows"]:
            if set(row["arms"]) != set(diagnostics.FOR_PLATFORM[study]):
                raise ValueError(f"Missing diagnostic intervention at {path}")
            for arm in row["arms"].values():
                for receipt in arm.get("receipts", {}).values():
                    verify_receipt(receipt, files)
        reports[path.relative_to(ROOT).as_posix()] = {"paired_seed_cells": data["paired_seed_cells"]}
    path = reactive_traffic.OUTPUT / "paired_results.json"
    data = read_json(path)
    if (not data["gate"]["passed"] or tuple(data["targets"]) != reactive_traffic.TARGETS
            or tuple(data["methods"]) != reactive_traffic.METHODS or tuple(data["seeds"]) != ev.SEEDS
            or len(data["receipts"]) != 2 * 4 * 5 * 6 or data["models_retrained"] != 0):
        raise ValueError("Incomplete native reactive comparison")
    last = data["gate"]["attempts"][-1]
    trial = last["targets"]
    plausible = sum(0.02 < r["collision_rate"] < 0.95 for r in trial.values())
    backgrounds = sum(r["background_collision_episodes"] for r in trial.values())
    projected = reactive_traffic.projected_collection_wall(trial)
    conditions = ("scripted", "reactive")
    expected = {(c, t, seed, m) for c in conditions for t in reactive_traffic.TARGETS
                for seed in ev.SEEDS for m in reactive_traffic.METHODS}
    actual = {(r["traffic"], r["target"], r["seed"], r["method"]) for r in data["receipts"]}
    chosen = 2000 if projected <= 4 * 3600 else 1000
    if (backgrounds != 0 or plausible < 3 or chosen != data["candidates_per_target"]
            or actual != expected or set(trial) != set(reactive_traffic.TARGETS)
            or any(r["episodes"] != reactive_traffic.PILOT for r in trial.values())):
        raise ValueError("The accepted pilot fails the native reactive criteria")
    for reference in data["receipts"]:
        verify_receipt(reference, files)
    for target in data["targets"]:
        parameters = last["parameters"]
        physical_dir = reactive_traffic.OUTPUT / "physical" / f"settle_{parameters['settle_time_s']:g}" / target
        manifest = read_json(physical_dir / "manifest.json")
        calls = len(list((physical_dir / "executions").glob("*.json.gz")))
        if manifest["status"] != "complete" or calls != data["candidates_per_target"]:
            raise ValueError(f"Missing native reactive executions for {target}")
        bank = ExecutionBank(physical_dir)
        fingerprint = bank.snapshot_fingerprint
        for row in data["receipts"]:
            if row["traffic"] == "reactive" and row["target"] == target:
                spec = read_json(ROOT / row["path"])["specification"]
                if spec["bank"] != fingerprint:
                    raise ValueError(f"Reactive receipt uses another native bank: {row['path']}")
    reports[path.relative_to(ROOT).as_posix()] = {"new_physical_calls": data["new_physical_calls"],
                                                  "candidates_per_target": data["candidates_per_target"]}
    for name, stats in reports.items():
        path = ROOT / name
        if not path.with_suffix(".md").is_file():
            raise ValueError(f"Missing paired Markdown report at {path}")
        stats["sha256"] = sha256_file(path)
        stats["markdown_sha256"] = sha256_file(path.with_suffix(".md"))
    return reports, len(files)


def finalize():
    prepare_processes()
    reports, receipts = validate_reports()
    checkpoints = verified_checkpoints()
    current = contract()
    if any(name in current for name in ("experiments/parallel.py", "experiments/costs.py",
                                        "experiments/query.py", "experiments/history.py")):
        raise ValueError("The current model training contract still includes operational helpers")
    if contract(sealed=True) != read_json(LEGACY)["training_contract"]:
        raise ValueError("The archived model contract could not be authenticated")
    if completion(check_ledgers=True) != read_json(MANIFEST):
        raise ValueError("Release artifact identities differ from completion.json")
    lines = [
        "# Supplemental experiment verification", "",
        f"Verified {receipts:,} report references and {len(checkpoints)} sealed stage-one models.",
        "The [release manifest](../completion.json) and its paid ledgers passed verification.", "",
        "| Deliverable | Verified scope |", "|:---|:---|",
    ]
    for name, values in reports.items():
        path = ROOT / name
        link = Path(relpath(path.with_suffix(".md"), SUPPLEMENT)).as_posix()
        scope = ", ".join(f"{key.replace('_', ' ')} {value:,}" for key, value in values.items()
                          if not key.endswith("sha256"))
        lines.append(f"| [{path.stem}]({link}) | {scope} |")
    output = {"reports": reports, "verified_report_references": receipts,
              "sealed_checkpoints": checkpoints, "current_training_contract": current}
    write_json(SUPPLEMENT / "summary.json", output)
    (SUPPLEMENT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    finalize()
