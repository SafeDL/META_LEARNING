"""Run the registered offline iteration through audited deliverables."""

import argparse

from filelock import FileLock

from experiments.accumulation import joint_replay as accumulation
from experiments.budget import joint_regions
from experiments.joint_likelihood import evaluation
from experiments.joint_likelihood.decision import selected_method
from experiments.lifelong.iteration_calibration import OUTPUT
from experiments.parallel import METHOD_WORKERS
from experiments.plotting import joint_likelihood as figures
from experiments.protocol import ROOT
from experiments.regression import joint_replay as regression
from experiments.storage import read_json, write_json


def completion(paths):
    gate = read_json(OUTPUT / "rss_gate_replication.json")
    family = selected_method(gate)
    totals = {"highway": 48, "metadrive": 15}
    for platform, tasks in totals.items():
        report = read_json(evaluation.ROOTS[platform] / "rss_replication.json")
        design = report["comparisons"]["collision_only"]["design"]
        if design["registered_tasks"] != tasks or design["registered_seed_runs"] != 5 * tasks:
            raise ValueError(f"Incomplete paired matrix for {platform}")
    reports = {OUTPUT / "policy_regression/summary.json": ("tasks", 36)}
    reports.update({
        accumulation.ROOT / study / "summary.json": ("positions", count)
        for study, count in accumulation.STUDY_POSITIONS.items()
    })
    for report, (key, count) in reports.items():
        data = read_json(report)
        if data["algorithm"] != family or data[key] != count or data["new_physical_calls"] != 0:
            raise ValueError(f"Unaccepted or inconsistent result {report}")
    sources = [OUTPUT / name for name in ("evaluation_protocol.json", "evidence_weights.json", "models.json",
               "rss_gate.json", "rss_gate_replication.json", "discovery_simultaneous.json", "discovery_regions.json")]
    legacy = [ROOT / "results/lifelong_transfer/reports/summary.json",
              ROOT / "results/metadrive_transfer/reports/summary.json",
              ROOT / "results/metadrive_transfer/reports/feedback_and_reliability.json"]
    sources += [root / name for root in evaluation.ROOTS.values() for name in (
        "rss_seed_gate.json", "rss_replication.json", "prediction_and_calibration.json")]
    audits = [OUTPUT / "figure_audits" / f"{path.stem}.json" for path in paths]
    artifacts = {path.relative_to(ROOT).as_posix(): evaluation.digest(path)
                 for path in (*sources, *reports, *audits, *paths)}
    write_json(OUTPUT / "completion.json", {"algorithm": family, "new_physical_calls": 0,
               "rss_seed_11": gate["seed_11_decision"], "rss_five_seeds": gate["decision"],
               "replication_agreement": gate["agreement"], "artifacts": artifacts,
               "legacy_reports": {path.relative_to(ROOT).as_posix(): evaluation.digest(path) for path in legacy}})


def run(workers):
    OUTPUT.mkdir(exist_ok=True)
    with FileLock(OUTPUT / "pipeline.lock", timeout=0):
        # An independently started construction writes the same checked model files.
        for name in ("calibration", "metadrive_construction", "construct_collision", "construct_joint", "evaluation"):
            with FileLock(OUTPUT / f"{name}.lock"):
                pass
        with FileLock(OUTPUT / "cpu_online.lock"):
            print("Seed-11 gate", flush=True)
            evaluation.run("gate", workers)
            print("Five-seed replication", flush=True)
            evaluation.run("replicate", workers)
            joint_regions.run()
            print("Fixed-suite regression", flush=True)
            regression.run(workers)
            for study in accumulation.STUDY_POSITIONS:
                print("Continual evolution", study, flush=True)
                accumulation.run(study, workers)
        completion(figures.run())
        print("Completed all registered E01–E05 iteration artifacts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=METHOD_WORKERS)
    run(parser.parse_args().workers)
