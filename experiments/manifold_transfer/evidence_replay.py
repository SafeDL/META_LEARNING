"""Repeat missing paper comparisons, keeping original tables and clocks read-only."""
from argparse import ArgumentParser
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from traceback import print_exception

import numpy as np

from experiments.parallel import initialize_worker
from experiments.resume import paid_feedback_hash
from experiments.storage import freeze, read_json, sha256_file

from . import evaluate, highway_baselines, study_inputs
from .expansion_report import SOURCES
from .folds import FORMAL_SCENARIOS, OUT, SEEDS

ROOT = OUT / "replay"
DEFAULT_WORKERS = 12
REFERENCES = {
    "evaluation.json.gz": SOURCES["evaluation.json.gz"],
    "inputs.json.gz": "41c4df22d663e5308c047a325c8b2f255d611cdd9ff4e3db4ede08a8e839d9fe",
    "regression_recent.json.gz": "ddfac3843d21e01b68d6bdf6d1478ad376108e83398d92d2f2fbcf765bfb76c6",
    "regression_scaling.json.gz": "be16766e92343a9ceb4289ca2720640fc3b73154673e010f6cd321ccbff2675b",
    "lazy_nystrom_scaling.json.gz": "3aeec4d523aef0f4ff03946539788257f8c2a086fb33b1055855cd0a4ce7e8aa",
    "metadrive_regression.json.gz": "2869f5c06d2f02ae25f9cd293a1ff78d7c1f0859dccc242a31491a96ce0e1ce6",
}
# Counts include the independently checked pilot receipts on resume.
COUNTS = {"pooled": 480, "discovery": 2220, "regression_a": 126, "regression_b": 900,
          "serial_a": 15, "serial_b": 30, "cold_start": 2040, "mismatch": 2100,
          "ablations": 2805, "revision_ablations": 36, "noise_robustness": 4515,
          "high_dim_stress": 1820}
CONTROLS = {
    "cold_start.json.gz": SOURCES["cold_start.json.gz"],
    "ablations.json.gz": SOURCES["ablations.json.gz"],
    "mechanism_diagnostics.json": SOURCES["mechanism_diagnostics.json"],
    "mismatch_gating.json.gz": "c5ee475b8a614ea1a373594a32bd200837f31c6da6f97bfe654c81f889ce9f95",
    "platform_b_ablations.json.gz": "c2edbbc69ebb37e5210c55dcb57a6b1f9ba4ba910015059c42210f88f6da2c4c",
    "noise_robustness.json.gz": "b504cd57ae3ec7bda5ccfc601748f2b3b39498db1f90fe457063a485889edead",
    "high_dim_stress.json.gz": "09c77a11d891d4deeb5c79c23cb3f77dc9ecdbf1a6201e0799e109a55758c5c1",
}


def check_values(values, expected, key):
    for field, value in values.items():
        if value != expected[field]:
            assert value is not None and expected[field] is not None, (key, field)
            np.testing.assert_allclose(value, expected[field], atol=1e-12, rtol=0,
                                       err_msg=str((key, field)))


def discovery(task, seed, arm, mode):
    if arm in highway_baselines.METHODS:
        highway_baselines.replay(task, seed, arm, mode)
        return highway_baselines.path_for(task, seed, arm, mode)

    ref = task["refs"][seed]
    identity = {k: ref[k] for k in ("library", "scene", "ads", "version", "seed", "digest",
                                    "calibration", "budget", "initial", "cohort", "slot") if k in ref}
    prefix, order = evaluate.orders(task, seed)
    assert ref["initial"] == prefix == order[:20] and ref["budget"] == task["budget"]
    trial = evaluate.comparison(task, identity, arm)
    idx = trial["selected_indices"]
    values, _ = evaluate.endpoints(idx, task["labels"], task["outside"])
    values.update(evaluate.fixed_metrics(trial, order, task["labels"], initial=prefix))
    values["cluster100"] = evaluate.cluster_recall(task["groups"], idx)
    folder = "strict_A" if arm == "strict" else arm
    path = OUT / "paid" / folder / task["scene"] / task["ads"] / str(seed) / "result.json.gz"
    check_values(values, ref["methods"][arm], path)
    return path


def discovery_jobs(phase):
    only = None
    if phase == "pooled":
        only = {k for k in study_inputs.references() if k[0] in FORMAL_SCENARIOS}
    for task in study_inputs.tasks("benchmark", only=only):
        for seed in SEEDS:
            if phase == "discovery":
                for arm in evaluate.RECENT:
                    yield discovery, task, seed, arm, "discovery"
                if task["library"] == "A":
                    yield discovery, task, seed, "strict", "discovery"
            if task["library"] == "A":
                for arm in (("pooled",) if phase == "pooled" else ("rgpe_mean", "gp50")):
                    for mode in ("prediction", "discovery"):
                        yield discovery, task, seed, arm, mode


def receipt_entry(path):
    """Recompute the ledger digest before sealing an index and when auditing it."""
    data = read_json(path)
    ledger = data["query_ledger"]
    assert data["new_physical_calls"] == 0, path
    assert paid_feedback_hash(ledger) == data["paid_feedback_hash"], path
    return dict(sha256=sha256_file(path), queries=len(ledger),
                paid_feedback_hash=data["paid_feedback_hash"])


def run(phase, jobs, workers, references=REFERENCES):
    """Only verified receipts enter the index. A failed job cannot certify its phase."""
    if not __debug__:
        raise RuntimeError("Replay requires assertions enabled")
    initialize_worker()
    digest, _ = evaluate.frozen()
    for name, expected in references.items():
        assert sha256_file(OUT / name) == expected, name
    print("Start", phase, datetime.now(timezone.utc).isoformat(), workers, flush=True)
    pending, verified, failed = {}, {}, []

    def collect():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            key = pending.pop(future)
            try:
                result = future.result()
                for path in result if isinstance(result, list) else [result]:
                    name = path.as_posix()
                    assert name not in verified, name
                    verified[name] = receipt_entry(path)
                    print(f"Verified {phase} {len(verified)} / {COUNTS[phase]} {name}", flush=True)
            except Exception as exc:
                failed.append(key)
                print(f"FAILED {phase} {key}", flush=True)
                print_exception(exc)

    with ThreadPoolExecutor(workers) as pool:
        for fn, task, seed, arm, mode in jobs:
            key = (task["scene"], task["ads"], task["version"], seed, arm, mode)
            pending[pool.submit(fn, task, seed, arm, mode)] = key
            if len(pending) >= 2 * workers:
                collect()
        while pending:
            collect()
    if failed or len(verified) != COUNTS[phase]:
        raise RuntimeError((phase, len(verified), failed))
    assert evaluate.frozen()[0] == digest
    for name, expected in references.items():
        assert sha256_file(OUT / name) == expected, name
    freeze(ROOT / (phase + ".json.gz"), dict(
        phase=phase, calibration=digest, references=references, new_physical_calls=0,
        timing="independent replay only", receipts=verified,
    ))
    print("Complete", phase, len(verified), sum(r["queries"] for r in verified.values()),
          datetime.now(timezone.utc).isoformat(), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=COUNTS)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=DEFAULT_WORKERS)
    args = parser.parse_args()
    from . import evidence_controls, evidence_regression

    phase = args.phase
    if phase in evidence_controls.TABLES:
        run(phase, evidence_controls.jobs(phase), args.workers, {**REFERENCES, **CONTROLS})
    else:
        jobs = discovery_jobs if phase in ("pooled", "discovery") else evidence_regression.jobs
        workers = 1 if phase == "pooled" or phase.startswith("serial") else args.workers
        run(phase, jobs(phase), workers)


if __name__ == "__main__":
    main()
