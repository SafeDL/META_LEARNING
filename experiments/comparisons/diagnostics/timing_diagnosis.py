"""Repeated paired selector clocks on separate physical cores, with Laplace work counts."""

import ctypes
import platform
import struct
import time
from pathlib import Path
from statistics import median
from unittest.mock import patch

import psutil
import torch
from filelock import FileLock

from experiments.comparisons.diagnostics import timing
from experiments.comparisons.evaluation.replay import OUTPUT, model_registry
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.initialization import initial_indices
from experiments.parallel import initialize_worker, prepare_processes
from experiments.query import QueryLedger, run_isolated
from experiments.resume import paid_feedback_hash
from experiments.source_registration import source_contract_matches, specification_matches
from experiments.storage import compact_feedback, read_json, write_json
from testing_methods.baselines import joint_selection
from testing_methods.history_transfer import inference

OUT = OUTPUT / "blind_validation/timing"
SELECTOR_CPU = 14
EVALUATOR_CPU = 16
ROUNDS = 3
METRICS = ("wall_s", "cpu_s", "laplace_calls", "newton_iterations", "backtracks")


def core_assignment():
    """Read the Windows group-zero core index and efficiency class from CPU Set records."""
    get_sets = ctypes.windll.kernel32.GetSystemCpuSetInformation
    size = ctypes.c_uint32()
    get_sets(None, 0, ctypes.byref(size), None, 0)
    buf = ctypes.create_string_buffer(size.value)
    if not get_sets(buf, size, ctypes.byref(size), None, 0):
        raise ctypes.WinError()
    records = {}
    pos = 0
    while pos < size.value:
        length, kind = struct.unpack_from("<II", buf.raw, pos)
        if kind == 0:
            group, logical, core, _, _, efficiency = struct.unpack_from("<HBBBBB", buf.raw, pos + 12)
            if group == 0:
                records[logical] = {"core_index": core, "efficiency_class": efficiency}
        pos += length
    if (records[SELECTOR_CPU]["efficiency_class"] != max(v["efficiency_class"] for v in records.values())
            or records[SELECTOR_CPU]["core_index"] == records[EVALUATOR_CPU]["core_index"]):
        raise ValueError("The selector requires a performance core separate from the evaluator")
    return records


def profiled_select(*, oracle, **task):
    process = psutil.Process()
    process.cpu_affinity([SELECTOR_CPU])
    initialize_worker()
    if process.cpu_affinity() != [SELECTOR_CPU] or task["pretrained"].mean.dtype != torch.float64:
        raise RuntimeError("Selector affinity or model precision differs from protocol")
    # select uses four CPU clock boundaries per decision (before/after choice and update).
    # Attach process time and cumulative solver counters to exactly those boundaries.
    counters = [0, 0, 0]
    clocks = []
    original_laplace = inference.laplace

    def counted_laplace(*args, **kwargs):
        state = original_laplace(*args, **kwargs)
        counters[0] += 1
        counters[1] += state.iterations
        counters[2] += state.backtracks
        return state

    def clock(device):
        if device != "cpu":
            raise ValueError("The diagnosis is registered for CPU")
        wall = time.perf_counter()
        clocks.append((wall, time.process_time(), *counters))
        return wall

    with patch.object(inference, "laplace", counted_laplace), patch.object(joint_selection, "synchronized_time", clock):
        # Sampling memory in this process would share the selector's dedicated core.
        # The evaluator retains its external memory limit and the usual query transport.
        result = joint_selection.select.__wrapped__(oracle=oracle, **task)
    if len(clocks) != 4 * len(result["queries"]):
        raise ValueError("Selector clock boundaries changed")
    for step, row in enumerate(result["queries"]):
        for phase, offset in (("selection", 0), ("adaptation", 2)):
            start, end = clocks[4 * step + offset:4 * step + offset + 2]
            values = dict(zip(METRICS, (b - a for a, b in zip(start, end))))
            if values["wall_s"] != row[phase + "_s"]:
                raise ValueError("Profiling region disagrees with production wall time")
            row[phase] = values
    result["selector_cpu"] = process.cpu_affinity()
    return result


def measure(bank, options, mode, fixed):
    candidates, domain, _, native, _ = bank
    initial = fixed[:timing.WARMUP]
    ledger = QueryLedger(candidates, timing.STOP_QUERY, native, domain=domain,
                         joint_feedback=True, allow_registration=False)
    public = dict(candidates=candidates, domain=domain, initial_indices=initial,
                  query_order=fixed if mode == "prediction" else None, budget=len(fixed),
                  snapshot_counts=(0,), **options)
    result = run_isolated(profiled_select, public, ledger, signal_evaluator_stop=True,
                          wall_limit_s=ev.LIMITS["wall_s"], memory_limit_bytes=ev.LIMITS["child_memory_bytes"])
    paid = result["selected_indices"]
    if (result["termination"] != "evaluator_stop" or len(paid) != timing.STOP_QUERY
            or paid[:timing.WARMUP] != initial or len(set(paid)) != len(paid)
            or (mode == "prediction" and paid != fixed[:len(paid)])):
        raise ValueError("Timing run changed its registered query protocol")
    rows = [{k: row[k] for k in ("query", "index", "conditioning_queries", "selection", "adaptation")}
            for row in result["queries"][timing.WARMUP:-1]]
    if any(row[phase]["laplace_calls"] <= 0 for row in rows for phase in ("selection", "adaptation")):
        raise ValueError("Online solver was not instrumented for every decision")
    return {"samples": rows, "selected_indices": paid, "selector_cpu": result["selector_cpu"],
            "paid_sha256": paid_feedback_hash([r["feedback"] for r in compact_feedback(ledger.records)])}


def scene_options(scene, bank, original, weights, registry):
    if original["bank_sha256"] != bank[2]:
        raise ValueError(f"Archived timing inputs changed for {scene}")
    if registry["highway", scene, "joint"]["model_sha256"] != original["model_sha256"]:
        raise ValueError(f"Archived model identity changed for {scene}")
    return timing.arm_options(scene, bank[0], registry, weights)


def summarize(pairs):
    report = {}
    for mode in ("discovery", "prediction"):
        rounds = []
        for repeat in range(ROUNDS):
            block = [p for p in pairs if p["round"] == repeat + 1 and p["mode"] == mode]
            if {p["scene"] for p in block} != set(ev.SCENES["highway"]) or len(block) != len(ev.SCENES["highway"]):
                raise ValueError("Incomplete scene block")
            totals = {}
            for arm in timing.ARMS:
                rows = [row for p in block for row in p[arm]["samples"]]
                if len(rows) != timing.PROTOCOL["samples_per_arm"]:
                    raise ValueError("Incomplete timing window")
                totals[arm] = {
                    phase: {key: sum(r[phase][key] for r in rows) for key in METRICS}
                    for phase in ("selection", "adaptation")
                }
                totals[arm]["total"] = {key: sum(totals[arm][p][key] for p in ("selection", "adaptation"))
                                        for key in METRICS}
            ratios = {p: {k: totals["unified"][p][k] / totals["two_stage"][p][k]
                          for k in ("wall_s", "cpu_s", "newton_iterations")}
                      for p in ("selection", "adaptation", "total")}
            rounds.append({"totals": totals, "ratios": ratios})
        report[mode] = {
            "rounds": rounds,
            "median_paired_ratio": {p: {k: median(r["ratios"][p][k] for r in rounds)
                                        for k in ("wall_s", "cpu_s", "newton_iterations")}
                                    for p in ("selection", "adaptation", "total")},
        }
    return report


def run():
    prepare_processes()
    initialize_worker()
    original = timing.validate_timing(read_json(timing.DESTINATION))
    selector_file = ev.SELECTOR_SOURCE["selector_sha256"]
    if not source_contract_matches(
        {selector_file: original["selector_sha256"]},
        {selector_file: ev.digest(Path(joint_selection.__file__))},
    ):
        raise ValueError("Production selector differs from the original timing study")
    cpu_info = core_assignment()
    process = psutil.Process()
    allowed = process.cpu_affinity()
    if not {SELECTOR_CPU, EVALUATOR_CPU}.issubset(allowed):
        raise ValueError("Diagnostic processors unavailable")
    try:
        process.cpu_affinity([EVALUATOR_CPU])
        if process.cpu_affinity() != [EVALUATOR_CPU]:
            raise ValueError("Evaluator affinity was not applied")
        weights = read_json(ev.OUTPUT / "evidence_weights.json")
        if (weights["lambda_r"], weights["lambda_w"]) != (0.1, 0.1):
            raise ValueError("Sealed weights differ from timing protocol")
        registry = model_registry()
        identity = {"diagnostic_sha256": ev.digest(Path(__file__)), "original_sha256": ev.digest(timing.DESTINATION),
                    "processor": platform.processor(), "cpu_sets": {str(k): v for k, v in cpu_info.items()},
                    "selector_cpu": SELECTOR_CPU, "evaluator_cpu": EVALUATOR_CPU,
                    "python_version": platform.python_version(), "torch_version": str(torch.__version__)}
        pairs = []
        for scene_index, scene in enumerate(ev.SCENES["highway"]):
            archived = original["scenes"][scene]
            bank = ev.make_bank("highway", scene, timing.TARGET)
            options = scene_options(scene, bank, archived, weights, registry)
            fixed = initial_indices(len(bank[0]), timing.PROTOCOL["selector_budget"], timing.SEED)
            if fixed[:timing.WARMUP] != archived["initial"]:
                raise ValueError("Common prefix differs from archived benchmark")
            for repeat in range(ROUNDS):
                for mode_index, mode in enumerate(("discovery", "prediction")):
                    order = timing.ARMS if (scene_index + repeat + mode_index) % 2 == 0 else timing.ARMS[::-1]
                    path = OUT / scene / f"{mode}_{repeat + 1}.json.gz"
                    spec = {"scene": scene, "mode": mode, "round": repeat + 1, "order": list(order),
                            "identity": identity}
                    if path.exists():
                        pair = read_json(path)
                        if (any(pair[k] != spec[k] for k in ("scene", "mode", "round", "order"))
                                or not specification_matches(pair["identity"], identity, source_fields={
                                    "diagnostic_sha256": "experiments/comparisons/diagnostics/timing_diagnosis.py"
                                })):
                            raise ValueError(f"Incompatible diagnostic receipt at {path}")
                    else:
                        pair = dict(spec)
                        for arm in order:
                            print(scene, mode, repeat + 1, arm, flush=True)
                            pair[arm] = measure(bank, options[arm], mode, fixed)
                        if mode == "prediction":
                            if pair["unified"]["paid_sha256"] != pair["two_stage"]["paid_sha256"]:
                                raise ValueError("Prediction controls received different inputs")
                        elif any(pair[arm]["selected_indices"] != archived[arm]["selected_indices"] for arm in order):
                            raise ValueError("Discovery queries differ from original run")
                        write_json(path, pair)
                    pairs.append(pair)
        summary = {"protocol": timing.PROTOCOL, "original_ratio": original["ratio"], "identity": identity,
                   "paired_repetitions": ROUNDS, "new_physical_calls": 0, "models_retrained": 0,
                   "prediction_order": "seeded permutation shared across arms",
                   "summary": summarize(pairs)}
        write_json(OUT / "summary.json", summary)
        return summary
    finally:
        process.cpu_affinity(allowed)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUT / "diagnosis.lock", timeout=0):
        receipt = run()
    for name, result in receipt["summary"].items():
        print(name, result["median_paired_ratio"])
