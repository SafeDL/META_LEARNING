"""Seal physical responses and disclose only individually paid replay feedback."""

import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

from experiments.comparisons.regression.audit import verify_execution
from experiments.comparisons.regression.execution import ATTENTION, response_archive
from experiments.comparisons.regression.fixed_inputs import (
    AUC_WINDOW,
    DQN_H0_COUNTS,
    H0_COUNTS,
    VERSIONS,
    methods_for,
    query_directory,
    scene_root,
    version_directory,
)
from experiments.comparisons.regression.preflight import DQN_CONTINUAL
from experiments.costs import measure_resources
from experiments.parallel import initialize_worker, prepare_processes
from experiments.protocol import episode_duration
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.schema import QueryFeedback
from experiments.storage import compact_result, freeze, read_json, write_json
from testing_methods.baselines.birchler_greedy.method import prioritize as greedy
from testing_methods.baselines.detour.method import prioritize as detour
from testing_methods.baselines.sdc_scissor import method as sdc_scissor
from testing_methods.baselines.spectre import method as spectre
from testing_methods.common.response import archive_fingerprints


def target_count(collisions):
    return (9 * collisions + 9) // 10


def truth_rows(kind, version, bank, registration, policy="ppo"):
    path = version_directory(kind, "truth", version, policy)
    checkpoint = registration["checkpoints"][version]["sha256"]
    rows, hashes = [], hashlib.sha256()
    physical_s = 0.0
    if version == "h0":
        for index, scene in enumerate(bank.candidates):
            row = read_json(bank.execution_path(index))
            if (row["scenario"] != asdict(scene) or row["call"] != index + 1
                    or row["feedback"]["scenario_id"] != scene.scenario_id
                    or row["feedback"]["collision"] != any(f["collision"] for f in row["trajectory"])):
                raise ValueError("The original native record disagrees with its sealed suite")
            rows.append(row["feedback"])
        physical_s = (sum(r["execution_s"] for r in rows) if policy == ATTENTION
                      else bank.manifest["physical_execution_s"])
        digest = bank.snapshot_fingerprint
    else:
        for index, scene in enumerate(bank.candidates):
            execution = path / f"{index:06d}.json.gz"
            row = read_json(execution)
            verify_execution(row, asdict(scene), checkpoint)
            time_s = row["trajectory"][-1]["time_s"]
            if (row["purpose"] != "fixed_suite" or time_s > episode_duration(kind) + 1e-9
                    or (time_s < episode_duration(kind) - 1e-9 and not (
                        row["feedback"]["collision"] or row["feedback"]["safety"]["violations"]))):
                raise ValueError(f"Invalid native horizon or execution purpose in {execution}")
            rows.append(row["feedback"])
            hashes.update(hashlib.sha256(execution.read_bytes()).digest())
            physical_s += row["feedback"]["execution_s"]
        digest = hashes.hexdigest()
    collisions = sum(row["collision"] for row in rows)
    h0_counts = H0_COUNTS if policy == "ppo" else DQN_H0_COUNTS
    if version == "h0":
        if policy == ATTENTION:
            expected = registration["h0_collisions"]
        elif policy == DQN_CONTINUAL:
            expected = read_json(bank.root / "quality.json")["profile"]["collisions"]
        else:
            expected = h0_counts[kind]
        if collisions != expected:
            raise ValueError(f"Unexpected h0 starting collision count for {kind}")
    return freeze(path / "sealed.json", {
        "kind": kind, "version": version, "checkpoint_sha256": checkpoint,
        "execution_sha256": digest, "collisions": collisions, "physical_execution_s": physical_s,
        "reused_physical_executions": len(rows) if version == "h0" else 0,
        "new_physical_executions": 0 if version == "h0" else len(rows), "feedback": rows,
    })


class FixedReplayLedger:
    """Stop at the registered evaluator threshold and persist one receipt per reveal."""

    def __init__(self, truth, initial, directory, specification, *, window=AUC_WINDOW):
        self._truth = truth
        self._initial = initial
        self._directory = directory
        self._specification = specification
        self._window = window
        self._target = target_count(sum(row["collision"] for row in truth))
        self._seen = set()
        self._collisions = 0
        self.budget = len(truth)
        self.records = []
        freeze(directory / "specification.json", specification)
        self._pending = {int(p.stem) for p in directory.glob("paid/*.json")}

    def register(self, _):
        raise ValueError("Regression replays use only the frozen suite")

    def query(self, index, *, purpose):
        step = len(self.records)
        if (type(index) is not int or index in self._seen or not 0 <= index < len(self._truth)
                or step >= self.budget):
            raise ValueError("Invalid, duplicated or unpaid regression query")
        initial = step < len(self._initial)
        if purpose != ("initial" if initial else "target") or (initial and index != self._initial[step]):
            raise ValueError("Selector diverged from the common initialization")
        feedback = QueryFeedback.from_dict(self._truth[index])
        value = feedback.to_dict()
        row = {"call": step + 1, "index": index, "scenario_id": value["scenario_id"],
               "feedback": value, "status": "complete", "purpose": purpose, "account": "target"}
        path = self._directory / "paid" / f"{step + 1:04d}.json"
        if step + 1 in self._pending:
            self._pending.remove(step + 1)
            if read_json(path) != json.loads(json.dumps(row)):
                raise ValueError("Selector diverged from its saved paid prefix")
        else:
            if self._pending:
                raise ValueError("Saved paid prefix has a gap")
            write_json(path, row)
        self.records.append(row)
        self._seen.add(index)
        self._collisions += value["collision"]
        if step + 1 >= self._window and self._collisions >= self._target:
            self.budget = step + 1
        if step > 0 and (step + 1) % 100 == 0:
            print(self._directory.parents[2].name, self._directory.parent.name,
                  self._directory.name, step + 1, "charges", flush=True)
        return feedback

    def finish(self):
        if self._pending or len(self.records) != self.budget:
            raise ValueError("The replay did not reach the registered evaluator stop")

    def publish(self, result, **metadata):
        self.finish()
        saved = {
            "specification": self._specification,
            "result": compact_result(result),
            "query_ledger": self.records,
            "paid_feedback_hash": paid_feedback_hash(self.records),
            "new_physical_calls": 0,
            **metadata,
        }
        path = self._directory / "result.json.gz"
        write_json(path, saved)
        saved = read_json(path)
        receipts = self._directory / "paid"
        for call in range(1, len(self.records) + 1):
            (receipts / f"{call:04d}.json").unlink()
        receipts.rmdir()
        (self._directory / "specification.json").unlink()
        return saved


@measure_resources
def fixed_selector(candidates, oracle, *, method, initial_indices, history=None):
    initialize_worker()
    if method == "sdc_scissor":
        return sdc_scissor.select(candidates, oracle, history=history, initial_indices=initial_indices)
    indices, feedback = [], []

    def query(index, purpose):
        value = oracle.query(index, purpose=purpose)
        indices.append(index)
        feedback.append({"query": len(indices), "index": index, "feedback": value.to_dict()})
        return value

    observed = [(i, query(i, "initial")) for i in initial_indices]
    started = time.perf_counter()
    if method == "detour":
        order = detour(history, candidates, observed, len(candidates) - len(observed))
    elif method == "birchler":
        order = greedy(candidates, initial_indices)
    elif method == "spectre":
        order = spectre.prioritize(candidates, history, observed)
    else:
        raise ValueError("Unknown fixed-suite method")
    ranking_s = time.perf_counter() - started
    for index in order:
        if oracle.stopped:
            break
        query(index, "target")
    result = {"method": method, "queries": feedback, "selected_indices": indices, "ranking_s": ranking_s}
    if method == "spectre":
        result["ranking_sha256"] = spectre.order_digest(order)
    return result


def replay_job(job):
    kind, version, method, candidates, initial, history, policy = job
    truth = read_json(version_directory(kind, "truth", version, policy) / "sealed.json")
    directory = query_directory(kind, version, method, policy)
    path = directory / "result.json.gz"
    spec = {"method": method, "version": version, "checkpoint_sha256": truth["checkpoint_sha256"],
            "initial_indices": initial, "truth_sha256": truth["execution_sha256"],
            "history": archive_fingerprints(history) if method != "birchler" else {},
            "source_snapshot": None}
    if method == "sdc_scissor":
        spec["selector_settings"] = sdc_scissor.SETTINGS
    elif method == "spectre":
        spec["selector_settings"] = spectre.SETTINGS
    if path.exists():
        if read_json(path)["specification"] != spec:
            raise ValueError("The completed replay belongs to a different fixed task")
        return kind, version, method
    ledger = FixedReplayLedger(truth["feedback"], initial, directory, spec)
    public = {"candidates": candidates, "method": method, "initial_indices": initial}
    if method in ("detour", "sdc_scissor"):
        public["history"] = [(s, bool(y)) for a in history for s, y in zip(a.scenarios, a.collision)]
    elif method == "spectre":
        public["history"] = history
    result = run_isolated(fixed_selector, public, ledger, signal_evaluator_stop=True)
    ledger.publish(result, evidence_gradient=None)
    return kind, version, method


def replay(kinds, workers, versions=VERSIONS[1:4], methods=None, *, policy="ppo"):
    from experiments.comparisons.regression.run_fixed import prepare

    allowed = tuple(method for method in methods_for(policy) if method != "full")
    methods = allowed if methods is None else methods
    if set(methods) - set(allowed):
        raise ValueError(f"Unregistered method requested for {policy}")
    prepare_processes()
    jobs = []
    for kind in kinds:
        if policy != "ppo" and not (scene_root(kind, policy) / "registration.json").exists():
            print(kind, "reference incomplete", flush=True)
            continue
        bank, history, models, records = prepare(kind, workers, policy=policy)
        if len(models) == 1:
            continue
        root = scene_root(kind, policy)
        registry = read_json(root / "registration.json")
        for i, version in enumerate(VERSIONS[1:4]):
            if version not in models:
                break
            if version in versions:
                if not (version_directory(kind, "truth", version, policy) / "sealed.json").exists():
                    truth_rows(kind, version, bank, registry, policy)
                for method in methods:
                    jobs.append((kind, version, method, bank.candidates, registry["initial_indices"],
                                 list(history) if method != "birchler" else [], policy))
            if i < len(records):
                history.append(response_archive(f"paid_policy_{i+1}", records[i], policy))
    if not jobs:
        print(f"No qualified {policy.upper()} tasks for the requested replay", flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=initialize_worker) as pool:
        futures = {pool.submit(replay_job, job): job[:3] for job in jobs}
        failures = []
        for future in as_completed(futures):
            try:
                print("replay complete", *future.result(), flush=True)
            except Exception as error:
                kind, version, method = futures[future]
                write_json(query_directory(kind, version, method, policy) / "failure.json",
                           {"kind": kind, "version": version, "method": method, "error": repr(error)})
                failures.append((kind, version, method))
                print("replay failed", kind, version, method, repr(error), flush=True)
        if failures:
            raise RuntimeError(f"Incomplete fixed-suite replays: {failures}")
