"""Stage 4A SAC fixed-suite lineage, metered native executions and single response model."""

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

import numpy as np
from filelock import FileLock

from controllers.highway.continuous_sac import CHECKPOINT, SUT_ID, create
from experiments.domain_risk import disclose_driving_quality, disclose_impact
from experiments.executions import ExecutionBank
from experiments.comparisons.joint_likelihood.decision import replay_settings
from experiments.comparisons.joint_likelihood.highway import registered_discovery
from experiments.parallel import initialize_worker, prepare_processes
from experiments.protocol import ROOT, episode_duration
from experiments.collection.public_ads.collect_continuous_sac import ENVIRONMENT_SEED, PHYSICAL, audit_bank
from experiments.collection.public_ads.continuous_sac import QUALIFICATION, selected_target, verify_release
from experiments.qualification import COURSES, DEVELOPMENT_COURSES
from experiments.query import PaidExecution, run_isolated
from experiments.comparisons.regression.audit import verify_execution
from experiments.comparisons.regression.dqn_learning import ordinary_courses
from experiments.comparisons.regression.execution import ATTENTION, response_archive
from experiments.comparisons.regression.fixed_inputs import (
    SUITE_SIZE,
    VERSION_DIRECTORIES,
    initial_indices,
    paid_reference_records,
    scene_root,
)
from experiments.comparisons.regression.protocol import (
    COLLISION_TARGET,
    QUERY_LIMIT,
    numeric_coordinate,
    repair_subset,
    stop_reason,
)
from experiments.comparisons.regression.queries import CollisionStoppingLedger, random_reference_selector
from experiments.rss import measurement_contract, trajectory_margin
from experiments.scenarios import FORMAL_SCENARIOS
from experiments.schema import QueryFeedback, Scenario
from experiments.source_registration import source_contract_matches
from experiments.storage import compact_result, freeze, read_json, write_json
from experiments.storage import sha256_file as sha
from experiments.comparisons.regression import sac_repair
from driving_envs.highway.collision_env import execute
from driving_envs.highway.repair_env import physical_coordinate
from testing_methods.history_transfer.joint_learning import source_subset, train_target

OUTPUT = ROOT / "results/unified_ablation/fixed_suite_regression/policy_regression" / SUT_ID
VERSIONS = ("h0", "R0", "R1", "R2")


def suite_cases(kind):
    saved = read_json(scene_root(kind) / "registration.json")
    cases = [Scenario(**s) for s in saved["candidates"]]
    if (len(cases) != SUITE_SIZE or any(s.kind != kind for s in cases)
            or len({numeric_coordinate(s) for s in cases}) != SUITE_SIZE
            or len({s.scenario_id for s in cases}) != SUITE_SIZE
            or saved["initial_indices"] != initial_indices(SUITE_SIZE)):
        raise ValueError("Invalid fixed suite or shared initial prefix")
    return cases


def public_plan(kind, *, recorded=None):
    path = scene_root(kind, ATTENTION) / "reference/protocol.json"
    original = read_json(path)
    plan = dict(history=original["history"], candidates=original["candidates"][:2],
                selection=original["selection"][:3], initial_indices=original["initial_indices"],
                environment_seed=ENVIRONMENT_SEED, duration_s=episode_duration(kind),
                geometry_source=path.relative_to(ROOT).as_posix(), geometry_source_sha256=sha(path))
    sources = ("experiments/comparisons/regression/sac_regression.py", "experiments/comparisons/regression/sac_repair.py",
               "driving_envs/highway/repair_env.py", "experiments/comparisons/regression/dqn_learning.py",
               "experiments/comparisons/regression/protocol.py", "experiments/comparisons/regression/queries.py",
               "experiments/comparisons/regression/audit.py", "experiments/comparisons/regression/fixed_inputs.py",
               "experiments/rss.py")
    source_sha256 = {name: sha(ROOT / name) for name in sources}
    if recorded is not None:
        if not source_contract_matches(recorded["source_sha256"], source_sha256):
            raise ValueError("SAC repair plan uses different source implementations")
        source_sha256 = recorded["source_sha256"]
    plan["source_sha256"] = source_sha256
    plan["h0_qualification_sha256"] = sha(QUALIFICATION / SUT_ID / "acceptance.json")
    pools = [plan["history"], *plan["candidates"], *plan["selection"]]
    outside = [Scenario(**row) for pool in pools for row in pool]
    coordinates = [numeric_coordinate(s) for s in outside]
    if (len(pools[0]) != 500 or len(plan["candidates"]) != 2 or len(plan["selection"]) != 3
            or any(len(b) != 64 for b in plan["selection"])
            or any(len(b) < QUERY_LIMIT or initial_indices(len(b)) != plan["initial_indices"]
                   for b in plan["candidates"])
            or original["environment_seed"] != ENVIRONMENT_SEED or original["duration_s"] != episode_duration(kind)
            or any(s.kind != kind for s in outside) or len(set(coordinates)) != len(coordinates)
            or len({s.scenario_id for s in outside}) != len(outside)
            or set(coordinates) & {numeric_coordinate(s) for s in suite_cases(kind)}):
        raise ValueError("SAC history, selection, reference pool and fixed suite must be disjoint")
    return plan


def qualified_h0():
    acceptance = verify_release(SUT_ID)
    if not acceptance["qualified"] or selected_target() != SUT_ID:
        raise ValueError("Continuous SAC must be the admitted continuous-action deployment")
    return acceptance


def h0_manifest_matches(manifest, cases, acceptance):
    kind = cases[0].kind
    return all(manifest.get(key) == value for key, value in {
        "format": "collision-execution-bank", "sut_id": SUT_ID, "status": "complete",
        "environment_seed": ENVIRONMENT_SEED, "candidate_count": len(cases),
        "qualification": (QUALIFICATION / SUT_ID / "acceptance.json").relative_to(ROOT).as_posix(),
        "contract": dict(public_ads=acceptance["runtime_contract"], scenario_kind=kind,
                         episode_duration_s=episode_duration(kind)), "scenarios": [asdict(s) for s in cases],
    }.items())


def verify_horizon(trace, feedback, kind):
    times = np.array([f["time_s"] for f in trace])
    duration = episode_duration(kind)
    if (len(times) < 2 or times[0] != 0 or not np.allclose(np.diff(times), .05, atol=1e-12, rtol=0)
            or times[-1] > duration + 1e-9 or (times[-1] < duration - 1e-9 and
            not (feedback["collision"] or feedback["safety"]["violations"]))):
        raise ValueError("Fixed-suite trajectory fails the native 20 Hz or horizon contract")


def reusable_h0(kind, cases, acceptance):
    source = PHYSICAL / kind / SUT_ID
    try:
        bank = ExecutionBank(source)
        if not h0_manifest_matches(bank.manifest, cases, acceptance):
            return None, "manifest_identity_mismatch"
        recorded = registered_discovery(kind, SUT_ID)["specification"]
        if (recorded["target"], recorded["scene"], recorded["bank"]) != (
            SUT_ID, kind, bank.snapshot_fingerprint
        ):
            return None, "sealed_bank_fingerprint_mismatch"
        if audit_bank(source, cases) != bank.manifest["audit"]:
            return None, "native_collision_or_RSS_audit_mismatch"
        for index in range(len(cases)):
            row = read_json(bank.execution_path(index))
            verify_horizon(row["trajectory"], row["feedback"], kind)
        return bank, "identical_qualified_suite"
    except (FileNotFoundError, ValueError, KeyError, IndexError, TypeError, EOFError, OSError) as error:
        return None, f"{type(error).__name__}: {error}"


def physical_record(path, digest, case, destination, purpose):
    identity = dict(scenario=asdict(case), checkpoint_sha256=digest, environment_seed=ENVIRONMENT_SEED,
                    purpose=purpose)
    if destination.exists():
        row = read_json(destination)
        if any(row.get(k) != v for k, v in identity.items()):
            raise ValueError("SAC paid execution uses a different identity")
        verify_execution(row, identity["scenario"], digest)
        return row
    destination.parent.mkdir(parents=True, exist_ok=True)
    attempt = destination.with_suffix(".attempt.json")
    with attempt.open("x", encoding="utf-8") as stream:
        json.dump({**identity, "status": "started"}, stream)
    started = time.perf_counter()
    try:
        result = execute(create(path, digest=digest), case, environment_seed=ENVIRONMENT_SEED,
                         duration_s=episode_duration(case.kind))
        result = disclose_driving_quality(disclose_impact(result))
        margin = trajectory_margin(result.trajectory)["minimum_margin"]
        feedback = replace(result.feedback, safety=replace(result.feedback.safety, rss_margin=margin),
                           rss_contract=measurement_contract())
        first, last = (next(a["x"] for a in f["actors"] if a["actor_id"] == "ego")
                       for f in (result.trajectory[0], result.trajectory[-1]))
        row = dict(**identity, trajectory=result.trajectory, feedback=feedback.to_dict(),
                   progress_m=last - first, physical_executions=1, wall_s=time.perf_counter() - started)
        verify_execution(row, identity["scenario"], digest)
        verify_horizon(row["trajectory"], row["feedback"], case.kind)
        write_json(destination, row)
    except Exception as error:
        write_json(attempt, {**identity, "status": "failed", "error": repr(error)})
        raise
    attempt.unlink()
    return row


def collect_one(job):
    physical_record(*job)


def collect(cases, path, digest, directory, purpose, workers):
    jobs = [(path, digest, case, directory / f"{i:06d}.json.gz", purpose) for i, case in enumerate(cases)]
    pending = [j for j in jobs if not j[3].exists()]
    if workers == 1:
        for job in pending:
            collect_one(job)
    elif pending:
        prepare_processes()
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=initialize_worker) as pool:
            for _ in pool.map(collect_one, pending):
                pass
    return [j[3] for j in jobs]


def evidence(path, case, digest, purpose):
    row = read_json(path)
    verify_execution(row, asdict(case), digest)
    verify_horizon(row["trajectory"], row["feedback"], case.kind)
    if row["purpose"] != purpose:
        raise ValueError("Unexpected SAC physical execution purpose")
    return {**{key: row[key] for key in ("scenario", "feedback", "checkpoint_sha256")},
            "simulated_s": row["trajectory"][-1]["time_s"]}


def paid_random(kind, iteration, plan, checkpoint, digest):
    root = OUTPUT / kind / "reference"
    directory = root / "random/queries"
    cases = [Scenario(**s) for s in plan["candidates"][iteration - 1]]
    ids = {case.scenario_id: i for i, case in enumerate(cases)}

    def file(index):
        ordinal = cases[index].scenario_id.rsplit(":", 1)[-1]
        return root / "query_executions" / f"{digest}_{ordinal}.json.gz"

    def as_paid(row):
        return PaidExecution(QueryFeedback.from_dict(row["feedback"]), row["trajectory"])

    def pay(case):
        return as_paid(physical_record(checkpoint, digest, case, file(ids[case.scenario_id]), "query"))

    result_path = directory / f"result_{iteration}.json"
    if not result_path.is_file():
        spec = dict(method="random", checkpoint_sha256=digest, collision_target=COLLISION_TARGET,
                    query_limit=QUERY_LIMIT, history_fingerprints=None)
        ledger = CollisionStoppingLedger(cases, QUERY_LIMIT, pay, checkpoint_path=directory / f"ledger_{iteration}.json",
                                        specification=spec, paid_execution=lambda i: as_paid(read_json(file(i))),
                                        joint_feedback=True, allow_registration=False)
        result = run_isolated(random_reference_selector, dict(candidates=cases, initial_indices=plan["initial_indices"],
                                                              budget=QUERY_LIMIT), ledger)
        collisions = sum(r["feedback"]["collision"] for r in ledger.records)
        reason = stop_reason(collisions, len(ledger.records))
        if reason is None or collisions > COLLISION_TARGET:
            raise ValueError("Random reference exceeded its paid budget")
        ledger.finish()
        write_json(result_path, dict(specification=spec, status="complete", collisions=collisions,
                                    actual_queries=len(ledger.records), stop_reason=reason, result=compact_result(result)))
    return paid_reference_records(root, plan, iteration, digest)


def h0_records(kind, plan, digest):
    directory = OUTPUT / kind / "reference/history"
    return [evidence(directory / f"{i:06d}.json.gz", Scenario(**case), digest, "history")
            for i, case in enumerate(plan["history"])]


def source(name, rows):
    return replace(response_archive(name, rows, SUT_ID), lineage=SUT_ID)


def history_inputs(kind, version):
    position = VERSIONS.index(version)
    if position == 0:
        raise ValueError("Only released regression targets have inference histories")
    directory = OUTPUT / kind
    plan = read_json(directory / "reference/protocol.json")
    if plan != public_plan(kind, recorded=plan):
        raise ValueError("Registered SAC history geometry changed")
    registration = read_json(directory / "registration.json")
    checkpoints = registration["checkpoints"]
    history = [source("h0", h0_records(kind, plan, checkpoints["h0"]["sha256"]))]
    for i in range(1, position):
        paid = paid_reference_records(directory / "reference", plan, i, checkpoints[VERSIONS[i]]["sha256"])
        history.append(source(f"paid_policy_{i}", paid))
    return history


def training_folds(archive):
    if len(archive.scenarios) != 500:
        raise ValueError("SAC response learning requires 500 h0 executions")
    indices = np.random.default_rng(ENVIRONMENT_SEED).permutation(len(archive.scenarios))
    return [replace(source_subset(archive, group), source_id=f"h0_training_fold_{i}")
            for i, group in enumerate(np.split(indices, 2))]


def train_response(kind):
    history = history_inputs(kind, "R0")
    family, weights = replay_settings()
    if family != "joint":
        raise ValueError("SAC Stage 4 requires the registered joint response kernel")
    train_target(training_folds(history[0]), OUTPUT / kind / "models/target_kernel.pt", lambda_r=weights["lambda_r"])


def protected_parameters(plan):
    points = [s for k in FORMAL_SCENARIOS for s in suite_cases(k)]
    points.extend(c.scenario for c in (*COURSES, *DEVELOPMENT_COURSES, *ordinary_courses("development")))
    points.extend(Scenario(**s) for block in plan["selection"] for s in block)
    return {physical_coordinate(s) for s in points}


def ordinary_reservations(plan):
    return {physical_coordinate(Scenario(**row))
            for block in [plan["history"], *plan["candidates"]] for row in block}


def repair_chain(kind, device, workers):
    qualified_h0()
    directory = OUTPUT / kind
    plan_path = directory / "reference/protocol.json"
    recorded = read_json(plan_path) if plan_path.is_file() else None
    plan = freeze(plan_path, public_plan(kind, recorded=recorded))
    parent, state = CHECKPOINT, None
    digest = sha(parent)
    root_row = dict(path=parent.relative_to(ROOT).as_posix(), sha256=digest)
    cases = [Scenario(**s) for s in plan["history"]]
    collect(cases, parent, digest, directory / "reference/history", "history", workers)
    paid = h0_records(kind, plan, digest)
    excluded = protected_parameters(plan)
    ordinary_reserved = ordinary_reservations(plan)
    previous_failures, rounds = [], []
    qualifier = QUALIFICATION / SUT_ID / "qualification"
    for i, version in enumerate(VERSIONS[1:]):
        current = [Scenario(**r["scenario"]) for r in paid if r["feedback"]["collision"]]
        release_dir = directory / "reference" / VERSION_DIRECTORIES[version]
        if current:
            report = sac_repair.train_round(parent, state, repair_subset(current), repair_subset(previous_failures),
                                           [Scenario(**r) for r in plan["selection"][i]], excluded,
                                           ordinary_reserved, release_dir, device)
            reason = "eligible_development_improvement" if report["step"] else "parent_retained"
            qualifier = release_dir / "qualification"
        else:
            report = sac_repair.retain_without_failures(parent, state, qualifier, paid, release_dir)
            reason = "no_paid_failure"
        previous_failures.extend(current)
        rounds.append(dict(version=version, path=report["path"], sha256=report["checkpoint_sha256"],
                           parent_sha256=sha(parent), selected_step=report["step"],
                           checkpoint_changed=bool(report["step"]), actual_online_steps=report["actual_online_steps"],
                           reason=reason))
        parent, state, digest = ROOT / report["path"], report["continuation"], report["checkpoint_sha256"]
        if version != VERSIONS[-1]:
            paid = paid_random(kind, i + 1, plan, parent, digest)
    chain = freeze(directory / "reference/chain.json", dict(status="complete", rounds=rounds,
                                                           versions=1 + len(rounds)))
    freeze(directory / "registration.json", dict(
        candidates=[asdict(s) for s in suite_cases(kind)], initial_indices=initial_indices(SUITE_SIZE),
        checkpoints={"h0": root_row, **{r["version"]: dict(path=r["path"], sha256=r["sha256"]) for r in rounds}},
        environment_seed=ENVIRONMENT_SEED, duration_s=episode_duration(kind),
        chain_sha256=sha(directory / "reference/chain.json"), history_plan_sha256=sha(directory / "reference/protocol.json"),
        h0_bank=(PHYSICAL / kind / SUT_ID).relative_to(ROOT).as_posix()))
    return chain


def seal_suite(kind, version, workers):
    accepted = qualified_h0()
    directory = OUTPUT / kind
    registration = read_json(directory / "registration.json")
    chain_file = directory / "reference/chain.json"
    plan_path = directory / "reference/protocol.json"
    plan = read_json(plan_path)
    if (registration["chain_sha256"] != sha(chain_file)
            or registration["history_plan_sha256"] != sha(plan_path)
            or plan != public_plan(kind, recorded=plan)):
        raise ValueError("Registered SAC chain changed")
    chain = read_json(chain_file)
    cases = suite_cases(kind)
    if registration["candidates"] != [asdict(s) for s in cases]:
        raise ValueError("SAC registration differs from the original fixed suite")
    checkpoint, digest = CHECKPOINT, sha(CHECKPOINT)
    if version not in registration["checkpoints"]:
        raise ValueError("Cannot seal an unreleased SAC version")
    for row in chain["rounds"][:VERSIONS.index(version)]:
        report = sac_repair.check_round(directory / "reference" / VERSION_DIRECTORIES[row["version"]], checkpoint)
        checkpoint, digest = ROOT / report["path"], report["checkpoint_sha256"]
    if registration["checkpoints"][version] != dict(path=checkpoint.relative_to(ROOT).as_posix(), sha256=digest):
        raise ValueError("Registered SAC checkpoint differs from qualified parent chain")
    destination = directory / "truth" / VERSION_DIRECTORIES[version]
    bank, reuse_reason = reusable_h0(kind, cases, accepted) if version == "h0" else (None, "new_fixed_suite")
    seal = destination / "sealed.json"
    if seal.is_file():
        existing = read_json(seal)
        if existing["reused_physical_executions"] and bank is None:
            raise ValueError("A previously sealed h0 source failed its identity audit")
        if not existing["reused_physical_executions"]:
            bank, reuse_reason = None, existing["reuse_reason"]
            if any(not (destination / f"{i:06d}.json.gz").is_file() for i in range(len(cases))):
                raise ValueError("A sealed SAC native execution is missing")
    rows, simulated_seconds = [], []
    if bank is not None:
        for i in range(len(cases)):
            row = read_json(bank.execution_path(i))
            rows.append(row["feedback"])
            simulated_seconds.append(row["trajectory"][-1]["time_s"])
        fingerprint = bank.snapshot_fingerprint
    else:
        paths = collect(cases, checkpoint, digest, destination, "fixed_suite", workers)
        hasher = hashlib.sha256()
        for case, path in zip(cases, paths, strict=True):
            record = evidence(path, case, digest, "fixed_suite")
            rows.append(record["feedback"])
            simulated_seconds.append(record["simulated_s"])
            hasher.update(bytes.fromhex(sha(path)))
        fingerprint = hasher.hexdigest()
    freeze(seal, dict(
        kind=kind, version=version, checkpoint_sha256=digest, execution_sha256=fingerprint,
        collisions=sum(r["collision"] for r in rows), physical_execution_s=sum(r["execution_s"] for r in rows),
        reused_physical_executions=len(rows) if bank else 0, new_physical_executions=0 if bank else len(rows),
        reuse_reason=reuse_reason, simulated_seconds=simulated_seconds, feedback=rows))


def pilot(kind, device):
    """Time native history cases and one throwaway SAC warm-up/update on paid failure resets."""
    accepted = qualified_h0()
    directory = OUTPUT / kind
    plan_path = directory / "reference/protocol.json"
    recorded = read_json(plan_path) if plan_path.is_file() else None
    plan = freeze(plan_path, public_plan(kind, recorded=recorded))
    cases = [Scenario(**s) for s in plan["history"][:32]]
    digest = accepted["runtime_contract"]["checkpoint_sha256"]
    path = directory / "pilot.json"
    attempt = directory / "pilot_training_attempt.json"
    if path.exists():
        result = read_json(path)
        if result["device"] != device or result["checkpoint_sha256"] != digest:
            raise ValueError("SAC pilot already exists with a different setting")
        return result
    files = collect(cases, CHECKPOINT, digest, directory / "reference/history", "history", 1)
    failures, physical_wall_s = [], 0.
    for case, file in zip(cases, files, strict=True):
        row = read_json(file)
        if evidence(file, case, digest, "history")["feedback"]["collision"]:
            failures.append(case)
        physical_wall_s += row["wall_s"]
    result = dict(device=device, checkpoint_sha256=digest, history_executions=len(files),
                  history_failures=len(failures), physical_wall_s=physical_wall_s,
                  single_worker_mean_s=physical_wall_s / len(files),
                  per_scene_budget=dict(history=500, random_reference_max=2 * QUERY_LIMIT,
                                        suite_per_released_checkpoint=SUITE_SIZE, repair_rounds_max=3,
                                        optimizer_and_warmup_transitions_per_round=sac_repair.STEPS[-1],
                                        development_and_formal_episodes_per_round_max=(
                                            40 + 64 + len(sac_repair.STEPS) * (40 + 64 + 5 + 5) + 5)))
    if failures:
        # These weights and transitions belong solely to the wall-time estimate.
        with attempt.open("x", encoding="utf-8") as claim:
            claim.write('{"status":"started"}')
        env = sac_repair.ContinuousRepairEnv(failures, [], protected_parameters(plan), ordinary_reservations(plan))
        try:
            model, warmup = sac_repair.continue_sac(CHECKPOINT, env, device)
            initial = model._n_updates
            started = time.perf_counter()
            model.learn(total_timesteps=warmup, reset_num_timesteps=False, log_interval=None)
            warmed = time.perf_counter()
            update_steps = 256
            model.learn(total_timesteps=update_steps, reset_num_timesteps=False, log_interval=None)
            elapsed = time.perf_counter() - warmed
            if model._n_updates - initial != update_steps:
                raise ValueError("Pilot failed to measure the specified number of SAC updates")
            result["timing"] = dict(warmup_transitions=warmup, warmup_s=warmed - started,
                                    measured_updates=update_steps, optimizer_and_rollout_s=elapsed,
                                    projected_first_round_s=warmed - started +
                                    (sac_repair.STEPS[-1] - warmup) * elapsed / update_steps,
                                    projected_warm_parent_round_s=sac_repair.STEPS[-1] * elapsed / update_steps)
        finally:
            env.close()
    else:
        result["timing"] = None
    saved = freeze(path, result)
    attempt.unlink(missing_ok=True)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit-h0", "pilot", "chain", "suite", "model"))
    parser.add_argument("--kind", choices=FORMAL_SCENARIOS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--version", choices=VERSIONS, action="append")
    args = parser.parse_args()
    if args.workers < 1 or (args.version and args.stage != "suite"):
        parser.error("--workers must be positive and --version applies only to suite")
    initialize_worker()
    if args.stage == "audit-h0":
        bank, reason = reusable_h0(args.kind, suite_cases(args.kind), qualified_h0())
        print(json.dumps(dict(kind=args.kind, reusable=bool(bank), reason=reason,
                              fingerprint=bank.snapshot_fingerprint if bank else None)), flush=True)
        return
    directory = OUTPUT / args.kind
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / ".pipeline.lock"):
        if args.stage == "pilot":
            print(json.dumps(pilot(args.kind, args.device), indent=2), flush=True)
        elif args.stage == "chain":
            print(json.dumps(repair_chain(args.kind, args.device, args.workers), indent=2), flush=True)
        elif args.stage == "suite":
            registration = read_json(directory / "registration.json")
            for version in args.version or [v for v in VERSIONS if v in registration["checkpoints"]]:
                seal_suite(args.kind, version, args.workers)
        else:
            train_response(args.kind)


if __name__ == "__main__":
    main()
