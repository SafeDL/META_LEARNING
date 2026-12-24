"""Collect the revised target DQN's common paper suite after independent repair confirmation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from time import perf_counter

from controllers.highway.catalog import FORMAL_BY_ID
from controllers.highway.contracts import runtime_contract
from controllers.highway.learning import ACTION_INTERFACE, CHECKPOINT_ROOT
from experiments.comparisons.regression.dqn_learning import (
    REPAIRS,
    STUDY,
    retains_skills,
)
from experiments.comparisons.regression.execution import checkpoint_identity, execute_record
from experiments.comparisons.regression.fixed_inputs import (
    SUITE_SIZE,
    VERSION_DIRECTORIES,
    fixed_bank,
    reference_protocol_path,
)
from experiments.comparisons.regression.preflight import DQN_CHECKPOINTS
from experiments.executions import ExecutionBank, execution_contract
from experiments.formal_scenarios import FREE_BOUNDS
from experiments.parallel import COLLECTION_WORKERS, initialize_worker, prepare_processes
from experiments.protocol import ROOT
from experiments.qualification import verify_course_evidence
from experiments.source_registration import maintained_path
from experiments.storage import freeze, read_json

TARGET_BANKS = STUDY / "base/physical/target"
TARGET = "target_dqn"
REVISED = replace(FORMAL_BY_ID[TARGET], training_run="target_dqn_continual")


def confirmed_training_root():
    base = STUDY / "base"
    checkpoint = base / "selected/policy.zip"
    identity = checkpoint_identity(checkpoint)
    report = read_json(base / "confirmation.json")
    if (not report["passed"] or report["selected_sha256"] != identity
            or report["capability"]["courses"] != verify_course_evidence(base / "qualification")["courses"]):
        raise ValueError("The new base requires independent driving and capability confirmation")
    directory = REPAIRS / "cut_in_onset/reference/prepared_policy"
    path = directory / "confirmation.json"
    if path.is_file() and (directory / "acceptance.json").exists():
        confirmed = read_json(path)
        selected = read_json(directory / "selection.json")
        skills = read_json(directory / "acceptance.json")
        if (skills["passed"] and skills["parent_sha256"] == identity
                and skills["selected_sha256"] == confirmed["selected_sha256"]
                and retains_skills(skills["before"], skills["after"])
                and confirmed["parent_sha256"] == identity and confirmed["passed"] and selected["step"]
                and selected["parent_sha256"] == identity and selected["published_sha256"] ==
                confirmed["selected_sha256"] == checkpoint_identity(directory / "selected/policy.zip")
                and confirmed["capability"]["courses"] == verify_course_evidence(
                    directory / "qualification")["courses"]):
            return REPAIRS
    raise ValueError("No paid repair from the new base has passed independent confirmation")


def admission():
    confirmed_training_root()
    return STUDY / "base/selected/policy.zip"


def register_candidate():
    training_root = confirmed_training_root()
    checkpoint = STUDY / "base/selected/policy.zip"
    identity = checkpoint_identity(checkpoint)
    candidate_dir = CHECKPOINT_ROOT / REVISED.training_run
    candidate_dir.mkdir(exist_ok=True)
    candidate = candidate_dir / "best.zip"
    if not candidate.exists():
        candidate.hardlink_to(checkpoint)
    if checkpoint_identity(candidate) != identity:
        raise ValueError("Revised registered controller and confirmed base differ")
    base = STUDY / "base"
    selection = read_json(base / "selection.json")
    parent = DQN_CHECKPOINTS["parent"]
    capability = read_json(base / "confirmation.json")["capability"]
    protocol = REPAIRS / "protocol.json"
    training_path = training_root.relative_to(ROOT).as_posix()
    if protocol.exists():
        archived_path = read_json(protocol)["training_root"]
        if maintained_path(archived_path) != training_path:
            raise ValueError("Registered DQN training location changed")
        training_path = archived_path
    freeze(protocol, {"training_root": training_path, "parent_sha256": identity,
                      "ancestor_sha256": checkpoint_identity(parent)})
    freeze(base / "qualification/qualification.json", {
        "sut_id": TARGET, "parameters": REVISED.parameters, "training_seed": REVISED.training_seed,
        "runtime_contract": runtime_contract(REVISED), **capability})
    return freeze(candidate_dir / "training.json", {
        "sut_id": TARGET, "training_seed": REVISED.training_seed, "object": asdict(REVISED),
        "status": "qualified", "configuration": {"action_interface": ACTION_INTERFACE,
        "algorithm": "DQN with successful parent demonstrations", "protocol": "experiments/comparisons/regression/dqn_learning.py"},
        "initial_checkpoint": {"path": parent.relative_to(ROOT).as_posix(), "sha256": checkpoint_identity(parent)},
        "actual_timesteps": selection["actual_online_steps"], "selected_step": selection["step"],
        "checkpoint_sha256": identity, "selection": (base / "selection.json").relative_to(ROOT).as_posix(),
        "qualification": capability})


def execute_target(job):
    checkpoint, scene, file, ordinal = job
    row = execute_record(checkpoint, scene, file, purpose="target_bank", public_interface=True,
                         policy="dqn", bank_call=ordinal)
    return row["feedback"]["execution_s"], row["wall_s"]


def collect_target(kind, workers):
    checkpoint = admission()
    original = fixed_bank(kind, "dqn")
    identity = checkpoint_identity(checkpoint)
    candidate = CHECKPOINT_ROOT / REVISED.training_run / "best.zip"
    if checkpoint_identity(candidate) != identity:
        raise ValueError("Revised registered controller and confirmed base differ")
    root = TARGET_BANKS / kind / TARGET
    if len(original.candidates) != SUITE_SIZE:
        raise ValueError("Revised suite size differs from PPO")
    contract = execution_contract(REVISED, kind=kind)
    spec = {"format": "collision-execution-bank", "sut_id": TARGET, "contract": contract,
            "scenarios": [asdict(s) for s in original.candidates], "environment_seed": 81001,
            "qualification": (STUDY / "base/qualification/qualification.json").relative_to(ROOT).as_posix()}
    if (root / "manifest.json").exists():
        bank = ExecutionBank(root)
        if any(bank.manifest[key] != value for key, value in spec.items()):
            raise ValueError("Native DQN bank no longer matches its registration")
        return audit_target(bank)
    freeze(root / "protocol.json", {
        "checkpoint_sha256": identity, "coordinates": [asdict(s) for s in original.candidates],
    })
    jobs = [(candidate, scene, root / "executions" / f"{i:06d}.json.gz", i + 1)
            for i, scene in enumerate(original.candidates)]
    prepare_processes()
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker) as pool:
        costs = list(pool.map(execute_target, jobs, chunksize=8))
    if any((root / "executions").glob("*.attempt.json")):
        raise ValueError("The bank still contains unfinished native executions")
    freeze(root / "manifest.json", {**spec, "status": "complete", "candidate_count": len(costs),
           "successful_calls": len(costs), "attempted_calls": len(costs), "failed_or_interrupted_calls": 0,
           "last_collection_wall_s": perf_counter() - started, "physical_execution_s": sum(s for s, _ in costs),
           "total_successful_call_wall_s": sum(w for _, w in costs)})
    return audit_target(ExecutionBank(root))


def audit_target(bank):
    from experiments.audit_transfer_targets import audit_bank

    path = bank.root / "quality.json"
    digest = bank.snapshot_fingerprint
    if path.exists():
        if read_json(path)["bank_sha256"] != digest:
            raise ValueError("Target quality evidence belongs to a different physical bank")
    else:
        freeze(path, {"bank_sha256": digest, **audit_bank(bank)})
    return bank


def prepare_regression(kind, *, through=None):
    from experiments.comparisons.regression.audit import verify_execution
    from experiments.comparisons.regression.dqn_learning import certify_continuation
    from experiments.comparisons.regression.execution import response_archive
    from experiments.comparisons.regression.fixed_inputs import (
        AUC_WINDOW,
        METHODS,
        NEW_WINDOW,
        VERSIONS,
        initial_indices,
        paid_reference_records,
        reference_root,
        scene_root,
    )
    from experiments.comparisons.regression.preflight import DQN_CONTINUAL
    from experiments.comparisons.regression.protocol import repair_subset
    from experiments.protocol import episode_duration
    from experiments.schema import Scenario

    parent = admission()
    root = reference_root(kind, DQN_CONTINUAL)
    protocol = read_json(reference_protocol_path(kind))
    chain = None
    versions = VERSIONS[1:VERSIONS.index(through) + 1] if through else VERSIONS[1:]
    if through is None:
        chain = read_json(root / "chain.json")
        if chain["status"] != "complete" or [r["version"] for r in chain["rounds"]] != list(versions):
            raise ValueError("Four qualified DQN repair releases are required for this scene")
    bank = ExecutionBank(TARGET_BANKS / kind / TARGET)
    if (bank.manifest["contract"] != execution_contract(REVISED, kind=kind)
            or bank.candidates != fixed_bank(kind, "dqn").candidates):
        raise ValueError("Regression requires the same DQN bank and ordered coordinates as E01")
    archives = []
    for name, digest in (("ancestor", checkpoint_identity(DQN_CHECKPOINTS["parent"])),
                         ("parent", checkpoint_identity(parent))):
        records = []
        for i, scene in enumerate(protocol["history"]):
            row = read_json(root / "history" / name / f"{i:04d}.json.gz")
            verify_execution(row, scene, digest)
            if row["purpose"] != "history":
                raise ValueError("DQN sources require paid historical executions")
            records.append(row)
        archives.append(response_archive(name, records, "dqn"))
    failures = [s for s, hit in zip(archives[-1].scenarios, archives[-1].collision, strict=True) if hit]
    current, historical = repair_subset(failures), []
    models, paid, repairs = {"h0": parent}, [], []
    for i, version in enumerate(versions):
        folder = root / VERSION_DIRECTORIES[version]
        selection = read_json(folder / "selection.json")
        spec = read_json(folder / "protocol.json")
        if (spec["current"] != [asdict(s) for s in current]
                or spec["historical"] != [asdict(s) for s in historical]
                or spec["parent_sha256"] != checkpoint_identity(parent)):
            raise ValueError("Repair did not use the preceding policy and its paid failure feedback")
        if selection["step"]:
            parent = folder / "selected/policy.zip"
            certify_continuation(parent.parent)
        identity = checkpoint_identity(parent)
        release = read_json(folder / ("confirmation.json" if i == 0 else "release.json"))
        if (identity != release["selected_sha256"] or identity != selection["published_sha256"]
                or (chain and identity != chain["rounds"][i]["sha256"])):
            raise ValueError("The released policy differs from the development selection")
        capability = verify_course_evidence(folder / "qualification")
        if capability["courses"] != release["capability"]["courses"]:
            raise ValueError("Released driving evidence differs from the official qualification")
        models[version] = parent
        repairs.append({"checkpoint_sha256": identity, "wall_s": selection["elapsed_s"],
                        "actual_environment_steps": selection["actual_online_steps"], "selected_step": selection["step"],
                        "qualification_executions": len(capability["courses"])})
        if i + 1 < len(versions):
            query_root = root
            if chain:
                query_root = ROOT / maintained_path(chain["rounds"][i]["query_root"])
            records = paid_reference_records(query_root, protocol, i + 1, identity)
            paid.append(records)
            historical = repair_subset(failures)
            current = [Scenario(**r["scenario"]) for r in records if r["feedback"]["collision"]]
            failures.extend(current)
    registration = {
        "candidates": [asdict(s) for s in bank.candidates], "h0_bank": str(bank.root.relative_to(ROOT)),
        "bank_sha256": bank.snapshot_fingerprint, "environment_seed": bank.manifest["environment_seed"],
        "duration_s": episode_duration(kind), "initial_indices": initial_indices(SUITE_SIZE),
        "methods": list(METHODS), "auc_window": AUC_WINDOW, "new_window": NEW_WINDOW, "repairs": repairs,
        "checkpoints": {v: {"path": str(p.relative_to(ROOT)), "sha256": checkpoint_identity(p)}
                        for v, p in models.items()}}
    if through:
        return bank, archives, models, paid, registration
    freeze(scene_root(kind, DQN_CONTINUAL) / "registration.json", registration)
    return bank, archives, models, paid


def version_suite(kind, version, workers, *, methods=()):
    from experiments.comparisons.regression.execution import response_archive
    from experiments.comparisons.regression.fixed_inputs import version_directory
    from experiments.comparisons.regression.fixed_replay import replay_job, truth_rows
    from experiments.comparisons.regression.preflight import DQN_CONTINUAL
    from experiments.comparisons.regression.run_fixed import collect_all

    bank, history, models, paid, registration = prepare_regression(kind, through=version)
    truth = version_directory(kind, "truth", version, DQN_CONTINUAL)
    if not methods:
        jobs = [(models[version], s, truth / f"{i:06d}.json.gz", "fixed_suite", DQN_CONTINUAL)
                for i, s in enumerate(bank.candidates)]
        collect_all(jobs, workers, f"{kind} {version}")
        return truth_rows(kind, version, bank, registration, DQN_CONTINUAL)
    sealed = read_json(truth / "sealed.json")
    if sealed["checkpoint_sha256"] != registration["checkpoints"][version]["sha256"]:
        raise ValueError("Paid replay requires the sealed responses of this exact qualified release")
    history.extend(response_archive(f"paid_policy_{i}", rows, "dqn") for i, rows in enumerate(paid, 1))
    jobs = [(kind, version, method, bank.candidates, registration["initial_indices"],
             [] if method == "birchler" else history, DQN_CONTINUAL)
            for method in methods]
    prepare_processes()
    with ProcessPoolExecutor(max_workers=min(len(jobs), workers), initializer=initialize_worker) as pool:
        for result in pool.map(replay_job, jobs):
            print("replay complete", *result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "collect", "suite", "replay"))
    parser.add_argument("--version", choices=("R0", "R1", "R2", "R3"))
    parser.add_argument("--rankers", nargs="+", choices=("detour", "birchler", "sdc_scissor", "spectre"))
    parser.add_argument("--scene", choices=FREE_BOUNDS)
    parser.add_argument("--workers", type=int, default=COLLECTION_WORKERS)
    args = parser.parse_args()
    if args.stage == "register":
        register_candidate()
    else:
        initialize_worker()
        for kind in ([args.scene] if args.scene else FREE_BOUNDS):
            if args.stage in ("suite", "replay"):
                if not args.version or (args.stage == "replay" and (not args.rankers or args.version == "R3")):
                    parser.error("A suite needs a release; replay needs rankers and one of R0–R2")
                version_suite(kind, args.version, args.workers, methods=args.rankers if args.stage == "replay" else ())
            else:
                collect_target(kind, args.workers)
