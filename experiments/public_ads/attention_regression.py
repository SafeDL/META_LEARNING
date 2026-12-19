"""Build and audit the public Social Attention DDQN fixed-suite repair chain."""

import argparse
from dataclasses import asdict, replace
from functools import lru_cache
from math import prod

from controllers.highway.public_agents import CHECKPOINTS, runtime_contract
from experiments.formal_scenarios import FREE_BOUNDS, coordinate_stream, development_coordinates
from experiments.joint_likelihood.highway import bank_for, registered_discovery
from experiments.parallel import initialize_worker
from experiments.protocol import ROOT, episode_duration
from experiments.public_ads.attention_repair import train_round
from experiments.public_ads.checks import adapted_interface
from experiments.public_ads.collect import OUTPUT as PUBLIC
from experiments.public_ads.qualify import (
    capabilities,
    development_scenes,
    drive,
    verification_source,
)
from experiments.qualification import verify_course_evidence
from experiments.regression.audit import verify_execution
from experiments.regression.dqn_learning import STUDY, used_coordinates
from experiments.regression.execution import ATTENTION, checkpoint_identity
from experiments.regression.fixed_inputs import (
    SUITE_SIZE,
    VERSION_DIRECTORIES,
    VERSIONS,
    initial_indices,
    methods_for,
    output_root,
    paid_reference_records,
    reference_protocol_path,
    scene_root,
    version_directory,
)
from experiments.regression.fixed_replay import truth_rows
from experiments.regression.preflight import RUN_ROOT
from experiments.regression.protocol import (
    QUERY_LIMIT,
    numeric_coordinate,
    repair_subset,
    sample_block,
)
from experiments.regression.queries import query_reference_round
from experiments.regression.run_fixed import collect_all
from experiments.scenarios import FORMAL_SCENARIOS
from experiments.schema import Scenario
from experiments.source_registration import source_contract_matches, specification_matches
from experiments.storage import freeze, read_json
from experiments.storage import sha256_file as sha
from simulator.highway.repair_env import physical_coordinate

OUTPUT = output_root(ATTENTION)
H0 = CHECKPOINTS / ATTENTION / "policy.pt"
METHODS = methods_for(ATTENTION)
SEED = 81001
HISTORY_SEED, REFERENCE_SEED, SELECTION_SEED = 75301, 75303, 75307
SELECTION_SIZE = 64


def preflight():
    source = PUBLIC / "qualification" / ATTENTION / "acceptance.json"
    frozen = read_json(source)
    directory = OUTPUT / "qualification"
    path = directory / "preflight.json"
    contract = runtime_contract(ATTENTION)
    if not specification_matches(frozen["runtime_contract"], contract):
        raise ValueError("Regression requires the original admitted attention deployment")
    spec = dict(runtime_contract=contract, verification_source=verification_source(),
                original_acceptance_sha256=sha(source))
    if path.exists():
        proof = read_json(path)
        evidence = verify_course_evidence(directory / VERSION_DIRECTORIES["h0"])
        previous = proof["specification"]
        recorded_sources = {f"experiments/{name}": digest
                            for name, digest in previous["verification_source"].items()}
        current_sources = {f"experiments/{name}": digest
                           for name, digest in spec["verification_source"].items()}
        if (previous["original_acceptance_sha256"] != spec["original_acceptance_sha256"]
                or not specification_matches(previous["runtime_contract"], contract)
                or not source_contract_matches(recorded_sources, current_sources)
                or not evidence["qualified"] or proof["courses"] != evidence["courses"]):
            raise ValueError("Current attention qualification differs from its regression receipt")
        return proof
    interface = adapted_interface(ATTENTION)
    qualified = capabilities(ATTENTION, directory / VERSION_DIRECTORIES["h0"])
    if not qualified["qualified"] or qualified["courses"] != frozen["courses"]:
        raise ValueError("Current attention h0 failed to reproduce its five admitted driving courses")
    development = []
    for scene, duration, _ in development_scenes():
        recorded = next(row for row in frozen["development_replays"] if row["scenario_id"] == scene.scenario_id)
        native_path = ROOT / recorded["trajectory"]
        if sha(native_path) != recorded["trajectory_sha256"]:
            raise ValueError("Sealed verification trajectory changed")
        native = read_json(native_path)
        current = drive(ATTENTION, scene, SEED, duration)
        if any(value != native[key] for key, value in current.items()):
            raise ValueError("Current attention policy did not reproduce its native development trajectory")
        development.append(recorded["trajectory_sha256"])
    return freeze(path, {**qualified, "specification": spec, "interface": interface,
                         "development_trajectory_hashes": development, "physical_executions": 14})


@lru_cache(maxsize=4)
def admitted_bank(kind):
    bank = bank_for(kind, ATTENTION)
    specification = registered_discovery(kind, ATTENTION)["specification"]
    if (specification["target"], specification["scene"], specification["bank"]) != (
        ATTENTION, kind, bank.snapshot_fingerprint
    ):
        raise ValueError(f"Attention fixed suite differs from the sealed native bank for {kind}")
    return bank


def excluded_coordinates(kind, *, include_unpaid=True):
    paths = {reference_protocol_path(kind)}
    paths.update(STUDY.glob("**/coordinates.json"))
    paths.update(STUDY.glob(f"**/{kind}/reference/**/protocol.json"))
    used = used_coordinates(kind)
    if not include_unpaid:
        ancestor = read_json(reference_protocol_path(kind))
        # used_coordinates also reserves two earlier diagnostic cohorts. Keep
        # them while releasing the unexecuted reference-candidate coordinates.
        used.difference_update(numeric_coordinate(Scenario(**r)) for b in ancestor["candidates"] for r in b)
        used.update(development_coordinates(kind))
        for split in ("history", "target"):
            used.update(tuple(r["independent"][n] for n in FREE_BOUNDS[kind]) for r in coordinate_stream(kind, split))
        paid_paths = [*RUN_ROOT.glob(f"**/{kind}/**/ledger_*.json"), *STUDY.glob(f"**/{kind}/**/ledger_*.json")]
        for path in paid_paths:
            ledger = read_json(path)
            pool = ledger["specification"]["candidates"]
            for row in ledger["query_ledger"]:
                used.add(numeric_coordinate(Scenario(**pool[row["index"]])))

    def walk(value):
        if isinstance(value, list):
            for entry in value:
                walk(entry)
        elif isinstance(value, dict):
            if value.get("kind") == kind and set(FREE_BOUNDS[kind]) <= set(value.get("parameters", {})):
                used.add(numeric_coordinate(Scenario(
                    value["scenario_id"], kind, value["parameters"], value.get("categories", {})
                )))
            else:
                for key, entry in value.items():
                    if include_unpaid or key != "candidates":
                        walk(entry)

    for path in sorted(paths):
        if path.exists():
            walk(read_json(path))
    return used


def protocol(kind, bank, device):
    used = excluded_coordinates(kind)
    grid_size = prod(hi - lo + 1 for lo, hi in FREE_BOUNDS[kind].values())
    full_reservation = grid_size - len(used) >= 500 + 3 * SUITE_SIZE + 4 * SELECTION_SIZE
    if not full_reservation:
        used = excluded_coordinates(kind, include_unpaid=False)
    used.update(numeric_coordinate(s) for s in bank.candidates)
    pool_size = min(SUITE_SIZE, ((grid_size - len(used) - 500 - 4 * SELECTION_SIZE) // 6) * 2)
    if pool_size < QUERY_LIMIT:
        raise ValueError("Clean coordinate grid cannot supply the registered reference-query budget")
    history = sample_block(kind, 500, HISTORY_SEED, used, "attention_history")
    candidates = [sample_block(kind, pool_size, REFERENCE_SEED + i * 100, used, f"attention_reference_{i}")
                  for i in range(3)]
    selection = [sample_block(kind, SELECTION_SIZE, SELECTION_SEED + i * 100, used, f"attention_development_{i}")
                 for i in range(4)]
    # Existing selected records use an ordinal in their filename. Allocate a
    # globally unique ordinal even when a round carries forward its parent.
    candidates = [[replace(s, scenario_id=f"regression:{kind}:attention_reference:{j + i * pool_size:04d}")
                   for j, s in enumerate(block)] for i, block in enumerate(candidates)]
    return freeze(scene_root(kind, ATTENTION) / "reference/protocol.json", dict(
        history=[asdict(s) for s in history], candidates=[[asdict(s) for s in b] for b in candidates],
        selection=[[asdict(s) for s in b] for b in selection],
        initial_indices=initial_indices(pool_size), environment_seed=SEED, duration_s=episode_duration(kind),
        bank_sha256=bank.snapshot_fingerprint, h0_sha256=checkpoint_identity(H0), training_device=device,
        history_seed=HISTORY_SEED, reference_seeds=[REFERENCE_SEED + i * 100 for i in range(3)],
        selection_seeds=[SELECTION_SEED + i * 100 for i in range(4)],
        response_training=dict(fold_seed=SEED, folds=[250, 250], inference_sources=1),
    ))


def reference_history(kind, plan, workers):
    root = scene_root(kind, ATTENTION) / "reference/history"
    jobs = [(H0, Scenario(**scene), root / f"{i:04d}.json.gz", "history", ATTENTION)
            for i, scene in enumerate(plan["history"])]
    if any(not job[2].exists() for job in jobs):
        collect_all(jobs, workers, f"{kind} attention h0 history")
    rows = []
    for checkpoint, scene, path, _, _ in jobs:
        record = read_json(path)
        verify_execution(record, asdict(scene), plan["h0_sha256"])
        if record["purpose"] != "history":
            raise ValueError("Initial attention source needs measured history")
        rows.append(record)
    return rows


def repair_chain(kind, bank, plan, history):
    root = scene_root(kind, ATTENTION) / "reference"
    outside = [Scenario(**s) for block in (plan["history"], *plan["candidates"], *plan["selection"])
               for s in block]
    coordinates = {numeric_coordinate(s) for s in outside}
    if (len(coordinates) != len(outside) or
            coordinates.intersection(excluded_coordinates(kind, include_unpaid=False))):
        raise ValueError("Public repair registration overlaps existing or reserved coordinates")
    excluded = {(s.kind, physical_coordinate(s)) for s in bank.candidates}
    excluded.update((s["kind"], physical_coordinate(Scenario(**s))) for b in plan["selection"] for s in b)
    parent = H0
    prior = [Scenario(**r["scenario"]) for r in history if r["feedback"]["collision"]]
    current, historical = repair_subset(prior), []
    rounds, records = [], []
    for i, version in enumerate(VERSIONS[1:]):
        if not current:
            break
        directory = root / VERSION_DIRECTORIES[version]
        parent_sha = checkpoint_identity(parent)
        selection = [Scenario(**r) for r in plan["selection"][i]]
        report = train_round(parent, current, historical, selection, excluded, directory,
                             device=plan["training_device"])
        if report["step"]:
            parent = directory / "policy.pt"
        evidence = verify_course_evidence(directory / "qualification")
        training = read_json(directory / "training_protocol.json")
        if (evidence["courses"] != report["qualification"]["courses"] or not evidence["qualified"]
                or training["parent_sha256"] != parent_sha
                or report["checkpoint_sha256"] != checkpoint_identity(parent)
                or report["actual_online_steps"] != sum(sum(e["transitions"].values()) for e in report["curriculum"])):
            raise ValueError("Attention release failed its lineage, step or capability audit")
        rounds.append(dict(version=version, selected_step=report["step"], parent_sha256=parent_sha,
                           path=parent.relative_to(ROOT).as_posix(), sha256=report["checkpoint_sha256"],
                           reason="eligible_development_improvement" if report["step"] else "parent_retained",
                           training_wall_s=report["elapsed_s"], online_steps=report["actual_online_steps"],
                           capabilities=evidence["courses"], demonstration_episodes=len(report["demonstrations"]),
                           selection_executions=len(selection) * (1 + len(report["candidates"])),
                           driving_course_executions=40 * (1 + len(report["candidates"]))
                           + 5 * (1 + len(report["candidates"]) + sum("formal" in r for r in report["candidates"]))))
        print(kind, version, rounds[-1]["reason"], flush=True)
        if i < 3:
            pool = [Scenario(**r) for r in plan["candidates"][i]]
            query_reference_round(pool, plan["initial_indices"], parent, root / "random/queries",
                                  iteration=i + 1, execution_root=root, policy=ATTENTION)
            paid = paid_reference_records(root, plan, i + 1, rounds[-1]["sha256"])
            records.append(paid)
            historical = repair_subset(prior)
            current = [Scenario(**r["scenario"]) for r in paid if r["feedback"]["collision"]]
            prior.extend(current)
    freeze(root / "chain.json", dict(status="complete" if len(rounds) == 4 else "no_paid_failure",
                                     rounds=rounds, last_version=rounds[-1]["version"] if rounds else "h0"))
    return rounds, records


def collect_released_suite(kind, version, workers):
    """Collect this frozen version while the reference chain trains later ones."""
    bank = admitted_bank(kind)
    parent = H0
    for row in VERSIONS[1:VERSIONS.index(version) + 1]:
        directory = scene_root(kind, ATTENTION) / "reference" / row
        training = read_json(directory / "training_protocol.json")
        report = read_json(directory / "training.json")
        capability = verify_course_evidence(directory / "qualification")
        if (training["parent_sha256"] != checkpoint_identity(parent)
                or not capability["qualified"] or capability["courses"] != report["qualification"]["courses"]):
            raise ValueError("Only a qualified version in the registered lineage can enter the suite")
        if report["step"]:
            parent = directory / "policy.pt"
        if checkpoint_identity(parent) != report["checkpoint_sha256"]:
            raise ValueError("Released attention checkpoint differs from its qualification")
    destination = version_directory(kind, "truth", version, ATTENTION)
    jobs = [(parent, scene, destination / f"{i:06d}.json.gz", "fixed_suite", ATTENTION)
            for i, scene in enumerate(bank.candidates)]
    pending = [job for job in jobs if not job[2].exists()]
    if pending:
        collect_all(pending, workers, f"{kind} attention {version} fixed suite")


def run_scene(kind, workers, device, *, history_only=False):
    initialize_worker()
    if not (OUTPUT / "qualification/preflight.json").exists():
        raise ValueError("Run the attention regression preflight before starting scene workers")
    preflight()
    bank = admitted_bank(kind)
    plan = protocol(kind, bank, device)
    original = reference_history(kind, plan, workers)
    if history_only:
        return
    rounds, reference = repair_chain(kind, bank, plan, original)
    root = scene_root(kind, ATTENTION)
    collisions = registered_discovery(kind, ATTENTION)["metrics"]["candidate_collisions"]
    registration = freeze(root / "registration.json", dict(
        candidates=[asdict(s) for s in bank.candidates], bank_sha256=bank.snapshot_fingerprint,
        initial_indices=initial_indices(SUITE_SIZE), h0_collisions=collisions,
        environment_seed=SEED, duration_s=episode_duration(kind), methods=METHODS,
        checkpoints={row["version"]: {"path": row["path"], "sha256": row["sha256"]} for row in (
            {"version": "h0", "path": H0.relative_to(ROOT).as_posix(), "sha256": plan["h0_sha256"]}, *rounds
        )},
    ))
    for version in registration["checkpoints"]:
        if version != "h0":
            collect_released_suite(kind, version, workers)
        truth_rows(kind, version, bank, registration, ATTENTION)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "history", "scene", "suite"))
    parser.add_argument("--kind", choices=FORMAL_SCENARIOS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--version", choices=VERSIONS[1:], action="append")
    args = parser.parse_args()
    if args.stage == "preflight":
        initialize_worker()
        preflight()
    elif not args.kind:
        parser.error("The history, scene and suite stages require --kind")
    elif args.stage == "suite":
        if not args.version:
            parser.error("The suite stage requires a released --version")
        initialize_worker()
        preflight()
        for version in args.version:
            collect_released_suite(args.kind, version, args.workers)
    else:
        run_scene(args.kind, args.workers, args.device, history_only=args.stage == "history")


if __name__ == "__main__":
    main()
