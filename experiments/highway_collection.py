"""Native HighwayEnv banks on directly sampled, registered coordinates."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from controllers.highway.catalog import FORMAL_HISTORY_SUTS, FORMAL_SUTS, FORMAL_TARGET_SUTS
from controllers.highway.contracts import runtime_contract
from controllers.highway.factory import create
from driving_envs.highway.timing import timing_contract
from testing_methods.common.response import archive_fingerprints

from .executions import ExecutionBank, collect_bank, execution_contract, require_qualified
from .formal_scenarios import (
    HISTORY_COUNTS,
    TARGET_COUNT,
    domain_contract,
    prepare_candidates,
    verify_candidates,
)
from .highway_development import verify_development
from .historical_responses import response_from_bank, save_verified
from .history import load_training_archives
from .prediction_metrics import CHECKPOINTS, FEEDBACK_COUNT
from .parallel import COLLECTION_WORKERS
from .protocol import ROOT
from .qualification import COURSES, QUALIFICATION_ROOT, qualify, replay_courses
from .scenarios import DOMAINS, FORMAL_SCENARIOS
from .source_registration import source_contract_matches
from .storage import freeze, load_archive, read_json, write_json

OUTPUT = ROOT / "results/k_shot_adaptation"
RUN_SCENARIOS = FORMAL_SCENARIOS
SEEDS = (11,)
PREDICTION_METHODS = ("target_only", "pooled_history", "full")
ACTIVE_EXPERIMENTS = ("prediction",)
BUDGET_METHODS = ("full", "target_only", "random", "av_bo_rf_ei", "samota", "scenario_fuzz")
HISTORY_VIEW_LIMIT = 512


def scenarios_for(root):
    path = Path(root) / "protocol.json"
    return tuple(read_json(path)["scenarios"]) if path.exists() else RUN_SCENARIOS


def register(root=OUTPUT):
    root = Path(root)
    path = root / "protocol.json"
    contract = {
        "format": "native-history-transfer-direct",
        "timing": timing_contract(),
        "history": [asdict(s) for s in FORMAL_HISTORY_SUTS],
        "targets": [asdict(s) for s in FORMAL_TARGET_SUTS],
        "scenarios": list(RUN_SCENARIOS),
        "domains": {k: DOMAINS[k].to_dict() for k in RUN_SCENARIOS},
        "parameter_domain": domain_contract(),
        "history_counts_per_ads": {k: HISTORY_COUNTS[k] for k in RUN_SCENARIOS},
        "target_count_per_task": TARGET_COUNT,
        "base_physical_executions": 8
        * sum(HISTORY_COUNTS[k] + TARGET_COUNT for k in RUN_SCENARIOS),
        "domain_validation_training_qualification_render_executions": "separately metered",
        "feedback_seeds": SEEDS,
        "k_shot": {
            "checkpoints": CHECKPOINTS,
            "query_count": FEEDBACK_COUNT,
            "evaluation_count": TARGET_COUNT - FEEDBACK_COUNT,
            "methods": PREDICTION_METHODS,
        },
        "active_experiments": list(ACTIVE_EXPERIMENTS),
        "historical_posterior_records_per_source": HISTORY_VIEW_LIMIT,
        "deferred_experiments": ["budget", "controls", "accumulation"],
        "target_selection": "existing previously observed target configurations; frozen before new K-shot",
        "reuse_old_execution_banks": False,
    }
    if path.exists():
        saved = read_json(path)
        registered = saved["parameter_domain"]["implementation"]
        implementation = contract["parameter_domain"]["implementation"]
        if not source_contract_matches(registered, implementation):
            raise ValueError(f"Registered domain implementation changed: {path}")
        contract["parameter_domain"]["implementation"] = registered
    return freeze(path, contract)



def readiness(root=OUTPUT):
    register(root)
    rows = []
    for sut in FORMAL_SUTS:
        try:
            evidence = require_qualified(sut)
            rows.append({"sut_id": sut.sut_id, "ready": True, "evidence": evidence})
        except (FileNotFoundError, ValueError) as error:
            rows.append({"sut_id": sut.sut_id, "ready": False, "reason": str(error)})
    reasons = []
    domain_ready = False
    try:
        verify_development()
        domain_ready = True
    except (FileNotFoundError, ValueError) as error:
        reasons.append(str(error))
    try:
        registered_populations(root)
        candidates_ready = True
    except (FileNotFoundError, ValueError) as error:
        candidates_ready = False
        reasons.append(str(error))
    ads_ready = all(r["ready"] for r in rows)
    if not ads_ready:
        reasons.append("Some ADS capability identities do not match")
    report = {
        "scope": "Native HighwayEnv collection prerequisites",
        "ready": ads_ready and domain_ready and candidates_ready,
        "ads_ready": ads_ready,
        "systems": rows,
        "collection": {
            "ready": ads_ready and domain_ready and candidates_ready,
            "domain_ready": domain_ready,
            "candidates_ready": candidates_ready,
            "reasons": reasons,
        },
    }
    write_json(Path(root) / "qualification/readiness.json", report)
    return report


def qualify_systems(root=OUTPUT):
    register(root)
    rows = []
    for sut in FORMAL_SUTS:
        try:

            def policy_factory(sut=sut):
                return create(sut.sut_id)

            contract = runtime_contract(sut)
            report = {
                "sut_id": sut.sut_id,
                "parameters": sut.parameters,
                "runtime_contract": contract,
                **qualify(policy_factory, save_root=QUALIFICATION_ROOT / sut.sut_id),
            }
            write_json(QUALIFICATION_ROOT / sut.sut_id / "qualification.json", report)
            rows.append({"sut_id": sut.sut_id, "qualified": report["qualified"]})
        except (FileNotFoundError, ValueError) as error:
            rows.append({"sut_id": sut.sut_id, "qualified": False, "reason": str(error)})
        print(rows[-1], flush=True)
    write_json(Path(root) / "qualification/capability_checks.json", rows)
    return readiness(root)


def replay_capabilities(root=OUTPUT):
    register(root)
    rows = []
    for sut in FORMAL_SUTS:
        directory = QUALIFICATION_ROOT / sut.sut_id
        saved = read_json(directory / "qualification.json")
        if not saved["qualified"] or saved["runtime_contract"] != runtime_contract(sut):
            raise ValueError(f"Cannot reuse changed ADS capability evidence: {sut.sut_id}")
        evidence = replay_courses(directory)
        if evidence["courses"] != saved["courses"]:
            raise ValueError(f"Capability summary differs: {sut.sut_id}")
        require_qualified(sut)
        rows.append({"sut_id": sut.sut_id, "courses": len(COURSES), "passed": True})
        print(rows[-1], flush=True)
    write_json(
        Path(root) / "qualification/capability_replay.json",
        {
            "systems": rows,
            "physical_replay_executions": sum(r["courses"] for r in rows),
            "new_response_queries": 0,
            "new_controller_training_runs": 0,
            "original_qualification_and_trajectories_unchanged": True,
        },
    )
    return readiness(root)


def prepare(root=OUTPUT):
    register(root)
    verify_development()
    for kind in scenarios_for(root):
        for split, count in (("history", HISTORY_COUNTS[kind]), ("target", TARGET_COUNT)):
            prepare_candidates(kind, count, split, Path(root) / "candidates" / split / kind)
    registered_populations(root)
    return readiness(root)


def registered_populations(root):
    populations = {}
    for kind in scenarios_for(root):
        for split in ("history", "target"):
            count = HISTORY_COUNTS[kind] if split == "history" else TARGET_COUNT
            populations[split, kind] = verify_candidates(
                Path(root) / "candidates" / split / kind, kind, count, split
            )
        if {s.coordinate() for s in populations["history", kind]} & {
            s.coordinate() for s in populations["target", kind]
        }:
            raise ValueError("Historical and target coordinate populations overlap")
    return populations


def collect(root=OUTPUT, *, workers=COLLECTION_WORKERS, history_only=False, target_only=False):
    root = Path(root)
    if history_only and target_only:
        raise ValueError("Choose either historical or target-only collection")
    if not readiness(root)["collection"]["ready"]:
        raise ValueError(
            "Formal collection prerequisites are incomplete; see qualification/readiness.json"
        )
    freeze(
        root / "execution_registration.json",
        {s.sut_id: runtime_contract(s) for s in FORMAL_SUTS},
    )
    # Check the entire input matrix before launching any ADS executions.
    populations = registered_populations(root)
    entries = []
    populations_to_collect = [] if target_only else [("history", FORMAL_HISTORY_SUTS)]
    if not history_only:
        populations_to_collect.append(("target", FORMAL_TARGET_SUTS))
    for split, systems in populations_to_collect:
        for kind in scenarios_for(root):
            for sut in systems:
                bank = collect_bank(
                    sut.sut_id,
                    populations[split, kind],
                    root / "physical" / split / kind / sut.sut_id,
                    workers=workers,
                    current_registration=True,
                )
                if split == "history":
                    path = root / "data/history" / kind / f"{sut.sut_id}.npz"
                    archive = save_verified(path, response_from_bank(bank.root, batch="native"))
                    entries.append(
                        {
                            "scenario": kind,
                            "source_id": sut.sut_id,
                            "role": "history",
                            "path": path.relative_to(root / "data").as_posix(),
                            "records": len(archive.scenarios),
                            "fingerprint": archive_fingerprints([archive])[sut.sut_id],
                        }
                    )
    if not target_only:
        write_json(root / "data/manifest.json", {"status": "complete", "archives": entries})
    else:
        write_json(
            root / "physical/target_collection.json",
            {
                "status": "complete",
                "target_tasks": len(FORMAL_TARGET_SUTS) * len(scenarios_for(root)),
                "expected_executions": len(FORMAL_TARGET_SUTS)
                * len(scenarios_for(root))
                * TARGET_COUNT,
                "used_for_method_development": False,
            },
        )


def scenario_history(root, kind):
    """Publish all registered sources for one completed scene, without target data."""
    root = Path(root)
    if kind not in scenarios_for(root):
        raise ValueError("Unknown formal historical scenario")
    scenes = registered_populations(root)["history", kind]
    entries = []
    for sut in FORMAL_HISTORY_SUTS:
        path = root / "data/history" / kind / f"{sut.sut_id}.npz"
        archive = load_archive(path)
        archive.continuous_margin
        bank = ExecutionBank(root / "physical/history" / kind / sut.sut_id)
        if (
            len(archive.scenarios) != HISTORY_COUNTS[kind]
            or archive.scenarios != scenes
            or bank.candidates != scenes
            or archive.role != "history"
            or archive.source_id != sut.sut_id
            or archive.family != sut.family
            or archive.lineage != sut.lineage
            or archive.provenance["contract"] != bank.manifest["contract"]
            or bank.manifest["contract"] != execution_contract(sut, kind=kind)
            or bank.manifest["environment_seed"] != 81001
        ):
            raise ValueError("Historical scene inputs differ from the registered completed sources")
        entries.append(
            {
                "scenario": kind,
                "source_id": sut.sut_id,
                "role": "history",
                "path": path.name,
                "records": len(archive.scenarios),
                "fingerprint": archive_fingerprints([archive])[sut.sut_id],
                "physical_bank_snapshot": bank.snapshot_fingerprint,
            }
        )
    manifest = root / "data/history" / kind / "manifest.json"
    freeze(manifest, {"status": "complete", "archives": entries})
    return load_training_archives(manifest, kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "status",
            "qualify",
            "replay-capabilities",
            "check-scene",
            "prepare",
            "collect",
            "collect-history",
            "collect-targets",
        ),
        default="status",
        nargs="?",
    )

    stage = parser.parse_args().stage
    actions = {
        "status": readiness,
        "qualify": qualify_systems,
        "replay-capabilities": replay_capabilities,
        "check-scene": verify_development,
        "prepare": prepare,
        "collect": collect,
        "collect-history": lambda: collect(history_only=True),
        "collect-targets": lambda: collect(target_only=True),
    }
    result = actions[stage]()
    if stage == "check-scene":
        result = {
            key: result[key] for key in ("status", "development_design_passed", "ads_executions")
        }
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
