"""Frozen policy release used by the registered HighwayEnv cohort."""

import json
from dataclasses import replace

from experiments.protocol import RESULTS_ROOT, ROOT

PUBLICATION = RESULTS_ROOT / "dqn_continual_learning/publication.json"


def published_release():
    if not PUBLICATION.is_file():
        return None
    release = json.loads(PUBLICATION.read_text(encoding="utf-8"))
    if release.get("status") != "published":
        raise ValueError("DQN publication receipt is incomplete")
    return release


def create_controller(sut_id):
    """Load a controller with the released policy weights."""
    from controllers.highway.catalog import FORMAL_BY_ID
    from controllers.highway.factory import create

    release = published_release() if sut_id == "target_dqn" else None
    if not release:
        return create(sut_id)
    from controllers.highway.contracts import runtime_contract
    from controllers.highway.decision_interface import DecisionInterface
    from controllers.highway.learning import LearnedController
    from experiments.qualification import verify_course_evidence

    sut = replace(FORMAL_BY_ID[sut_id], training_run=release["training_run"])
    gate = ROOT / release["qualification"]
    record = json.loads(gate.read_text(encoding="utf-8"))
    contract = runtime_contract(sut)
    if (contract != record["runtime_contract"] or contract["checkpoint_sha256"] != release["checkpoint_sha256"]
            or record["courses"] != verify_course_evidence(gate.parent)["courses"]):
        raise ValueError("Published DQN identity or driving capability evidence changed")
    return DecisionInterface(LearnedController(sut))
