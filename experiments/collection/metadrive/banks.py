"""Evaluator-side access to the frozen MetaDrive execution banks."""

import hashlib
import math

import numpy as np

from experiments.domain import Domain
from experiments.collection.metadrive.physical import BLOCK_SIZE, check_block
from experiments.collection.metadrive.physical import DESIGN as DESIGN
from experiments.collection.metadrive.qualification import ROOT as ROOT
from experiments.collection.metadrive.scenes import DOMAIN, FIELDS
from experiments.collection.metadrive.scenes import MAPS as MAPS
from experiments.query import PaidExecution
from experiments.rss import measurement_contract
from experiments.schema import QueryFeedback, SafetyMeasurements, Scenario
from testing_methods.common.response import ResponseArchive


def public_domain(scene):
    route, *ranges = DOMAIN[scene]
    return Domain({k: (r.start, r.stop - 1) for k, r in zip(FIELDS[1:], ranges, strict=True)},
                  dict.fromkeys(FIELDS[1:], 1), {FIELDS[0]: tuple(map(str, route))})


def public_candidates(scene, coordinates):
    return [Scenario(f"{scene}/{variant}/" + "/".join(map(str, values)), scene,
                     dict(zip(FIELDS[1:], values, strict=True)), {FIELDS[0]: str(variant)})
            for variant, *values in coordinates]


def physical_feedback(scene, profile, split, coordinates, fingerprint):
    candidates = public_candidates(scene, coordinates)
    records, block_digests, resources = [], [], []
    for start in range(0, len(coordinates), BLOCK_SIZE):
        path = ROOT / "physical" / split / scene / profile / f"block_{start // BLOCK_SIZE:02d}.json.gz"
        saved = check_block(scene, profile, coordinates[start:start + BLOCK_SIZE], path, fingerprint)
        block_digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
        resources.append(saved["resources"])
        records.extend({k: v for k, v in r.items() if k not in {"trajectory", "actions"}}
                       for r in saved["records"])
    return candidates, records, block_digests, resources


def histories(scene, design, fingerprint):
    coordinates = design["coordinates"][scene]["history"]
    domain = public_domain(scene)
    archives = []
    for profile in design["roster"]["history"]:
        cases, rows, digests, _ = physical_feedback(scene, profile, "history", coordinates, fingerprint)
        archives.append(ResponseArchive(
            profile, profile, profile, "history", cases,
            np.array([r["crash_vehicle"] for r in rows], dtype=bool),
            np.array([[r["minimum_envelope_clearance_m"], math.inf] for r in rows]),
            provenance={"contract": {"design_sha256": fingerprint, "block_sha256": digests,
                                     "geometry": "native MetaDrive ego-route Frenet axes"}},
            rss_margin=np.array([r["rss_margin"] for r in rows]), rss_contract=measurement_contract(),
            domain=domain,
        ))
    return archives


def bank_feedback(scenario, record, collision_only=False):
    if collision_only:
        return PaidExecution(QueryFeedback(scenario.scenario_id, record["crash_vehicle"],
                                          SafetyMeasurements(math.inf, math.inf), 0.0), [])
    safety = SafetyMeasurements(record["minimum_envelope_clearance_m"], math.inf,
                                tuple(record["events"]), rss_margin=record["rss_margin"])
    return PaidExecution(QueryFeedback(scenario.scenario_id, record["crash_vehicle"], safety,
                                      record["wall_s"], measurement_contract()), [])
