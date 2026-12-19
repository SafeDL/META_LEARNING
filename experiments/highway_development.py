"""Verify the registered HighwayEnv development evidence and native trace dynamics."""

import hashlib
import math
from dataclasses import asdict

from controllers.highway.catalog import FORMAL_SUTS
from controllers.highway.contracts import runtime_contract
from controllers.highway.control import steering_limit
from simulator.highway.timing import timing_contract

from .formal_scenarios import BRAKING_KIND, DEVELOPMENT_ROOT, FREE_BOUNDS, INTERACTION_ROOT
from .protocol import ROOT
from .schema import Scenario
from .source_registration import maintained_path, specification_matches
from .storage import read_json

REPLAY_PATH = DEVELOPMENT_ROOT.parents[1] / "replay.json"
SEALED_REPLAY_CHECK_SHA256 = "6e4e35c7be066a46596ccb09009e6c827c2d040fb959541a1789a2306ebfc64c"


def verify_braking(destination=DEVELOPMENT_ROOT):
    protocol = read_json(destination / "protocol.json")
    report = read_json(destination / "summary.json")
    scenes = [Scenario(**row) for row in protocol["development_scenes"]]
    audit = report.get("independent_archive_check", {})
    if (
        protocol["bounds"] != {name: list(bounds) for name, bounds in FREE_BOUNDS[BRAKING_KIND].items()}
        or protocol["timing"] != timing_contract()
        or protocol["event_time_s"] != 0
        or protocol["brake_ramp_s"] != 0
        or protocol["duration_s"] != 14
        or len(scenes) != 128
        or len({scene.coordinate() for scene in scenes}) != 128
        or any(scene.kind != BRAKING_KIND for scene in scenes)
        or report["status"] != "development_coverage_passed"
        or not report["native_records_valid"]
        or not report["development_design_passed"]
        or report["development_count_per_ads"] != 128
        or report["ads_executions"] != 2048
        or not audit.get("passed")
        or audit.get("ads_records") != 2048
    ):
        raise ValueError("Accepted braking development evidence does not match the current scene")
    rows = {row["sut_id"]: row for row in report["rows"]}
    if len(report["rows"]) != 16 or set(rows) != {sut.sut_id for sut in FORMAL_SUTS}:
        raise ValueError("Accepted scene must cover all historical and target ADS configurations")
    for sut in FORMAL_SUTS:
        saved = protocol["executions"][sut.sut_id]
        previous, current = dict(saved["object"]), asdict(sut)
        # Supported scenario names describe the study route, not ADS behaviour.
        previous.pop("supported_scenarios")
        current.pop("supported_scenarios")
        identity = runtime_contract(sut)
        original = saved["runtime_contract"]
        if (
            previous != current
            or original.get("checkpoint_sha256") != identity.get("checkpoint_sha256")
            or any(
                identity["source_files"][name] != digest
                for name, digest in original["source_files"].items()
                if name.startswith("controllers/")
                or name in ("simulator/highway/observation.py", "simulator/highway/timing.py")
            )
        ):
            raise ValueError(f"Accepted scene was developed with another ADS: {sut.sut_id}")
        row = rows[sut.sut_id]
        if (
            row["records"] != 128
            or not 0 < row["collisions"] < 128
            or row["avoidable_collisions"] < 1
            or not row["representative_collision_avoidable"]
            or [r["scenario_id"] for r in row["rows"]] != [s.scenario_id for s in scenes]
            or any(not (destination / sut.sut_id / f"{i:03d}.json.gz").is_file() for i in range(128))
        ):
            raise ValueError(f"Incomplete accepted development records: {sut.sut_id}")
    certificate = report["joint_reference_certificate"]
    payload = read_json(destination / certificate["path"])
    reference = payload["summary"]
    if (
        payload["scenario"] != asdict(scenes[40])
        or reference != certificate["summary"]
        or not reference["passed"]
        or reference["collision"]
        or reference["minimum_body_clearance_m"] < 0.1
        or reference["minimum_road_margin_m"] < 0.05 - 1e-9
        or reference["end_time_s"] != 14
        or not certificate["all_16_ads_collide_at_same_coordinate"]
    ):
        raise ValueError("The same-coordinate legal avoidance certificate is incomplete")
    return report



def evidence():
    braking = verify_braking()
    result = {BRAKING_KIND: (DEVELOPMENT_ROOT, "protocol.json", braking)}
    for kind in FREE_BOUNDS:
        if kind == BRAKING_KIND:
            continue
        directory = INTERACTION_ROOT / kind / "initial"
        secondary = kind == "cut_out_rear_gap"
        summary = read_json(directory / ("secondary_summary.json" if secondary else "summary.json"))
        audit = read_json(directory / ("secondary_audit.json" if secondary else "audit.json"))
        protocol_name = "extended_protocol.json" if secondary else "protocol.json"
        protocol = read_json(directory / protocol_name)
        if (
            summary["status"] != "development_coverage_passed"
            or not audit["passed"] or not audit["coverage_passed"]
            or summary["ads_executions"] != audit["ads_records"]
            or protocol["bounds"] != {name: list(bounds) for name, bounds in FREE_BOUNDS[kind].items()}
            or protocol["timing"] != timing_contract()
            or protocol["event_time_s"] != 0 or protocol["duration_s"] != 10
            or {row["sut_id"] for row in summary["rows"]} != {s.sut_id for s in FORMAL_SUTS}
        ):
            raise ValueError(f"Incomplete accepted development evidence: {kind}")
        for sut in FORMAL_SUTS:
            previous = dict(protocol["executions"][sut.sut_id]["object"])
            current = asdict(sut)
            previous.pop("supported_scenarios")
            current.pop("supported_scenarios")
            identity = runtime_contract(sut)
            original = protocol["executions"][sut.sut_id]["runtime_contract"]
            if previous != current or any(
                identity.get(name) != value for name, value in original.items() if name != "source_files"
            ) or any(
                identity["source_files"][name] != digest
                for name, digest in original["source_files"].items()
                if name not in ("experiments/scenarios.py", "simulator/highway/collision_env.py")
            ):
                raise ValueError(f"Accepted scene uses another ADS or dynamics: {kind}/{sut.sut_id}")
        result[kind] = directory, protocol_name, summary
    return result


def replay_specification(records):
    files = {}
    for kind, (directory, protocol_name, _) in records.items():
        names = (protocol_name, "summary.json", "secondary_summary.json", "secondary_audit.json") if kind == "cut_out_rear_gap" else (protocol_name, "summary.json", "audit.json")
        if kind == BRAKING_KIND:
            names = (protocol_name, "summary.json")
        for name in names:
            path = directory / name
            files[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "current_runtime_contracts": {s.sut_id: runtime_contract(s) for s in FORMAL_SUTS},
        "accepted_evidence_sha256": files,
        "check_source_sha256": SEALED_REPLAY_CHECK_SHA256,
        "selection": "first saved collision and first complete safe development record per ADS and scene",
        "new_formal_responses": 0,
    }


def verify_development():
    records = evidence()
    saved = read_json(REPLAY_PATH)
    specification = dict(saved["specification"])
    specification["accepted_evidence_sha256"] = {
        maintained_path(path): digest
        for path, digest in specification["accepted_evidence_sha256"].items()
    }
    expected = replay_specification(records)
    recorded_contracts = specification.pop("current_runtime_contracts")
    current_contracts = expected.pop("current_runtime_contracts")
    if (
        specification != expected
        or recorded_contracts.keys() != current_contracts.keys()
        or any(not specification_matches(recorded_contracts[name], value)
               for name, value in current_contracts.items())
        or saved["status"] != "complete"
        or len(saved["rows"]) != 2 * len(FORMAL_SUTS) * len(records)
    ):
        raise ValueError("Current-stack scene revalidation is incomplete")
    for row in saved["rows"]:
        path = ROOT / maintained_path(row["record"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("A revalidated scene record changed")
    return {
        "status": "development_coverage_passed",
        "development_design_passed": True,
        "ads_executions": sum(s[2]["ads_executions"] for s in records.values()),
        "native_replay_executions": saved["physical_replay_executions"],
    }


def check_dynamics(payload):
    trace = payload["trajectory"]
    assert trace[0]["time_s"] == 0
    for previous, current in zip(trace, trace[1:]):
        assert abs(current["time_s"]-previous["time_s"]-0.05) < 1e-8
        old = {v["actor_id"]:v for v in previous["actors"]}
        new = {v["actor_id"]:v for v in current["actors"]}
        assert old.keys() == new.keys()
        if current["collision"]:
            continue
        for name, before in old.items():
            if name == "obstacle":
                assert before == new[name]
                continue
            if name == "ego":
                acceleration = current["control"]["acceleration"]
                steering = current["control"]["steering"]
            else:
                control = current["background_controls"][name]
                assert control["scripted"]
                acceleration, steering = control["acceleration_mps2"],control["steering_rad"]
            assert -8-1e-8 <= acceleration <= 3+1e-8
            assert abs(steering) <= steering_limit(before["speed"],before["length"])+1e-8
            beta = math.atan(math.tan(steering)/2)
            expected = {
                "x": before["x"] + before["speed"]*math.cos(before["heading"]+beta)*0.05,
                "y": before["y"] + before["speed"]*math.sin(before["heading"]+beta)*0.05,
                "heading": before["heading"] + 2*before["speed"]*math.sin(beta)/before["length"]*0.05,
                "speed": before["speed"]+acceleration*0.05,
            }
            assert all(abs(new[name][key]-value)<1e-7 for key,value in expected.items()), (payload["scenario"]["scenario_id"],name,current["time_s"])
    return len(trace)-1
