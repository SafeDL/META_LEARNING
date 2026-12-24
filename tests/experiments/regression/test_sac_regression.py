"""Stage 4A provenance, paid reset isolation and SB3 continuation contracts."""

import gzip
import io
import pickle
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.save_util import load_from_pkl, save_to_pkl

from driving_envs.highway.repair_env import physical_coordinate
from experiments.comparisons.regression import sac_regression as pipeline
from experiments.comparisons.regression import sac_repair, sac_suite
from experiments.comparisons.regression.protocol import sample_block
from experiments.schema import QueryFeedback, SafetyMeasurements, Scenario
from experiments.storage import read_json, write_json


def sample_case(i):
    return Scenario(f"synthetic-{i}", "cut_in_onset", {"gap_m": i})


def test_h0_reuse_requires_same_runtime_full_order_seed_and_horizon():
    cases = [sample_case(0), sample_case(1)]
    runtime = {"checkpoint_sha256": "qualified",
               "timing": {"simulation_frequency": 20, "policy_frequency": 5}}
    acceptance = {"runtime_contract": runtime}
    root = pipeline.QUALIFICATION / pipeline.SUT_ID / "acceptance.json"
    manifest = dict(format="collision-execution-bank", sut_id=pipeline.SUT_ID, status="complete",
                    environment_seed=81001, candidate_count=2, qualification=root.relative_to(pipeline.ROOT).as_posix(),
                    contract=dict(public_ads=runtime, scenario_kind="cut_in_onset", episode_duration_s=10.0),
                    scenarios=[asdict(s) for s in cases])
    assert pipeline.h0_manifest_matches(manifest, cases, acceptance)
    for key, value in (("environment_seed", 11), ("sut_id", "ppo"),
                       ("scenarios", manifest["scenarios"][::-1]), ("qualification", "another")):
        assert not pipeline.h0_manifest_matches({**manifest, key: value}, cases, acceptance)
    changed = deepcopy(manifest)
    changed["contract"]["public_ads"]["timing"]["policy_frequency"] = 4
    assert not pipeline.h0_manifest_matches(changed, cases, acceptance)
    changed = deepcopy(manifest)
    changed["contract"]["episode_duration_s"] = 14
    assert not pipeline.h0_manifest_matches(changed, cases, acceptance)
    safe = {"collision": False, "safety": {"violations": []}}
    with pytest.raises(ValueError):
        pipeline.verify_horizon([{"time_s": t} for t in (0., .05)], safe, "cut_in_onset")
    pipeline.verify_horizon([{"time_s": t} for t in (0., .05)], {**safe, "collision": True}, "cut_in_onset")
    with pytest.raises(ValueError):
        pipeline.verify_horizon([{"time_s": t} for t in (0., .1)], {**safe, "collision": True}, "cut_in_onset")


def test_fixed_suite_reuses_only_the_same_published_checkpoint(tmp_path, monkeypatch):
    scene = "cut_in_onset"
    root = tmp_path / scene
    h0 = {"path": "original.pt", "sha256": "original"}
    other = {"path": "repaired.pt", "sha256": "repaired"}
    registry = dict(environment_seed=pipeline.ENVIRONMENT_SEED, duration_s=pipeline.episode_duration(scene),
                    checkpoints={"h0": h0, "R0": h0, "R1": other, "R2": other})
    root.mkdir()
    write_json(root / "registration.json", registry)
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "OUTPUT", tmp_path)
    seen = []

    def seal_path(version):
        return root / "truth" / pipeline.VERSION_DIRECTORIES[version] / "sealed.json"

    def seal(kind, version, workers):
        seen.append(version)
        pipeline.freeze(seal_path(version), {"version": version, "feedback": [1, 2],
                        "checkpoint_sha256": registry["checkpoints"][version]["sha256"],
                        "new_physical_executions": 2 if version == "R1" else 0})

    def qualified(path, parent):
        identity = h0 if parent.name == "original.pt" else other
        return {"path": identity["path"], "checkpoint_sha256": identity["sha256"]}

    monkeypatch.setattr(pipeline, "seal_suite", seal)
    monkeypatch.setattr(sac_repair, "check_round", qualified)
    for _ in range(2):
        sac_suite.seal_releases(scene, 2)
    assert seen == ["h0", "R1", "h0", "R1"]
    for source, duplicated in (("h0", "R0"), ("R1", "R2")):
        result = read_json(seal_path(duplicated))
        assert result["version"] == duplicated and result["new_physical_executions"] == 0
        assert result["reused_physical_executions"] == 2
        assert result["reuse_source_sha256"] == pipeline.sha(seal_path(source))

    registry["checkpoints"]["R2"] = h0
    write_json(root / "registration.json", registry)
    with pytest.raises(ValueError, match="registered qualified policy"):
        sac_suite.seal_releases(scene, 2)


def test_sac_history_identity_and_training_folds_stay_disjoint():
    cases = sample_block("cut_in_onset", 500, 19, set(), "synthetic")
    rows = [dict(scenario=asdict(case), checkpoint_sha256="qualified", feedback=QueryFeedback(
        case.scenario_id, bool(i % 2), SafetyMeasurements(2., 1., rss_margin=0.0), 0.1,
        rss_contract=pipeline.measurement_contract()).to_dict()) for i, case in enumerate(cases)]
    h0 = pipeline.source("h0", rows)
    left, right = pipeline.training_folds(h0)
    assert h0.lineage == left.lineage == right.lineage == "continuous_sac"
    assert [left.source_id, right.source_id] == ["h0_training_fold_0", "h0_training_fold_1"]
    order = np.random.default_rng(81001).permutation(500)
    assert left.scenarios == [cases[i] for i in order[:250]]
    assert right.scenarios == [cases[i] for i in order[250:]]


def test_paid_resets_and_ordinary_reservations_are_distinct():
    case = sample_case(1)
    coord = physical_coordinate(case)
    with pytest.raises(ValueError):
        sac_repair.ContinuousRepairEnv([case], [], {coord}, set())
    env = sac_repair.ContinuousRepairEnv([case], [], set(), {coord})
    assert coord in env.excluded
    assert env.current == (case,)
    assert env.action_space.shape == (2,)
    env.close()


def test_replay_and_rng_share_an_sb3_readable_stream(tmp_path, monkeypatch):
    space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32, seed=77)
    model = SimpleNamespace(device=torch.device("cpu"), action_space=space,
                            save_replay_buffer=lambda stream: save_to_pkl(stream, [1, 2, 3]))
    env = SimpleNamespace(curriculum_state=lambda: {"rng": {"sentinel": 1}})
    monkeypatch.setattr(sac_repair, "ROOT", tmp_path)
    path = tmp_path / "continuation.pkl.gz"
    saved = sac_repair.save_continuation(model, env, path, "digest")
    assert saved["sha256"] == sac_repair.checkpoint_identity(path)
    with gzip.open(path, "rb") as zipped, io.BufferedReader(zipped) as stream:
        state = pickle.load(stream)
        assert state["checkpoint_sha256"] == "digest"
        assert state["reset_rng"] == {"sentinel": 1}
        assert load_from_pkl(stream) == [1, 2, 3]
    first = space.sample()
    sac_repair.restore_rng(model, state["rng"])
    np.testing.assert_array_equal(space.sample(), first)


def test_no_paid_failure_preserves_three_versions_and_queries_two_independent_pools(tmp_path, monkeypatch):
    checkpoint = tmp_path / "h0.pt"
    checkpoint.write_bytes(b"qualified baseline")
    digest = pipeline.sha(checkpoint)
    qualifier = tmp_path / "qualification" / pipeline.SUT_ID / "qualification"
    qualifier.mkdir(parents=True)
    (qualifier / "course_evidence.json").write_text("{}")
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(sac_repair, "ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "OUTPUT", tmp_path / "output")
    monkeypatch.setattr(pipeline, "PHYSICAL", tmp_path / "physical")
    monkeypatch.setattr(pipeline, "QUALIFICATION", tmp_path / "qualification")
    monkeypatch.setattr(pipeline, "CHECKPOINT", checkpoint)
    monkeypatch.setattr(pipeline, "qualified_h0", lambda: {})
    monkeypatch.setattr(sac_repair, "verify_course_evidence", lambda path: {"qualified": True, "courses": []})
    plan = dict(history=[asdict(sample_case(0))], candidates=[[asdict(sample_case(1))], [asdict(sample_case(2))]],
                selection=[[], [], []])
    monkeypatch.setattr(pipeline, "public_plan", lambda kind, *, recorded=None: plan)
    monkeypatch.setattr(pipeline, "collect", lambda *args: None)
    monkeypatch.setattr(pipeline, "protected_parameters", lambda plan: set())
    monkeypatch.setattr(pipeline, "suite_cases", lambda k: [sample_case(3)])

    def paid(row):
        return [dict(scenario=row, checkpoint_sha256=digest, feedback={"collision": False})]

    references = []

    def query_reference(kind, iteration, plan, checkpoint_path, identity):
        assert checkpoint_path == checkpoint and identity == digest
        references.append(iteration)
        return paid(plan["candidates"][iteration - 1][0])

    monkeypatch.setattr(pipeline, "h0_records", lambda *args: paid(plan["history"][0]))
    monkeypatch.setattr(pipeline, "paid_random", query_reference)
    chain = pipeline.repair_chain("cut_in_onset", "cpu", 1)
    assert references == [1, 2]
    assert [r["version"] for r in chain["rounds"]] == ["R0", "R1", "R2"]
    for row in chain["rounds"]:
        assert (row["reason"], row["checkpoint_changed"], row["actual_online_steps"]) == ("no_paid_failure", False, 0)
        assert row["parent_sha256"] == row["sha256"] == digest
