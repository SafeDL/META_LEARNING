"""Receipt identity, replay outcomes and timing are distinct checks."""
import numpy as np
import pytest

from experiments.manifold_transfer import (
    evidence_controls,
    evidence_queue,
    evidence_regression,
    receipts,
)
from experiments.manifold_transfer import evidence_replay as replay
from experiments.resume import paid_feedback_hash
from experiments.schema import Scenario
from experiments.storage import write_json


def receipt(path, seconds=1.0):
    records = [dict(index=2, wall_s=seconds, feedback=dict(collision=False))]
    data = dict(query_ledger=records, paid_feedback_hash=paid_feedback_hash(records),
                new_physical_calls=0)
    write_json(path, data)
    return data


def test_changed_reveal_clock_requires_new_hash_but_same_outcomes(tmp_path):
    path = tmp_path / "repeat.json.gz"
    old = receipt(tmp_path / "original.json.gz")
    new = receipt(path, 2.0)
    assert old["paid_feedback_hash"] != new["paid_feedback_hash"]
    expected = dict(receipts={"gp50": old["paid_feedback_hash"]}, methods={"gp50": dict(hits=3)})
    row = dict(new_physical_calls=0, error=0, receipts={"gp50": new["paid_feedback_hash"]},
               methods={"gp50": dict(hits=3, wall_s=11.0)})
    assert evidence_controls.check_batch(row, expected, {"gp50": path}) == [path]
    row["methods"]["gp50"]["hits"] = 4
    with pytest.raises(AssertionError):
        evidence_controls.check_batch(row, expected, {"gp50": path})
    row["methods"]["gp50"]["hits"] = 3
    new["query_ledger"][0]["index"] = 3
    write_json(path, new)
    with pytest.raises(AssertionError):
        evidence_controls.check_batch(row, expected, {"gp50": path})


def test_incomplete_or_failed_replays_never_seal_an_index(tmp_path, monkeypatch):
    path = tmp_path / "trial.json.gz"
    receipt(path)
    monkeypatch.setattr(replay, "ROOT", tmp_path)
    monkeypatch.setattr(replay, "initialize_worker", lambda: None)
    monkeypatch.setattr(replay.evaluate, "frozen", lambda: ("frozen", None))
    monkeypatch.setitem(replay.COUNTS, "test", 2)
    task = dict(scene="scenario", ads="target", version="")
    job = (lambda *args: path, task, 11, "gp50", "discovery")
    for jobs in ([job], [job, job]):
        with pytest.raises(RuntimeError):
            replay.run("test", jobs, 1, {})
        assert not (tmp_path / "test.json.gz").exists()
    monkeypatch.setitem(replay.COUNTS, "test", 1)
    data = receipt(path)
    data["query_ledger"][0]["wall_s"] = 2.0
    write_json(path, data)
    with pytest.raises(RuntimeError):
        replay.run("test", [job], 1, {})
    assert not (tmp_path / "test.json.gz").exists()


def test_completed_phase_is_immutable_and_tampering_fails(tmp_path, monkeypatch):
    for module in (replay, evidence_queue):
        monkeypatch.setattr(module, "ROOT", tmp_path)
        monkeypatch.setattr(module, "OUT", tmp_path)
    monkeypatch.setattr(replay, "initialize_worker", lambda: None)
    monkeypatch.setattr(replay.evaluate, "frozen", lambda: ("frozen", None))
    monkeypatch.setattr(evidence_queue, "frozen", replay.evaluate.frozen)
    monkeypatch.setattr(evidence_queue, "REFERENCES", {})
    monkeypatch.setitem(replay.COUNTS, "test", 1)
    path = tmp_path / "trial.json.gz"
    receipt(path)
    task = dict(scene="scenario", ads="target", version="")
    job = (lambda *args: path, task, 11, "gp50", "discovery")
    replay.run("test", [job], 1, {})
    index = evidence_queue.index("test")
    saved = index.read_bytes()
    assert evidence_queue.validate("test")[path.as_posix()]["queries"] == 1
    replay.run("test", [job], 1, {})
    assert index.read_bytes() == saved
    receipt(path, 9.0)
    with pytest.raises(AssertionError):
        evidence_queue.validate("test")
    with pytest.raises(ValueError):
        replay.run("test", [job], 1, {})
    assert index.read_bytes() == saved


@pytest.mark.parametrize("channel", ["binary", "strict"])
def test_fixed_suite_reuses_only_verified_feedback(tmp_path, monkeypatch, channel):
    path = tmp_path / "suite.json.gz"
    task = dict(
        cases=[Scenario(str(i), "toy", {"x": i}) for i in range(2)],
        rows=[dict(collision=bool(i), wall_s=0.5, rss=0.2) for i in range(2)],
        labels=np.array([False, True]),
    )
    spec = dict(initial=[1], method=channel)
    calls = []

    def run(selector, public, ledger, *, signal_evaluator_stop):
        assert signal_evaluator_stop and public == {"initial": [1]}
        queries = []
        for step, i in enumerate([1, 0], 1):
            feedback = ledger.query(i, purpose="initial" if step == 1 else "target").to_dict()
            assert ("rss_margin" in feedback["safety"]) == (channel == "strict")
            queries.append(dict(query=step, index=i, feedback=feedback, selection_s=0.25))
        calls.append(queries)
        return dict(selected_indices=[1, 0], queries=queries)

    monkeypatch.setattr(receipts, "run_isolated", run)

    def replay_suite():
        ledger = receipts.suite_ledger(task, channel)
        return receipts.run_fixed_suite(path, ledger, spec, None, dict(initial=[1]))

    data = replay_suite()
    assert data["result"]["queries"][0]["selection_s"] == 0.25
    assert data["query_ledger"][0]["feedback"]["execution_s"] == 0.5
    assert replay_suite() == data and len(calls) == 1
    data["result"]["queries"][0]["feedback"]["collision"] = False
    write_json(path, data)
    with pytest.raises(AssertionError):
        replay_suite()
    assert len(calls) == 1


def test_regression_requires_evaluator_stop_and_correct_held_out_pool():
    y = np.zeros(510, dtype=bool)
    y[:10] = True
    task = dict(labels=y, previous=np.zeros_like(y), cases=range(510))
    result = dict(selected_indices=list(range(500)))
    assert evidence_regression.metrics(result, task)["q90"] == 9
    result["selected_indices"].append(500)
    with pytest.raises(ValueError, match="Paid order does not stop"):
        evidence_regression.metrics(result, task)
    result["selected_indices"].pop()
    result["snapshot"] = dict(indices=list(range(19, 510)), probabilities=[0.5] * 491)
    with pytest.raises(AssertionError):
        evidence_regression.metrics(result, task)


def test_queue_plan_uses_only_registered_comparisons():
    phases = [*evidence_queue.PARALLEL, *evidence_controls.TABLES, *evidence_queue.SERIAL]
    assert len(phases) == len(set(phases)) == len(replay.COUNTS)
    assert set(phases) == replay.COUNTS.keys()
    assert all(f"{name}.json.gz" in replay.CONTROLS for name in evidence_controls.TABLES.values())
    assert replay.COUNTS["discovery"] + replay.COUNTS["pooled"] == 1980 + 720
    assert replay.COUNTS["regression_a"] == 18 * (10 - 4 + 1)
    assert replay.COUNTS["regression_b"] == 18 * 5 * 10


def test_progress_uses_latest_run_and_monotone_verified_count(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence_queue, "LOGS", tmp_path)
    (tmp_path / "discovery-1.log").write_text("Verified discovery 50 / 2220 old\n")
    (tmp_path / "discovery-2.log").write_text(
        "Verified discovery 1 / 2220 a\ninterleaved diagnostic\nVerified discovery 3 / 2220 c\nFAILED item\n"
    )
    assert evidence_queue.progress("discovery") == (3, 1)
    assert evidence_queue.progress("pooled") == (0, 0)
