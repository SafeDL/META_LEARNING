"""Paid feedback from sealed banks, including evaluator-stopped regression runs."""

from experiments.low_rate.matrix import paid
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback, compact_result, read_json, write_json

from .ledger import SuiteLedger
from .study_replay import verify


def replay_receipt(spec, result, ledger):
    """Keep the selector output and evaluator ledger separate, including their clocks."""
    records = compact_feedback(ledger.records)
    return dict(
        specification=spec,
        result=compact_result(result),
        query_ledger=records,
        paid_feedback_hash=paid_feedback_hash(records),
        new_physical_calls=0,
    )


def suite_ledger(task, channel):
    cases = task["cases"]
    positions = {case.scenario_id: i for i, case in enumerate(cases)}

    def reveal(case):
        return paid(case, task["rows"][positions[case.scenario_id]], channel)

    return SuiteLedger(cases, reveal, int(task["labels"].sum()))


def run_fixed_suite(path, ledger, spec, selector, public):
    if not path.exists():
        result = run_isolated(selector, public, ledger, signal_evaluator_stop=True)
        write_json(path, replay_receipt(spec, result, ledger))
    data = read_json(path)
    ledger.budget = len(data["query_ledger"])
    verify(data, ledger, spec["initial"], spec)
    return data
