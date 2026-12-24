"""Read the historical responses and paid references for the fixed regression suites."""

from experiments.comparisons.regression import fixed_inputs as fi
from experiments.comparisons.regression.audit import verify_execution
from experiments.comparisons.regression.execution import ATTENTION, response_archive
from experiments.comparisons.regression.preflight import DQN_CONTINUAL
from experiments.protocol import RESULTS_ROOT
from experiments.resume import paid_feedback_hash
from experiments.storage import read_json

POLICIES = ("ppo", DQN_CONTINUAL, ATTENTION)
TARGET_VERSIONS = fi.VERSIONS[1:4]
LOCALREL_OUTPUT = RESULTS_ROOT / "lifelong_transfer/policy_regression"


def checked_order(saved, truth, initial):
    rows, result = saved["query_ledger"], saved["result"]
    order = [row["index"] for row in rows]
    if (
        saved["paid_feedback_hash"] != paid_feedback_hash(rows)
        or saved["specification"]["truth_sha256"] != truth["execution_sha256"]
        or saved["specification"]["checkpoint_sha256"] != truth["checkpoint_sha256"]
        or order != result["selected_indices"] or order[:len(initial)] != initial
        or len(set(order)) != len(order)
        or any(
            type(index) is not int or not 0 <= index < len(truth["feedback"])
            or row["call"] != number or row["status"] != "complete"
            or row["feedback"] != truth["feedback"][index]
            for number, (row, index) in enumerate(zip(rows, order, strict=True), 1)
        )
    ):
        raise ValueError("Fixed regression replay differs from its paid sealed responses")
    return order


def _dqn_inputs(scene, registration):
    # Read the executed archives directly. Re-certifying the policy optimizer can write into the old study.
    protocol = read_json(fi.reference_protocol_path(scene))
    lineage = read_json(fi.output_root(DQN_CONTINUAL) / "protocol.json")
    history = []
    root = fi.reference_root(scene, DQN_CONTINUAL)
    for name in ("ancestor", "parent"):
        rows = []
        for i, case in enumerate(protocol["history"]):
            row = read_json(root / "history" / name / f"{i:04d}.json.gz")
            verify_execution(row, case, lineage[f"{name}_sha256"])
            if row["purpose"] != "history":
                raise ValueError("DQN source requires an executed historical response")
            rows.append(row)
        history.append(response_archive(name, rows, "dqn"))
    reference = []
    for i, version in enumerate(TARGET_VERSIONS[:-1], 1):
        reference.append(fi.paid_reference_records(root, protocol, i, registration["checkpoints"][version]["sha256"]))
    return history, reference


def reference_inputs(scene, policy, candidates, registration):
    if policy == DQN_CONTINUAL:
        return _dqn_inputs(scene, registration)
    root = fi.reference_root(scene, policy)
    plan = read_json(root / "protocol.json")
    if policy == ATTENTION:
        records = []
        for i, case in enumerate(plan["history"]):
            record = read_json(root / "history" / f"{i:04d}.json.gz")
            verify_execution(record, case, registration["checkpoints"]["h0"]["sha256"])
            if record["purpose"] != "history":
                raise ValueError("Invalid attention historical feedback purpose")
            records.append(record)
        archives = [response_archive("h0", records, policy)]
    else:
        archives = fi.reference_history(scene, plan, candidates, policy)
    reference = [fi.paid_reference_records(root, plan, i, registration["checkpoints"][v]["sha256"])
                 for i, v in enumerate(TARGET_VERSIONS[:-1], 1)]
    return archives, reference
