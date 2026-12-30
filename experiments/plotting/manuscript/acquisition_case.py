"""Recover the three Fig. 9 controls independently, with the original 200-test horizon.

Run with python -B -m experiments.plotting.manuscript.acquisition_case.
Only the evaluator reads pool labels and cluster membership.
"""
import numpy as np

from experiments.manifold_transfer import study_inputs, study_replay
from experiments.manifold_transfer.calibrate import cluster_recall
from experiments.parallel import initialize_worker
from experiments.plotting.manuscript import AUDITS_DIR, RESULTS_DIR
from experiments.plotting.manuscript.data import load_result
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import read_json, sha256_file, write_json

SCENE, ADS, SEED = "cut_in_onset", "decision_transformer", 11
ARMS = ("latent_greedy", "full_var_lq", "prob_ucb", "manifold")
OUTPUT = AUDITS_DIR / "acquisition_case.json"


def export_case():
    initialize_worker()
    ref, = (r for r in load_result("platform_b_ablations.json.gz")["rows"]
            if (r["scene"], r["ads"], r["seed"]) == (SCENE, ADS, SEED))
    task, = study_inputs.tasks("ablations", only={(SCENE, ADS)})
    prefix, budget = ref["initial"], ref["budget"]
    if task["digest"] != ref["digest"] or ref["clusters"] != len(task["groups"]):
        raise ValueError("Changed bank or clustering")
    calls = [study_replay.inputs(task, arm, prefix, budget, SEED) for arm in ARMS[:-1]]
    transport = study_replay.Transport(task, budget, calls)
    results = run_isolated(study_replay.batch, dict(calls=[c[:2] for c in calls]), transport)["rows"]
    receipt = RESULTS_DIR / "paid/A" / SCENE / ADS / str(SEED) / "result.json.gz"
    ours = read_json(receipt)
    if paid_feedback_hash(ours["query_ledger"]) != ours["paid_feedback_hash"]:
        raise ValueError("Invalid receipt")
    queries = {}
    truth = task["labels"]
    ledgers = [ledger.records for ledger in transport.ledgers] + [ours["query_ledger"]]
    for arm, result, ledger in zip(ARMS, [*results, ours["result"]], ledgers, strict=True):
        indices = result["selected_indices"]
        if (indices[:20] != prefix or len(indices) != budget or len(set(indices)) != budget
                or indices != [q["index"] for q in ledger] or indices != [q["index"] for q in result["queries"]]
                or [q["feedback"]["collision"] for q in ledger] != truth[indices].tolist()):
            raise ValueError(f"Invalid query trace for {arm}")
        hits = truth[indices].cumsum()
        expected = ref["methods"][arm]
        np.testing.assert_allclose(
            [hits[-1], hits[99], hits[20:].mean()/truth.sum(), cluster_recall(task["groups"], indices)],
            [expected[k] for k in ("hits", "hits100", "aurc", "cluster100")], rtol=0, atol=1e-12)
        queries[arm] = indices
    data = dict(scene="Cut-in", ads="Decision-Transformer", seed=SEED, calibration=ref["calibration"],
                bank=ref["digest"], receipt=sha256_file(receipt), new_physical_calls=0,
                replayed=list(ARMS[:-1]), queries=queries, collision=truth.tolist(),
                clusters=[sorted(map(int, g)) for g in task["groups"]],
                **{k: [c.parameters[k] for c in task["cases"]]
                   for k in ("gap_m", "ego_speed_mps", "closing_speed_mps", "lateral_duration_s")},
                side=[c.categories["side"] for c in task["cases"]])
    write_json(OUTPUT, data)


if __name__ == "__main__":
    export_case()
