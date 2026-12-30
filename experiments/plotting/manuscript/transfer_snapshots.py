"""Evaluator-side export of the frozen Cut-in case for Fig. 6.

Run from the repository root with -m. The selector only sees public features,
history and a metered binary response per step. The evaluator opens the native
pool labels for the final panel after the isolated process has terminated.
"""
import numpy as np
import torch

from experiments.comparisons.joint_likelihood.highway import bank_for
from experiments.initialization import initial_indices
from experiments.manifold_transfer.evaluate import frozen
from experiments.manifold_transfer.folds import histories
from experiments.manifold_transfer.report import ADS_NAMES
from experiments.manifold_transfer.study_inputs import original
from experiments.parallel import initialize_worker
from experiments.plotting.manuscript import AUDITS_DIR, RESULTS_DIR
from experiments.protocol import ROOT
from experiments.query import PaidExecution, QueryLedger, run_isolated
from experiments.resume import paid_feedback_hash
from experiments.scenarios import features
from experiments.schema import QueryFeedback
from experiments.storage import read_json, sha256_file, write_json
from testing_methods.common.classification import torch_moments
from testing_methods.manifold_transfer.selection import Gate, Model, acquire, decompose

SCENE, ADS, SEED = "cut_in_onset", "target_linear_mpc", 11
STAGES = (0, 20, 50, 100)
EXAMPLES = ("history_fvdm_lane", "history_uct")
OUTPUT = AUDITS_DIR / "linear_mpc_transfer_snapshots.json"
GP50 = AUDITS_DIR / "linear_mpc_gp50_queries.json"
RECEIPT = RESULTS_DIR / "paid/A" / SCENE / ADS / str(SEED) / "result.json.gz"


def _replay(oracle, x, base, sources, initial, budget, cfg):
    """Run the registered operator at the original horizon, retaining full-pool predictions."""
    torch.set_num_threads(1)
    model = Model(base, x, sources)
    gate = Gate(sources["weights"], cfg, budget)
    pool = torch.arange(len(x))
    remaining = torch.ones(len(x), dtype=torch.bool)
    paid, labels, queries, snapshots = [], [], [], {}
    t0 = len(initial)
    for n in range(STAGES[-1] + 1):
        state = model.fit(paid, labels, warmup=t0)
        w = gate.weights
        if n in STAGES:
            # Prediction on the identical public support at each stage. Previously tested
            # candidates are included for projection only and are never selectable again.
            mu, var = model.predict(pool, paid, state)
            prob = w @ torch_moments(mu, var)[0].clamp(1e-15, 1 - 1e-15)
            snapshots[str(n)] = dict(probability=prob.tolist(), weights=w.tolist())
            if n == STAGES[-1]:
                break
        ix = torch.tensor([initial[n]]) if n < t0 else remaining.nonzero().flatten()
        mu, var = model.predict(ix, paid, state)
        moments = decompose(w[:, None], mu, var)
        extra = model.extra[:, ix] if cfg.acquisition == "reducible_lq" else None
        scores = acquire(cfg, n + 1, budget, w[:, None], var, moments, extra, t0=t0)
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite acquisition score")
        j = int(scores.argmax())
        i = int(ix[j])
        p = torch_moments(mu[:, j], var[:, j])[0].clamp(1e-15, 1 - 1e-15)
        q = dict(index=i, probability=float(w @ p), weights=w.tolist(), score=float(scores[j]))
        feedback = oracle.query(i, purpose="initial" if n < t0 else "target")
        gate.update((p if feedback.collision else 1 - p).log())
        remaining[i] = False
        paid.append(i)
        labels.append(feedback.collision)
        queries.append(dict(q, feedback=feedback.to_dict()))
    return dict(selected_indices=paid, queries=queries, snapshots=snapshots)


def _case_fields(cases):
    return dict(gap_m=[s.parameters["gap_m"] for s in cases],
                ego_speed_mps=[s.parameters["ego_speed_mps"] for s in cases],
                closing_speed_mps=[s.parameters["closing_speed_mps"] for s in cases],
                lateral_duration_s=[s.parameters["lateral_duration_s"] for s in cases],
                side=[s.categories["side"] for s in cases])


def _verify(result, saved):
    """Compare the online predictions and all 1,980 archived pre-query-21 probabilities."""
    if result["selected_indices"] != saved["selected_indices"][:100]:
        raise ValueError("The original paid order was not reproduced")
    errors = {}
    for key in ("score", "probability", "weights"):
        expected = np.array([q[key] for q in saved["queries"][:100]])
        actual = np.array([q[key] for q in result["queries"]])
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        errors[key] = float(np.max(np.abs(actual - expected)))
    for n in STAGES:
        snapshot = result["snapshots"][str(n)]
        upcoming = saved["queries"][n]
        np.testing.assert_allclose(snapshot["weights"], upcoming["weights"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(snapshot["probability"][upcoming["index"]],
                                   upcoming["probability"], atol=1e-12, rtol=0)
    frozen20 = saved["snapshot"]
    idx = frozen20["indices"]
    if idx != sorted(set(range(2000)) - set(saved["selected_indices"][:20])):
        raise ValueError("Incomplete archived candidate snapshot")
    full = np.array(result["snapshots"]["20"]["probability"])
    delta = full[idx] - frozen20["probabilities"]
    np.testing.assert_allclose(delta, 0, atol=1e-12, rtol=0)
    errors["snapshot20"] = float(np.max(np.abs(delta)))
    return errors


def export_snapshots():
    if not __debug__:
        raise RuntimeError("Frozen model checks require assertions")
    initialize_worker()
    calibration, cfg = frozen()
    bank = bank_for(SCENE, ADS)
    cases = bank.candidates
    history, _ = histories(SCENE)
    models = original(SCENE, history, cases)
    sources = models["sources"]
    spec = read_json(RESULTS_DIR / "inputs.json.gz")
    data = read_json(RECEIPT)
    receipt, records = data["result"], data["query_ledger"]
    digest = bank.snapshot_fingerprint
    initial = initial_indices(len(cases), 20, SEED)
    identity = dict(library="A", scene=SCENE, ads=ADS, version="", digest=digest, seed=SEED,
                    calibration=calibration, initial=initial, budget=200)
    if (data["specification"] != identity or len(cases) != 2000 or len(history) != 8
            or spec["banks"][str(bank.root)] != digest
            or paid_feedback_hash(records) != data["paid_feedback_hash"]):
        raise ValueError("Unexpected receipt, calibration or candidate bank")
    past = {s.coordinate() for s in history[0].scenarios}
    if any(c.coordinate() in past for c in cases):
        raise ValueError("Historical and target pools overlap")

    def reveal(case):
        n = len(ledger.records) - 1
        record = records[n]
        if (case.scenario_id != record["scenario_id"] or record["status"] != "complete"
                or record["index"] != receipt["selected_indices"][n] or record["call"] != n + 1
                or record["purpose"] != ledger.records[n]["purpose"]
                or receipt["queries"][n]["feedback"] != record["feedback"]):
            raise ValueError(f"Unexpected replay request at step {n + 1}")
        return PaidExecution(QueryFeedback.from_dict(record["feedback"]), [])

    public = dict(x=features(cases, domain=bank.domain), base=models["base"], sources=sources,
                  initial=initial, budget=identity["budget"], cfg=cfg)
    ledger = QueryLedger(cases, 100, reveal, allow_registration=False)
    result = run_isolated(_replay, public, ledger)
    errors = _verify(result, receipt)

    # Evaluator only. Neither GP50 nor the truth table is an input to the model.
    path = RESULTS_DIR / "measurements" / f"{digest}.json.gz"
    if sha256_file(path) != spec["files"][str(path.relative_to(ROOT)).replace("/", "\\")]:
        raise ValueError("Unregistered native labels")
    truth = np.array([r["collision"] for r in read_json(path)], dtype=bool)
    ours = result["selected_indices"]
    gp = read_json(GP50)
    other = gp["indices"]
    if (gp["bank"] != digest or gp["seed"] != SEED or gp["ads"] != ADS_NAMES[ADS]
            or gp["physical_calls"] != 0 or len(set(other)) != len(other) or len(other) != 100
            or min(other) < 0 or max(other) >= len(cases) or other[:20] != initial):
        raise ValueError("Invalid paired GP50 replay")
    np.testing.assert_array_equal(truth[ours], [r["feedback"]["collision"] for r in records[:100]])
    paired = dict(ours=ours, gp50=other)
    hits = {name: int(truth[order].sum()) for name, order in paired.items()}
    ref, = [r for r in read_json(RESULTS_DIR / "evaluation.json.gz")["rows"]
            if r["library"] == "A" and r["scene"] == SCENE and r["ads"] == ADS and r["seed"] == SEED]
    if (ref["digest"] != digest or ref["initial"] != initial or len(truth) != len(cases)
            or int(truth.sum()) != ref["methods"]["manifold"]["total"]
            or hits != {k: ref["methods"][arm]["hits100"] for k, arm in
                        (("ours", "manifold"), ("gp50", "gp50"))}):
        raise ValueError("Published case and paired replay disagree")
    examples = {ADS_NAMES[a.source_id]: dict(**_case_fields(a.scenarios), collision=a.collision.tolist())
                for a in history if a.source_id in EXAMPLES}
    out = dict(ads=ADS_NAMES[ADS], scene="Cut-in", seed=SEED, budget=200,
               history=examples, pool=dict(**_case_fields(cases), collision=truth.tolist()),
               branches=[ADS_NAMES[s] for s in sources["names"]] + ["Shared features", "Raw features"],
               snapshots=result["snapshots"], queries=paired, hits100=hits,
               provenance=dict(bank=digest, model=models["model_hash"], calibration=calibration,
                               receipt=sha256_file(RECEIPT), gp50=sha256_file(GP50),
                               gp50_origin=gp["origin"], native=sha256_file(path),
                               replayed_queries=len(ledger.records), physical_calls=0,
                               checked_snapshot_size=len(receipt["snapshot"]["indices"]),
                               max_abs_errors=errors))
    write_json(OUTPUT, out)
    return out


if __name__ == "__main__":
    exported = export_snapshots()
    print(OUTPUT, exported["hits100"], exported["provenance"]["max_abs_errors"])
