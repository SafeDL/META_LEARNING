"""Evaluator-side comparison of pre-feedback and archived 20-test predictions."""

from collections import defaultdict

import numpy as np
import torch

from experiments.executions import ExecutionBank
from experiments.low_rate import confirmation_bank, ramp_models
from experiments.manifold_transfer.banks import orders
from experiments.manifold_transfer.evaluate import frozen
from experiments.manifold_transfer.folds import BANKS, histories
from experiments.manifold_transfer.report import ADS_NAMES
from experiments.manifold_transfer.statistics import prediction
from experiments.manifold_transfer.study_inputs import original
from experiments.parallel import initialize_worker
from experiments.plotting.manuscript import AUDITS_DIR, RESULTS_DIR
from experiments.plotting.manuscript.data import load_result
from experiments.plotting.manuscript.discovery_traces import TRACE_PATH, native, receipt_path
from experiments.plotting.manuscript.evaluation_tasks import (
    PLATFORMS,
    PROTOCOL,
    SCENES,
    SEEDS,
    _truth_path,
)
from experiments.scenarios import features
from experiments.storage import read_json, sha256_file, write_json
from testing_methods.common.classification import torch_moments
from testing_methods.manifold_transfer.selection import Gate, Model

OUTPUT = AUDITS_DIR / "feedback_evidence.json"
NLL_ARMS = ("manifold", "hyperbo", "atslg", "rgpe_mean", "gp50", "strict", "huang_bo_rf")


def _prior(scene, cases, domain, budget, config):
    """One initial prediction per common scenario pool. No target labels."""
    history, _ = histories(scene)
    old = {s.coordinate() for s in history[0].scenarios}
    if old.intersection(s.coordinate() for s in cases):
        raise ValueError(f"Historical and target cases overlap in {scene}")
    models = original(scene, history, cases)
    sources = models["sources"]
    model = Model(models["base"], features(cases, domain=domain), sources)
    gate = Gate(sources["weights"], config, budget)
    mu, var = model.predict(torch.arange(len(cases)), [], None)
    p = gate.weights @ torch_moments(mu, var)[0].clamp(1e-15, 1 - 1e-15)
    return p.numpy(), models["model_hash"]


def export_feedback():
    if not __debug__:
        raise RuntimeError("Frozen model checks require assertions")
    initialize_worker()
    calibration, cfg = frozen()
    inputs = load_result("inputs.json.gz")
    banks = {digest: root for root, digest in inputs["banks"].items()}
    refs = load_result("benchmark_summary.json")["sources"]
    base, extra = "evaluation.json.gz", "platform_b_expansion.json.gz"
    for name in (base, extra):
        if sha256_file(RESULTS_DIR / name) != refs[name]:
            raise ValueError(f"Source changed: {name}")
    groups = defaultdict(list)
    for group, expanded in ((load_result(base)["rows"], False),
                            (load_result(extra)["rows"]["discovery"], True)):
        for r in group:
            if r["library"] in PROTOCOL:
                groups[r["scene"]].append((r, expanded))
    traces = {(r["scene"], r["ads"], r["seed"]): r for r in read_json(TRACE_PATH)}
    rows, models = [], {}
    nll = defaultdict(list)
    for scene, display in SCENES.items():
        cohort = groups[scene]
        lib = cohort[0][0]["library"]
        size, budget = PROTOCOL[lib]
        if lib == "A":
            public = ExecutionBank(banks[cohort[0][0]["digest"]])
            domain, cases = public.domain, public.candidates
        else:
            root = next(p for p in BANKS if p.name == scene)
            source = ramp_models if root == BANKS[0] else confirmation_bank
            domain, cases = source.public(read_json(root / "registration.json"), "target")
        assert len(cases) == size
        prior, models[display] = _prior(scene, cases, domain, budget, cfg)
        task = dict(cases=cases, library=lib)
        split = {seed: orders(task, seed) for seed in SEEDS}
        for r, expanded in cohort:
            key, seed, digest = r["ads"], r["seed"], r["digest"]
            trace = traces[display, ADS_NAMES[key], seed]
            if lib == "A" and ExecutionBank(banks[digest]).candidates != cases:
                raise ValueError(f"Candidate order changed for {display}")
            path = receipt_path(r, "manifold", expanded)
            assert r["calibration"] == calibration and r["budget"] == budget
            assert sha256_file(path) == trace["methods"]["manifold"]["sha256"]
            result = read_json(path)["result"]
            prefix, order = split[seed]
            assert r["initial"] == prefix == order[:20] == result["selected_indices"][:20]
            snap = result["snapshot"]
            assert snap["indices"] == sorted(set(range(size)) - set(prefix))
            prob = np.full(size, np.nan)
            prob[snap["indices"]] = snap["probabilities"]
            first, next_query = (result["queries"][t] for t in (0, 20))
            errors = [abs(prior[first["index"]] - first["probability"]),
                      abs(prob[next_query["index"]] - next_query["probability"])]
            assert max(errors) < 1e-12
            holdout = sorted(set(range(size)) - set(order))
            # Evaluation only. Both probability vectors are fixed before opening truth.
            raw, sha = native(_truth_path(lib, scene, key, digest))
            assert trace["truth_sha256"] == sha
            labels = np.array([x["collision"] for x in (raw[key] if isinstance(raw, dict) else raw)])
            assert len(labels) == size and int(labels.sum()) == trace["C_tot"]
            before, after = (prediction(p, holdout, labels) for p in (prior, prob))
            official = r["methods"]["manifold"]
            for k, value in after.items():
                np.testing.assert_allclose(value, official[k], atol=1e-12, rtol=0)
            nll[display, ADS_NAMES[key]].append([r["methods"][a]["nll"] for a in NLL_ARMS])
            rows.append(dict(platform=PLATFORMS[lib], scene=display, ads=ADS_NAMES[key], seed=seed,
                             sparse=trace["C_tot"] < budget, holdout=len(holdout),
                             expected_random_top20=20*float(labels[holdout].mean()),
                             before=before, after=after, max_error=float(max(errors))))
        print(display, len(cohort), flush=True)
    if len(rows) != 370 or len({(r["scene"], r["ads"], r["seed"]) for r in rows}) != 370:
        raise ValueError("Incomplete feedback study")
    # Preserve the untruncated task means behind Fig. 14(a) alongside the same holdouts.
    if len(nll) != 74 or any(len(values) != len(SEEDS) for values in nll.values()):
        raise ValueError("Missing matched NLL values")
    raw_nll = [dict(scene=scene, ads=ads, nll=dict(zip(NLL_ARMS, np.mean(values, axis=0), strict=True)))
               for (scene, ads), values in nll.items()]
    data = dict(calibration=calibration, models=models, traces_sha256=sha256_file(TRACE_PATH),
                feedback=[0, 20], new_physical_calls=0, nll_at_20_by_task=raw_nll, rows=rows)
    write_json(OUTPUT, data)


if __name__ == "__main__":
    export_feedback()
