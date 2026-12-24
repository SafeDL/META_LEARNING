"""Stage II replay. Only public selector inputs cross the evaluator boundary."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.low_rate import (
    confirmation_bank,
    confirmation_models,
    matrix,
    ramp_matrix,
    ramp_models,
    scoring,
    selection,
)
from experiments.parallel import initialize_worker
from experiments.query import QueryLedger, run_isolated
from experiments.resume import paid_feedback_hash
from experiments.source_registration import source_contract_matches
from experiments.storage import compact_feedback, freeze, read_json, sha256_file, write_json

from . import platform_b_expand as physical
from . import study_audit, study_inputs, study_replay
from .banks import discovery, orders
from .calibrate import cluster_recall, clusters
from .evaluate import RECENT, frozen, oracle_aurc
from .folds import BANKS, SEEDS, histories
from .ledger import audit, costs, fixed_metrics, windows
from .priors import load_priors
from .statistics import endpoints

OUT = physical.OUT
CANONICAL = ("gp50", "strict", "rgpe_mean", "pooled", "scenario_fuzz", "static", "random")
MAIN = ("manifold", *RECENT, *CANONICAL)
STUDIES = dict(discovery=MAIN, prediction=CANONICAL[:-1], cold_start=study_replay.COLD,
               mismatch=study_replay.MISMATCH)


def admitted():
    assert frozen()[0] == physical.FROZEN
    gate = read_json(OUT/"admission_audit.json")
    assert gate["early_stop"] is False and len(gate["admitted"]) == 2
    assert gate["registration"] == sha256_file(OUT/"registration_round2.json")
    assert gate["protocol"] == read_json(OUT/"registration_round2.json")
    code = Path(physical.__file__).resolve()
    key = code.relative_to(physical.ROOT).as_posix()
    assert source_contract_matches({key: gate["protocol"]["code"]}, {key: sha256_file(code)})
    assert gate["protocol"]["hashes"] == physical.hashes()
    assert gate["round1_sha256"] == sha256_file(OUT/"admission_audit_round1.json") == physical.ROUND1_SHA
    assert gate["round1"] == read_json(OUT/"admission_audit_round1.json")
    for a, v in gate["round1"]["candidates"].items():
        assert gate["candidates"][a] == v == read_json(OUT/"decisions"/(a+".json"))
    accepted = []
    for name in physical.ROUND2:
        item = gate["candidates"][name]
        if len(accepted) == 2:
            assert "skipped" in item
            continue
        assert item == read_json(OUT/"decisions"/(name+".json"))
        assert item["passed_scenes"] == [b.name for b in BANKS if item["screens"][b.name]["passed"]]
        assert item["admitted"] == (item["isolated"]["qualified"] and len(item["passed_scenes"]) >= 2)
        if item["admitted"]:
            accepted.append(name)
    assert accepted == gate["admitted"]
    return gate


def native(gate, root, name, spec):
    meta = gate["protocol"]["screens"][root.name]
    assert root.name in gate["candidates"][name]["passed_scenes"]
    assert meta["bank"] == sha256_file(root/"registration.json")
    h, t = [spec["design"][k]["coordinates"] for k in ("history", "target")]
    assert len(h) == 800 and len(t) == 1200 and len(set(map(tuple, h+t))) == 2000
    directory = OUT/"native"/root.name/name
    index = directory/"trials.json.gz"
    digest = sha256_file(index)
    rows = read_json(index)
    assert read_json(directory/"resources.json") == dict(**physical.resources(rows), trials_sha256=digest)
    for i, (r, point) in enumerate(zip(rows, t, strict=True)):
        path = directory/f"{i:04d}.json.gz"
        physical.verify_file(path, r["file_sha256"])
        assert r["ads"] == name and r["coordinate"] == point and r["kind"] == meta["kind"]
        assert r["registration"] == gate["registration"] and r["stage"] == "native"
        assert r["background_contact"] is False and 0 <= r["rss_recompute_error"] == r["error"] < 1e-12
        assert r["rss"] == min(r["margins"].values()) and r["wall_s"] > 0
        assert ("driving_quality" in r) == (not r["collision"])
        r["quality"] = r.get("driving_quality")
    return digest, rows


def tasks(gate):
    for j, root in enumerate(BANKS):
        scene = root.name
        names = [a for a in gate["admitted"] if scene in gate["candidates"][a]["passed_scenes"]]
        if not names:
            continue
        reg = read_json(root/"registration.json")
        assert reg["seeds"] == SEEDS and reg["fixed"] == list(selection.FIXED)
        domain, cases = (confirmation_bank if j else ramp_models).public(reg, "target")
        history, _ = histories(scene)
        x = domain.features(cases)
        full = study_inputs.original(scene, history, cases)
        models = matrix.build_models(root, "cpu", history, x)
        models.update(matrix.build_models(root, "cuda", history, x))
        models.update(confirmation_models.graph_inputs(root, reg, history) if j else ramp_matrix.graph_model())
        full.update(priors=load_priors(scene), fitted_history=models["rgpe_mean"]["fitted_history"])
        for name in names:
            digest, rows = native(gate, root, name, reg)
            task = discovery("B", scene, name, cases, domain, rows, full["base"], full["sources"],
                             history, digest=digest, cohort="确认" if j else "先导", slot=f"MD-S{j+1}")
            np.testing.assert_array_equal(task["x"], x)
            groups = clusters(x, task["labels"], task["support"]["radius"])
            refs = {}
            for seed in SEEDS:
                prefix, order = orders(task, seed)
                assert prefix == order[:20] == np.random.default_rng(seed).permutation(1200)[:20].tolist()
                refs[seed] = dict(library="B", scene=scene, ads=name, version="", seed=seed, digest=digest,
                                  calibration=physical.FROZEN, initial=prefix, budget=180, clusters=len(groups),
                                  saturated=bool(task["labels"].sum() >= 180), slot=task["slot"], cohort=task["cohort"])
            task.update(full, models=models, groups=groups, refs=refs)
            reduced = study_inputs.reduced(scene, physical.PARADIGM[name], history, cases)
            task["reduced"] = dict(task, **reduced)
            yield task


def specifications(task, seed):
    prefix, _ = orders(task, seed)
    for study, names in STUDIES.items():
        t = task["reduced"] if study == "mismatch" else task
        initial = prefix[:5] if study == "cold_start" else prefix
        budget = 100 if study in ("prediction", "cold_start") else 180
        for arm in names:
            spec = study_replay.identity(t, seed, arm, initial, budget)
            spec.update(mode=study, arm=arm, gate=sha256_file(OUT/"admission_audit.json"))
            if arm in CANONICAL and study in ("prediction", "discovery"):
                public = dict(candidates=t["cases"], domain=t["domain"], arm=arm, seed=seed, mode=study,
                              inputs=selection.arm_inputs(arm, t["x"].shape[1], t["models"]))
                call = selection.select, public, arm
                spec["code"]["canonical"] = sha256_file(Path(selection.__file__))
            else:
                selector, public, rss = study_replay.inputs(t, arm, initial, budget, seed)
                call = selector, public, "strict" if rss else "binary"
            spec["feedback"] = call[2]
            path = OUT/"paid"/t["scene"]/t["ads"]/str(seed)/study/(arm+".json.gz")
            yield (study, arm), (path, spec, call)


class Ledgers:
    """Route sequential isolated calls to independent budgets and channels."""
    def __init__(self, task, jobs):
        self.records = []
        self.ledgers = []
        self.current = 0
        cases = task["cases"]
        positions = {c.scenario_id:i for i,c in enumerate(cases)}
        assert len(positions) == len(cases)
        for _, spec, (_, _, feedback) in jobs:
            def reveal(c, channel=feedback):
                return matrix.paid(c, task["rows"][positions[c.scenario_id]], channel)
            self.ledgers.append(QueryLedger(cases, spec["budget"], reveal, allow_registration=False))
        self.budget = sum(ledger.budget for ledger in self.ledgers)

    def query(self, index, *, purpose):
        ledger = self.ledgers[self.current]
        value = ledger.query(index, purpose=purpose)
        self.records.append(ledger.records[-1])
        if len(ledger.records) == ledger.budget:
            self.current += 1
        return value


def isolated(oracle, calls):
    physical.runtime()
    return study_replay.batch(oracle, calls)


def run_batch(task, jobs):
    missing = [job for job in jobs if not job[0].exists()]
    if not missing:
        return
    transport = Ledgers(task, missing)
    public = dict(calls=[call[:2] for _, _, call in missing])
    result = run_isolated(isolated, public, transport)
    for (path, spec, _), row, ledger in zip(missing, result["rows"], transport.ledgers, strict=True):
        records = compact_feedback(ledger.records)
        row["queries"] = compact_feedback(row["queries"])
        data = dict(specification=spec, result=row, query_ledger=records, wall_s=row["resources"]["wall_s"],
                    paid_feedback_hash=paid_feedback_hash(records), new_physical_calls=0)
        study_replay.verify(data, ledger, spec["initial"], spec)
        write_json(path, data)


def launch(task, seed, jobs):
    start = perf_counter()
    try:
        run_batch(task, jobs)
    except Exception as exc:
        print("Failed", task["scene"], task["ads"], seed, jobs[0][1]["arm"], repr(exc), flush=True)
        raise
    print(task["scene"], task["ads"], seed, jobs[0][1]["mode"], jobs[0][1]["arm"],
          len(jobs), round(perf_counter() - start, 1), flush=True)


def measure(task, seed, files):
    """Read back every closed ledger, reconstruct endpoint and pre-query statistics."""
    plan = dict(specifications(task, seed))
    ledgers = Ledgers(task, plan.values()).ledgers
    results, calls, hashes, receipts = ({s:{} for s in STUDIES} for _ in range(4))
    errors, prediction_resources = [], {}
    prefix, order = orders(task, seed)
    y = task["labels"]
    for ((study, arm), (path, spec, call)), ledger in zip(plan.items(), ledgers, strict=True):
        data = read_json(path)
        files[path.relative_to(OUT).as_posix()] = sha256_file(path)
        result = study_replay.verify(data, ledger, spec["initial"], spec)
        results[study][arm] = result
        calls[study][arm] = call
        hashes[study][arm] = data["paid_feedback_hash"]
        receipts[study][arm] = data["query_ledger"], ledger.execute
        if arm.startswith("manifold"):
            assert all("rss_margin" not in q["feedback"]["safety"] for q in result["queries"])
        if arm in CANONICAL and study in ("discovery", "prediction"):
            record = scoring.audit(data, spec, task["cases"], task["rows"], ledger.execute,
                                   {"1.0":task["outside"]})
            errors.append(record["max_error"])
            if arm == "pooled":
                assert result["resources"]["device"] == "cuda"
            if study == "prediction":
                assert result["selected_indices"] == order
                prediction_resources[arm] = dict(costs(result, task["durations"])[0], paid=len(order))
        elif arm == "manifold" and study == "discovery":
            errors.append(audit(result, data["query_ledger"], task["cases"], ledger.execute, call[1]))
    methods, times, curves = {}, {}, {}
    for arm, result in results["discovery"].items():
        idx = result["selected_indices"]
        values, err = endpoints(idx, y, task["outside"])
        errors.append(err)
        ceiling = oracle_aurc(values["total"], len(idx), len(prefix))
        values.update(aurc_max=ceiling, efficiency=values["aurc"]/ceiling if ceiling else None,
                      cluster100=cluster_recall(task["groups"], idx))
        if arm != "random":
            source = results["prediction"].get(arm, result)
            values.update(fixed_metrics(source, order, y, initial=prefix))
        resources, times[arm] = costs(result, task["durations"])
        methods[arm] = dict(values, **resources)
        curves[arm] = y[idx].cumsum()
    assert all(t is not None for t in times.values())
    windows(methods, times, curves)
    ref = task["refs"][seed]
    ref.update(methods=methods)
    row = dict(ref, support=task["support"], error=max(errors), new_physical_calls=0,
               paid_feedback_hash=hashes["discovery"], prediction_resources=prediction_resources,
               prediction_hash=hashes["prediction"])
    output = dict(discovery=row)
    for study, t in (("cold_start", task), ("mismatch", task["reduced"])):
        output[study] = study_audit.measure(t, seed, study, prefix[:5] if study=="cold_start" else prefix,
                                           results[study], calls[study], hashes[study], receipts[study])
    return output


def verified():
    initialize_worker()
    gate = admitted()
    files = {}
    rows = dict(discovery=[], cold_start=[], mismatch=[])
    native_costs = {}
    for task in tasks(gate):
        scene, ads = task["scene"], task["ads"]
        raw = read_json(OUT/"native"/scene/ads/"resources.json")
        native_costs[scene+"/"+ads] = dict(raw, collisions=int(task["labels"].sum()),
            safe_quality=sum(r["quality"] is not None for r in task["rows"]),
            background_contacts=sum(r["background_contact"] for r in task["rows"]), unique_inputs=2000)
        for seed in SEEDS:
            for study, row in measure(task, seed, files).items():
                rows[study].append(row)
        print("verified", scene, ads, len(files), flush=True)
    n = len(native_costs)*len(SEEDS)
    assert len(files) == n*sum(map(len, STUDIES.values()))
    assert set(files) == {p.relative_to(OUT).as_posix() for p in (OUT/"paid").rglob("*.json.gz")}
    assert all(len(data)==n for data in rows.values())
    peak = max([r["error"] for data in rows.values() for r in data] +
               [v["max_error"] for v in native_costs.values()])
    assert 0 <= peak < 1e-12 and frozen()[0] == physical.FROZEN
    return dict(rows=rows, receipts=files, max_error=peak, calibration=physical.FROZEN,
                new_physical_calls=0, native=native_costs, admitted=gate["admitted"],
                admission_sha256=sha256_file(OUT/"admission_audit.json"),
                batch=read_json(OUT/"paid/batch.json"))


def main():
    physical.prepare_processes()
    physical.runtime()
    initialize_worker()
    gate = admitted()
    assert torch.cuda.is_available() and "4090 D" in torch.cuda.get_device_name(0)
    for a in gate["admitted"]:
        for scene in gate["candidates"][a]["passed_scenes"]:
            assert (OUT/"native"/scene/a/"resources.json").is_file()
    start = perf_counter()
    jobs = []
    # Reserve exactly one of the worker slots for both CUDA modes.
    with ThreadPoolExecutor(1) as gpu, ThreadPoolExecutor(physical.WORKERS - 1) as cpu:
        for task in tasks(gate):
            for seed in SEEDS:
                plan = dict(specifications(task, seed))
                for pool, group in ((gpu, [v for (_, a), v in plan.items() if a == "pooled"]),
                                    (cpu, [v for (_, a), v in plan.items() if a != "pooled"])):
                    jobs.append(pool.submit(launch, task, seed, group))
        for job in as_completed(jobs):
            job.result()
    assert frozen()[0] == physical.FROZEN
    path = OUT/"paid/batch.json"
    if not path.exists():
        freeze(path, dict(wall_s=perf_counter()-start, workers=physical.WORKERS, gpu_workers=1,
                          device=torch.cuda.get_device_name(0), batches=len(jobs), new_physical_calls=0))


if __name__ == "__main__":
    main()
