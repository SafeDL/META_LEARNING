"""Shared closed-bank replay for discovery interventions."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.low_rate.matrix import paid
from experiments.parallel import initialize_worker
from experiments.query import QueryLedger, run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback, read_json, write_json, sha256_file

from . import study_inputs, study_replay
from .banks import archived, controls, orders
from .evaluate import frozen, RECENT
from .folds import BANKS, OUT, SEEDS
from .priors import load_priors
from .robustness_reports import record
from .study_audit import calculate


def tasks():
    from .expansion_ablations import expansion

    initialize_worker()
    frozen()
    inputs = []
    for t in study_inputs.tasks("ablations"):
        t.pop("collision")
        if t["library"] == "B":
            t["root"] = next(p for p in BANKS if p.name == t["scene"])
        inputs.append(t)
    for t in expansion():
        if "removed" not in t:
            t.pop("collision")
            t["expanded"] = True
            inputs.append(t)
    for task in inputs:
        assert np.isfinite([r["rss"] for r in task["rows"]]).all()
        task["priors"] = load_priors(task["scene"])
        task["low"] = task["library"] == "B" or not task["refs"][11]["saturated"]
    assert len(inputs) == 74 and sum(t["low"] for t in inputs) == 43
    assert len(set(t["ads"] for t in inputs if t["low"])) == 17
    return inputs


def receipts(task, seed):
    folder = Path(task["scene"]) / task["ads"] / str(seed)
    if task.get("expanded"):
        for arm in task["refs"][seed]["methods"]:
            if arm != "joint":
                yield arm, OUT / "platform_b_expansion/paid" / folder / "discovery" / (
                    arm + ".json.gz"
                ), False
        return
    for arm, path, separate in controls(task, seed, "discovery"):
        if arm != "joint":
            yield arm, path, separate
    for arm in (
        task["library"],
        *RECENT,
        *(["strict_A"] if task["library"] == "A" else []),
    ):
        name = {"A": "manifold", "B": "manifold", "strict_A": "strict"}.get(arm, arm)
        yield name, OUT / "paid" / arm / folder / "result.json.gz", False


def read_receipt(task, seed, path, separate=False):
    prefix, _ = orders(task, seed)
    return archived(path, task["cases"], task["labels"], prefix, {}, separate=separate)


def clean(task, seed, arm):
    if arm == "online_rank_rss":
        name = "expansion_ablations" if task.get("expanded") else "ablations"
        path = study_replay.path_for(name, task, seed, arm)
        result = read_receipt(task, seed, path)
        values, err = calculate(task, result, *orders(task, seed))
    else:
        values = task["refs"][seed]["methods"][arm]
    return dict(
        values,
        censored=1 - values["reach90"] if values["reach90"] is not None else None,
    )


def select_batch(oracle, calls):
    initialize_worker()
    results = [fn(oracle=oracle, **args) for fn, args in calls]
    return dict(
        rows=results,
        selected_indices=[i for r in results for i in r["selected_indices"]],
        queries=[q for r in results for q in r["queries"]],
    )


def replay(name, task, seed, jobs, *, read_only=False):
    """jobs maps a method to selector, public inputs, feedback channel, perturbation and provenance."""
    folder = OUT / "paid" / name / task["scene"] / task["ads"] / str(seed)
    paths = {k: folder / (k + ".json.gz") for k in jobs}
    ids = {c.scenario_id: i for i, c in enumerate(task["cases"])}
    prefix, order = orders(task, seed)
    base = record(task, seed)
    base.update(initial=prefix, budget=task["budget"])
    specs, ledgers = {}, {}
    for key, (fn, args, channel, transform, provenance) in jobs.items():

        def reveal(case, ch=channel, perturb=transform):
            i = ids[case.scenario_id]
            execution = paid(case, task["rows"][i], ch)
            return execution if perturb is None else perturb(i, execution)

        ledgers[key] = QueryLedger(
            task["cases"], task["budget"], reveal, allow_registration=False
        )
        specs[key] = dict(
            digest=task["digest"],
            seed=seed,
            initial=prefix,
            arm=key,
            feedback=channel,
            calibration=task["refs"][seed]["calibration"],
            **provenance,
        )
    missing = [k for k in jobs if not paths[k].exists()]
    if missing:
        assert not read_only, paths[missing[0]]
        transport = study_replay.Transport(task, task["budget"], [])
        transport.ledgers = [ledgers[k] for k in missing]
        transport.budget = task["budget"] * len(missing)
        results = run_isolated(
            select_batch, dict(calls=[jobs[k][:2] for k in missing]), transport
        )
        for k, r in zip(missing, results["rows"], strict=True):
            records = compact_feedback(ledgers[k].records)
            r["queries"] = compact_feedback(r["queries"])
            write_json(
                paths[k],
                dict(
                    result=r,
                    specification=specs[k],
                    query_ledger=records,
                    paid_feedback_hash=paid_feedback_hash(records),
                    new_physical_calls=0,
                ),
            )
    rows = {}
    for k, path in paths.items():
        data = read_json(path)
        result = study_replay.verify(data, ledgers[k], prefix, specs[k])
        values, err = calculate(task, result, prefix, order)
        values.update(
            censored=1 - values["reach90"] if values["reach90"] is not None else None,
            slot_s=values["selection_s"] / values["paid"],
        )
        base["error"] = max(base["error"], err)
        base["receipts"][k] = data["paid_feedback_hash"]
        base["methods"][k] = values
        rows[k] = result
    return base, rows


def dispatch(fn, tasks, *args):
    initialize_worker()
    start = perf_counter()
    with ThreadPoolExecutor(16) as pool:
        jobs = [pool.submit(fn, t, s, *args) for t in tasks for s in SEEDS]
        for n, j in enumerate(as_completed(jobs), 1):
            j.result()
            if n % 5 == 0:
                print(n, len(jobs), perf_counter() - start, flush=True)
    return [j.result() for j in jobs]
