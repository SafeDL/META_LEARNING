"""Complete discovery and missing-paradigm interventions on the sealed platforms."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter

import numpy as np

from experiments.low_rate import confirmation_bank, ramp_models
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback, read_json, write_json

from . import study_inputs
from . import study_replay as replay
from .banks import discovery, orders
from .calibrate import clusters
from .evaluate import frozen
from .folds import BANKS, OUT, SEEDS, WORKERS, histories
from .ledger import audit
from .study_audit import calculate, intervention
from .subset_training import MODELS

EXTRA = "expansion_ablations"
MISSING = "mismatch_gating"
GATES = ("flat_uniform", "online_rank_rss")


def expansion():
    from .expansion_replay import admitted, native

    gate = admitted()
    refs = read_json(OUT / "platform_b_expansion.json.gz")["rows"]["discovery"]
    for j, root in enumerate(BANKS):
        scene = root.name
        history, _ = histories(scene)
        spec = read_json(root / "registration.json")
        domain, cases = (confirmation_bank if j else ramp_models).public(spec, "target")
        model = study_inputs.original(scene, history, cases)
        model["collision"] = study_inputs.original(scene, history, cases, True)
        for ads in gate["admitted"]:
            records = {r["seed"]: r for r in refs if (r["ads"], r["scene"]) == (ads, scene)}
            if not records:
                continue
            digest, rows = native(gate, root, ads, spec)
            task = discovery(
                "B",
                scene,
                ads,
                cases,
                domain,
                rows,
                model["base"],
                model["sources"],
                history,
                digest=digest,
                slot=f"MD-S{j+1}",
            )
            task.update(model, refs=records)
            task["groups"] = clusters(task["x"], task["labels"], task["support"]["radius"])
            assert sorted(records) == SEEDS
            assert all(
                r["digest"] == digest
                and r["support"] == task["support"]
                and r["clusters"] == len(task["groups"])
                for r in records.values()
            )
            yield task
            removed = "learning" if ads == "coptidice" else "planning"
            yield dict(task, **study_inputs.reduced(scene, removed, history, cases))


def paid_batch(task, seed, directory, calls, specs):
    paths = {a: directory / (a + ".json.gz") for a in calls}
    missing = [a for a in calls if not paths[a].exists()]
    if missing:
        transport = replay.Transport(task, task["budget"], [calls[a] for a in missing])
        public = dict(calls=[calls[a][:2] for a in missing])
        result = run_isolated(replay.batch, public, transport)
        for a, row, ledger in zip(missing, result["rows"], transport.ledgers, strict=True):
            records = compact_feedback(ledger.records)
            row["queries"] = compact_feedback(row["queries"])
            write_json(
                paths[a],
                dict(
                    specification=specs[a],
                    result=row,
                    query_ledger=records,
                    paid_feedback_hash=paid_feedback_hash(records),
                    new_physical_calls=0,
                ),
            )
    ledgers = replay.Transport(task, task["budget"], calls.values()).ledgers
    prefix, order = orders(task, seed)
    methods, hashes, weights, errors = {}, {}, {}, []
    for arm, ledger in zip(calls, ledgers, strict=True):
        saved = read_json(paths[arm])
        result = replay.verify(saved, ledger, prefix, specs[arm])
        public = calls[arm][1]
        if "cfg" in public:
            if "arm" in public:
                errors.append(intervention(result, public))
            else:
                errors.append(
                    audit(result, saved["query_ledger"], task["cases"], ledger.execute, public)
                )
            weights[arm] = [q["weights"] for q in result["queries"]]
        values, err = calculate(task, result, prefix, order)
        errors.append(err)
        methods[arm] = values
        hashes[arm] = saved["paid_feedback_hash"]
    assert np.isfinite(errors).all() and max(errors) < 1e-12
    return dict(
        methods=methods,
        paid_feedback_hash=hashes,
        weights=weights,
        error=max(errors),
        new_physical_calls=0,
    )


def run(task, seed):
    mismatch = "removed" in task
    study = MISSING if mismatch else EXTRA
    arms = (
        GATES
        if mismatch
        else (("lse_straddle",) if task["library"] == "A" else replay.roster("ablations", "B"))
    )
    prefix, _ = orders(task, seed)
    budget = task["budget"]
    calls, specs = {}, {}
    for a in arms:
        arm = a + "_mismatch" if mismatch else a
        calls[arm] = replay.inputs(task, a, prefix, budget, seed)
        specs[arm] = replay.identity(task, seed, arm, prefix, budget)
    directory = replay.path_for(study, task, seed, arms[0]).parent
    data = paid_batch(task, seed, directory, calls, specs)
    if mismatch:
        data.update(removed=task["removed"], subset_sha256=task["subset_sha256"])
    write_json(directory / "metrics.json.gz", data)
    return study, task["ads"], seed


def complete_straddle():
    refs = study_inputs.references()
    low = [k for k, v in refs.items() if v[11]["library"] == "A" and not v[11]["saturated"]]
    assert len(low) == 17
    batch = OUT / "paid" / EXTRA / "straddle.json"
    if batch.exists():
        return
    start = perf_counter()
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = [
            pool.submit(run, task, seed)
            for task in study_inputs.tasks("ablations", only=low)
            for seed in SEEDS
        ]
        for job in as_completed(pending):
            job.result()
    write_json(batch, dict(wall_s=perf_counter() - start, workers=WORKERS, jobs=len(pending)))


def main():
    initialize_worker()
    digest, _ = frozen()
    assert len(list(MODELS.glob("*/*/receipt.json"))) == 24
    start = perf_counter()
    with ThreadPoolExecutor(WORKERS) as pool:
        tasks = [pool.submit(run, task, seed) for task in expansion() for seed in SEEDS]
        tasks.extend(
            pool.submit(run, task, seed)
            for task in study_inputs.tasks("mismatch")
            for seed in SEEDS
        )
        assert len(tasks) == 400
        for i, future in enumerate(as_completed(tasks), 1):
            result = future.result()
            if i % 10 == 0:
                print(i, result, perf_counter() - start, flush=True)
    assert frozen()[0] == digest
    path = OUT / "paid" / EXTRA / "batch.json"
    if not path.exists():
        write_json(path, dict(wall_s=perf_counter() - start, workers=WORKERS, jobs=len(tasks)))
    from .paired_reports import ablations

    ablations()


if __name__ == "__main__":
    main()
