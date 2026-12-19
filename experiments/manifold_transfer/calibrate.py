"""History-only contest. Each seed runs in a spawned selector process with 12 fresh ledgers."""
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from experiments.initialization import initial_indices
from experiments.low_rate.matrix import paid
from experiments.low_rate.scoring import support
from experiments.parallel import initialize_worker
from experiments.query import QueryLedger, run_isolated
from experiments.storage import read_json, sha256_file, write_json
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer.joint_learning import load
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources
from testing_methods.manifold_transfer.selection import Settings, select

from .folds import BANKS, FORMAL_SCENARIOS, OUT, SEEDS, WORKERS, jobs
from .ledger import audit, costs, fixed_metrics
from .statistics import endpoints

FROZEN = OUT / "calibration_frozen.json"
HISTORY = OUT / "history"
COUPLED = (.675, .225, .10)
SYM = (.5, .25, .25)
HIST = (2/3, 1/6, 1/6)
LQ = "latent_quantile"
ARMS = {
    "coupled_k2": Settings(COUPLED, COUPLED, 2, LQ, .5),
    "coupled_k4": Settings(COUPLED, COUPLED, 4, LQ, .5),
    "d_sym_k2": Settings(SYM, SYM, 2, LQ, .5),
    "d_sym_k4": Settings(SYM, SYM, 4, LQ, .5),
    "d_hist_k2": Settings(HIST, SYM, 2, LQ, .5),
    "lq_050": Settings(HIST, SYM, 4, LQ, .5),
    "greedy": Settings(HIST, SYM, 4, "greedy", 0.),
    "lq_025": Settings(HIST, SYM, 4, LQ, .25),
    "lq_100": Settings(HIST, SYM, 4, LQ, 1.),
    "lq_linear": Settings(HIST, SYM, 4, "latent_quantile_linear", .5),
    "lq_cluster": Settings(HIST, SYM, 4, "lq_cluster", .5),
    "oc_100": Settings(HIST, SYM, 4, "option_convex", 1.),
}


class Ledgers:
    def __init__(self, held, arms, budget):
        cases = held.scenarios
        position = {s.scenario_id: i for i, s in enumerate(cases)}
        assert len(position) == len(cases)

        def reveal(case):
            i = position[case.scenario_id]
            return paid(case, dict(collision=bool(held.collision[i]), wall_s=0.), "binary")

        self.reveal = reveal
        self.ledgers = [QueryLedger(cases, budget, reveal, allow_registration=False) for _ in arms]
        self.records = []
        self.budget = budget*len(arms)
        self.length = budget

    def query(self, index, *, purpose):
        ledger = self.ledgers[len(self.records)//self.length]
        feedback = ledger.query(index, purpose=purpose)
        self.records.append(ledger.records[-1])
        return feedback


def batch(oracle, arms, **public):
    torch.set_num_threads(1)
    rows = [select(oracle, cfg=ARMS[name], **public) for name in arms]
    return dict(rows=rows, selected_indices=[i for r in rows for i in r["selected_indices"]],
                queries=[q for r in rows for q in r["queries"]])


def clusters(x, labels, radius):
    pos = np.flatnonzero(labels)
    if radius is None or len(pos) < 2:
        return []
    _, group = connected_components(cdist(x[pos], x[pos]) <= 1.5*radius, directed=False)
    return [set(pos[group == i]) for i in np.flatnonzero(np.bincount(group) >= 2)]


def cluster_recall(groups, order):
    return sum(not g.isdisjoint(order[:100]) for g in groups)/len(groups) if groups else None


def trial(folder, held, public, seed, offset, durations, outside, groups):
    path = folder / str(seed) / "contest.json.gz"
    budget = public["budget"]
    prefix = initial_indices(len(held.scenarios), 20, seed)
    if not path.exists():
        # Balance the first-use optimizer overhead across arms.
        arms = list(ARMS)
        arms = arms[offset:] + arms[:offset]
        transport = Ledgers(held, arms, budget)
        task = dict(public, initial=prefix)
        result = run_isolated(batch, dict(task, arms=arms), transport)
        rows = {}
        for name, row, ledger in zip(arms, result["rows"], transport.ledgers, strict=True):
            error = audit(row, ledger.records, held.scenarios, transport.reveal, dict(task, cfg=ARMS[name]))
            order = row["selected_indices"]
            resources, _ = costs(row, durations)
            rows[name] = dict(indices=order, labels=[r["feedback"]["collision"] for r in ledger.records],
                              snapshot=row["snapshot"], resources=resources, error=error)
        write_json(path, rows)
    rows = read_json(path)
    assert rows.keys() == ARMS.keys()
    values = {}
    for name, row in rows.items():
        idx = row["indices"]
        assert len(set(idx)) == len(idx) == budget and idx[:20] == prefix and row["error"] < 1e-12
        assert np.array_equal(held.collision[idx], row["labels"])
        metrics, error = endpoints(idx, held.collision, outside)
        metrics.update(fixed_metrics(row, prefix, held.collision))
        metrics.update(row["resources"])
        metrics.update(aurc100=endpoints(idx[:100], held.collision, outside)[0]["aurc"],
                       cluster100=cluster_recall(groups, idx), error=max(error, row["error"]))
        values[name] = metrics
    return values


def seconds(scene, held):
    if scene not in FORMAL_SCENARIOS:
        root = next(p for p in BANKS if p.name == scene)
        rows = read_json(root/"history/trials.json.gz")[held.source_id]
        records = {r["file_sha256"]: r["seconds"] for r in rows}
        return np.array([records[i] for i in held.provenance["record_ids"]])
    root = Path("results/k_shot_adaptation/physical/history")/scene/held.source_id
    times = []
    for case, key in zip(held.scenarios, held.provenance["record_ids"], strict=True):
        path = root / held.provenance["executions"][key]["execution"]
        record = read_json(path)
        assert record["scenario"]["scenario_id"] == case.scenario_id
        times.append(record["trajectory"][-1]["time_s"])
    return np.array(times)


def submit(pool, job, index):
    scene, _, direction, train, held = job
    folder = HISTORY / scene / held.source_id / str(direction)
    receipt = read_json(folder/"training.json")
    assert receipt["kernel"] == sha256_file(folder/"target_kernel.pt")
    assert receipt["validation"] == [c.scenario_id for c in held.scenarios]
    base, spec = load(folder/"target_kernel.pt")
    assert spec["history_fingerprints"] == archive_fingerprints(train)
    assert held.source_id not in spec["history_fingerprints"]
    sources = build_sources(base, train, held.scenarios, MarginScale(**spec["margin_scale"]))
    a = scene in FORMAL_SCENARIOS
    public = dict(x=held.x, budget=200 if a else 180, base=base, sources=sources)
    hx = np.concatenate([h.x[h.collision] for h in train])
    info, masks = support(hx, held.x, held.collision)
    groups = clusters(held.x, held.collision, info["radius"])
    durations = seconds(scene, held)
    assert np.isfinite(durations).all() and min(durations) >= 0
    tasks = [pool.submit(trial, folder, held, public, seed, (index*len(SEEDS)+j) % len(ARMS),
                         durations, masks["1.0"], groups) for j, seed in enumerate(SEEDS)]
    cohort = "A" if a else ("先导" if scene == BANKS[0].name else "确认")
    fold = dict(platform="A" if a else "B", cohort=cohort, scene=scene, held=held.source_id,
                direction=direction, total=int(held.collision.sum()), radius=info["radius"],
                outside=info["outside"]["1.0"], clusters=len(groups), kernel=receipt["kernel"])
    return fold, tasks


def main():
    initialize_worker()
    start = perf_counter()
    files = [Path(__file__).with_name(name+".py") for name in ("calibrate", "ledger", "folds", "statistics")]
    files.extend(Path("testing_methods/manifold_transfer").glob("*.py"))
    protocol = dict(arms={k: asdict(v) for k, v in ARMS.items()}, seeds=SEEDS, workers=WORKERS,
                    code={p.name: sha256_file(p) for p in files}, native=0, torch_threads=1)
    path = HISTORY/"protocol.json"
    if path.exists():
        assert read_json(path) == json.loads(json.dumps(protocol))
    else:
        write_json(path, protocol)
    results, pending = [], deque()

    def collect():
        fold, tasks = pending.popleft()
        fold["seeds"] = [task.result() for task in tasks]
        results.append(fold)
        print(len(results), fold["scene"], fold["held"], fold["direction"], perf_counter()-start, flush=True)

    # Threads service the evaluator pipes only. run_isolated spawns one CPU process per task.
    with ThreadPoolExecutor(WORKERS) as pool:
        for index, job in enumerate(jobs()):
            pending.append(submit(pool, job, index))
            if len(pending) >= 6:
                collect()
        while pending:
            collect()
    assert len(results) == 96
    write_json(HISTORY/"paired.json.gz", dict(protocol=protocol, folds=results, wall_s=perf_counter()-start))


if __name__ == "__main__":
    main()
