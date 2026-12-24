"""Six history-only arms. No fitting of offline kernels or calibration writes."""

import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.initialization import initial_indices
from experiments.low_rate.scoring import support
from experiments.manifold_transfer.reports import report_path
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.storage import read_json, sha256_file, write_json
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer.joint_learning import load
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources
from testing_methods.manifold_transfer.selection import Settings, select

from .antihijack_report import publish
from .calibrate import HISTORY, SYM, Ledgers, cluster_recall, clusters, seconds
from .folds import BANKS, FORMAL_SCENARIOS, OUT, SEEDS, WORKERS, jobs
from .ledger import audit, costs, fixed_metrics
from .statistics import endpoints

THIRD = (1/3, 1/3, 1/3)
ARMS = {
    "greedy_sym": Settings(SYM, SYM, 4, "greedy", 0.),
    "branch_lq": Settings(SYM, SYM, 4, "branch_lq", .5),
    "mix_quantile": Settings(SYM, SYM, 4, "mix_quantile", .5),
    "reducible_lq": Settings(SYM, SYM, 4, "reducible_lq", .5),
    "prior_third": Settings(THIRD, THIRD, 4, "latent_quantile", .5),
    "flat_uniform": Settings(None, None, 4, "latent_quantile", .5),
}
REFERENCES = ("d_sym_k4", "lq_050")
HISTORY_ROOTS = [HISTORY, Path("results/k_shot_adaptation/data/history"),
                 Path("results/k_shot_adaptation/physical/history"), *(p/"history" for p in BANKS)]
INPUTS = {OUT/"contest.json.gz", *(p/"registration.json" for p in BANKS),
          *(p/"models/safety.json.gz" for p in BANKS[1:])}


def history_only(event, args):
    """Deny any results file outside the historical inputs and this run's outputs."""
    if event != "open" or not isinstance(args[0], str) or "results" not in args[0].lower():
        return
    path = Path(os.path.abspath(args[0]))
    if not path.is_relative_to(Path.cwd() / "results"):
        return
    path = path.relative_to(Path.cwd())
    if path.name in {"antihijack.json.gz", "antihijack.json.tmp", "antihijack.md"}:
        if path.parent == OUT or path == report_path("antihijack") or path.is_relative_to(HISTORY):
            return
    if args[1] in ("r", "rb") and (path in INPUTS or any(path.is_relative_to(p) for p in HISTORY_ROOTS)):
        return
    raise PermissionError(path)


def batch(oracle, arms, **public):
    torch.set_num_threads(1)
    rows = [select(oracle, cfg=ARMS[name], **public) for name in arms]
    return dict(rows=rows, selected_indices=[i for r in rows for i in r["selected_indices"]],
                queries=[q for r in rows for q in r["queries"]])


def trial(folder, held, public, seed, offset, durations, outside, groups):
    folder = folder / str(seed)
    path = folder / "antihijack.json.gz"
    budget = public["budget"]
    prefix = initial_indices(len(held.scenarios), 20, seed)
    contest = read_json(folder / "contest.json.gz")
    rows = {name: contest[name] for name in REFERENCES}
    assert all(r["indices"][:20] == prefix for r in rows.values())
    if not path.exists():
        names = list(ARMS)
        names = names[offset:] + names[:offset]
        transport = Ledgers(held, names, budget)
        task = dict(public, initial=prefix)
        result = run_isolated(batch, dict(task, arms=names), transport)
        saved = {}
        for name, row, ledger in zip(names, result["rows"], transport.ledgers, strict=True):
            checks = {}
            error = audit(row, ledger.records, held.scenarios, transport.reveal,
                          dict(task, cfg=ARMS[name]), residuals=checks)
            resources, _ = costs(row, durations)
            saved[name] = dict(indices=row["selected_indices"], snapshot=row["snapshot"],
                               labels=[r["feedback"]["collision"] for r in ledger.records],
                               resources=resources, error=error, residuals=checks)
        write_json(path, saved)
    saved = read_json(path)
    assert saved.keys() == ARMS.keys()
    rows.update(saved)
    values = {}
    for name, row in rows.items():
        idx = row["indices"]
        assert len(set(idx)) == len(idx) == budget and idx[:20] == prefix
        assert np.array_equal(held.collision[idx], row["labels"])
        if name in ARMS:
            assert row["error"] == max(row["residuals"].values())
            if ARMS[name].w0 == SYM:
                assert row["snapshot"] == rows["d_sym_k4"]["snapshot"]
        metrics, err = endpoints(idx, held.collision, outside)
        early, early_err = endpoints(idx[:100], held.collision, outside)
        metrics.update(fixed_metrics(row, prefix, held.collision))
        metrics.update(row["resources"])
        metrics.update(aurc100=early["aurc"], cluster100=cluster_recall(groups, idx),
                       error=max(err, early_err, row["error"]))
        assert metrics["error"] < 1e-12 and metrics["gpu_mb"] == 0
        assert metrics["equivalent_s"] == float(durations[idx].sum())
        if name in ARMS:
            metrics["residuals"] = row["residuals"]
        values[name] = metrics
    return values


def submit(pool, job, index):
    scene, _, direction, train, held = job
    folder = HISTORY / scene / held.source_id / str(direction)
    receipt = read_json(folder / "training.json")
    assert receipt["kernel"] == sha256_file(folder / "target_kernel.pt")
    assert receipt["validation"] == [c.scenario_id for c in held.scenarios]
    assert held.role == "history" and all(a.role == "history" for a in train)
    base, spec = load(folder / "target_kernel.pt")
    assert spec["history_fingerprints"] == archive_fingerprints(train)
    assert held.source_id not in spec["history_fingerprints"]
    sources = build_sources(base, train, held.scenarios, MarginScale(**spec["margin_scale"]))
    a = scene in FORMAL_SCENARIOS
    assert len(train) == (7 if a else 3)
    public = dict(x=held.x, budget=200 if a else 180, base=base, sources=sources)
    hx = np.concatenate([h.x[h.collision] for h in train])
    info, masks = support(hx, held.x, held.collision)
    groups = clusters(held.x, held.collision, info["radius"])
    durations = seconds(scene, held)
    assert np.isfinite(durations).all() and durations.min() >= 0
    tasks = [pool.submit(trial, folder, held, public, seed, (index*len(SEEDS)+j) % len(ARMS),
                         durations, masks["1.0"], groups) for j, seed in enumerate(SEEDS)]
    fold = dict(id=f"{scene}/{held.source_id}/{direction}", platform="A" if a else "B",
                cohort="A" if a else ("先导" if scene == BANKS[0].name else "确认"),
                scene=scene, held=held.source_id, direction=direction, sources=len(train),
                total=int(held.collision.sum()), radius=info["radius"],
                outside=info["outside"]["1.0"], clusters=len(groups), kernel=receipt["kernel"])
    return fold, tasks


def main():
    initialize_worker()
    start = perf_counter()
    protocol = read_json(HISTORY / "protocol.json")
    assert protocol["seeds"] == SEEDS == [11, 23, 37, 53, 71] and WORKERS == 16
    refs = {name: protocol["arms"][name] for name in REFERENCES}
    assert refs["d_sym_k4"]["w0"] == list(SYM)
    assert refs["lq_050"]["w0"] == [2/3, 1/6, 1/6]
    for cfg in refs.values():
        assert cfg["share_target"] == list(SYM) and cfg["k"] == 4
        assert cfg["acquisition"] == "latent_quantile" and cfg["kappa"] == .5
    paths = [Path(__file__).with_name(name+".py") for name in
             ("antihijack", "antihijack_report", "calibrate", "ledger", "folds", "statistics")]
    paths.extend(Path("testing_methods/manifold_transfer").glob("*.py"))
    plan = dict(arms={a: asdict(v) for a, v in ARMS.items()}, references=refs, seeds=SEEDS,
                workers=WORKERS, torch_threads=1, native=0, bootstrap=10000, bootstrap_seed=202,
                code={p.name: sha256_file(p) for p in paths})
    folds, pending = [], deque()

    def collect():
        fold, tasks = pending.popleft()
        fold["seeds"] = [task.result() for task in tasks]
        folds.append(fold)
        print(len(folds), fold["id"], round(perf_counter()-start, 2), flush=True)

    # Only the evaluator services pipes in threads. Each seed has a spawned selector process.
    with ThreadPoolExecutor(WORKERS) as pool:
        for index, job in enumerate(jobs()):
            pending.append(submit(pool, job, index))
            if len(pending) >= 6:
                collect()
        while pending:
            collect()
    assert len({f["id"] for f in folds}) == len(folds) == 96
    assert plan["code"] == {p.name: sha256_file(p) for p in paths}
    publish(folds, plan, perf_counter()-start)


if __name__ in ("__main__", "__mp_main__"):
    sys.addaudithook(history_only)

if __name__ == "__main__":
    main()
