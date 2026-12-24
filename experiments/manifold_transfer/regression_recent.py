"""Stopped online baselines for the registered fixed-suite weight changes."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.costs import measure_resources
from experiments.low_rate.matrix import paid
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.rss import measurement_contract, trajectory_margin
from experiments.storage import compact_feedback, read_json, sha256_file, write_json
from testing_methods.baselines import recent
from testing_methods.common.response import archive_fingerprints

from .banks import archived, regression
from .evaluate import frozen
from .folds import OUT, WORKERS
from .ledger import SuiteLedger, costs, windows
from .statistics import endpoints
from .study_replay import verify

CACHE = OUT / "paid/regression_recent"
ARMS = ("hyperbo", "huang_bo_rf")


def train(history):
    """Separate independent GP likelihoods for noncoincident paid designs."""
    assert history and all(a.role == "history" for a in history)
    if all(np.array_equal(a.x, history[0].x) for a in history):
        return recent.train(history, "hyperbo")
    designs = [
        (
            torch.as_tensor(a.x, dtype=torch.double),
            torch.from_numpy(recent.objective(a.collision, a.continuous_margin))[None],
        )
        for a in history
    ]
    torch.manual_seed(recent.SEED)
    model = recent.Prior(history[0].x.shape[1]).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for i in range(recent.STEPS + 1):
        optimizer.zero_grad()
        loss = sum(recent.negative_log_likelihood(model, x, y) for x, y in designs)
        losses.append(float(loss.detach()))
        if i < recent.STEPS:
            loss.backward()
            optimizer.step()
    assert np.isfinite(losses).all()
    return dict(weights=model.state_dict(), losses=losses)


@measure_resources
def select(oracle, x, initial, budget, method, seed, prior=None):
    torch.set_num_threads(1)
    rf = method == "huang_bo_rf"
    assert rf == (prior is None)
    x = np.asarray(x, dtype=np.float32 if rf else np.float64)
    remaining = np.ones(len(x), bool)
    idx, labels, margins, queries = [], [], [], []
    t0 = len(initial)
    for step in range(budget):
        start = perf_counter()
        if not step and not rf:
            gp = recent.frozen_gp(method, torch.from_numpy(x), prior)
        if step >= t0:
            state = (
                recent.forest(x, idx, labels, margins, seed, step == t0)
                if rf
                else recent.condition(gp, idx, labels, margins)
            )
        ready = perf_counter()
        value = None
        if step < t0:
            i = int(initial[step])
        else:
            pool = np.flatnonzero(remaining)
            if rf:
                scores, p = recent.rf_predict(state, x[pool])
            else:
                scores, p = recent.predict(gp, state, idx, pool)
                scores = scores.numpy()
            assert np.isfinite(scores).all()
            if step == t0:
                snapshot = dict(indices=pool.tolist(), probabilities=p.tolist())
            j = int(scores.argmax())
            i, value = int(pool[j]), float(scores[j])
        assert remaining[i]
        selection_s = perf_counter() - ready
        feedback = oracle.query(i, purpose="initial" if step < t0 else "target")
        update = perf_counter()
        remaining[i] = False
        idx.append(i)
        labels.append(feedback.collision)
        margins.append(feedback.safety.rss_margin)
        queries.append(
            dict(
                query=step + 1,
                index=i,
                feedback=feedback.to_dict(),
                score=value,
                selection_s=selection_s,
                adaptation_s=ready - start + (perf_counter() - update),
            )
        )
        if oracle.stopped:
            break
    return dict(selected_indices=idx, queries=queries, snapshot=snapshot)


def directory(task):
    return CACHE / task["scene"] / task["ads"] / task["version"]


def margins(task):
    (path,) = [Path(p) for p, v in task["inputs"].items() if v == task["digest"]]
    truth = read_json(path)
    errors, rss = [], []
    for i, (case, feedback) in enumerate(zip(task["cases"], truth["feedback"], strict=True)):
        native = read_json(path.parent / f"{i:06d}.json.gz")
        trace = native["trajectory"]
        assert native["feedback"] == feedback and feedback["scenario_id"] == case.scenario_id
        assert native["checkpoint_sha256"] == truth["checkpoint_sha256"]
        assert native["scenario"]["scenario_id"] == case.scenario_id
        assert trace[-1]["time_s"] == task["durations"][i]
        assert any(r["collision"] for r in trace) == feedback["collision"] == task["labels"][i]
        assert feedback["rss_contract"] == measurement_contract()
        value = trajectory_margin(trace)["minimum_margin"]
        errors.append(abs(value - feedback["safety"]["rss_margin"]))
        rss.append(value)
    assert np.isfinite(rss).all() and np.isfinite(errors).all() and max(errors) < 1e-12
    return dict(digest=task["digest"], rss=rss, error=max(errors))


def prepare():
    from experiments.comparisons.regression.matrix import scene_tasks

    inputs = []
    seen = set()
    for task in regression():
        policy, scene, version = (task[k] for k in ("ads", "scene", "version"))
        if (policy, scene) not in seen:
            seen.add((policy, scene))
            sources = {v: h for _, _, v, _, _, _, h, *_ in scene_tasks(policy, scene)}
        history = sources[version]
        assert [a.source_id for a in history] == task["sources"]["names"]
        assert not {c.coordinate() for c in task["cases"]}.intersection(
            c.coordinate() for a in history for c in a.scenarios
        )
        folder = directory(task)
        path = folder / "hyperbo.pt"
        if not path.with_suffix(".json").exists():
            start = perf_counter()
            prior = train(history)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(prior, path)
            write_json(
                path.with_suffix(".json"),
                dict(
                    history=archive_fingerprints(history),
                    wall_s=perf_counter() - start,
                    sha256=sha256_file(path),
                    losses=prior["losses"],
                ),
            )
        meta = read_json(path.with_suffix(".json"))
        assert meta["history"] == archive_fingerprints(history) and meta["sha256"] == sha256_file(
            path
        )
        path = folder / "margins.json.gz"
        if not path.exists():
            write_json(path, margins(task))
        data = read_json(path)
        assert data["digest"] == task["digest"] and data["error"] < 1e-12
        for row, value in zip(task["rows"], data["rss"], strict=True):
            row["rss"] = value
        task.update(offline=meta, error=data["error"])
        inputs.append(task)
        print("prepared", scene, policy, version, flush=True)
    assert len(inputs) == 18
    return sorted(inputs, key=lambda t: -t["estimate"])


def run(task, method):
    (seed,) = task["seeds"]
    prefix, cases = task["prefix"], task["cases"]
    folder = directory(task)
    path = folder / (method + ".json.gz")
    spec = dict(
        digest=task["digest"],
        method=method,
        seed=seed,
        initial=prefix,
        inputs=task["inputs"],
        prior=task["offline"]["sha256"] if method == "hyperbo" else None,
        recent=sha256_file(Path(recent.__file__)),
    )
    positions = {c.scenario_id: i for i, c in enumerate(cases)}

    def reveal(c):
        return paid(c, task["rows"][positions[c.scenario_id]], "strict")

    ledger = SuiteLedger(cases, reveal, int(task["labels"].sum()))
    if not path.exists():
        public = dict(x=task["x"], initial=prefix, budget=len(cases), seed=seed, method=method)
        if method == "hyperbo":
            public["prior"] = torch.load(
                folder / "hyperbo.pt", weights_only=True, map_location="cpu"
            )
        result = run_isolated(select, public, ledger, signal_evaluator_stop=True)
        records = compact_feedback(ledger.records)
        result["queries"] = compact_feedback(result["queries"])
        write_json(
            path,
            dict(
                specification=spec,
                result=result,
                query_ledger=records,
                paid_feedback_hash=paid_feedback_hash(records),
                new_physical_calls=0,
            ),
        )
    data = read_json(path)
    ledger.budget = len(data["query_ledger"])
    result = verify(data, ledger, prefix, spec)
    assert all(np.isfinite(q["score"]) for q in result["queries"][len(prefix) :])
    return result


def measure(task, results, digest):
    row = {k: task[k] for k in ("library", "scene", "ads", "version", "digest", "offline")}
    prefix, labels = task["prefix"], task["labels"]
    (seed,) = task["seeds"]
    folder = OUT / "paid/regression" / task["scene"] / task["ads"] / task["version"] / str(seed)
    files, methods, times, curves = {}, {}, {}, {}
    paths = dict(task["receipts"], manifold=folder / "result.json.gz")
    for arm, path in paths.items():
        if arm != "joint":
            results[arm] = archived(path, task["cases"], labels, prefix, files)
    errors = [task["error"]]
    for arm, result in results.items():
        idx = result["selected_indices"]
        values, err = endpoints(idx, labels, None, task["previous"])
        errors.append(err)
        resources, times[arm] = costs(result, task["durations"])
        assert times[arm] is not None
        methods[arm] = dict(values, **resources)
        curves[arm] = labels[idx].cumsum()
    assert len(methods) == 7
    windows(methods, times, curves)
    return dict(
        row,
        methods=methods,
        error=max(errors),
        new_physical_calls=0,
        seed=seed,
        initial=prefix,
        calibration=digest,
        receipts=files,
    )


def main():
    initialize_worker()
    digest, _ = frozen()
    start = perf_counter()
    tasks = prepare()
    released = perf_counter()
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {(i, a): pool.submit(run, task, a) for i, task in enumerate(tasks) for a in ARMS}
        for n, job in enumerate(as_completed(jobs.values()), 1):
            print(n, len(job.result()["queries"]), perf_counter() - released, flush=True)
    rows = [measure(t, {a: jobs[i, a].result() for a in ARMS}, digest) for i, t in enumerate(tasks)]
    assert frozen()[0] == digest
    if not (CACHE / "batch.json").exists():
        write_json(
            CACHE / "batch.json",
            dict(
                preparation_s=released - start, workers=WORKERS, replay_s=perf_counter() - released
            ),
        )
    write_json(CACHE / "metrics.json.gz", rows)
    from .paired_reports import regression_table

    regression_table()


if __name__ == "__main__":
    main()
