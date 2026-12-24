"""Run only the registered main comparisons after historical calibration is frozen."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.executions import ExecutionBank
from experiments.low_rate.matrix import paid
from experiments.low_rate.selection import arm_inputs
from experiments.parallel import initialize_worker
from experiments.query import QueryLedger, run_isolated
from experiments.resume import paid_feedback_hash
from experiments.source_registration import source_contract_matches
from experiments.storage import compact_feedback, freeze, read_json, sha256_file, write_json
from testing_methods.baselines import joint_selection
from testing_methods.manifold_transfer.selection import Settings

from .banks import archived, controls, highway, metadrive, orders, regression
from .calibrate import FROZEN, cluster_recall, clusters
from .folds import OUT, WORKERS
from .ledger import costs, diagnostics, fixed_metrics, replay, windows
from .lock import CONFIG, hashes
from .statistics import endpoints


def frozen():
    digest = sha256_file(FROZEN)
    assert digest == FROZEN.with_suffix(".sha256").read_text()
    record = read_json(FROZEN)
    for key, expected in hashes().items():
        assert record[key] == expected
    params = record["settings"]
    for k in ("share_target", "w0"):
        params[k] = tuple(params[k])
    cfg = Settings(**params)
    assert cfg == CONFIG
    return digest, cfg


RECENT = ("huang_bo_rf", "hyperbo", "atslg")


def comparison(task, identity, method):
    from testing_methods.baselines import recent

    prefix, seed = identity["initial"], identity["seed"]
    cases, rows = task["cases"], task["rows"]
    budget = task["budget"]
    strict = method == "strict"
    folder = "strict_A" if strict else method
    path = OUT/"paid"/folder/task["scene"]/task["ads"]/str(seed)/"result.json.gz"
    channel = "binary" if method == "atslg" else "strict"
    positions = {c.scenario_id:i for i,c in enumerate(cases)}
    assert len(positions) == len(cases)

    def reveal(case):
        return paid(case, rows[positions[case.scenario_id]], channel)

    spec = dict(identity, method=method, feedback=channel,
                code=sha256_file(Path((joint_selection if strict else recent).__file__)))
    if method in ("hyperbo", "atslg"):
        spec["prior"] = task["priors"][method][0]
    if not path.exists():
        ledger = QueryLedger(cases, budget, reveal, allow_registration=False)
        if strict:
            selector = joint_selection.select
            public = dict(candidates=cases, domain=task["domain"], initial_indices=prefix,
                          budget=budget, snapshot_counts=(len(prefix),), raw_only=True,
                          joint_online=True, ucb=False, lambda_r=.1, lambda_w=.1,
                          **arm_inputs("strict", task["x"].shape[1], {}))
        else:
            selector = recent.select
            public = dict(x=task["x"], initial=prefix, budget=budget, method=method, seed=seed)
            if "prior" in spec:
                public["prior"] = task["priors"][method][1]
        start = perf_counter()
        result = run_isolated(selector, public, ledger)
        write_json(path, dict(specification=spec, result=result, query_ledger=ledger.records,
                              paid_feedback_hash=paid_feedback_hash(ledger.records),
                              wall_s=perf_counter()-start, new_physical_calls=0))
    data = read_json(path)
    saved = data["specification"]
    if strict and saved["code"] != spec["code"]:
        assert source_contract_matches(
            {"testing_methods/history_transfer/joint_selection.py": saved["code"]},
            {"testing_methods/baselines/joint_selection.py": spec["code"]},
        )
        spec["code"] = saved["code"]
    assert saved == spec and data["new_physical_calls"] == 0
    result, records = data["result"], data["query_ledger"]
    idx = result["selected_indices"]
    assert paid_feedback_hash(records) == data["paid_feedback_hash"]
    assert len(set(idx)) == len(idx) == budget and idx[:len(prefix)] == prefix
    for t, (i, rec, q) in enumerate(zip(idx, records, result["queries"], strict=True), 1):
        assert i == rec["index"] == q["index"] and rec["call"] == q["query"] == t
        assert rec["status"] == "complete" and rec["purpose"] == ("initial" if t <= len(prefix) else "target")
        expected = compact_feedback([dict(feedback=reveal(cases[i]).feedback.to_dict())])[0]
        assert rec["feedback"] == q["feedback"] == expected["feedback"]
    return result


def oracle_aurc(total, budget, t0):
    if not total:
        return None
    return float(np.minimum(np.arange(t0+1, budget+1), total).mean()/total)


def evaluate(task, seed, digest, cfg):
    reg = task["library"] == "regression"
    labels = task["labels"]
    cases = task["cases"]
    prefix, order = orders(task, seed)
    identity = {k:task[k] for k in ("library", "scene", "ads", "version", "digest", "changed", "cohort", "slot")
                if k in task}
    identity.update(seed=seed, calibration=digest, initial=prefix, budget=task["budget"])
    directory = OUT/"paid"/task["library"]/task["scene"]/task["ads"]/task["version"]/str(seed)
    public = dict(x=task["x"], base=task["base"], sources=task["sources"], initial=prefix,
                  budget=task["budget"], cfg=cfg)
    files = dict(task.get("inputs", {}))
    trials = {}
    for key,path,separate in controls(task, seed, "discovery"):
        trials[key] = archived(path, cases, labels, prefix, files, separate=separate)
    result, error = replay(directory/"result.json.gz", cases, task["rows"], public, identity, reg)
    trials["manifold"] = result
    if order is not None:
        assert order[:len(prefix)] == prefix
        for arm in (("strict", *RECENT) if task["library"] == "A" else RECENT):
            trials[arm] = comparison(task, identity, arm)
        groups = clusters(task["x"], labels, task["support"]["radius"])
        identity.update(clusters=len(groups), saturated=bool(labels.sum() >= task["budget"]))
    methods, times, curves = {}, {}, {}
    for key,r in trials.items():
        idx = r["selected_indices"]
        assert reg or len(idx) == task["budget"]
        values, err = endpoints(idx, labels, task["outside"], task["previous"])
        if order is not None:
            ceiling = oracle_aurc(values["total"], len(idx), len(prefix))
            values.update(aurc_max=ceiling, efficiency=values["aurc"]/ceiling if ceiling else None,
                          cluster100=cluster_recall(groups, idx))
        error = max(error, err)
        resources, times[key] = costs(r, task["durations"])
        methods[key] = {**values, **resources}
        curves[key] = np.cumsum(labels[idx])
    # The internal audit receipt must not determine the common window.
    windows(methods, {k:v for k,v in times.items() if k != "joint"}, curves)
    if order is not None:
        for key in ("manifold", *RECENT, *(["strict"] if task["library"] == "A" else [])):
            methods[key].update(fixed_metrics(trials[key], order, labels, initial=prefix))
        for key,path,separate in controls(task, seed, "prediction"):
            prior = archived(path, cases, labels, prefix, files, separate=separate)
            assert prior["selected_indices"] == order[:len(prior["selected_indices"])]
            methods[key].update(fixed_metrics(prior, order, labels, initial=prefix))
    diag = diagnostics(result, prefix)
    diag["hits"] = curves["manifold"].tolist()
    if task["ads"] == "target_beam" and task["scene"] == "cut_out_rear_gap":
        diag.update(names=task["sources"]["names"], components=[q["weights"] for q in result["queries"]])
    return dict(**identity, methods=methods, error=error, files=files, diagnostic=diag,
                support=task.get("support"))


def tasks():
    yield from sorted(regression(), key=lambda t: -t["estimate"])
    from .priors import load_priors
    for cohort in (highway, metadrive):
        scene = None
        for task in cohort():
            if scene != task["scene"]:
                scene = task["scene"]
                priors = load_priors(scene)
            yield dict(task, priors=priors)
    yield from highway(reactive=True)


def verify(files, banks):
    for path, digest in files.items():
        assert sha256_file(Path(path)) == digest, path
    def check_bank(pair):
        path, digest = pair
        assert ExecutionBank(path).snapshot_fingerprint == digest, path

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(check_bank, banks.items()))


def main():
    initialize_worker()
    digest, cfg = frozen()
    start = perf_counter()
    files, banks, rows = {}, {}, []
    pending = set()
    with ThreadPoolExecutor(WORKERS) as pool:
        for task in tasks():
            if "bank_path" in task:
                banks[task["bank_path"]] = task["digest"]
                measurement = OUT/"measurements"/(task["digest"]+".json.gz")
                files[str(measurement)] = sha256_file(measurement)
            for arm, (fingerprint, _) in task.get("priors", {}).items():
                files[str(OUT/"baselines"/arm/(task["scene"]+".pt"))] = fingerprint
            if "root" in task:
                files[str(task["root"]/"target/trials.json.gz")] = task["digest"]
            for seed in task["seeds"]:
                pending.add(pool.submit(evaluate, task, seed, digest, cfg))
                if len(pending) >= 3*WORKERS:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    rows.extend(job.result() for job in done)
            print(task["library"], task["scene"], task["ads"], task["version"], len(rows), flush=True)
        rows.extend(job.result() for job in pending)
    rows.sort(key=lambda r: (r["library"], r["scene"], r["ads"], r["version"], r["seed"]))
    for row in rows:
        files.update(row.pop("files"))
    assert len(rows) == 378
    assert len({(r["library"], r["scene"], r["ads"], r["version"], r["seed"]) for r in rows}) == 378
    assert max(r["error"] for r in rows) < 1e-12
    verify(files, banks)
    assert frozen()[0] == digest
    freeze(OUT/"inputs.json.gz", dict(files=files, banks=banks, calibration=digest))
    write_json(OUT/"evaluation.json.gz", dict(rows=rows, wall_s=perf_counter()-start, workers=WORKERS,
                                             native_calls=0, max_error=max(r["error"] for r in rows)))


if __name__ == "__main__":
    main()
