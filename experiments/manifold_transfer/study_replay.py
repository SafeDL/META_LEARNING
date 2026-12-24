"""One isolated selector batch per task/seed, with a fresh closed ledger per arm."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from experiments.initialization import initial_indices
from experiments.low_rate.matrix import paid
from experiments.low_rate.selection import arm_inputs
from experiments.parallel import initialize_worker
from experiments.query import QueryLedger, run_isolated
from experiments.resume import paid_feedback_hash
from experiments.source_registration import maintained_path, source_contract_matches
from experiments.storage import compact_feedback, read_json, sha256_file, write_json
from testing_methods.baselines import recent, rgpe
from testing_methods.baselines.response_baselines import standardized_gp
from testing_methods.baselines import joint_selection
from testing_methods.manifold_transfer import ablations, selection

from .folds import OUT, SEEDS
from .lock import CONFIG
from .regression_arms import ARMS

ABLATIONS = ("no_offline_rss", *ablations.RSS_ARMS, *ARMS, "full_var_lq", "prob_ucb")
COLD = ("manifold", "huang_bo_rf", "hyperbo", "atslg", "rgpe_mean", "strict")
MISMATCH = ("manifold_mismatch", "hyperbo_mismatch", "atslg_mismatch", "full_var_lq_mismatch")
FULL = replace(CONFIG, acquisition="latent_quantile")
WORKERS = 16


def roster(study, library):
    if study == "ablations":
        return ABLATIONS + (("lse_straddle",) if library == "B" else ())
    return {"cold_start": COLD, "mismatch": MISMATCH}[study]


def inputs(task, arm, initial, budget, seed):
    """Allowlist public inputs. The task object stays in the evaluator."""
    method = arm.removesuffix("_mismatch")
    x = task["x"]
    common = dict(initial=initial, budget=budget, x=x)
    if method in ("huang_bo_rf", "hyperbo", "atslg"):
        if method != "huang_bo_rf":
            common["prior"] = task["priors"][method][1]
        return recent.select, dict(common, method=method, seed=seed), method != "atslg"
    if method in ("strict", "rgpe_mean", "gp50"):
        args = dict(
            candidates=task["cases"],
            domain=task["domain"],
            initial_indices=initial,
            budget=budget,
            snapshot_counts=(len(initial),),
        )
        if method == "rgpe_mean":
            args.update(fitted_history=task["fitted_history"], seed=seed, acquisition="mean")
            return rgpe.select, args, True
        if method == "gp50":
            models = {"joint": dict(pretrained=task["base"], margin_scale=task["scale"])}
            args.update(arm_inputs("gp50", x.shape[1], models), query_order=None, device="cpu", lambda_r=0.1)
            return standardized_gp.select, args, True
        args.update(
            arm_inputs("strict", x.shape[1], {}),
            raw_only=True,
            joint_online=True,
            lambda_r=0.1,
            lambda_w=0.1,
            ucb=False,
        )
        return joint_selection.select, args, True
    model = task["collision"] if arm == "no_offline_rss" else task
    cfg = FULL if method == "full_var_lq" else ARMS.get(method, CONFIG)
    common.update(cfg=cfg, base=model["base"], sources=model["sources"])
    if arm in (*ablations.RSS_ARMS, "prob_ucb", "lse_straddle", "manifold_mismatch"):
        rss = arm in ablations.RSS_ARMS
        return ablations.select, dict(common, arm=arm, scale=task["scale"] if rss else None), rss
    if method not in ("manifold", "no_offline_rss", *ARMS, "full_var_lq"):
        raise ValueError(arm)
    return selection.select, common, False


class Transport:
    def __init__(self, task, budget, calls):
        cases = task["cases"]
        ids = {c.scenario_id: i for i, c in enumerate(cases)}
        assert len(ids) == len(cases)
        self.records, self.ledgers = [], []
        self.length, self.budget = budget, budget * len(calls)
        for _, _, rss in calls:

            def reveal(c, channel="strict" if rss else "binary"):
                return paid(c, task["rows"][ids[c.scenario_id]], channel)

            self.ledgers.append(QueryLedger(cases, budget, reveal, allow_registration=False))

    def query(self, index, *, purpose):
        ledger = self.ledgers[len(self.records) // self.length]
        feedback = ledger.query(index, purpose=purpose)
        self.records.append(ledger.records[-1])
        return feedback


def batch(oracle, calls):
    initialize_worker()
    rows = [selector(oracle=oracle, **args) for selector, args in calls]
    return dict(
        rows=rows,
        selected_indices=[i for r in rows for i in r["selected_indices"]],
        queries=[q for r in rows for q in r["queries"]],
    )


def matches_receipt(saved, current):
    """Only the three relocated imports can differ in a sealed study receipt."""
    if saved == current:
        return True
    if saved != {**current, "code": saved["code"]} or saved["code"].keys() != current["code"].keys():
        return False
    paths = {
        "joint_selection.py": "testing_methods/history_transfer/joint_selection.py",
        "study_replay.py": "experiments/manifold_transfer/study_replay.py",
        "canonical": "experiments/low_rate/selection.py",
    }
    changed = [k for k in saved["code"] if saved["code"][k] != current["code"][k]]
    return all(k in paths for k in changed) and source_contract_matches(
        {paths[k]: saved["code"][k] for k in changed},
        {maintained_path(paths[k]): current["code"][k] for k in changed},
    )


def verify(data, ledger, initial, spec):
    assert data["new_physical_calls"] == 0 and matches_receipt(data["specification"], spec)
    r, records = data["result"], data["query_ledger"]
    assert data["paid_feedback_hash"] == paid_feedback_hash(records)
    idx = r["selected_indices"]
    assert idx[: len(initial)] == initial and len(set(idx)) == len(idx) == ledger.budget
    assert not ledger.allow_registration
    for t, (i, q, rec) in enumerate(zip(idx, r["queries"], records, strict=True), 1):
        c = ledger.candidates[i]
        assert q["query"] == rec["call"] == t and i == rec["index"] == q["index"]
        assert rec["scenario_id"] == c.scenario_id and rec["status"] == "complete"
        assert rec["purpose"] == ("initial" if t <= len(initial) else "target")
        native = compact_feedback([dict(feedback=ledger.execute(c).feedback.to_dict())])[0]
        assert q["feedback"] == rec["feedback"] == native["feedback"]
    return r


def identity(task, seed, arm, initial, budget):
    ref = task["refs"][seed]
    assert ref["initial"][: len(initial)] == initial
    spec = {k: ref[k] for k in ("library", "scene", "ads", "seed", "digest", "calibration")}
    method = arm.removesuffix("_mismatch")
    if method in ("atslg", "hyperbo"):
        spec["prior"] = task["priors"][method][0]
    elif method not in ("huang_bo_rf", "strict"):
        spec["model"] = (task["collision"] if arm == "no_offline_rss" else task)["model_hash"]
    if "subset_sha256" in task:
        spec.update(subset=task["subset_sha256"], removed=task["removed"])
    return dict(
        spec,
        method=arm,
        initial=initial,
        budget=budget,
        code={
            p.name: sha256_file(p)
            for p in map(
                Path, (ablations.__file__, recent.__file__, rgpe.__file__, joint_selection.__file__, __file__)
            )
        },
    )


def path_for(study, task, seed, arm):
    return OUT / "paid" / study / task["scene"] / task["ads"] / str(seed) / (arm + ".json.gz")


def replay(study, task, seed, *, read_only=False):
    names = roster(study, task["library"])
    cold = study == "cold_start"
    budget = 100 if cold else task["budget"]
    prefix = initial_indices(len(task["cases"]), 5 if cold else 20, seed)
    calls = {a: inputs(task, a, prefix, budget, seed) for a in names}
    paths = {a: path_for(study, task, seed, a) for a in names}
    specs = {a: identity(task, seed, a, prefix, budget) for a in names}
    missing = [a for a in names if not paths[a].exists()]
    if missing:
        if read_only:
            raise FileNotFoundError(paths[missing[0]])
        transport = Transport(task, budget, [calls[a] for a in missing])
        public = dict(calls=[calls[a][:2] for a in missing])
        result = run_isolated(batch, public, transport)
        for a, row, ledger in zip(missing, result["rows"], transport.ledgers, strict=True):
            write_json(
                paths[a],
                dict(
                    specification=specs[a],
                    result=row,
                    query_ledger=ledger.records,
                    paid_feedback_hash=paid_feedback_hash(ledger.records),
                    new_physical_calls=0,
                ),
            )
    from .study_audit import measure

    ledgers = Transport(task, budget, calls.values()).ledgers
    results, hashes, receipts = {}, {}, {}
    for a, ledger in zip(names, ledgers, strict=True):
        data = read_json(paths[a])
        results[a] = verify(data, ledger, prefix, specs[a])
        hashes[a] = data["paid_feedback_hash"]
        receipts[a] = data["query_ledger"], ledger.execute
    return measure(task, seed, study, prefix, results, calls, hashes, receipts)


def run(study, *, read_only=False):
    from .study_inputs import tasks
    from .evaluate import frozen

    initialize_worker()
    digest, _ = frozen()
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(WORKERS, initializer=initialize_worker) as pool:
        jobs = [
            pool.submit(replay, study, task, seed, read_only=read_only)
            for task in tasks(study)
            for seed in SEEDS
        ]
        for i, job in enumerate(as_completed(jobs), 1):
            row = job.result()
            rows.append(row)
            if i % 10 == 0:
                print(study, i, row["scene"], row["ads"], round(perf_counter() - start, 2), flush=True)
    assert len(rows) == 340 and frozen()[0] == digest
    rows.sort(key=lambda r: (r["library"], r["scene"], r["ads"], r["seed"]))
    path = OUT / "paid" / study / "batch.json"
    if not path.exists():
        write_json(path, dict(workers=WORKERS, wall_s=perf_counter() - start, tasks=len(rows)))
    return rows
