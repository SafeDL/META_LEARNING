"""Evaluator-owned banks and paper controls for discovery and version regression."""
import numpy as np

from experiments.executions import ExecutionBank
from experiments.initialization import initial_indices
from experiments.low_rate.scoring import support
from experiments.prediction_metrics import split_candidates
from experiments.protocol import ROOT
from experiments.resume import paid_feedback_hash
from experiments.rss import trajectory_margin
from experiments.scenarios import features
from experiments.storage import read_json, sha256_file
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources

from .folds import OUT, SEEDS

HIGHWAY_PAID = ROOT / "results/lifelong_transfer/joint_likelihood/paid"
A_PREDICTION = ("target_only_fair_joint", "pooled_history")
A_DISCOVERY = (*A_PREDICTION, "random", "static_prior", "scenario_fuzz", "paired_system_active_evaluation")
B_METHODS = ("gp50", "strict", "rgpe_mean", "pooled", "scenario_fuzz", "static", "random")


def archived(path, cases, labels, prefix, files, *, separate=False):
    files[str(path)] = sha256_file(path)
    data = read_json(path)
    result = data["result"]
    idx = result["selected_indices"]
    if separate:
        ledger = path.with_name(path.name.replace(".json.gz", "_ledger.json.gz"))
        files[str(ledger)] = sha256_file(ledger)
        records = read_json(ledger)["query_ledger"]
    else:
        records = data.get("query_ledger")
    if records is not None:
        assert [r["index"] for r in records] == idx
        assert all(r["feedback"] == q["feedback"] for r,q in zip(records, result["queries"], strict=True))
        if "paid_feedback_hash" in data:
            assert paid_feedback_hash(records) == data["paid_feedback_hash"], path
    elif "paid_feedback_hash" in data:
        assert paid_feedback_hash([q["feedback"] for q in result["queries"]]) == data["paid_feedback_hash"]
    assert idx[:20] == prefix and len(idx) == len(set(idx)), path
    for i,q in zip(idx, result["queries"], strict=True):
        assert i == q["index"] and q["feedback"]["collision"] == labels[i], path
        assert q["feedback"]["scenario_id"] == cases[i].scenario_id
    return result


def controls(task, seed, mode):
    """Existing paper receipts only. The three HighwayEnv replays have their own provenance."""
    scene, target, library = (task[k] for k in ("scene", "ads", "library"))
    if mode not in ("discovery", "prediction"):
        raise ValueError(mode)
    if library == "A":
        directory = HIGHWAY_PAID / mode / scene / target / f"seed_{seed}"
        for key in A_PREDICTION if mode == "prediction" else A_DISCOVERY:
            yield key, directory / (key + ".json.gz"), True
    elif library == "B":
        directory = task["root"] / "evaluation/paid" / target / f"s{seed}" / mode
        for key in B_METHODS:
            if mode == "prediction" and key == "random":
                continue
            yield key, directory / (key + ".json.gz"), False
    elif library == "regression" and mode == "discovery":
        for key, path in task["receipts"].items():
            yield key, path, False
    else:
        raise ValueError((library, mode))


def discovery(library, scene, target, cases, domain, rows, model, sources, history, **extra):
    x = features(cases, domain=domain)
    y = np.array([r["collision"] for r in rows], dtype=bool)
    hx = np.concatenate([a.x[a.collision] for a in history])
    info, masks = support(hx, x, y)
    assert len(rows) == len(cases) == (1200 if library == "B" else 2000)
    return dict(library=library, scene=scene, ads=target, cases=cases, rows=rows, labels=y,
                durations=np.array([r["seconds"] for r in rows]), outside=masks["1.0"], support=info,
                domain=domain, x=x, base=model, sources=sources, budget=180 if library == "B" else 200,
                version="", seeds=SEEDS, previous=None, **extra)


def highway_rows(root):
    bank = ExecutionBank(root)
    fingerprint = bank.snapshot_fingerprint
    path = OUT/"measurements"/(fingerprint+".json.gz")
    if path.exists():
        return fingerprint, read_json(path)
    rows = []
    for case in bank.candidates:
        execution = bank(case)
        f, trace = execution.feedback, execution.trajectory
        assert f.scenario_id == case.scenario_id and f.collision == bool(trace[-1]["collision"])
        row = dict(collision=f.collision, wall_s=f.execution_s, seconds=trace[-1]["time_s"])
        row["rss"] = trajectory_margin(trace)["minimum_margin"]
        rows.append(row)
    from experiments.storage import freeze
    freeze(path, rows)
    return fingerprint, rows


def regression():
    from experiments.comparisons.regression import matrix as m
    from experiments.comparisons.regression.fixed_inputs import VERSION_DIRECTORIES, VERSIONS
    from experiments.source_registration import maintained_path
    from testing_methods.common.response import shared_domain

    report = read_json(m.OUT / "paired_results.json")
    index = {(r["policy"],r["scene"],r["version"]):r for r in report["rows"]}
    assert len(index) == 48
    for policy,scene in sorted({(a,b) for a,b,_ in index}):
        for task in m.scene_tasks(policy,scene):
            _,_,version,root,reg,cases,history,checkpoint,model,spec = task
            original = index[policy,scene,version]
            paths = [root/"truth"/VERSION_DIRECTORIES[v]/"sealed.json"
                     for v in (VERSIONS[VERSIONS.index(version)-1],version)]
            prior, truth = map(read_json, paths)
            inputs = {str(p):sha256_file(p) for p in [*paths,checkpoint]}
            for b in (prior,truth):
                assert b["checkpoint_sha256"] == reg["checkpoints"][b["version"]]["sha256"]
                assert [r["scenario_id"] for r in b["feedback"]] == [s.scenario_id for s in cases]
                assert b["collisions"] == sum(r["collision"] for r in b["feedback"])
            changed = truth["checkpoint_sha256"] != prior["checkpoint_sha256"]
            assert changed == original["checkpoint_changed"]
            if not changed:
                continue
            prefix = reg["initial_indices"]
            receipts = {}
            for key in m.CONTROLS:
                receipt = original["receipts"][key]
                path = ROOT/maintained_path(receipt["path"])
                assert sha256_file(path) == receipt["sha256"]
                metrics = m.audited_metrics(path, truth, prior, prefix)
                assert metrics == {k:v for k,v in original["metrics"][key].items() if k!="resources"}
                receipts[key] = path
            rows = [dict(collision=r["collision"], wall_s=r["execution_s"]) for r in truth["feedback"]]
            durations = truth.get("simulated_seconds")
            if durations is None:
                durations = []
                for i,r in enumerate(truth["feedback"]):
                    native = read_json(paths[1].parent/f"{i:06d}.json.gz")
                    assert native["feedback"] == r and native["checkpoint_sha256"] == truth["checkpoint_sha256"]
                    durations.append(native["trajectory"][-1]["time_s"])
            sources = build_sources(model, history, cases, MarginScale(**spec["margin_scale"]))
            yield dict(library="regression", scene=scene, ads=policy, version=version, changed=changed,
                       x=features(cases,domain=shared_domain(history)), base=model, sources=sources,
                       cases=cases, rows=rows, labels=np.array([r["collision"] for r in rows]),
                       previous=[r["collision"] for r in prior["feedback"]], durations=np.array(durations),
                       estimate=max(original["metrics"][k]["logical_queries"] for k in m.CONTROLS),
                       outside=None, seeds=[m.fi.SEED], prefix=prefix, budget=len(cases), receipts=receipts,
                       inputs=inputs, digest=inputs[str(paths[1])])


def orders(task, seed):
    cases = task["cases"]
    if task["library"] == "regression":
        return task["prefix"], None
    prefix = initial_indices(len(cases), 20, seed)
    if task["library"] == "A":
        return prefix, split_candidates(cases, seed, budget=200)["query_order"]
    return prefix, initial_indices(len(cases), 100, seed)
