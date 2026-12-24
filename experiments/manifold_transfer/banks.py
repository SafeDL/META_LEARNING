"""Evaluator-only reading of the four whitelisted cohorts and archived paid runs."""
from pathlib import Path

import numpy as np

from experiments.executions import ExecutionBank
from experiments.initialization import initial_indices
from experiments.low_rate import confirmation_bank, ramp_models
from experiments.low_rate.matrix import branch
from experiments.low_rate.scoring import support
from experiments.prediction_metrics import split_candidates
from experiments.resume import paid_feedback_hash
from experiments.rss import trajectory_margin
from experiments.scenarios import features
from experiments.storage import read_json, sha256_file
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources

from .folds import BANKS, FORMAL_SCENARIOS, OUT, SEEDS, histories

RELEASE = Path("results/unified_ablation")
REACTIVE = RELEASE / "supplement/reactive_traffic"
GP = {"target_only_unfrozen_50":"gp50", "standardized_pooled_gp":"pooled"}
B_METHODS = ("joint", "gp50", "strict", "rgpe_mean", "pooled", "scenario_fuzz", "static", "random")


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
    scene, target, library = (task[k] for k in ("scene", "ads", "library"))
    if library == "A":
        from experiments.comparisons.evaluation.cohort_results import directory_for
        for key in ("joint", *GP, "target_only_fair_joint", "pooled_history", "random",
                    "static_prior", "scenario_fuzz", "paired_system_active_evaluation"):
            if mode == "prediction" and key not in ("joint", *GP, "target_only_fair_joint", "pooled_history"):
                continue
            directory, _ = directory_for("highway", scene, target, seed, mode, key)
            yield GP.get(key,key), directory / (key+".json.gz"), True
        root = RELEASE / "rgpe/highway/paid" / scene / target / f"seed_{seed}"
        yield "rgpe_mean", root / ("rgpe_mean.json.gz" if mode=="discovery" else "rgpe_prediction.json.gz"), False
    elif library == "B":
        for key in B_METHODS:
            if mode == "prediction" and key == "random":
                continue
            yield key, task["root"]/"evaluation/paid"/target/f"s{seed}"/mode/(key+".json.gz"), False
    elif library == "reactive":
        for key in ("joint", *GP, "rgpe_mean", "random"):
            yield GP.get(key,key), REACTIVE/"paid/reactive/candidates_2000"/target/f"seed_{seed}"/(key+".json.gz"), False
    else:
        for key,path in task["receipts"].items():
            yield key, path, False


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


def highway_rows(root, reactive=False):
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
        if not reactive:
            row["rss"] = trajectory_margin(trace)["minimum_margin"]
        rows.append(row)
    from experiments.storage import freeze
    freeze(path, rows)
    return fingerprint, rows


def highway(reactive=False):
    from experiments.comparisons.evaluation.ablation_replay import joint_model
    from experiments.comparisons.joint_likelihood.highway import TARGETS, bank_for
    targets = ("online_mc_ppo","target_linear_mpc","target_ppo","social_attention_ddqn") if reactive else TARGETS
    for scene in (["cut_in_onset"] if reactive else FORMAL_SCENARIOS):
        history, _ = histories(scene)
        model, spec = joint_model("highway", scene, history)
        pool = None
        for target in targets:
            bank = (ExecutionBank(REACTIVE/"physical/settle_0"/target) if reactive else bank_for(scene, target))
            if pool is None:
                pool = bank.candidates
                sources = build_sources(model, history, pool, MarginScale(**spec["margin_scale"]))
            assert bank.candidates == pool
            fingerprint, rows = highway_rows(bank.root, reactive)
            yield discovery("reactive" if reactive else "A", scene, target, pool, bank.domain,
                            rows, model, sources, history, bank_path=str(bank.root), digest=fingerprint)


def metadrive():
    for i, root in enumerate(BANKS):
        spec = read_json(root/"registration.json")
        history, _ = histories(root.name)
        public = ramp_models.public if not i else confirmation_bank.public
        domain, cases = public(spec, "target")
        bank = ramp_models.checked_split(root, "target", spec)
        common = branch(root, "joint")
        for target, rows in bank.items():
            yield discovery("B", root.name, target, cases, domain, rows, common["pretrained"],
                            common["sources"], history, root=root, cohort="确认" if i else "先导",
                            slot=f"MD-S{i+1}", digest=sha256_file(root/"target/trials.json.gz"))


def regression():
    from experiments.comparisons.regression import matrix as m
    from experiments.comparisons.regression.fixed_inputs import VERSION_DIRECTORIES, VERSIONS
    from experiments.protocol import ROOT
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
            for key in ("unified", *m.CONTROLS):
                receipt = original["receipts"][key]
                path = ROOT/maintained_path(receipt["path"])
                assert sha256_file(path) == receipt["sha256"]
                metrics = m.audited_metrics(path, truth, prior, prefix)
                assert metrics == {k:v for k,v in original["metrics"][key].items() if k!="resources"}
                receipts["joint" if key=="unified" else key] = path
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
                       estimate=original["metrics"]["unified"]["resources"]["wall_s"],
                       outside=None, seeds=[m.fi.SEED], prefix=prefix, budget=len(cases), receipts=receipts,
                       inputs=inputs, digest=inputs[str(paths[1])])


def orders(task, seed):
    cases = task["cases"]
    if task["library"] == "regression":
        return task["prefix"], None
    prefix = initial_indices(len(cases), 20, seed)
    if task["library"] == "reactive":
        return prefix, None
    if task["library"] == "A":
        return prefix, split_candidates(cases, seed, budget=200)["query_order"]
    return prefix, initial_indices(len(cases), 100, seed)
