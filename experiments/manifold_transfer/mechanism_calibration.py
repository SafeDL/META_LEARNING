"""History-only fits and isolated replays for the reviewer experiments. Run with -B -m."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
from pathlib import Path


def selector_io(event, args):
    if event in ("open", "os.listdir", "os.scandir") and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0])
        for name in (path, os.path.realpath(path)):
            if {"results", "natural_dataset"} & set(name.casefold().replace("\\", "/").split("/")):
                raise PermissionError("Selector cannot open private data")


if __name__ == "__mp_main__":
    sys.addaudithook(selector_io)

# During training imports no data at all is needed. Install the narrower
# historical read list before releasing this initial guard.
_import_guard = "--fit-child" in sys.argv
if _import_guard:
    sys.addaudithook(lambda event, args: selector_io(event, args) if _import_guard else None)


import numpy as np
import torch
from scipy.special import expit, log_softmax, softmax

from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback, read_json, sha256_file, write_json
from testing_methods.common.classification import NODES, WEIGHTS, torch_moments
from testing_methods.history_transfer.joint_likelihood import raw_kernel
from testing_methods.manifold_transfer import selection
from testing_methods.manifold_transfer.posterior import Model
from testing_methods.manifold_transfer.selection import Gate, Settings, decompose

from . import expansion_ablations, ledger, study_inputs, study_replay
from . import mechanism_calibration_report as report
from . import naturalistic_gmm as gmm
from . import naturalistic_gmm_bank as bank
from . import naturalistic_gmm_eval as ng
from . import naturalistic_gmm_models as models
from .banks import orders
from .calibrate import cluster_recall
from .folds import OUT, SEEDS
from .lock import CONFIG
from .receipts import replay_receipt
from .statistics import endpoints

ROOT = OUT / "mechanism_calibration"
SUMMARY = ROOT / "sensitivity_audit.json.gz"
LOCK = dict(calibration=ng.ANCHOR, new_physical_calls=0, nonfinite=0)
ARMS = ("embed_only_no_source_prior", "raw_residual_with_source_prior",
        "frozen_init_gate", "pure_bayes_no_share")
COHORTS = ("low", "mismatch", "gmm")


def check(data):
    assert all(data[k] == v for k, v in LOCK.items())
    return data


def sealed(name):
    data = read_json(OUT / (name + ".json.gz"))
    assert data["calibration"] == ng.ANCHOR and data["new_physical_calls"] == data.get("nonfinite", 0) == 0
    return data


@lru_cache(None)
def benchmark():
    data = sealed("naturalistic_gmm_benchmark")
    for path in (bank.REG, bank.SUMMARY, models.SUMMARY, gmm.MODELS, ng.TEST):
        assert data["inputs"][path.name] == sha256_file(path)
    return data


def key(row):
    return row["scene"], row["ads"], row["seed"]


@lru_cache(None)
def natural_rows():
    rows = benchmark()["rows"]["discovery"]
    assert len(rows) == 240
    return {key(r): r for r in rows}


def ref_for(task, seed):
    return natural_rows()[task["scene"], gmm.ADS[task["ads"]], seed]


def archived(task, seed, group, mode):
    ref = ref_for(task, seed)
    path = ng.path_for(task, seed, group)
    token = benchmark()["files"]["/".join(map(str, key(ref)))][group]["sha256"]
    assert sha256_file(path) == token
    for entry in read_json(path)["ledgers"]:
        spec = entry["specification"]
        if spec["mode"] == mode:
            assert all(spec[k] == v for k, v in task["identity"].items()) and spec["seed"] == seed
            assert entry["paid_feedback_hash"] == paid_feedback_hash(entry["query_ledger"])
            yield spec["arm"], entry


def isolated(oracle, calls):
    sys.addaudithook(selector_io)
    return study_replay.batch(oracle, calls)


def replay(task, calls, budget):
    transport = study_replay.Transport(task, budget, calls)
    results = run_isolated(isolated, dict(calls=[c[:2] for c in calls]), transport)
    return list(zip(results["rows"], transport.ledgers, strict=True))


def predict_mix(w, mean, var):
    return w @ torch_moments(mean, var)[0].clamp(1e-15, 1-1e-15)


def terminal(oracle, x, base, sources, prefix):
    """Only the first 179 indices cross the boundary. Fit the same warm-start path."""
    model = Model(base, x, sources)
    gate = Gate(sources["weights"], CONFIG, ng.BUDGET)
    paid, labels, queries = [], [], []
    for t, i in enumerate(prefix, 1):
        state = model.fit(paid, labels, warmup=20)
        m, v = model.predict(torch.tensor([i]), paid, state)
        p = torch_moments(m[:, 0], v[:, 0])[0].clamp(1e-15, 1-1e-15)
        f = oracle.query(i, purpose="initial" if t <= 20 else "target")
        gate.update((p if f.collision else 1-p).log())
        queries.append(dict(query=t, index=i, feedback=f.to_dict()))
        paid.append(i)
        labels.append(f.collision)
    ix = torch.tensor(sorted(set(range(len(x))) - set(paid)))
    m, v = model.predict(ix, paid, model.fit(paid, labels, warmup=20))
    centers = (gate.weights[:, None] * m).sum(0)
    probs = predict_mix(gate.weights, m, v)
    j, k = int(centers.argmax()), int(probs.argmax())
    return dict(selected_indices=paid, queries=queries, latent=int(ix[j]), probability=int(ix[k]),
                center=float(centers[j]), p=float(probs[j]), p_max=float(probs[k]))


def terminal_task(task):
    name = gmm.ADS[task["ads"]]
    path = ROOT / "terminal_criterion" / task["scene"] / (name + ".json.gz")
    token = dict(task["identity"], ads=name)
    if path.exists():
        saved = check(read_json(path))
        assert saved["identity"] == token and [r["seed"] for r in saved["rows"]] == SEEDS
        return saved["rows"]
    calls, entries = [], []
    for seed in SEEDS:
        ref = ref_for(task, seed)
        entry = next(e for a, e in archived(task, seed, "search", "discovery") if a == "manifold")
        idx = [q["index"] for q in entry["query_ledger"]]
        assert len(idx) == 180 and idx == ref["methods"]["manifold"]["selected_indices"]
        assert entry["paid_feedback_hash"] == ref["paid_feedback_hash"]["manifold"]
        assert entry["specification"]["feedback"] == "binary"
        calls.append((terminal, dict(x=task["x"], base=task["base"], sources=task["sources"], prefix=idx[:-1]), False))
        entries.append(entry)
    rows = []
    for seed, entry, (out, account) in zip(SEEDS, entries, replay(task, calls, 179), strict=True):
        ref = ref_for(task, seed)
        records = entry["query_ledger"]
        for a, b in zip(compact_feedback(account.records), records[:-1], strict=True):
            assert dict(a, wall_s=b["wall_s"]) == b
        last = entry["result"]["queries"][-1]
        i, j = out["latent"], out["probability"]
        assert i == last["index"] == records[-1]["index"] and j not in out["selected_indices"]
        err = max(abs(out["center"] - last["center"]), abs(out["p"] - last["probability"]),
                  abs(out["center"] - last["score"]))
        assert err < 1e-10, err
        y = task["labels"]
        assert y[i] == records[-1]["feedback"]["collision"]
        delta = int(y[j]) - int(y[i])
        a = ref["methods"]["manifold"]["aurc"]
        b = float(y[out["selected_indices"] + [j]].cumsum()[20:].mean() / y.sum())
        assert abs(b - a - delta / (160 * y.sum())) < 1e-12
        rows.append(dict(scene=task["scene"], ads=name, seed=seed, total=int(y.sum()), error=err,
                         latent=i, probability=j, center=out["center"], p=out["p"], p_max=out["p_max"],
                         hit_latent=int(y[i]), hit_probability=int(y[j]), hits=delta, aurc=b-a))
    write_json(path, dict(**LOCK, identity=token, rows=rows))
    print("Verified", task["scene"], name, len(rows), flush=True)
    return rows


def f3b(workers):
    if not SUMMARY.exists():
        benchmark()
        with ThreadPoolExecutor(workers) as pool:
            batches = pool.map(terminal_task, (t for t in ng.tasks() if t["labels"].any()))
            rows = [r for batch in batches for r in batch]
        data = report.f3b(benchmark(), rows, sealed("platform_b_ablations"), sealed("platform_b_expansion"))
        data.update(LOCK)
        report.safe(json.dumps(data, ensure_ascii=False, allow_nan=False))
        write_json(SUMMARY, data)
    saved = check(read_json(SUMMARY))
    report.safe(json.dumps(saved, ensure_ascii=False, allow_nan=False))
    assert saved["terminal"] == report.final_step(saved["terminal"]["rows"])
    assert saved["boxes"]["tasks"] == 39
    report.brief(saved)


def intervention_model(arm, base, x, sources):
    if arm == ARMS[0]:
        empty = dict(means=np.empty((0, len(x), 2)), blocks=np.empty((0, len(x), 2, 2)),
                     weights=np.empty(0), names=[])
        model = Model(base, x, empty)
        assert model.m == 0 and model.group == [0, 1]
        return model
    model = Model(base, x, sources)
    if arm == ARMS[1]:
        raw = raw_kernel(base, joint=False)
        model.distance[0] = model.distance[1].clone()
        model.shared_params = model.offset.new_tensor(
            [float(base.mean), float(raw.log_scale), float(raw.log_lengthscale)], requires_grad=True)
        model.q[0] = float(raw.shared_fraction)
        model.private[0] = float(raw.log_collision_lengthscale)
        model.optimizer = torch.optim.Adam([dict(params=[model.shared_params], lr=.003),
                                            dict(params=[model.raw_params], lr=.01)])
        np.testing.assert_allclose((model.offset + float(base.mean)).numpy(),
                                   np.asarray(sources["means"])[:, :, 0], atol=1e-13, rtol=0)
    return model


def intervene(oracle, arm, x, base, sources, initial, budget, cfg: Settings):
    assert arm in ARMS and len(initial) == 20 and cfg == CONFIG
    model = intervention_model(arm, base, x, sources)
    m = model.m
    pi = (torch.tensor([.5, .5], dtype=torch.double) if not m
          else torch.tensor([.5/m]*m + [.25, .25], dtype=torch.double))
    w, log_w = pi.clone(), pi.log()
    eta = 0. if arm == ARMS[3] else cfg.k / min(budget, 200)
    remaining = torch.ones(len(x), dtype=torch.bool)
    paid, labels, queries = [], [], []
    for t in range(1, budget+1):
        state = model.fit(paid, labels, warmup=20)
        ix = torch.tensor([initial[t-1]]) if t <= 20 else remaining.nonzero().flatten()
        mean, var = model.predict(ix, paid, state)
        moments = decompose(w[:, None], mean, var)
        center, within, dis = moments
        if t == 21:
            snapshot = dict(indices=ix.tolist(), probabilities=predict_mix(w, mean, var).tolist())
        score = selection.acquire(cfg, t, budget, w[:, None], var, moments, model.extra[:, ix], t0=20)
        assert torch.isfinite(score).all()
        j = int(score.argmax())
        i = int(ix[j])
        p = torch_moments(mean[:, j], var[:, j])[0].clamp(1e-15, 1-1e-15)
        q = dict(query=t, index=i, hits=sum(labels), probability=float(w @ p), center=float(center[j]),
                 within=float(within[j]), dis=float(dis[j]), score=float(score[j]), weights=w.tolist(),
                 component_p=p.tolist(), component_mean=mean[:, j].tolist(), component_var=var[:, j].tolist())
        f = oracle.query(i, purpose="initial" if t <= 20 else "target")
        ll = (p if f.collision else 1-p).log()
        if arm == ARMS[3]:
            log_w = torch.log_softmax(log_w + ll, dim=0)
            w = log_w.exp()
        elif arm != ARMS[2]:
            w = (1-eta)*(w.log()+ll).softmax(0) + eta*pi
        remaining[i] = False
        paid.append(i)
        labels.append(f.collision)
        queries.append(dict(q, feedback=f.to_dict()))
    return dict(queries=queries, selected_indices=paid, snapshot=snapshot)


def audit_arm(entry, account, public):
    """Reconstruct every gate from its initial distribution, never from recorded weights."""
    arm, budget = public["arm"], public["budget"]
    result = study_replay.verify(entry, account, public["initial"], entry["specification"])
    qs, order = result["queries"], result["selected_indices"]
    assert arm in ARMS and len(qs) == budget and all("rss_margin" not in q["feedback"]["safety"] for q in qs)

    def column(k):
        return np.asarray([q[k] for q in qs])

    m = 0 if arm == ARMS[0] else len(public["sources"]["weights"])
    prior = np.r_[np.full(m, .5/m), .25, .25] if m else np.array([.5, .5])
    mean, v = column("component_mean"), column("component_var")
    assert mean.shape == v.shape == (budget, m+2) and np.all(v >= 0)
    p = (expit(mean[..., None] + np.sqrt(2*v.clip(1e-12))[..., None]*NODES) @ WEIGHTS).clip(1e-15, 1-1e-15)
    y = np.array([r["feedback"]["collision"] for r in entry["query_ledger"]], bool)
    assert np.array_equal(column("hits"), y.cumsum()-y)
    weights = np.empty_like(p)
    eta = 4 / min(budget, 200)
    log_w = np.log(prior)
    for i, ll in enumerate(np.log(np.where(y[:, None], p, 1-p))):
        weights[i] = np.exp(log_w)
        if arm == ARMS[3]:
            log_w = log_softmax(log_w+ll)
        elif arm != ARMS[2]:
            log_w = np.log((1-eta)*softmax(log_w+ll) + eta*prior)
    center = (weights*mean).sum(1)
    within = (weights*v).sum(1)
    dis = (weights*(mean-center[:, None])**2).sum(1)
    residual = v.copy()
    if m:
        residual[:, :m] -= np.asarray(public["sources"]["blocks"])[:, order, 0, 0].T.clip(0)
    end = min(500, budget)
    z = .5*np.sqrt(np.maximum(0, end-np.arange(1, budget+1))/max(1, end-20))
    z[:20] = 0
    score = center + z*np.sqrt((weights*residual.clip(0)).sum(1)+dis)
    expected = dict(weights=weights, component_p=p, probability=(weights*p).sum(1),
                    center=center, within=within, dis=dis, score=score)
    errors = {k: float(np.max(np.abs(column(k)-a))) for k, a in expected.items()}
    assert all(e < 1e-12 for e in errors.values()), errors
    return errors


def metrics(task, seed, result):
    prefix, order = orders(task, seed)
    idx, labels = result["selected_indices"], task["labels"]
    assert idx[:20] == prefix and len(idx) == task["budget"]
    values, err = endpoints(idx, labels, task["outside"])
    assert err < 1e-12
    values["cluster100"] = cluster_recall(task["groups"], idx)
    fixed = ledger.fixed_metrics(result, order, labels, initial=prefix)
    values.update(fixed, nll20=fixed["nll"], brier20=fixed["brier"])
    if "identity" in task:
        values.update(ledger.fixed_metrics(result, prefix, labels))
    return values


@lru_cache(None)
def references(cohort):
    if cohort == "gmm":
        rows = list(natural_rows().values())
        report.published.slices(rows)
    elif cohort == "low":
        rows = [r for r in sealed("platform_b_ablations")["rows"] if not r["saturated"]]
        assert sum(r["library"] == "A" for r in rows) == 17*5
    else:
        rows = sealed("mismatch_gating")["rows"]
        b = [r for r in rows if r["library"] == "B"]
        assert len(b) == 26*5 and sum(r["removed"] == "learning" for r in b) == 18*5
    groups = {}
    for r in rows:
        ads = report.published.ADS[r["ads"]] if cohort == "gmm" else r["ads"]
        groups.setdefault((r["scene"], ads), {})[r["seed"]] = r
    n, blocks = dict(low=(43, 17), mismatch=(74, 20), gmm=(48, 8))[cohort]
    assert len(groups) == n and len({a for _, a in groups}) == blocks
    assert len(rows) == 5*n and all(sorted(v) == SEEDS for v in groups.values())
    return groups


def cohort_tasks(cohort):
    from itertools import chain
    refs = references(cohort)
    if cohort == "gmm":
        stream = ng.tasks()
    else:
        mismatch = cohort == "mismatch"
        original = study_inputs.tasks("mismatch" if mismatch else "ablations", only=refs)
        extra = (t for t in expansion_ablations.expansion() if ("removed" in t) == mismatch)
        stream = chain(original, extra)
    seen = set()
    for task in stream:
        cell = task["scene"], task["ads"]
        assert cell in refs and cell not in seen
        seen.add(cell)
        if cohort != "gmm":
            assert all(r["digest"] == task["digest"] for r in refs[cell].values())
        if cohort == "mismatch":
            assert all(r["removed"] == task["removed"] and r["subset_sha256"] == task["subset_sha256"]
                       and r["sources"] == task["sources"]["names"] for r in refs[cell].values())
        yield task
    assert seen == refs.keys()


def reference_metrics(task, seed, cohort):
    from .paired_reports import receipt
    ref = references(cohort)[task["scene"], task["ads"]][seed]
    arm = "manifold_mismatch" if cohort == "mismatch" else "manifold"
    if cohort == "gmm":
        entry = next(e for a, e in archived(task, seed, "search", "discovery") if a == arm)
    else:
        entry = read_json(receipt(ref, arm))
    assert entry["paid_feedback_hash"] == paid_feedback_hash(entry["query_ledger"])
    assert ref["initial"] == orders(task, seed)[0]
    assert entry["result"]["selected_indices"] == [r["index"] for r in entry["query_ledger"]]
    assert all(task["labels"][r["index"]] == r["feedback"]["collision"] for r in entry["query_ledger"])
    expected = ref["methods"][arm]
    actual = metrics(task, seed, entry["result"])
    for k in ("aurc", "r100", "uu100", "cluster100", "nll", "nll20"):
        if k in expected:
            assert actual[k] == expected[k] or (cohort == "low" and None not in (actual[k], expected[k])
                                                and abs(actual[k]-expected[k]) < 1e-12), (k, actual[k], expected[k])
    return actual


def identity(task, seed):
    return dict(scene=task["scene"], ads=report.ADS[task["ads"]], seed=seed,
                digest=task["identity"]["trials"] if "identity" in task else task["digest"],
                model=task["identity"]["models"] if "identity" in task else task["model_hash"])


def seed_path(task, seed, *parts):
    return ROOT.joinpath(*parts, task["scene"], task["ads"], str(seed)+".json.gz")


def f1(task, seed, cohort):
    path = seed_path(task, seed, "mechanism_isolation", cohort)
    spec = dict(identity(task, seed), cohort=cohort)
    prefix, _ = orders(task, seed)
    budget = task["budget"]
    calls = [(intervene, dict(x=task["x"], base=task["base"], sources=task["sources"], initial=prefix,
                              budget=budget, cfg=CONFIG, arm=a), False) for a in ARMS]
    if not path.exists():
        ref = reference_metrics(task, seed, cohort)
        entries = {}
        for (result, account), (_, public, _) in zip(replay(task, calls, budget), calls, strict=True):
            a = public["arm"]
            e = LOCK | replay_receipt(dict(spec, arm=a), result, account)
            e["errors"] = audit_arm(e, account, public)
            e["metrics"] = metrics(task, seed, result)
            entries[a] = e
        write_json(path, dict(**LOCK, identity=spec, reference=ref, arms=entries,
                              max_error=max(max(e["errors"].values()) for e in entries.values())))
    saved = check(read_json(path))
    assert saved["identity"] == spec and set(saved["arms"]) == set(ARMS)
    accounts = study_replay.Transport(task, budget, calls).ledgers
    for (_, public, _), account in zip(calls, accounts, strict=True):
        a = public["arm"]
        e = check(saved["arms"][a])
        assert e["specification"] == dict(spec, arm=a)
        assert audit_arm(e, account, public) == e["errors"]
        assert metrics(task, seed, e["result"]) == e["metrics"]
    assert saved["max_error"] == max(max(e["errors"].values()) for e in saved["arms"].values()) < 1e-12
    return saved["max_error"]


N0, N1, N2, L0, L1, L2 = bank.HISTORY
SUBSETS = dict(r13_a=(N0, L0, L1, L2), r13_b=(N1, L0, L1, L2), r13_c=(N2, L0, L1, L2),
               r22_a=(N0, N1, L0, L1), r22_b=(N1, N2, L1, L2), r22_c=(N0, N2, L0, L2),
               r31_a=(N0, N1, N2, L0), r31_b=(N0, N1, N2, L1), r31_c=(N0, N1, N2, L2))
NEW = tuple(SUBSETS)[1:]
assert SUBSETS["r13_a"] == models.SOURCES["m4"]


def model_root(scene, subset):
    assert scene in gmm.SCENES and subset in NEW
    return ROOT / "four_source_models" / scene / subset


def allowed_inputs(scene, subset):
    return models.PUBLIC | {bank.ROOT / bank.BANKS / scene / "history" / name / filename
                            for name in SUBSETS[subset] for filename in ("trials.json.gz", "resources.json")}


def fit_child(scene, subset):
    global _import_guard
    assert _import_guard and sys.dont_write_bytecode
    root = model_root(scene, subset)
    allowed, reads = allowed_inputs(scene, subset), set()
    sys.addaudithook(partial(models.historical_io, allowed=allowed, output=root, reads=reads))
    _import_guard = False
    initialize_worker()
    reg = read_json(bank.REG)
    # The temporary registry entry belongs only to this dedicated trainer.
    models.SOURCES[subset] = SUBSETS[subset]
    history = models.archives(reg, scene, subset)
    assert [a.source_id for a in history] == list(SUBSETS[subset]) and all(len(a.x) == 600 for a in history)
    _, cases = models.public(reg, scene, "target")
    _, _, info = models.branch(root, "joint", history, cases, True)
    assert info["min_eigenvalue"] >= -1e-10 and reads == allowed and len(reads) == 10
    files = sorted(p.relative_to(bank.ROOT).as_posix() for p in reads)
    run = dict(**LOCK, scene=scene, subset=subset, sources=list(SUBSETS[subset]),
               reads=files, audit="sys.addaudithook", pid=os.getpid(), executable=sys.executable,
               inputs={p: sha256_file(Path(p)) for p in files}, **info)
    assert not (root / "run.json").exists()
    write_json(root / "run.json", run)


@lru_cache(None)
def full_archives(scene):
    return {a.source_id: a for a in models.archives(read_json(bank.REG), scene, "m6")}


@lru_cache(None)
def load_subset(scene, subset):
    reg = read_json(bank.REG)
    history = [full_archives(scene)[k] for k in SUBSETS[subset]]
    _, cases = models.public(reg, scene, "target")
    if subset == "r13_a":
        root = models.MODELS / scene / "m4"
        assert models.matches_protocol(read_json(root / "registration.json"), models.protocol(reg, history, "m4"))
        summary = read_json(models.SUMMARY)
        assert summary["bank"] == sha256_file(bank.REG)
        assert sha256_file(models.SUMMARY) == benchmark()["inputs"][models.SUMMARY.name]
        run = summary["scenes"][scene]["m4"]["models"]["joint"]
    else:
        root = model_root(scene, subset)
        run = check(read_json(root / "run.json"))
        assert (run["scene"], run["subset"], run["sources"]) == (scene, subset, list(SUBSETS[subset]))
        assert run["audit"] == "sys.addaudithook" and len(run["reads"]) == 10
        assert {bank.ROOT / p for p in run["reads"]} == allowed_inputs(scene, subset)
        assert run["inputs"] == {p: sha256_file(Path(p)) for p in run["reads"]}
    base, sources, info = models.branch(root, "joint", history, cases, False)
    assert sources["names"] == list(SUBSETS[subset]) and all(run[k] == v for k, v in info.items())
    return base, sources, info


def f2_fit(scene, subset):
    if subset != "r13_a" and not (model_root(scene, subset) / "run.json").exists():
        subprocess.run([sys.executable, "-B", "-m", "experiments.manifold_transfer.mechanism_calibration",
                        "f2_fit", "--fit-child", "--scene", scene, "--subset", subset], check=True)
    return load_subset(scene, subset)[2]


def f2_eval(task, seed, subset):
    assert subset in NEW
    base, sources, info = load_subset(task["scene"], subset)
    path = seed_path(task, seed, "source_ratio_control", subset)
    prefix, _ = orders(task, seed)
    spec = dict(identity(task, seed), subset=subset, kernel=info["model"], prior=info["prior"])
    public = dict(x=task["x"], base=base, sources=sources, initial=prefix, budget=ng.BUDGET, cfg=CONFIG)
    calls = [(selection.select, public, False)]
    if not path.exists():
        (result, account), = replay(task, calls, ng.BUDGET)
        entry = LOCK | replay_receipt(spec, result, account)
        entry["max_error"] = ledger.audit(result, entry["query_ledger"], task["cases"], account.execute, public)
        entry["metrics"] = metrics(task, seed, result)
        write_json(path, entry)
    entry = check(read_json(path))
    account, = study_replay.Transport(task, ng.BUDGET, calls).ledgers
    result = study_replay.verify(entry, account, prefix, spec)
    assert all("rss_margin" not in q["feedback"]["safety"] for q in result["queries"])
    err = ledger.audit(result, entry["query_ledger"], task["cases"], account.execute, public)
    assert err == entry["max_error"] < 1e-9 and metrics(task, seed, result) == entry["metrics"]
    return err


FIXED = ("manifold", "no_offline_rss", "flat_uniform", "atslg", "hyperbo", "huang_bo_rf")
REUSED = ("gp50", "strict", "rgpe_mean", "pooled", "static", "scenario_fuzz")


def fixed_prefix(oracle, arm, order, x, initial, budget, seed=None, prior=None, method=None,
                 cfg=None, base=None, sources=None):
    from testing_methods.baselines import recent

    assert initial == order[:20] and budget == ng.BUDGET and len(order) == 1200
    paid, labels, margins, queries, snapshots = [], [], [], [], {}
    holdout = order[100:]
    rf = method == "huang_bo_rf"
    if method is None:
        model = Model(base, x, sources)
        gate = Gate(sources["weights"], cfg, budget)
    else:
        assert method == arm
        x = np.asarray(x, dtype=np.float32 if rf else np.float64)
        if not rf:
            gp = recent.frozen_gp(method, torch.from_numpy(x), prior)

    # One fit per prefix. Reuse the state for a snapshot and the next disclosure.
    for n in range(101):
        if method is None:
            state = model.fit(paid, labels, warmup=20)
        if n in ng.COUNTS:
            if method is None:
                m, v = model.predict(torch.tensor(holdout), paid, state)
                prob = predict_mix(gate.weights, m, v)
            elif rf:
                trees = recent.forest(x, paid, labels, margins, seed, snapshot=True)
                _, prob = recent.rf_predict(trees, x[holdout])
            else:
                fit = recent.condition(gp, paid, labels, margins)
                # Keep the sealed GP matrix multiplication shape at step 20.
                pool = np.setdiff1d(np.arange(len(x)), paid)
                _, all_p = recent.predict(gp, fit, paid, pool)
                prob = all_p[np.searchsorted(pool, holdout)]
            snapshots[str(n)] = prob.tolist()
        if n == 100:
            break
        i = order[n]
        if method is None:
            m, v = model.predict(torch.tensor([i]), paid, state)
            p = torch_moments(m[:, 0], v[:, 0])[0].clamp(1e-15, 1-1e-15)
        f = oracle.query(i, purpose="initial" if n < 20 else "target")
        if method is None:
            gate.update((p if f.collision else 1-p).log())
        elif method != "atslg":
            margins.append(f.safety.rss_margin)
        queries.append(dict(query=n+1, index=i, feedback=f.to_dict()))
        paid.append(i)
        labels.append(f.collision)
    return dict(selected_indices=paid, queries=queries, probabilities=snapshots)


def saved_snapshots(task, seed, order):
    snapshots = {}
    for group in ("adaptation", "pooled", "search", "graph"):
        for arm, entry in archived(task, seed, group, "prediction"):
            if arm not in REUSED:
                continue
            r = entry["result"]
            assert r["selected_indices"] == order[:100] == [v["index"] for v in entry["query_ledger"]]
            assert arm not in snapshots
            snapshots[arm] = {}
            for s in r["prediction_snapshots"]:
                k = s["paid_queries"]
                assert s["observed_indices"] == order[:k]
                if k in ng.COUNTS:
                    snapshots[arm][str(k)] = np.asarray(s["probabilities"])[order[100:]].tolist()
    assert set(snapshots) == set(REUSED)
    return snapshots


def f3a(task, seed):
    path = seed_path(task, seed, "multistep_calibration")
    order = np.random.default_rng(seed).permutation(1200).tolist()
    spec = identity(task, seed)
    calls = []
    for arm in FIXED:
        _, args, strict = study_replay.inputs(task, arm, order[:20], ng.BUDGET, seed)
        assert strict == (arm in ("hyperbo", "huang_bo_rf"))
        calls.append((fixed_prefix, dict(args, order=order, arm=arm), strict))
    if not path.exists():
        entries = {}
        for arm, (out, account), (_, _, strict) in zip(FIXED, replay(task, calls, 100), calls, strict=True):
            arm_spec = dict(spec, arm=arm, feedback="strict" if strict else "binary")
            entries[arm] = LOCK | replay_receipt(arm_spec, out, account)
        reused = saved_snapshots(task, seed, order)
        data = dict(**LOCK, identity=spec, prefix=order[:100], holdout=order[100:], arms=entries, reused=reused)
        data["metrics"], data["max_error"] = audit_fixed(task, seed, data, order, calls)
        write_json(path, data)
    data = check(read_json(path))
    assert data["identity"] == spec
    scores, error = audit_fixed(task, seed, data, order, calls)
    assert scores == data["metrics"] and error == data["max_error"]
    return error


def audit_fixed(task, seed, data, order, calls):
    assert data["prefix"] == order[:100] and data["holdout"] == order[100:]
    assert set(data["arms"]) == set(FIXED) and set(data["reused"]) == set(REUSED)
    accounts = study_replay.Transport(task, 100, calls).ledgers
    snapshots = data["reused"].copy()
    for arm, account, (_, _, strict) in zip(FIXED, accounts, calls, strict=True):
        e = check(data["arms"][arm])
        spec = dict(data["identity"], arm=arm, feedback="strict" if strict else "binary")
        result = study_replay.verify(e, account, order[:20], spec)
        assert result["selected_indices"] == order[:100]
        assert all(("rss_margin" in q["feedback"]["safety"]) == strict for q in result["queries"])
        snapshots[arm] = result["probabilities"]
    y = task["labels"][order[100:]]
    ref = ref_for(task, seed)["methods"]
    fixed = next(r["methods"] for r in benchmark()["rows"]["prediction"] if key(r) == key(ref_for(task, seed)))
    scores, errors = {}, []
    for arm, probs in snapshots.items():
        assert set(probs) == {"20", "50", "100"}
        scores[arm] = {k: report.calibration(p, y) for k, p in probs.items()}
        for k in ("nll", "brier"):
            errors.append(abs(scores[arm]["20"][k] - ref[arm][k+"20"]))
            if arm in REUSED:
                for step in ("20", "50", "100"):
                    assert abs(scores[arm][step][k]-fixed[arm][k+step]) < 1e-12
    assert all(v < 1e-12 for v in errors), errors
    return scores, max(errors)


def archived_m4(task, seed):
    # No new selection or fit is allowed for the registered four-source group.
    _, sources, _ = load_subset(task["scene"], "r13_a")
    assert sources["names"] == task["subset"]["sources"]["names"]
    ref = ref_for(task, seed)
    entry = next(e for a, e in archived(task, seed, "search", "discovery") if a == "manifold_m4")
    assert entry["paid_feedback_hash"] == ref["paid_feedback_hash"]["manifold_m4"]
    m = metrics(task, seed, entry["result"])
    assert all(m[k] == ref["methods"]["manifold_m4"][k] for k in report.F2_KEYS)
    return m


def mismatch_layers(rows):
    layers = {"mismatch": rows, "mismatch_a": [r for r in rows if r["library"] == "A"]}
    for removed in ("planning", "learning"):
        layers["mismatch_b_" + removed] = [
            r for r in rows if r["library"] == "B" and r["removed"] == removed]
    return layers


def statistics():
    """Recompute the published contrasts from existing per-seed measurements only."""
    data = dict(f1={}, f3b=check(read_json(SUMMARY)))
    four, fixed = [], []
    for cohort in COHORTS:
        rows = []
        for (scene, ads), by_seed in references(cohort).items():
            task = dict(scene=scene, ads=ads)
            for seed, ref in by_seed.items():
                saved = check(read_json(seed_path(task, seed, "mechanism_isolation", cohort)))
                assert saved["identity"]["seed"] == seed
                reference = ref["methods"]["manifold_mismatch" if cohort == "mismatch" else "manifold"]
                for key in ("aurc", "r100", "uu100", "cluster100", "nll", "nll20"):
                    if key in reference and reference[key] != saved["reference"][key]:
                        assert abs(reference[key] - saved["reference"][key]) < 1e-12
                methods = {a: saved["arms"][a]["metrics"] for a in ARMS}
                methods["manifold"] = saved["reference"]
                if cohort == "mismatch":
                    methods["strict"] = ref["methods"]["strict"]
                rows.append(dict(ref, methods=methods))
                if cohort != "gmm":
                    continue
                calibration = check(read_json(seed_path(task, seed, "multistep_calibration")))
                fixed.append(dict(ref, methods=calibration["metrics"]))
                ratios = {"3+3": ref["methods"]["manifold"], "r13_a": ref["methods"]["manifold_m4"]}
                for subset in NEW:
                    result = check(read_json(seed_path(task, seed, "source_ratio_control", subset)))
                    ratios[subset] = result["metrics"]
                report.average_ratios(ratios)
                four.append(dict(ref, methods=ratios))
        if cohort == "gmm":
            slices = report.published.slices(rows)
            for k in ("all", "positive", "sparse"):
                data["f1"][k] = report.summarize_ablation(slices[k], ARMS)
        elif cohort == "mismatch":
            for name, sub_rows in mismatch_layers(rows).items():
                data["f1"][name] = report.summarize_ablation(sub_rows, ARMS, mismatch=True)
        else:
            data["f1"][cohort] = report.summarize_ablation(rows, ARMS)
    data.update(f2=report.summarize_ratios(four), f3a=report.summarize_calibration(fixed))
    return data


def collect():
    """Stage 2 only. Require complete, re-audited ledgers before publishing."""
    path = OUT / "mechanism_calibration.json.gz"
    if path.exists():
        return report.publish(check(read_json(path)))
    for folder, count in (("mechanism_isolation", 825), ("source_ratio_control", 1920), ("multistep_calibration", 240)):
        if len(list((ROOT / folder).rglob("*.json.gz"))) != count:
            raise SystemExit(f"Incomplete {folder} cohort. Report deferred.")
    peak = 0.0
    for cohort in COHORTS:
        for task in cohort_tasks(cohort):
            for seed in SEEDS:
                peak = max(peak, f1(task, seed, cohort))
                saved = read_json(seed_path(task, seed, "mechanism_isolation", cohort))
                assert saved["reference"] == reference_metrics(task, seed, cohort)
                if cohort == "gmm":
                    peak = max(peak, f3a(task, seed))
                    archived_m4(task, seed)
                    for subset in NEW:
                        peak = max(peak, f2_eval(task, seed, subset))
    report.publish(dict(**LOCK, arms=list(ARMS), max_error=peak, **statistics(),
                        sources={a: [gmm.ADS[s] for s in group] for a, group in SUBSETS.items()}))


def smoke():
    errors = {}
    natural = next(t for t in cohort_tasks("gmm") if (t["scene"], t["ads"]) == (gmm.CUT, "cbf_qp"))
    for cohort in COHORTS:
        task = natural if cohort == "gmm" else next(cohort_tasks(cohort))
        errors[cohort] = f1(task, 11, cohort)
        print("F1", cohort, task["scene"], report.ADS[task["ads"]], errors[cohort], flush=True)
    errors["f3a"] = f3a(natural, 11)
    print("F3a", errors["f3a"], flush=True)
    archived_m4(natural, 11)
    info = f2_fit(gmm.CUT, "r22_a")
    errors["f2"] = f2_eval(natural, 11, "r22_a")
    print("F2", errors["f2"], "minimum eigenvalue", info["min_eigenvalue"], flush=True)
    assert max(errors.values()) < 1e-12
    ng.check_lock()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("f3b", "f1", "f3a", "f2_fit", "f2_eval", "report", "smoke"):
        sub = commands.add_parser(command)
        if command not in ("smoke", "report"):
            sub.add_argument("--workers", type=int, default=4)
        if command == "f1":
            sub.add_argument("--cohort", choices=COHORTS)
        if command in ("f2_fit", "f2_eval"):
            sub.add_argument("--subset", choices=tuple(SUBSETS) if command == "f2_fit" else NEW)
        if command == "f2_fit":
            sub.add_argument("--fit-child", action="store_true", help=argparse.SUPPRESS)
        if command in ("f1", "f3a", "f2_fit", "f2_eval"):
            sub.add_argument("--scene")
        if command in ("f1", "f3a", "f2_eval"):
            sub.add_argument("--ads", metavar="ADS", type=lambda a: report.REGISTRY.get(a, a))
            sub.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    assert sys.dont_write_bytecode and os.environ.get("PYTHONDONTWRITEBYTECODE") == "1"
    if getattr(args, "fit_child", False):
        return fit_child(args.scene, args.subset)
    initialize_worker()
    assert ng.check_lock() == CONFIG
    if args.command == "smoke":
        return smoke()
    if args.command == "f3b":
        return f3b(args.workers)
    if args.command == "report":
        return collect()
    if args.command == "f2_fit":
        scenes = [args.scene] if args.scene else gmm.SCENES
        subsets = [args.subset] if args.subset else SUBSETS
        jobs = [(s, a) for s in scenes for a in subsets]
        with ThreadPoolExecutor(args.workers) as pool:
            for job, info in zip(jobs, pool.map(lambda x: f2_fit(*x), jobs), strict=True):
                print(*job, info["min_eigenvalue"], flush=True)
        return
    cohorts = ([args.cohort] if args.cohort else COHORTS) if args.command == "f1" else ["gmm"]
    seeds = [args.seed] if args.seed else SEEDS
    subsets = [args.subset] if getattr(args, "subset", None) else NEW
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = []
        for cohort in cohorts:
            for task in cohort_tasks(cohort):
                if (args.scene and task["scene"] != args.scene) or (args.ads and task["ads"] != args.ads):
                    continue
                for seed in seeds:
                    if args.command == "f1":
                        jobs.append(pool.submit(f1, task, seed, cohort))
                    elif args.command == "f3a":
                        jobs.append(pool.submit(f3a, task, seed))
                    else:
                        jobs.extend(pool.submit(f2_eval, task, seed, a) for a in subsets)
        if not jobs:
            parser.error("No matching tasks")
        print(args.command, len(jobs), "max error", max(j.result() for j in jobs))


if __name__ == "__main__":
    main()
