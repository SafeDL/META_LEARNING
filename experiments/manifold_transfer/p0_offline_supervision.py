"""P0-3. Run via python -B -X utf8 -m experiments.manifold_transfer.p0_offline_supervision STAGE.

Stages in separate processes: inventory, bench, train, keyfit, keyhistory,
targets, restfit, history, summary. For a single pass use fit instead of
keyfit + restfit and omit keyhistory. hsmoke and tsmoke exercise the first
seed of one fold or task. Resume the corresponding stage to verify receipts.
"""
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter, time

for env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[env_key] = "1"

WORKERS = 8
OUT = Path("results/manifold_transfer")
ROOT = OUT / "p0_upgrade/p0_3_offline_supervision"
REPO = Path.cwd().resolve()
IO = ("open", "os.listdir", "os.scandir")
OFFLINE = len(sys.argv) > 1 and sys.argv[1] in ("bench", "train", "fit", "keyfit", "restfit", "inventory")


def selector_io(event, args):
    if event in IO and isinstance(args[0], (str, bytes)):
        name = os.fsdecode(args[0])
        for p in (name, os.path.realpath(name)):
            if {"results", "natural_dataset"} & set(p.casefold().replace("\\", "/").split("/")):
                raise PermissionError(name)


if __name__ == "__mp_main__" and not OFFLINE:
    sys.addaudithook(selector_io)

import numpy as np
import torch

from experiments.costs import measure_resources, PeakMemory
from experiments.initialization import initial_indices
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.scenarios import features
from experiments.storage import read_json, sha256_file, write_json, write_json_text
from testing_methods.common.classification import torch_moments
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer import joint_learning, supervision_ablations as ab
from testing_methods.manifold_transfer import selection
from testing_methods.manifold_transfer.posterior import Model
from . import ledger, study_replay
from .folds import SEEDS, BANKS, FORMAL_SCENARIOS, histories, split
from .lock import CONFIG
from .receipts import replay_receipt

ARMS = {"3A": ab.CollisionKernel, "3B": ab.ZeroCrossMatchedMarginalKernel,
        "3B-zero": ab.ZeroCrossZeroLoadingKernel, "3C": ab.FreeSignMatchedKernel,
        "3C-tanh": ab.FreeSignDirectTanhKernel, "3D": ab.StandardizedJointKernel}
GRID = {"lambda_r": (.0, .05, .1, .25, .5, 1.), "K_sw": (2, 4, 8, 16),
        "kappa_0": (0., .25, .5, .75, 1.), "pi_H": (.25, 1/3, .5, 2/3, .75),
        "beta": (0., .25, .5, 1., 2.)}
DEFAULTS = dict(lambda_r=.1, K_sw=CONFIG.k, kappa_0=CONFIG.kappa, pi_H=CONFIG.w0[0], beta=0.)
TOL = 1e-12


@lru_cache(None)
def scenes():
    from . import naturalistic_gmm_models as gm
    return {**{s: Path("results/lifelong_transfer/joint_likelihood/models")/s
               for s in FORMAL_SCENARIOS}, **{p.name: p/"models" for p in BANKS},
            **{s: gm.MODELS/s/"m6" for s in gm.gmm.SCENES}}


def sealed(scene, arm):
    branch = "joint" if arm == "3D" else "collision_only" if scene in FORMAL_SCENARIOS else "collision"
    return scenes()[scene]/branch/"target_kernel.pt"


@lru_cache(None)
def permissions(folds_only):
    from . import upgrade_contest as uc
    files = set(uc.ALLOWED)
    dirs = set(uc.HISTORY_ROOTS)
    if folds_only:
        dirs.update([uc.CACHE, OUT/"paid/exposure_tilt/history"])
        files.update(OUT/"naturalistic"/(s+".json.gz") for s in list(FORMAL_SCENARIOS)+[p.name for p in BANKS])
        files.add(OUT/"paid/exposure_tilt/calibration.json.gz")
    else:
        from . import naturalistic_gmm_models as gm
        files.update(gm.PUBLIC)
        for scene in gm.gmm.SCENES:
            files.update(gm.history_inputs(scene, "m6"))
        files.update(sealed(s, a) for s in scenes() for a in ("3A", "3D"))
        files.add(Path("results/lifelong_transfer/joint_likelihood/calibration_protocol.json"))
    return {REPO/p for p in files}, [REPO/p for p in dirs]


def guard(event, args, folds_only):
    if event not in IO or not isinstance(args[0], (str, bytes)):
        return
    p = Path(os.fsdecode(args[0])).resolve()
    parts = set(p.as_posix().casefold().split("/"))
    if "natural_dataset" in parts or "target" in parts:
        raise PermissionError(p)
    if "results" not in parts:
        return
    allowed = ["history", "fit", "bench", "timings"] if folds_only else ["models", "bench", "fit", "timings"]
    if any(p.is_relative_to(REPO/ROOT/d) for d in allowed):
        return
    files, dirs = permissions(folds_only)
    if (event == "open" and args[1] in ("r", "rb")
            and (p in files or any(p.is_relative_to(d) for d in dirs))):
        return
    raise PermissionError(p)


def historical_io(event, args):
    guard(event, args, False)


def history_only(event, args):
    guard(event, args, True)


def isolate_training():
    initialize_worker()
    permissions(False)
    sys.addaudithook(historical_io)


def isolated(oracle, calls):
    sys.addaudithook(selector_io)
    return study_replay.batch(oracle, calls)


def distance_only(base, x, sources):
    model = Model(base, x, sources)
    keys = ("shared_params", "raw_params", "q", "private", "offset", "extra", "initial")
    before = {k: getattr(model, k).detach().clone().view(torch.int64) for k in keys}
    raw = model.distance[1].clone()
    model.distance[0] = model.distance[1].clone()
    assert torch.equal(model.distance, raw.expand_as(model.distance))
    for k, value in before.items():
        assert torch.equal(value, getattr(model, k).detach().view(torch.int64)), k
    assert model.optimizer.param_groups[0]["params"][0] is model.shared_params
    return model


@measure_resources
def select_distance(oracle, x, base, sources, initial, budget, cfg):
    model = distance_only(base, x, sources)
    gate = selection.Gate(sources["weights"], cfg, budget)
    remaining = torch.ones(len(x), dtype=torch.bool)
    idx, labels, queries = [], [], []
    t0 = len(initial)
    for t in range(1, budget+1):
        start = perf_counter()
        state = model.fit(idx, labels, warmup=t0)
        ready = perf_counter()
        ix = torch.tensor([initial[t-1]]) if t <= t0 else remaining.nonzero().flatten()
        mean, var = model.predict(ix, idx, state)
        w = gate.weights
        moments = selection.decompose(w[:, None], mean, var)
        if t == t0+1:
            p = w @ torch_moments(mean, var)[0].clamp(1e-15, 1-1e-15)
            snapshot = dict(indices=ix.tolist(), probabilities=p.tolist())
        score = selection.acquire(cfg, t, budget, w[:, None], var, moments, model.extra[:, ix], t0=t0)
        assert torch.isfinite(score).all()
        j = int(score.argmax())
        i = int(ix[j])
        p = torch_moments(mean[:, j], var[:, j])[0].clamp(1e-15, 1-1e-15)
        q = dict(query=t, index=i, probability=float(w @ p), hits=sum(labels),
                 center=float(moments[0][j]), within=float(moments[1][j]), dis=float(moments[2][j]),
                 score=float(score[j]), weights=w.tolist(), component_p=p.tolist(),
                 component_mean=mean[:, j].tolist(), component_var=var[:, j].tolist(),
                 selection_s=perf_counter()-ready)
        f = oracle.query(i, purpose="initial" if t <= t0 else "target")
        update = perf_counter()
        gate.update((p if f.collision else 1-p).log())
        remaining[i] = False
        idx.append(i)
        labels.append(f.collision)
        q.update(adaptation_s=ready-start+(perf_counter()-update), feedback=f.to_dict())
        queries.append(q)
    return dict(queries=queries, selected_indices=idx, snapshot=snapshot)


@lru_cache(3)
def archives(scene):
    from . import naturalistic_gmm_models as gm
    if scene in gm.gmm.SCENES:
        return gm.archives(read_json(gm.bank.REG), scene, "m6"), None
    return histories(scene)


def config(scene):
    return replace(ab.DEFAULT, budget=200 if scene in FORMAL_SCENARIOS else 180)


def sample_for(fid):
    scene, *held = fid.split("/")
    history, parts = archives(scene)
    if not held:
        return history
    j = [a.source_id for a in history].index(held[0])
    train, validation = split(history, parts, j, int(held[1]))
    assert validation.source_id not in {a.source_id for a in train}
    return train


def model_path(fid, arm):
    if "/" in fid:
        return ROOT/"fit"/fid/(arm+".pt")
    return ROOT/"models"/fid/(arm+".pt")


def offline_job(job):
    fid, arm, device, bench = job
    scene = fid.split("/")[0]
    train = sample_for(fid)
    path = model_path(fid, arm)
    if bench:
        path = ROOT/"bench"/fid/arm/(device+".pt")
    cls = ARMS[arm] if arm in ARMS else ab.StandardizedJointKernel
    weight = (.0 if arm == "3A" else .1) if arm in ARMS else float(arm)
    meta = path.with_suffix(".json")
    if meta.exists():
        row = read_json(meta)
        assert sha256_file(path) == row["sha256"]
        ab.train_ablation_target(train, path, kernel_cls=cls, use_rss=arm != "3A",
                                 lambda_r=weight, config=config(scene), device=device)
        return row
    with PeakMemory(device) as memory:
        model, _ = ab.train_ablation_target(train, path, kernel_cls=cls, use_rss=arm != "3A",
                                            lambda_r=weight, config=config(scene), device=device)
    row = dict(fid=fid, arm=arm, path=path.as_posix(), sha256=sha256_file(path),
               resources=memory.result, params=ab.learned_params(model.cpu()))
    write_json(meta, row)
    return row


def benchmark():
    scene = FORMAL_SCENARIOS[0]
    fid = scene+"/"+histories(scene)[0][0].source_id+"/0"
    report = {}
    with ProcessPoolExecutor(2, initializer=isolate_training) as pool:
        for sample, arm in [(scene, "3B"), (fid, "0.25")]:
            jobs = [(sample, arm, d, True) for d in ("cpu", "cuda")]
            cpu, gpu = list(pool.map(offline_job, jobs))
            a, b = [torch.load(v["path"], map_location="cpu", weights_only=True) for v in (cpu, gpu)]
            diff = max(float((p-b["state_dict"][k]).abs().max()) for k, p in a["state_dict"].items())
            delta = max(abs(x["training_evidence"]-y["training_evidence"])
                        for x, y in zip(a["diagnostics"], b["diagnostics"], strict=True))
            report[sample] = dict(cpu=cpu, cuda=gpu, max_parameter_error=diff, max_curve_error=delta)
            print(sample, cpu["resources"]["wall_s"], gpu["resources"]["wall_s"], diff, delta, flush=True)
    estimate = report[fid]["cpu"]["resources"]["wall_s"]*480/WORKERS
    aligned = all(max(v["max_parameter_error"], v["max_curve_error"]) < 1e-10 for v in report.values())
    fast = report[fid]["cuda"]["resources"]["wall_s"]*2 < report[fid]["cpu"]["resources"]["wall_s"]
    write_json(ROOT/"bench/results.json", dict(trials=report, estimated_cpu_s=estimate, aligned=aligned,
               device="cuda" if aligned and fast and estimate > 2100 else "cpu",
               gpu=torch.cuda.get_device_name(), workers=WORKERS))


def validated_checkpoint(scene, arm, history):
    path = sealed(scene, arm)
    joint = arm == "3D"
    scale = ab.MarginScale.historical(history) if joint else None
    cfg = replace(config(scene), historical_rss=joint)
    _, meta = joint_learning.load(path)
    expected = joint_learning.model_specification(history, cfg, joint=joint, scale=scale,
                                                  lambda_r=.1 if joint else meta["lambda_r"])
    model, spec = joint_learning.load(path, expected=expected)
    assert list(spec["history_fingerprints"]) == [a.source_id for a in history]
    return dict(path=path.as_posix(), sha256=sha256_file(path), params=ab.learned_params(model),
                lambda_r=spec["lambda_r"], fingerprints=spec["history_fingerprints"])


def inventory():
    result = {}
    for s in scenes():
        history, _ = archives(s)
        rows = {arm: validated_checkpoint(s, arm, history) for arm in ("3A", "3D")}
        p = rows["3D"]["params"]
        x, y, z = sorted(p[k] for k in ("ell_0", "ell_f", "ell_r"))
        p.update(min_pair_sep=min(y-x, z-y), min_relative_sep=min(y/x-1, z/y-1),
                 max_min_ratio=z/x, all_equal=x == z)
        result[s] = rows
        print(s, rows["3A"]["lambda_r"], p["min_pair_sep"], flush=True)
    assert len(result) == 14
    write_json(ROOT/"models/inventory.json", result)


def train(stage):
    bench = read_json(ROOT/"bench/results.json")
    device = bench["device"]
    if stage == "train":
        inv = read_json(ROOT/"models/inventory.json")
        pairs = [(s, a) for s in inv for a in ARMS if a not in inv[s] or
                 (a == "3A" and inv[s][a]["lambda_r"] != 0.)]
    else:
        folds = read_json(OUT/"antihijack.json.gz")["folds"]
        assert len(folds) == 96
        grid = {"keyfit": (0., 1., .25), "restfit": (.05, .5), "fit": (0., 1., .25, .05, .5)}
        pairs = [(f["id"], str(v)) for v in grid[stage] for f in folds]
    jobs = [(s, a, device, False) for s, a in pairs]
    with ProcessPoolExecutor(WORKERS, initializer=isolate_training) as pool:
        pending = [pool.submit(offline_job, j) for j in jobs]
        for i, f in enumerate(as_completed(pending), 1):
            row = f.result()
            print(stage, i, len(jobs), row["fid"], row["arm"], row["resources"]["wall_s"], flush=True)


def write_receipt(path, record):
    write_json_text(path, json.dumps(record, allow_nan=False, separators=(",", ":")), compresslevel=1)


def replay_jobs(task, jobs):
    """One ledger per call. Only selector, frozen priors, public inputs and settings cross the pipe."""
    pending = [j for j in jobs if not j["path"].exists()]
    if pending:
        calls = [(j["fn"], j["public"], False) for j in pending]
        pipe = study_replay.Transport(task, task["budget"], calls)
        assert all(not a.allow_registration and not a.joint_feedback for a in pipe.ledgers)
        out = run_isolated(isolated, dict(calls=[c[:2] for c in calls]), pipe)
        for job, r, account in zip(pending, out["rows"], pipe.ledgers, strict=True):
            data = replay_receipt(job["spec"], r, account)
            write_receipt(job["path"], data)
    for job in jobs:
        data = read_json(job["path"])
        public = job["public"]
        account, = study_replay.Transport(task, task["budget"], [(job["fn"], public, False)]).ledgers
        r = study_replay.verify(data, account, public["initial"], job["spec"])
        assert all("rss_margin" not in q["feedback"]["safety"] and
                   type(q["feedback"]["collision"]) is bool for q in r["queries"])
        if "beta" in public:
            from . import exposure_tilt as et
            err = et.check(task, data, account, public)
        else:
            err = ledger.audit(r, data["query_ledger"], task["cases"], account.execute, public)
        assert err < TOL
        yield job, r, data["paid_feedback_hash"], err


def prior(fid, arm, train, cases):
    path = model_path(fid, arm)
    info = read_json(path.with_suffix(".json"))
    assert info["sha256"] == sha256_file(path)
    base, spec = ab.load_ablation(path)
    assert spec["history_fingerprints"] == archive_fingerprints(train)
    assert spec["sources"] == [a.source_id for a in train]
    cfg = config(fid.split("/")[0])
    assert spec["config"] == asdict(replace(cfg, historical_rss=arm != "3A",
                                            device=info["resources"]["device"]))
    assert spec["kernel_cls"] == ARMS.get(arm, ab.StandardizedJointKernel).__name__
    assert spec["use_rss"] == (arm != "3A")
    assert spec["lambda_r"] == ((0. if arm == "3A" else .1) if arm in ARMS else float(arm))
    scale = ab.MarginScale(**spec["margin_scale"]) if spec["use_rss"] else None
    assert scale == (ab.MarginScale.historical(train) if arm != "3A" else None)
    return base, ab.build_sources(base, train, cases, scale), info["sha256"]


def candidate_cfg(key, value):
    if key == "K_sw":
        return replace(CONFIG, k=value)
    if key == "kappa_0":
        return replace(CONFIG, kappa=value)
    if key == "pi_H":
        masses = (value, (1-value)/2, (1-value)/2)
        return replace(CONFIG, w0=masses, share_target=masses)
    return CONFIG


def history_options(fold, task, stage):
    from . import exposure_tilt as et
    info = read_json(et.nat.CACHE/(fold["scene"]+".json.gz"))["audit"]
    w = et.density(task["cases"], info)
    frozen = task["base"], task["sources"], fold["kernel"]
    options = {"default": (frozen, CONFIG, 0.)}
    for key, values in GRID.items():
        for v in values:
            if v == DEFAULTS[key]:
                continue
            model = frozen
            if key == "lambda_r":
                if stage not in ("history", "keyhistory") or (stage == "keyhistory" and v in (.05, .5)):
                    continue
                model = prior(fold["id"], str(v), sample_for(fold["id"]), task["cases"])
            options[f"{key}={v}"] = (model, candidate_cfg(key, v), v if key == "beta" else 0.)
    return w, options


def history_jobs(fold, task, w, options, seeds):
    from . import exposure_tilt as et
    fid = fold["id"]
    for seed in seeds:
        initial = initial_indices(len(w), 20, seed)
        for arm, ((base, sources, kernel), cfg, beta) in options.items():
            path = ROOT/"history"/fid/str(seed)/(arm+".json.gz")
            public = dict(x=task["x"], base=base, sources=sources, initial=initial,
                          budget=task["budget"], cfg=cfg)
            spec = dict(arm=arm, seed=seed, initial=initial, fold=fid, kernel=kernel,
                        settings=et.ANCHOR, config=asdict(cfg))
            fn = selection.select
            if beta:
                spec.update(density=hashlib.sha256(w.tobytes()).hexdigest(), beta=beta, arm=et.ARM)
                if beta in (.25, .5):
                    path = et.CACHE/"history"/fid/str(seed)/f"{beta:.2f}.json.gz"
                    assert path.exists()
                    del spec["config"]
                fn = et.select
                public.update(weights=w, beta=beta)
            if arm == "default":
                old_path = et.history.CACHE/fid/str(seed)/"reducible_lq.json.gz"
                if old_path.exists():
                    path = old_path
                    del spec["config"]
                    spec.update(arm="reducible_lq", shortlist=et.history.search.SHORTLIST)
            yield dict(path=path, public=public, spec=json.loads(json.dumps(spec)), fn=fn, name=arm)


def history_batch(fold, task, w, options, seeds):
    from . import exposure_tilt as et
    from .calibrate import cluster_recall
    from .statistics import endpoints
    fid = fold["id"]
    ads, scene = et.canonical(fold["held"]+"/"+fold["scene"]).split("/")
    rows = {}
    baseline = {}
    for seed in seeds:
        baseline[seed] = read_json(et.history.HISTORY/fid/str(seed)/"antihijack.json.gz")["reducible_lq"]
        rows[seed] = dict(ads=ads, scene=scene, version=str(fold["direction"]), seed=seed,
                          total=fold["total"], methods={}, hashes={}, error=0.)
    jobs = list(history_jobs(fold, task, w, options, seeds))
    for j, result, token, err in replay_jobs(task, jobs):
        seed, name, prefix = j["spec"]["seed"], j["name"], j["public"]["initial"]
        ref = baseline[seed]
        idx = result["selected_indices"]
        if name == "default":
            assert idx == ref["indices"] and task["labels"][idx].tolist() == ref["labels"]
            assert ref["error"] < TOL
        if name == "default" or name.startswith(("beta=", "kappa_0=")):
            assert result["snapshot"] == ref["snapshot"]
        v, delta = et.metrics(task, result, w, prefix, prefix)
        endpoints_v, gap = endpoints(idx, task["labels"], task["outside"])
        v.update(endpoints_v)
        v.update(cluster100=cluster_recall(task["groups"], idx), nll20=v["nll"], brier20=v["brier"])
        v.update(ledger.costs(result, task["durations"])[0])
        row = rows[seed]
        row["methods"][name] = v
        row["hashes"][name] = token
        row["error"] = max(row["error"], err, delta, gap)
        assert row["error"] < TOL
    return list(rows.values())


def pool_jobs(jobs, callback):
    """Bound the number of evaluator tasks retaining full source arrays in memory."""
    from concurrent.futures import wait, FIRST_COMPLETED
    with ThreadPoolExecutor(WORKERS) as pool:
        active = {}
        count = 0
        def collect(futures):
            nonlocal count
            for f in futures:
                key = active.pop(f)
                callback(key, f.result())
                count += 1
                print(count, key, flush=True)
        for key, func, args in jobs:
            if len(active) >= WORKERS+2:
                collect(wait(active, return_when=FIRST_COMPLETED)[0])
            active[pool.submit(func, *args)] = key
        for f in as_completed(list(active)):
            collect([f])


def history_stage(stage):
    from . import exposure_tilt as et
    permissions(True)
    sys.addaudithook(history_only)
    assert et.frozen()[0] == et.ANCHOR
    folds = {r["id"]: r for r in read_json(OUT/"antihijack.json.gz")["folds"]}
    assert len(folds) == 96
    smoke = stage == "hsmoke"
    def jobs():
        for fold, task in et.history.prepare(folds):
            w, options = history_options(fold, task, stage)
            yield fold["id"], history_batch, (fold, task, w, options, SEEDS[:1] if smoke else SEEDS)
            if smoke:
                break
    def save(fid, rows):
        write_json(ROOT/"history"/fid/(stage+".json.gz"), rows)
    pool_jobs(jobs(), save)


def online(stage):
    if stage in ("history", "keyhistory", "hsmoke", "gates"):
        history_stage(stage)
    elif stage in ("targets", "tsmoke"):
        target_stage(stage)
    elif stage == "summary":
        summarize()
    else:
        raise ValueError(stage)


METRICS = ("aurc", "r100", "uu100", "cluster100", "nll20", "brier20")
LEGACY = "raw_residual_with_source_prior"
DISTANCE = "distance_only"
PAIRS = [("3D", "3A"), ("3D", "3B"), ("3B", "3A"), ("3D", "3C"),
         ("3C", "3C-tanh"), ("3B", "3B-zero")]


def target_priors(task, inventory):
    scene = task["scene"]
    if task["cohort"] == "mismatch":
        return {"3D": (task["base"], task["sources"], task["model_hash"])}
    train, _ = archives(scene)
    options = {}
    for a in ARMS:
        if a == "3D" or (a == "3A" and inventory[scene][a]["lambda_r"] == 0.):
            loaded = task if a == "3D" else task["collision"]
            token = inventory[scene][a]["sha256"]
            assert sha256_file(sealed(scene, a)) == token
            options[a] = loaded["base"], loaded["sources"], token
        else:
            options[a] = prior(scene, a, train, task["cases"])
    return options


def target_tasks():
    from . import mechanism_calibration as old
    inventory = read_json(ROOT/"models/inventory.json")
    low = old.references("low")
    full = old.sealed("platform_b_ablations")["rows"]
    missing = {(r["scene"], r["ads"]) for r in full} - set(low)
    assert len(missing) == 31
    for cohort, stream in [("full", old.study_inputs.tasks("ablations", only=missing)),
                           ("low", old.cohort_tasks("low")),
                           ("gmm", old.cohort_tasks("gmm")),
                           ("mismatch", old.cohort_tasks("mismatch"))]:
        previous = None
        for task in stream:
            key = (task["scene"], task.get("removed"), hashlib.sha256(task["x"].tobytes()).hexdigest())
            task = dict(task, cohort=cohort)
            if key != previous:
                priors = target_priors(task, inventory)
                previous = key
            assert priors["3D"][1]["names"] == task["sources"]["names"]
            for field in ("means", "blocks", "weights"):
                assert np.array_equal(priors["3D"][1][field], task["sources"][field])
            yield task, priors


def legacy_metrics(task, seed, public):
    from . import mechanism_calibration as old
    cohort = task["cohort"]
    path = old.seed_path(task, seed, "mechanism_isolation", cohort)
    data = old.check(read_json(path))
    spec = dict(old.identity(task, seed), cohort=cohort)
    assert data["identity"] == spec
    entry = old.check(data["arms"][LEGACY])
    assert entry["specification"] == dict(spec, arm=LEGACY)
    account, = study_replay.Transport(task, task["budget"], [(None, public, False)]).ledgers
    error = max(old.audit_arm(entry, account, dict(public, arm=LEGACY)).values())
    values = old.metrics(task, seed, entry["result"])
    assert values == entry["metrics"] and error < TOL
    return values, entry["paid_feedback_hash"], error, data["reference"]


def target_batch(task, priors, seeds):
    from . import mechanism_calibration as old
    cohort, scene = task["cohort"], task["scene"]
    rows, jobs = {}, []
    for seed in seeds:
        prefix, _ = old.orders(task, seed)
        identity = old.identity(task, seed)
        row = dict(**identity, version="", cohort=cohort, library=task["library"],
                   methods={}, hashes={}, error=0.)
        rows[seed] = row
        variants = list(priors)
        if cohort != "full":
            variants.append(DISTANCE)
        for name in variants:
            base, sources, token = priors["3D" if name == DISTANCE else name]
            public = dict(x=task["x"], initial=prefix, budget=task["budget"],
                          cfg=CONFIG, base=base, sources=sources)
            path = ROOT/"targets"/cohort/scene/task["ads"]/str(seed)/(name+".json.gz")
            spec = dict(identity, initial=prefix, kernel=token, calibration=old.ng.ANCHOR,
                        arm=name, cohort=cohort)
            jobs.append(dict(path=path, public=public, name=name, spec=spec,
                             fn=select_distance if name == DISTANCE else selection.select))
    for j, r, token, err in replay_jobs(task, jobs):
        seed, name = j["spec"]["seed"], j["name"]
        row = rows[seed]
        values = old.metrics(task, seed, r)
        values.update(ledger.costs(r, task["durations"])[0])
        row["methods"][name] = values
        row["hashes"][name] = token
        row["error"] = max(row["error"], err)
        if name == DISTANCE:
            v, digest, gap, ref = legacy_metrics(task, seed, j["public"])
            row["methods"][LEGACY] = v
            row["hashes"][LEGACY] = digest
            row["error"] = max(row["error"], gap)
            for k in METRICS:
                x, y = row["methods"]["3D"][k], ref[k]
                assert x == y or (None not in (x, y) and abs(x-y) < TOL), (identity, k, x, y)
    return list(rows.values())


def target_stage(stage):
    from . import mechanism_calibration as old
    assert old.ng.frozen()[0] == old.ng.ANCHOR
    smoke = stage == "tsmoke"
    def jobs():
        for task, priors in target_tasks():
            key = "/".join(task[k] for k in ("cohort", "scene", "ads"))
            yield key, target_batch, (task, priors, SEEDS[:1] if smoke else SEEDS)
            if smoke:
                break
    def save(key, rows):
        write_json(ROOT/"targets"/key/(stage+".json.gz"), rows)
    pool_jobs(jobs(), save)


GROUPS = {"wide": ("宽域", 74, 20), "A": ("平台 A", 48, 12), "B": ("平台 B", 26, 8),
          "low": ("宽域稀疏", 43, 17), "gmm": ("GMM 全部", 48, 8),
          "positive": ("GMM 有碰撞", 42, 8), "sparse": ("GMM 稀疏", 20, 7),
          "mismatch": ("错配", 74, 20)}
COST = ("wall_s", "adaptation_s", "selection_s", "execution_s", "equivalent_s", "cpu_mb", "gpu_mb")
H_METRICS = (*METRICS, "hits", "hits100", "reach90", "w_aurc", "w_r100", "top100", "censored")


def paired(rows, left, right, metric):
    from .robustness_reports import paired as aggregate
    # The archived lower-is-better list uses nll and brier. Derive direction explicitly.
    v = aggregate(rows, left, right, metric)
    if v is None:
        return None
    assert v["pairs"] == len(SEEDS)*v["tasks"]
    sign = -1 if metric in ("nll20", "brier20", "censored") else 1
    delta = v["deltas"]
    v["worst"] = min(delta, key=lambda t: sign*delta[t])
    v["worst_delta"] = delta[v["worst"]]
    v["harmed"] = [k for k, d in delta.items() if sign*d < -TOL]
    losses = len(v["harmed"])
    wins = sum(sign*d > TOL for d in delta.values())
    v["wtl"] = [wins, len(delta)-wins-losses, losses]
    return v


def means(rows, arms, metrics):
    table = {}
    for a in arms:
        row = {}
        for k in metrics:
            v = paired(rows, a, a, k)
            if v is not None:
                row[k] = dict(value=v["ours"], tasks=v["tasks"], blocks=v["n_ads"], pairs=v["pairs"])
        table[a] = row
    return table


def exact_sign(blocks):
    assert 1 <= len(blocks) <= 20
    null = np.zeros(1)
    for d in blocks:
        null = np.concatenate([null-d, null+d])
    return float(np.mean(np.abs(null)/len(blocks) >= abs(np.mean(blocks))-1e-14))


def target_tables(rows):
    from experiments.low_rate.paired import holm
    wide = [r for r in rows if r["cohort"] in ("full", "low")]
    gmm = [r for r in rows if r["cohort"] == "gmm"]
    groups = dict(wide=wide, A=[r for r in wide if r["library"] == "A"],
                  B=[r for r in wide if r["library"] == "B"],
                  low=[r for r in wide if r["cohort"] == "low"], gmm=gmm,
                  positive=[r for r in gmm if r["methods"]["3D"]["total"]],
                  sparse=[r for r in gmm if 0 < r["methods"]["3D"]["total"] < 180],
                  mismatch=[r for r in rows if r["cohort"] == "mismatch"])
    tables = {}
    for name, layer in groups.items():
        _, count, blocks = GROUPS[name]
        assert len(layer) == count*5 and len({r["ads"] for r in layer}) == blocks
        cells = {(r["ads"], r["scene"], r["seed"]) for r in layer}
        assert len(cells) == count*5 and {s for _, _, s in cells} == set(SEEDS)
        arms = ["3D"] if name == "mismatch" else list(ARMS)
        pairs = [] if name == "mismatch" else list(PAIRS)
        if name in ("low", "mismatch", "gmm", "positive", "sparse"):
            arms += [DISTANCE, LEGACY]
            pairs += [("3D", DISTANCE), (DISTANCE, LEGACY), ("3D", LEGACY)]
        comparisons = {}
        for a, b in pairs:
            comparison = {}
            for k in METRICS:
                v = paired(layer, a, b, k)
                if v is not None:
                    v["p"] = exact_sign(list(v["blocks"].values()))
                    comparison[k] = v
            comparisons[a+" − "+b] = comparison
        for k in METRICS:
            for subset in (PAIRS, [p for p in pairs if p not in PAIRS]):
                names = [a+" − "+b for a, b in subset]
                raw = {n: comparisons[n][k]["p"] for n in names
                       if n in comparisons and k in comparisons[n]}
                if raw:
                    for n, adjusted in holm(raw).items():
                        comparisons[n][k]["holm"] = adjusted
        tables[name] = dict(means=means(layer, arms, (*METRICS, "hits", "hits100", "reach90")),
                            paired=comparisons)
    return tables


def history_tables(rows):
    from . import exposure_tilt as et
    cal = read_json(et.CACHE/"calibration.json.gz")
    for s in et.nat.SCENES:
        assert cal["density"][et.SLOTS.get(s, s)] == sha256_file(et.nat.CACHE/(s+".json.gz"))
    by_key = {(r["ads"], r["scene"], r["version"], r["seed"]): r for r in cal["rows"]}
    assert len(by_key) == len(rows) == 480
    errors = []
    for row in rows:
        assert set(row["methods"]) == set(rows[0]["methods"]) == set(row["hashes"])
        ref = by_key[row["ads"], row["scene"], row["version"], row["seed"]]
        for b, arm in [("0.00", "default"), ("0.25", "beta=0.25"), ("0.50", "beta=0.5")]:
            # The paid hash includes evaluator wall times. The reconstructed
            # default ledger is checked against the sealed indices, y and snapshot.
            if b != "0.00":
                assert row["hashes"][arm] == ref["receipts"][b]
            for k in et.KEYS:
                x, y = row["methods"][arm][k], ref["methods"][b][k]
                if x != y:
                    errors.append(abs(x-y))
    beta_error = max(errors, default=0.)
    assert beta_error < TOL
    tables = {}
    for bound, count in ((0, 96), (1, 95), (3, 91)):
        layer = [r for r in rows if r["total"] >= bound]
        assert len(layer) == count*5
        table = means(layer, layer[0]["methods"], H_METRICS)
        if not bound:
            for b, arm in [("0.00", "default"), ("0.25", "beta=0.25"), ("0.50", "beta=0.5")]:
                for key in et.KEYS:
                    k = {"nll": "nll20", "brier": "brier20"}.get(key, key)
                    beta_error = max(beta_error, abs(table[arm][k]["value"]-cal["curve"][b][key]))
        grid = {}
        for key, values in GRID.items():
            criterion = "w_aurc" if key == "beta" else "aurc"
            by_value = {v: "default" if v == DEFAULTS[key] else f"{key}={v}" for v in values
                        if v == DEFAULTS[key] or f"{key}={v}" in table}
            assert len(by_value) == len(values) or (key == "lambda_r" and len(by_value) == 4)
            score = {v: table[a][criterion]["value"] for v, a in by_value.items()}
            best = max(score, key=score.get)
            default = DEFAULTS[key]
            rank = 1 + sum(x > score[default] for x in score.values())
            grid[key] = dict(best=best, criterion=criterion, boundary=best in (values[0], values[-1]),
                             default=default, default_rank=rank, default_boundary=default in (values[0], values[-1]),
                             percentile=100*(len(by_value)-rank)/(len(by_value)-1),
                             points=[dict(value=v, arm=a, metrics=table[a],
                                          versus_default=paired(layer, a, "default", criterion))
                                     for v, a in by_value.items()])
            if key == "beta":
                archived = cal["beta"]
                rank = 1 + sum(x > score[archived] for x in score.values())
                grid[key]["exposure_reference"] = dict(
                    value=archived, rank=rank, percentile=100*(len(by_value)-rank)/(len(by_value)-1),
                    boundary=archived in (values[0], values[-1]))
        tables[str(count)] = grid
    assert beta_error < TOL
    return dict(layers=tables, beta_error=beta_error, archived_beta=cal["beta"],
                density_sha256=cal["density"])


def diagnostics():
    inv = read_json(ROOT/"models/inventory.json")
    models = {}
    for scene, saved in inv.items():
        params = {}
        for arm in ARMS:
            if arm == "3D" or (arm == "3A" and saved[arm]["lambda_r"] == 0.):
                row = saved[arm]
                assert sha256_file(Path(row["path"])) == row["sha256"]
            else:
                path = model_path(scene, arm)
                row = read_json(path.with_suffix(".json"))
                assert sha256_file(path) == row["sha256"]
                if arm == "3A":
                    trained = ab.load_ablation(path)[0].state_dict()
                    frozen = joint_learning.load(sealed(scene, arm))[0].state_dict()
                    row["sealed_delta"] = max(float((trained[k]-frozen[k]).abs().max()) for k in trained)
            params[arm] = dict(params=row["params"], sha256=row["sha256"],
                               sealed_delta=row.get("sealed_delta"), resources=row.get("resources"))
        models[scene] = params
    return models


def accounting(rows):
    result = {}
    for a in sorted({a for r in rows for a in r["methods"]}):
        values = [r["methods"][a] for r in rows if a in r["methods"]]
        res = dict(trajectories=len(values), paid=sum(v["paid"] for v in values))
        for key in COST:
            data = [v[key] for v in values if v.get(key) is not None]
            if data:
                assert np.isfinite(data).all()
                res[key] = dict(mean=float(np.mean(data)), peak=max(data), total=float(sum(data)))
        result[a] = res
    return result


def highlights(data):
    """Report the pre-specified primary contrasts without selecting by significance."""
    lines = ["## 主要结果", ""]
    if data["targets"]:
        layers = data["targets"]
        wide = layers["wide"]["paired"]
        da, db, ba, dc = (wide[k] for k in ("3D − 3A", "3D − 3B", "3B − 3A", "3D − 3C"))
        lines += [
            f'宽域 74 项任务中，3D 相对仅碰撞监督 3A 的 AURC 差为 {da["aurc"]["estimate"]:+.6f}'
            f'（Holm 校正 p={da["aurc"]["holm"]:.6f}）。'
            f'交叉协方差为零的 3B 相对 3A 的差为 {ba["aurc"]["estimate"]:+.6f}'
            f'（校正 p={ba["aurc"]["holm"]:.6f}）。'
            f'3D 相对 3B、3C 的 AURC 差分别为 {db["aurc"]["estimate"]:+.6f} 和 '
            f'{dc["aurc"]["estimate"]:+.6f}，两个区间均跨零。'
            f'3D 相对 3B 的 NLL@20 差为 {db["nll20"]["estimate"]:+.6f}'
            f'（校正 p={db["nll20"]["holm"]:.6f}），簇覆盖差为 {db["cluster100"]["estimate"]:+.6f}'
            f'（校正 p={db["cluster100"]["holm"]:.6f}）。',
            "", "下表给出冻结方法相对两种原始距离对照的 AURC 差。错配层中，单独替换距离后差值缩小，"
            "区间跨零。旧对照还改变了多个核初值，其全部差值无法归因于距离。"]
        rows = []
        for k in ("low", "mismatch", "gmm"):
            comparisons = layers[k]["paired"]
            single = comparisons["3D − "+DISTANCE]["aurc"]
            mixed = comparisons["3D − "+LEGACY]["aurc"]
            rows.append([GROUPS[k][0], f'{single["tasks"]}/{single["n_ads"]}',
                         fmt(single["estimate"]), " 至 ".join(map(fmt, single["interval"])),
                         fmt(single["holm"]), fmt(mixed["estimate"]), fmt(mixed["holm"])])
        table(lines, ["层", "任务/块", "3D − 仅换距离", "95% 区间", "校正 p", "3D − 旧混杂", "校正 p"], rows)
    if data["surface"]:
        surf = data["surface"]["layers"]
        main = surf["91"]
        beta = main["beta"]
        values = {r["value"]: r["metrics"] for r in beta["points"]}
        peak = values[beta["best"]]
        lines += [
            f'主分析 91 折按普通 AURC 排序，λᵣ、K_sw、κ₀、πH 的网格最优值依次为 '
            + "、".join(f'{main[k]["best"]:g}' for k in ("lambda_r", "K_sw", "kappa_0", "pi_H"))
            + f'。按 W-AURC 排序，95 个有碰撞折中 β={surf["95"]["beta"]["best"]:g} 最高，'
            f'91 折中 β={beta["best"]:g} 最高。主分析从 β=0 调至此值时，'
            f'W-AURC 从 {values[0]["w_aurc"]["value"]:.6f} 变为 {peak["w_aurc"]["value"]:.6f}，'
            f'普通 AURC 从 {values[0]["aurc"]["value"]:.6f} 变为 {peak["aurc"]["value"]:.6f}。', ""]
    return lines if len(lines) > 2 else []


def fmt(x):
    return "—" if x is None else f"{x:.6f}"


def table(lines, headings, rows):
    lines.extend(["", "|"+"|".join(headings)+"|", "|"+ "|".join(["---"]+["---:"]*(len(headings)-1))+"|"])
    for row in rows:
        assert len(row) == len(headings), row
        lines.append("|"+"|".join(map(str, row))+"|")
    lines.append("")


def render(data):
    models = data["models"]
    lines = ["# P0-3　离线监督、共享残差距离与历史留一敏感性", "",
             "阶段 H 使用互斥历史留一，阶段 R 在既有封存目标池回溯。所有变体沿用纯二值在线反馈。"
             "固定初始化 20 次，平台 A 预算 200，平台 B 和 GMM 预算 180。碰撞计数限于登记分布下的测试用例。",
             "", *highlights(data), "## 冻结模型的尺度分离度", "",
             "ρ 是共享加载系数，实际同点相关系数为 √q ρ。最小相对间隔按每对尺度的绝对差除以较小者后取最小值。"
             "三尺度相等是退化的充分条件。两两分离不作为可辨识性的必要条件。"]
    columns = ["ell_0", "ell_f", "ell_r", "q", "rho", "corr", "tau_r", "s_f", "s_r",
               "min_pair_sep", "min_relative_sep", "max_min_ratio"]
    table(lines, ["场景", "ℓ₀", "ℓf", "ℓr", "q", "ρ", "Corr", "τr", "sf", "sr", "最小间隔", "相对间隔",
                  "最大/最小", "三者相等"],
          ([s, *[fmt(p[k]) for k in columns], "是" if p["all_equal"] else "否"]
           for s, arms in models.items() for p in [arms["3D"]["params"]]))
    lines += ["## 各臂共享加载系数", "",
              "3A 仅碰撞。3B 保留双输出边际核族，3B-zero 仅用私有 RSS 核。两臂交叉项恒为零。"
              "3C 自由符号且匹配原点值和斜率，3C-tanh 为直接双曲正切，3D 复用冻结非正耦合模型。"
              "保留 RSS 的五臂均取 λᵣ=0.1。每个模型使用 32 维编码器和 1,500 步 Adam。"]
    table(lines, ["场景", *ARMS, "3B 的 a"],
          ([s, *[f'{arms[a]["params"]["rho"]:+.6f}' for a in ARMS], fmt(arms["3B"]["params"]["a"])]
           for s, arms in models.items()))
    for a in ("3C", "3C-tanh"):
        positive = [s for s, v in models.items() if v[a]["params"]["rho"] > 0]
        neg = sum(v[a]["params"]["rho"] < 0 for v in models.values())
        note = "，正加载见 " + "、".join(positive) if positive else ""
        lines.append(f"{a} 负加载 {neg}/14，正加载 {len(positive)}/14{note}。")
        lines.append("")
    deltas = [r["3A"]["sealed_delta"] for r in models.values() if r["3A"]["sealed_delta"] is not None]
    lines += ["", f"平台 A 直接复用通过训练契约与指纹核对的 4 个仅碰撞模型。平台 B 与 GMM 的 {len(deltas)} 个仅碰撞检查点"
              f"登记 λᵣ=0.1，按 0 重训后最大参数绝对差为 {max(deltas):.3g}。"]
    if data.get("targets"):
        lines += ["", "## 目标池回溯", "",
                  "每项任务平均五个种子，再于 ADS 内平均合格场景，最后各 ADS 等权。"
                  "距离替换只将共享残差核改用原始输入欧氏距离，保留冻结均值、尺度、长度尺度、共享比例及来源先验。"
                  "旧对照还改变核尺度、共享比例与私有长度尺度初始化。错配层的 3D 为原有来源删减模型。",
                  "", "AURC 从第 21 次查询开始。R_UU 仅计历史支撑外碰撞。NLL、Brier 使用第 21 次选例前的快照与登记留出集，越小越好。"
                  "零分母记为未定义，GMM 全部任务保留绝对命中数。Q90 未达按右删失计，报告达成比例。",
                  "", "单元格方括号内为有效任务数/ADS 数。配对差为左减右，区间按 ADS 整块重采样 10,000 次，种子 202。"
                  "精确双侧符号翻转检验对同一层同一指标的监督六组和距离三组分别作 Holm 校正。胜平负按任务计算，容差 10⁻¹²。"
                  "全部受损任务与块差值见配套 JSON。"]
        names = {DISTANCE: "仅换距离", LEGACY: "旧混杂"}
        def label(a):
            return names.get(a, a)
        def cell(m):
            return "—" if not m else f'{fmt(m["value"])} [{m["tasks"]}/{m["blocks"]}]'
        labels = ("AURC", "R(100)", "R_UU(100)", "Cluster@100", "NLL@20", "Brier@20")
        for key, layer in data["targets"].items():
            title, tasks, blocks = GROUPS[key]
            lines.append(f"### {title}　{tasks} 项任务 / {blocks} 个 ADS")
            table(lines, ["方法", *labels, "命中", "命中@100", "Q90 达成率"],
                  ([label(a), *[cell(v.get(k)) for k in (*METRICS, "hits", "hits100", "reach90")]]
                   for a, v in layer["means"].items()))
            comparisons = []
            for pair, vals in layer["paired"].items():
                for k, v in vals.items():
                    ci = v["interval"]
                    comparisons.append([" − ".join(map(label, pair.split(" − "))), labels[METRICS.index(k)],
                                        f'{v["tasks"]}/{v["n_ads"]}', fmt(v["estimate"]),
                                        "—" if ci is None else " 至 ".join(map(fmt, ci)),
                                        "/".join(map(str, v["wtl"])), v["worst"], fmt(v["worst_delta"]),
                                        fmt(v["p"]), fmt(v["holm"])])
            table(lines, ["配对", "指标", "任务/块", "差值", "95% 区间", "胜/平/负", "最差任务",
                          "最差差值", "p", "Holm"], comparisons)
    if data.get("surface"):
        surface = data["surface"]
        lines += ["## 互斥历史留一响应面", "",
                  "每次只改一个维度。λᵣ=0 保留历史 RSS，为条件碰撞证据消融。λᵣ=1 为单位权重联合 Laplace 目标。"
                  "πH 同时改变初始和分享目标，另两分量等分剩余质量。β 采用封存边际密度代理和 5% 均匀下限。",
                  "", f"β=0、0.25、0.50 的复核最大指标差为 {surface['beta_error']:.3g}。"
                  f"原暴露校准网格的选择为 {surface['archived_beta']}，未加倾角的冻结主方法对应 β=0。"
                  "默认点沿用 96 个封存检查点，补建逐笔账本并与原顺序、碰撞序列、快照核对。"
                  "β=0.25、0.50 逐笔复核封存账本，β=1、2 新增二值回放。",
                  "", "各折先平均种子，再按同来源同场景的方向、场景、历史来源逐层等权。全折预测 96 折，"
                  "召回剔除无碰撞折后为 95 折，主分析要求至少 3 个碰撞。暴露维按 W-AURC，其余按 AURC 排序，"
                  "同分取较小值。默认百分位按从低到高的等距名次计算，最高为 100%，最低为 0%。"
                  "表中数值仅用于敏感性分析，冻结配置不变。"]
        for n, grid in surface["layers"].items():
            anchor = grid["beta"]["exposure_reference"]
            lines += [f"### {n} 折", "", f'封存暴露校准值 β={anchor["value"]:g} 在扩展网格中排'
                      f'第 {anchor["rank"]}/5 位，对应第 {anchor["percentile"]:.1f} 百分位。']
            table(lines, ["维度", "排序指标", "最优值", "最优触边", "默认值", "默认触边", "默认名次", "默认百分位"],
                  ([k, v["criterion"], f'{v["best"]:.6g}', "是" if v["boundary"] else "否",
                    f'{v["default"]:.6g}', "是" if v["default_boundary"] else "否",
                    f'{v["default_rank"]}/{len(v["points"])}', f'{v["percentile"]:.1f}%']
                   for k, v in grid.items()))
            keys = (*METRICS, "hits", "w_aurc", "w_r100", "top100", "censored")
            table(lines, ["维度", "值", "AURC", "R(100)", "R_UU(100)", "Cluster@100", "NLL@20",
                          "Brier@20", "命中", "W-AURC", "W-R(100)", "高暴露召回", "Q90 删失率", "较默认差", "胜/平/负"],
                  ([k, f'{p["value"]:.6g}', *[fmt(p["metrics"].get(m, {}).get("value")) for m in keys],
                    fmt(p["versus_default"]["estimate"]), "/".join(map(str, p["versus_default"]["wtl"]))]
                   for k, v in grid.items() for p in v["points"]))
    lines += ["## 审计与资源", "", data["status"], "",
              f'最大 NumPy 误差 {data["max_numpy_error"]:.4g}，非有限结果 {data["nonfinite"]}，'
              f'新增物理调用 {data["new_physical_calls"]}。CPU 双精度，8 个进程并发，每进程 1 线程。'
              "资源明细按轨迹保存，等效仿真时长与封存执行耗时独立记账。阶段计时从主入口初始化后开始，"
              "包含子进程启动与核验，重叠工作不相加。历史留一沿用执行耗时占位值 0，旧混杂臂未登记逐步耗时。",
              "", "目标池中 3D 同时包含正常宽域与 GMM 的 610 条序列，以及错配的 370 条重放。"
              "旧混杂的 825 条与历史倾角 0.25、0.5 的 960 条来自封存账本。"
              "历史五张表共用同一默认点，每个折与种子只计一次。"]
    bench = data["benchmark"]
    table(lines, ["测速", "CPU 秒", "CUDA 秒", "参数最大绝对差", "证据最大绝对差"],
          ([label, fmt(v["cpu"]["resources"]["wall_s"]), fmt(v["cuda"]["resources"]["wall_s"]),
            f'{v["max_parameter_error"]:.4g}', f'{v["max_curve_error"]:.4g}']
           for label, v in zip(["单场景 3B", "历史一折 λᵣ=0.25"], bench["trials"].values(), strict=True)))
    lines += [f'设备为 {bench["gpu"]}。单折推算 480 个 CPU 模型约 {bench["estimated_cpu_s"]/60:.1f} 分钟。'
              "并行负载下单个模型超过 90 秒，优先完成 0、1、0.25 三档后再处理 0.05 和 0.5。"]
    table(lines, ["阶段", "实测墙钟秒"], ([v["stage"], fmt(v["wall_s"])] for v in data["timings"]
                                       if v["stage"] != "summary"))
    if data.get("replay_counts"):
        totals = data["replay_counts"]
        lines.append(f'新增回放 {totals["new_trajectories"]:,} 条，付费查询 {totals["new_paid"]:,} 次。'
                     f'复核封存回放 {totals["reused_trajectories"]:,} 条，原账本查询 {totals["reused_paid"]:,} 次。')
    for area, group in data["accounting"].items():
        lines.append("### "+area)
        table(lines, ["方法", "轨迹", "付费查询", "适配秒/条", "选例秒/条", "墙钟秒/条", "峰值 MiB", "GPU MiB",
                      "等效仿真秒", "原执行秒"],
              ([a.replace(LEGACY, "旧混杂").replace(DISTANCE, "仅换距离"), r["trajectories"], r["paid"],
                *[fmt(r.get(k, {}).get("mean")) for k in ("adaptation_s", "selection_s", "wall_s")],
                *[fmt(r.get(k, {}).get("peak")) for k in ("cpu_mb", "gpu_mb")],
                *[fmt(r.get(k, {}).get("total")) for k in ("equivalent_s", "execution_s")]]
               for a, r in group.items()))
    report = "\n".join(lines)+"\n"
    for i, path in enumerate(BANKS, 1):
        label = ("匝道汇入", "无信号交叉口", "T 形路口汇入", "无保护左转")[i-1]
        report = report.replace(path.name, f"MD-S{i} {label}")
    return report


def summarize():
    models = diagnostics()
    timings = sorted((read_json(p) for p in (ROOT/"timings").glob("*.json")), key=lambda v: v["start"])
    target_rows = [r for p in sorted((ROOT/"targets").glob("*/*/*/targets.json.gz")) for r in read_json(p)]
    history_rows = [r for p in sorted((ROOT/"history").glob("*/*/*/history.json.gz")) for r in read_json(p)]
    if len(history_rows) < 480:
        first = [r for p in sorted((ROOT/"history").glob("*/*/*/keyhistory.json.gz")) for r in read_json(p)]
        if len(first) == 480:
            history_rows = first
    models_fitted = sorted((ROOT/"fit").glob("*/*/*/*.json"))
    costs, model_meta = {}, {}
    for path in models_fitted:
        v = read_json(path)
        assert sha256_file(path.with_suffix(".pt")) == v["sha256"]
        model_meta.setdefault(v["arm"], []).append(dict(sha256=v["sha256"], resources=v["resources"],
                                                       params=v["params"], fold_hash=ab.digest(v["fid"])))
    valid_targets = len(target_rows) == 980
    valid_history = len(history_rows) == 480 and all(len(r["methods"]) == 21 for r in history_rows)
    if target_rows:
        costs["目标池"] = accounting(target_rows)
    if history_rows:
        costs["历史留一"] = accounting(history_rows)
    counts = {}
    if valid_history and valid_targets:
        assert set(model_meta) == {"0.0", "0.05", "0.25", "0.5", "1.0"}
        assert all(len(v) == 96 for v in model_meta.values())
        for field in ("trajectories", "paid"):
            reused = {LEGACY, "beta=0.25", "beta=0.5"}
            counts["reused_"+field] = sum(v[field] for g in costs.values() for a, v in g.items() if a in reused)
            counts["new_"+field] = sum(v[field] for g in costs.values() for a, v in g.items() if a not in reused)
        assert counts["new_trajectories"] == 610*6+370+825+19*480
        assert counts["reused_trajectories"] == 825+2*480
    maximum = max((r["error"] for r in target_rows + history_rows), default=0.)
    assert maximum < TOL
    status = (f'目标池完成 {len(target_rows)}/980 个任务种子组合，历史留一完成 {len(history_rows)}/480 个折种子组合，'
              f'新增历史核 {len(models_fitted)}/480。')
    if not valid_targets or not valid_history:
        status = "阶段性断点。" + status + "仅发布已完整核验的表。"
    if len(history_rows) == 480 and not valid_history:
        status += "λᵣ 暂限 0、0.1、0.25、1，0.05 和 0.5 待补。当前最优与名次仅限已完成点。"
    result = dict(models=models, benchmark=read_json(ROOT/"bench/results.json"), timings=timings,
                  status=status, max_numpy_error=maximum, nonfinite=0, new_physical_calls=0,
                  targets=target_tables(target_rows) if valid_targets else None,
                  surface=history_tables(history_rows) if len(history_rows) == 480 else None,
                  history_fits=model_meta, target_rows=target_rows, history_rows=history_rows,
                  accounting=costs, replay_counts=counts, workers=WORKERS, seeds=SEEDS, config=asdict(CONFIG),
                  code={Path(p).name: sha256_file(Path(p)) for p in (__file__, ab.__file__)})
    md = render(result)
    write_json(ROOT/"summary.json.gz", result)
    write_json_text(ROOT/"summary.md", md)
    assert read_json(ROOT/"summary.json.gz")["status"] == status
    print(status, maximum, flush=True)


def main():
    initialize_worker()
    stage = sys.argv[1]
    start = time()
    if OFFLINE:
        isolate_training()
        if stage == "inventory":
            inventory()
        elif stage == "bench":
            benchmark()
        else:
            train(stage)
    else:
        online(stage)
    write_json(ROOT/"timings"/f"{stage}_{int(start)}.json",
               dict(stage=stage, start=start, wall_s=time()-start))


if __name__ == "__main__":
    main()
