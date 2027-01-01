"""P2-3. Local sealed replay. Run with -B -X utf8 -m experiments.manifold_transfer.p2_3_timing."""
import os
import sys

THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
os.environ.update(dict.fromkeys(THREADS, "1"), PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True

import argparse
import copy
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import platform
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import scipy
import torch

from experiments.parallel import initialize_worker
initialize_worker()

from experiments.costs import measure_resources, synchronized_time
from experiments.initialization import initial_indices
from experiments.query import QueryFeedback, run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import read_json, sha256_file, compact_feedback
from testing_methods.baselines import rgpe
from testing_methods.baselines.response_baselines import standardized_gp as gp
from testing_methods.common.classification import torch_moments
from testing_methods.common.response import archive_fingerprints, shared_domain
from testing_methods.history_transfer.joint_learning import load
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources, raw_kernel
from testing_methods.manifold_transfer import matched_controls as mc, scaling, u1_v2 as u1
from testing_methods.manifold_transfer.u2_acquisition import reducible_lq
from . import ledger, study_replay, timing_bench
from .folds import OUT, BANKS, histories
from .receipts import suite_ledger
from .report import ADS_NAMES, NAMES

ROOT = (OUT / "p0_upgrade/p2_3_timing").resolve()
JOINT = Path("results/lifelong_transfer/joint_likelihood")
MD = OUT / "metadrive_regression"
POLICIES = {"PPO": "ppo", "持续训练 DQN": "dqn_continual", "SAC": "continuous_sac"}
CORE = ("manifold", "U1 v2", "embed_only", "CM-SPGP", "Binary-Strict-GP")
RANK = ("sdc_scissor", "spectre", "detour", "birchler")
ROSTER = {
    "RQ1": (*CORE, "hyperbo", "atslg", "huang_bo_rf", "rgpe_mean", "strict", "gp50"),
    "RQ2": ("lazy_nystrom", *CORE, "hyperbo", "huang_bo_rf", *RANK),
}
LIGHT = ("hyperbo", "atslg", "huang_bo_rf", "rgpe_mean", "CM-SPGP", "embed_only", *RANK)
METRICS = ("wall_s", "adaptation_s", "selection_s", "decision_s", "cpu_mb", "gpu_mb")
NAMES = dict(NAMES, manifold="Ours v1 (manifold)", lazy_nystrom="lazy_nystrom", strict="strict", gp50="gp50")
CONTRACT = "Pooled GP needs the frozen deep CUDA model; target-only needs raw CPU features"
LIMIT = 10 * 3600
TOL = 1e-12
SOURCES = ("platform_b_ablations", "lazy_nystrom_scaling", "metadrive_regression")


def protected(path):
    p = Path(path).resolve()
    if ROOT not in p.parents or not ROOT.is_relative_to(Path.cwd().resolve() / "results"):
        raise PermissionError(p)
    return p


def allowed_codes(resume_code=None):
    """Current script hash, plus one explicit earlier measurement hash when resuming post-processing."""
    codes = {sha256_file(Path(__file__))}
    if resume_code is not None:
        if not (isinstance(resume_code, str) and len(resume_code) == 64
                and all(c in "0123456789abcdef" for c in resume_code)):
            raise ValueError("resume_code must be a 64-digit lowercase hex sha256")
        codes.add(resume_code)
    return codes


def paired_variability(serial, rows, multi):
    """w8/w1 wall-clock ratios. Only the single-slot CUDA arm has no w8 counterpart."""
    out = {}
    for group, arms in serial.items():
        out[group] = {}
        for arm in arms:
            ratios = [b["methods"][arm]["wall_s"]/a["methods"][arm]["wall_s"]
                      for a, b in zip(rows, multi) if arm in a["methods"] and arm in b["methods"]
                      and group in (a["rq"]+"/all", a["rq"]+"/"+a["lib"])]
            if not ratios:
                assert arm == "pooled", (group, arm)
                continue
            out[group][arm] = distribution(ratios)
    return out


def atomic(path, obj):
    p = protected(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, allow_nan=False)
    data = raw.encode("utf8")
    if p.suffix == ".gz":
        data = gzip.compress(data, compresslevel=3, mtime=0)
    tmp = protected(p.with_name(f".{p.name}.{os.getpid()}.tmp"))
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)


def git_stat():
    return subprocess.check_output(["git", "diff", "--stat"], text=True, encoding="utf8").strip()


def fingerprint():
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    gpu = torch.cuda.get_device_properties(0)
    assert "14900K" in cpu and "4090 D" in gpu.name
    assert torch.get_num_threads() == 1 and all(os.environ[k] == "1" for k in THREADS)
    info = dict(cpu=cpu, physical=psutil.cpu_count(False), logical=psutil.cpu_count(),
                gpu=gpu.name, gpu_mib=gpu.total_memory / 2**20, os=platform.platform(),
                python=sys.version, executable=sys.executable, torch=str(torch.__version__),
                numpy=np.__version__, scipy=scipy.__version__, cuda=torch.version.cuda,
                env={k: os.environ[k] for k in (*THREADS, "PYTHONDONTWRITEBYTECODE")},
                torch_threads=torch.get_num_threads(), git=git_stat(), time=datetime.now().astimezone().isoformat())
    info["cpu_before_pct"] = psutil.cpu_percent(interval=5)
    return info


@lru_cache(None)
def registration():
    from .evaluate import frozen
    digest, _ = frozen()
    tasks = {}
    for i, name in enumerate(SOURCES):
        raw = read_json(OUT / (name + ".json.gz"))
        assert raw["new_physical_calls"] == raw["nonfinite"] == 0 and raw["max_error"] < TOL
        for r in raw["rows"]:
            lib = "AB"[i-1] if i else r["library"]
            if r["seed"] != (81001 if i == 1 else 11):
                continue
            if not i:
                assert r["calibration"] == digest
            rq = "RQ2" if i else "RQ1"
            key = (rq, lib, r["scene"], r["ads"], r["version"])
            assert key not in tasks and len(set(r["initial"])) == 20
            tasks[key] = r
    assert Counter(k[:2] for k in tasks) == {("RQ1", "A"): 48, ("RQ1", "B"): 26,
                                            ("RQ2", "A"): 18, ("RQ2", "B"): 18}
    return tasks


def title(key):
    rq, lib, scene, ads, version = key
    slots = {p.name: f"MD-S{i}" for i, p in enumerate(BANKS, 1)}
    return "/".join(filter(None, [rq, lib, slots.get(scene, scene), ADS_NAMES.get(ads, ads), version]))


def pool_history(history, scale):
    return (np.concatenate([a.x for a in history]), np.concatenate([a.collision for a in history]),
            scale.transform(np.concatenate([a.continuous_margin for a in history])))


@lru_cache(1)
def bank_index():
    return read_json(OUT / "inputs.json.gz")


def discovery(key, ref):
    from experiments.executions import ExecutionBank
    from experiments.low_rate import ramp_models, confirmation_bank
    from .priors import load_priors
    from .study_inputs import original
    _, lib, scene, ads, _ = key
    history, _ = histories(scene)
    digest = ref["digest"]
    offline = {}
    if lib == "A":
        inputs = bank_index()
        path, = [Path(k) for k, v in inputs["banks"].items() if v == digest]
        bank = ExecutionBank(path)
        assert bank.root.name == ads and bank.snapshot_fingerprint == digest
        cases, domain = bank.candidates, bank.domain
        data = OUT / "measurements" / (digest + ".json.gz")
        assert sha256_file(data) == inputs["files"][str(data)]
        rows = read_json(data)
        kernel = JOINT / "models" / scene / "joint/target_kernel.pt"
    else:
        root, = [p for p in BANKS if p.name == scene]
        spec = read_json(root / "registration.json")
        domain, cases = (ramp_models if root == BANKS[0] else confirmation_bank).public(spec, "target")
        data = root / "target/trials.json.gz"
        extra = ads in ("md_idm_policy", "coptidice")
        if extra:
            data = OUT / "platform_b_expansion/native" / scene / ads / "trials.json.gz"
        assert sha256_file(data) == digest
        rows = read_json(data) if extra else read_json(data)[ads]
        assert [r["coordinate"] for r in rows] == spec["design"]["target"]["coordinates"]
        kernel = root / "models/joint/target_kernel.pt"
        offline["kernel"] = read_json(kernel.with_name("receipt.json"))["training_s"]
    model = original(scene, history, cases)
    for arm in ("hyperbo", "atslg"):
        offline[arm] = read_json(OUT / "baselines" / arm / (scene + ".json"))["resources"]["wall_s"]
    start = perf_counter()
    fitted = rgpe.fit_history(history)
    offline["rgpe_mean"] = perf_counter() - start
    assert initial_indices(len(cases), 20, 11) == ref["initial"]
    from experiments.scenarios import features
    return dict(**model, cases=cases, x=features(cases, domain=domain), rows=rows, domain=domain,
                durations=np.array([r["seconds"] for r in rows]), history=history, kernel=kernel,
                budget=ref["budget"], priors=load_priors(scene), fitted_history=fitted, offline=offline)


def regression(key, ref):
    _, lib, scene, ads, version = key
    j = int(version[1:])
    offline = {}
    if lib == "A":
        from experiments.comparisons.regression.matrix import scene_tasks
        from experiments.comparisons.regression.fixed_inputs import VERSIONS, VERSION_DIRECTORIES
        policy = POLICIES[ads]
        _, _, _, root, reg, cases, history, kernel, base, meta = next(
            t for t in scene_tasks(policy, scene) if t[2] == version)
        assert reg["initial_indices"] == ref["initial"]
        folder = OUT / "paid/regression_recent" / scene / policy / version
        paths = [root / "truth" / VERSION_DIRECTORIES[v] / "sealed.json" for v in VERSIONS[j:j+2]]
        before, after = map(read_json, paths)
        assert before["checkpoint_sha256"] != after["checkpoint_sha256"]
        margins = read_json(folder / "margins.json.gz")
        assert margins["digest"] == sha256_file(paths[1]) == ref["digest"] and margins["error"] < TOL
        previous = before["feedback"]
        assert all([v["scenario_id"] for v in a] == [c.scenario_id for c in cases]
                   for a in (previous, after["feedback"]))
        rows = [dict(collision=v["collision"], wall_s=v["execution_s"], rss=m)
                for v, m in zip(after["feedback"], margins["rss"], strict=True)]
        seconds = after.get("simulated_seconds")
        if seconds is None:
            seconds = [read_json(paths[1].parent / f"{i:06d}.json.gz")["trajectory"][-1]["time_s"]
                       for i in range(len(cases))]
        domain = shared_domain(history)
    else:
        from experiments.low_rate import ramp_models, confirmation_bank
        from experiments.rss import measurement_contract
        from testing_methods.common.response import ResponseArchive
        audit = read_json(MD / "admission_audit.json")
        assert sha256_file(MD / "protocol.json") == audit["protocol"]
        weights = read_json(MD / "protocol.json")["weights"][ads]
        root = BANKS[int(scene[-1])-1]
        spec = read_json(root / "registration.json")
        public = (ramp_models if root == BANKS[0] else confirmation_bank).public
        domain, old = public(spec, "history")
        _, cases = public(spec, "target")

        def bank(i, split):
            name = f"{scene}/{ads}/v{i}/{split}"
            path = MD / name / "trials.json.gz"
            digest = sha256_file(path)
            assert digest == audit["banks"][name]["sha256"]
            if i == j+1:
                assert digest == ref["digest"]
            values = read_json(path)
            assert [r["coordinate"] for r in values] == spec["design"][split]["coordinates"]
            return values

        history = []
        for i in range(j+1):
            h = bank(i, "history")
            history.append(ResponseArchive(
                f"v{i}", ads, ads, "history", old, np.array([r["collision"] for r in h]),
                np.array([[r["clearance"], np.inf] for r in h]),
                provenance=dict(contract=dict(actor=weights[i], scene=scene),
                                record_ids=[r["file_sha256"] for r in h]), domain=domain,
                rss_margin=np.array([r["rss"] for r in h]), rss_contract=measurement_contract()))
        previous, rows = bank(j, "target"), bank(j+1, "target")
        seconds = [r["seconds"] for r in rows]
        kernel = MD / "models" / scene / ads / "kernel.pt"
        folder = kernel.parent / version
        base, meta = load(kernel)
        receipt = read_json(kernel.with_suffix(".json"))
        assert receipt["sha256"] == sha256_file(kernel)
        offline["kernel"] = receipt["wall_s"]
        assert ref["initial"] == initial_indices(len(cases), 20, 11)
    scale = MarginScale(**meta["margin_scale"])
    from experiments.scenarios import features
    task = dict(rows=rows, cases=cases, history=history, base=base, kernel=kernel, scale=scale,
                domain=domain, budget=len(cases), durations=np.asarray(seconds), offline=offline,
                previous=np.array([r["collision"] for r in previous]), x=features(cases, domain=domain),
                sources=build_sources(base, history, cases, scale))
    try:
        receipt = read_json(folder / "hyperbo.json")
        assert receipt["history"] == archive_fingerprints(history)
        assert receipt["sha256"] == sha256_file(folder / "hyperbo.pt")
        task["hyperbo"] = torch.load(folder / "hyperbo.pt", weights_only=True, map_location="cpu")
        offline["hyperbo"] = receipt["wall_s"]
    except FileNotFoundError as error:
        task["missing"] = {"hyperbo": repr(error)}
    return task


def prepare(key):
    ref = registration()[key]
    task = (discovery if key[0] == "RQ1" else regression)(key, ref)
    cases, history = task["cases"], task["history"]
    pool = {c.coordinate() for c in cases}
    assert len(pool) == len(cases) == len(task["rows"]) == len(task["durations"])
    assert all(pool.isdisjoint(c.coordinate() for c in h.scenarios) for h in history)
    y = np.array([r["collision"] for r in task["rows"]])
    assert y.dtype == bool and y.sum() == ref["methods"]["manifold"]["total"]
    task.update(labels=y, key=key, seed=ref["seed"], prefix=ref["initial"], digest=ref["digest"])
    return task


def selector_io(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes)):
        raw = os.fsdecode(args[0])
        for name in (raw, os.path.realpath(raw)):
            if {"results", "natural_dataset"}.intersection(name.casefold().replace("\\", "/").split("/")):
                raise PermissionError("Sealed inputs unavailable to selector")


def isolated(oracle, selector, public):
    sys.addaudithook(selector_io)
    initialize_worker()
    assert torch.get_num_threads() == 1
    return selector(oracle=oracle, **public)


@measure_resources
def binary(oracle, *, arm, base, x, initial, budget, sources=None):
    """Timed adapter for frozen U1 and controls. Honor the evaluator's final feedback."""
    if arm in ("U1 v2", "embed_only"):
        src = u1.canonical_sources(sources) if arm == "U1 v2" else u1.empty_sources(len(x))
        model = u1.U1Model(base, x, src)
        gate = u1.U1Gate(src["support"], budget)
    else:
        model = mc.SingleKernel({"CM-SPGP": "B5", "Binary-Strict-GP": "B0"}[arm], base, x)
        gate = None
    remaining = torch.ones(len(x), dtype=torch.bool)
    paid, labels, queries = [], [], []
    for t in range(1, budget+1):
        start = perf_counter()
        state = model.fit(paid, labels, warmup=20)
        ready = perf_counter()
        ix = torch.tensor([initial[t-1]]) if t <= 20 else remaining.nonzero().flatten()
        w = gate.weights if gate else torch.ones(1, dtype=torch.double)
        mu, var = model.predict(ix, paid, state)
        extra = model.extra[:, ix]
        if gate:
            extra = torch.nn.functional.pad(extra, (0, 0, 0, 2))
        score = reducible_lq(mu, var, extra, w, t, budget, 20)
        if not torch.isfinite(score).all():
            raise FloatingPointError(arm)
        j = int(score.argmax())
        i = int(ix[j])
        p = torch_moments(mu[:, j], var[:, j])[0].clamp(1e-15, 1-1e-15)
        q = dict(query=t, index=i, probability=float(w @ p), weights=w.tolist(), lq=float(score[j]),
                 mu=mu[:, j].tolist(), var=var[:, j].tolist(), extra=extra[:, j].tolist(), p=p.tolist())
        q["selection_s"] = perf_counter()-ready
        f = oracle.query(i, purpose="initial" if t <= 20 else "target")
        update = perf_counter()
        if gate:
            gate.update(p, f.collision)
        q.update(label=f.collision, after=gate.weights.tolist() if gate else [1.], feedback=f.to_dict())
        queries.append(q)
        remaining[i] = False
        paid.append(i)
        labels.append(f.collision)
        q["adaptation_s"] = ready-start + (perf_counter()-update)
        if oracle.stopped:
            break
    return dict(queries=queries, selected_indices=paid, support=list(map(float, src["support"])) if gate else None)


def binary_error(result, budget):
    qs = result["queries"]
    assert all(q["label"] == q["feedback"]["collision"] for q in qs)
    if result["support"] is not None:
        return u1.audit_u1_v2(qs, result["support"], budget)
    m, v = [np.array([q[k][0] for q in qs]) for k in ("mu", "var")]
    nodes, weights = np.polynomial.hermite.hermgauss(32)
    p = ((.5 + .5*np.tanh((m[:, None]+np.sqrt(2*v.clip(1e-12))[:, None]*nodes)/2))
         @ (weights/np.sqrt(np.pi))).clip(1e-15, 1-1e-15)
    end = min(500, budget)
    t = np.arange(1, len(m)+1)
    score = m + .5*np.sqrt((end-t).clip(0)/(end-20)*v.clip(0))*(t > 20)
    assert all(q["weights"] == q["after"] == [1.] and q["extra"] == [0.] for q in qs)
    return max(u1.discrepancy([q["probability"] for q in qs], p),
               u1.discrepancy([q["lq"] for q in qs], score))


def public_inputs(task, arm):
    initial, budget, seed = task["prefix"], task["budget"], task["seed"]
    if arm in CORE[1:]:
        args = dict(x=task["x"], base=task["base"], arm=arm, initial=initial, budget=budget)
        if arm == "Binary-Strict-GP":
            args["base"] = raw_kernel(task["base"], joint=False)
        if arm == "U1 v2":
            history = task["history"]
            src = task["sources"]
            args["sources"] = dict(src, support=u1.support_scores(task["base"], history, src),
                                   digests=list(map(u1.canonical_archive_digest, history)))
        return binary, args, False
    if arm == "pooled":
        return gp.select, dict(candidates=task["cases"], domain=task["domain"], initial_indices=initial,
                               budget=budget, pretrained=task["base"], margin_scale=task["scale"],
                               history=pool_history(task["history"], task["scale"]), query_order=None,
                               snapshot_counts=(), device="cuda", lambda_r=.1), True
    if arm == "lazy_nystrom":
        _, args, _ = study_replay.inputs(task, "manifold", initial, budget, seed)
        return scaling.select, dict(args, arm=arm), False
    if task["key"][0] == "RQ2" and arm not in CORE:
        if arm in ("hyperbo", "huang_bo_rf"):
            from .regression_recent import select
            prior = task["hyperbo"] if arm == "hyperbo" else None
            return select, dict(x=task["x"], initial=initial, budget=budget, seed=seed,
                                method=arm, prior=prior), True
        assert arm in RANK
        history = task["history"] if arm == "spectre" else None
        if task["key"][1] == "B":
            from types import SimpleNamespace
            if arm in ("detour", "sdc_scissor"):
                history = [SimpleNamespace(scenarios=h.scenarios, collision=h.collision) for h in task["history"]]
            return ranking, dict(candidates=task["cases"], domain=task["domain"], method=arm,
                                 initial_indices=initial, history=history), arm == "spectre"
        if arm in ("detour", "sdc_scissor"):
            history = [(s, bool(y)) for h in task["history"]
                       for s, y in zip(h.scenarios, h.collision, strict=True)]
        from experiments.comparisons.regression.fixed_replay import fixed_selector
        return fixed_selector, dict(candidates=task["cases"], method=arm,
                                    initial_indices=initial, history=history), arm == "spectre"
    selector, args, rss = study_replay.inputs(task, arm, initial, budget, seed)
    if arm == "gp50":
        args["snapshot_counts"] = ()
    return selector, args, rss


def ranking(oracle, **kwargs):
    from .metadrive_replay import rank
    return rank(oracle, **kwargs)


class Journal:
    """Durable before disclosure. A deterministic rebuild never calls QueryLedger.query twice."""
    def __init__(self, account, prefix, path, spec):
        self.account, self.prefix, self.path = account, prefix, path
        self.records = account.records
        self.saved = []
        self.handle = None
        if path is None:
            return
        path = protected(path)
        if not path.exists():
            atomic(path, json.dumps(spec, sort_keys=True)+"\n")
        with path.open("r+b") as f:
            assert json.loads(f.readline()) == spec
            while True:
                pos = f.tell()
                line = f.readline()
                if not line.endswith(b"\n"):
                    if line:
                        f.seek(pos)
                        f.truncate()
                    break
                row, digest = json.loads(line)
                assert paid_feedback_hash(row) == digest
                self.saved.append(row)
        self.handle = path.open("ab", buffering=0)

    @property
    def budget(self):
        return self.account.budget

    def query(self, index, *, purpose):
        n = len(self.records)
        if n < len(self.prefix):
            assert index == self.prefix[n] and purpose == "initial"
        else:
            assert purpose == "target"
        if n < len(self.saved):
            row = self.saved[n]
            assert row["index"] == index and row["purpose"] == purpose and row["call"] == n+1
            f = QueryFeedback.from_dict(row["feedback"])
            assert f.to_dict() == self.account.execute(self.account.candidates[index]).feedback.to_dict()
            self.records.append(row)
            if isinstance(self.account, ledger.SuiteLedger):
                self.account.hits += f.collision
                if n+1 >= 500 and self.account.hits >= self.account.goal:
                    self.account.budget = n+1
            return f
        f = self.account.query(index, purpose=purpose)
        if self.handle:
            row = self.records[-1]
            line = json.dumps([row, paid_feedback_hash(row)], allow_nan=False)+"\n"
            self.handle.write(line.encode())
        return f

    def close(self):
        if self.handle:
            self.handle.close()


def require_binary(f):
    mc.check_binary(f)
    assert not {"trajectory", "rss_contract", "role_margins"}.intersection(f)
    assert f["safety"]["min_clearance_m"] is f["safety"]["min_ttc_s"] is None


def trajectory(task, arm, path=None, spec=None):
    regression_task = task["key"][0] == "RQ2"
    selector, public, rss = public_inputs(task, arm)
    initial = task["prefix"]
    if regression_task:
        account = suite_ledger(task, "strict" if rss else "binary")
        if not account.goal:
            account.goal = len(task["cases"])+1
    else:
        account, = study_replay.Transport(task, task["budget"], [(selector, public, rss)]).ledgers
    journal = Journal(account, initial, path, spec)
    start = perf_counter()
    try:
        result = run_isolated(isolated, dict(selector=selector, public=public), journal,
                              signal_evaluator_stop=regression_task)
    finally:
        journal.close()
    elapsed = perf_counter()-start
    records = compact_feedback(account.records)
    result["queries"] = compact_feedback(result["queries"])
    digest = paid_feedback_hash(records)
    data = dict(result=result, query_ledger=records, paid_feedback_hash=digest, specification=arm,
                new_physical_calls=0)
    study_replay.verify(data, account, initial, arm)
    if not rss:
        for record in records:
            require_binary(record["feedback"])
    error = None
    if arm in ("manifold", "lazy_nystrom"):
        error = ledger.audit(result, records, task["cases"], account.execute, public)
    if arm in CORE[1:]:
        error = binary_error(result, task["budget"])
    assert error is None or error < TOL
    # Strict JSON also rejects nonfinite scores, model snapshots and per-step measurements.
    json.dumps(result, allow_nan=False)
    row, times = ledger.costs(result, task["durations"])
    idx = result["selected_indices"]
    y = task["labels"]
    curve = y[idx].cumsum()
    assert np.array_equal(y[idx], [r["feedback"]["collision"] for r in records])
    assert times is not None and len(idx) >= len(journal.saved)
    if "ranking_s" in result and arm != "sdc_scissor":
        # A static order becomes due only after the common warm-up.
        times[20, 0], times[0, 0] = times[0, 0], 0.
    row.update(decision_s=row["adaptation_s"]+row["selection_s"], device=result["resources"]["device"],
               isolation_wall_s=elapsed, initialization_s=result.get("model_inference_s"),
               indices=idx, hits=int(curve[-1]), curve=curve.tolist(), times=times.tolist(), paid=len(idx),
               error=error, new_physical_calls=0, nonfinite=0, binary=not rss, rss_leaks=0 if not rss else None,
               recovered=len(journal.saved), paid_feedback_hash=digest, query_ledger=records,
               audit_trace=result["queries"] if error is not None else None)
    assert row["device"] == ("cuda" if arm == "pooled" else "cpu")
    assert all(math.isfinite(row[k]) and row[k] >= 0 for k in METRICS)
    if regression_task:
        goal = (9*int(y.sum())+9)//10
        q = int(np.searchsorted(curve, goal))+1 if 0 < goal <= curve[-1] else None
        assert len(idx) == min(len(y), max(500, q or len(y)))
        prev = task["previous"]
        row.update(q90=q, censored=q is None, retained=int((y & prev)[idx].sum()),
                   new100=int((y & ~prev)[idx[:100]].sum()), total=int(y.sum()))
    return row


def cpu_contract(base):
    try:
        gp.select([], None, pretrained=copy.deepcopy(base), domain=None, initial_indices=[], budget=0,
                  margin_scale=None, history=([], [], []), query_order=None, snapshot_counts=(),
                  device="cpu", lambda_r=.1)
    except ValueError as exc:
        if str(exc) != CONTRACT:
            raise
        return str(exc)
    raise AssertionError("Pooled CPU select unexpectedly succeeded")


def compare_forecast(base, x, y, margins, query_x):
    """Copy one frozen state and use identical float64 arrays. Synchronize both timer boundaries."""
    results, row = {}, {}
    x, margins, query_x = (np.asarray(a, np.float64) for a in (x, margins, query_x))
    for device in ("cpu", "cuda"):
        model = copy.deepcopy(base).double().to(device).eval().requires_grad_(False)
        start = synchronized_time(device)
        p, theta = gp.forecast(model, x, y, margins, query_x, pooled=True, lambda_r=.1)
        row[device+"_s"] = synchronized_time(device)-start
        results[device] = (np.asarray(p), theta)
    (p, a), (q, b) = results.values()
    assert a.keys() == b.keys() and p.shape == q.shape == (len(query_x),)
    d = abs(p-q)
    theta = np.array([abs(a[k]-b[k]) for k in a])
    assert np.isfinite(theta).all() and np.isfinite(d).all()
    row.update(max_p=float(d.max()), mean_p=float(d.mean()), max_theta=float(theta.max()),
               **{"pass": bool(max(d.max(), theta.max()) < TOL)})
    return row


def devices(task, receipt):
    hx, hy, hr = pool_history(task["history"], task["scale"])
    out = []
    for n in (20, 60):
        paid = receipt["query_ledger"][:n]
        idx = [q["index"] for q in paid]
        labels = [q["feedback"]["collision"] for q in paid]
        rss = [q["feedback"]["safety"]["rss_margin"] for q in paid]
        assert len(idx) == n and idx[:20] == task["prefix"]
        row = compare_forecast(task["base"], np.vstack((hx, task["x"][idx])), np.r_[hy, labels],
                               np.r_[hr, task["scale"].transform(rss)], task["x"])
        out.append(dict(task=title(task["key"]), t=n, pool=len(task["x"]), **row))
    return out


def distribution(values):
    a = np.asarray(values, float)
    assert len(a) and np.isfinite(a).all()
    q1, mid, q3, p90, p95 = np.percentile(a, [25, 50, 75, 90, 95])
    sd = float(a.std(ddof=1)) if len(a) > 1 else None
    return dict(median=float(mid), mean=float(a.mean()), q1=float(q1), q3=float(q3), iqr=float(q3-q1),
                p90=float(p90), p95=float(p95), maximum=float(a.max()), minimum=float(a.min()),
                sd=sd, cv=sd/float(a.mean()) if sd is not None and a.mean() != 0 else None)


def common_window(methods, seconds=None):
    finish = {}
    for arm, m in methods.items():
        s, a, c = np.asarray(m["times"]).T
        finish[arm] = np.cumsum(s+a+(c if seconds is None else seconds))
    end = min(t[-1] for t in finish.values())
    out = {}
    for arm, t in finish.items():
        n = int(t.searchsorted(end, side="right"))
        out[arm] = dict(completed=n, hits=methods[arm]["curve"][n-1] if n else 0, window_s=float(end))
    return out


def break_even(block, left, right, low=.1, high=1000.):
    """Each hit is counted on a closed interval, the intersection of all endpoint half-lines."""
    counts = Counter(r["scene"] for r in block)
    scale = math.lcm(*counts.values())
    events = defaultdict(lambda: [0, 0])
    events[low]
    events[high]
    for row in block:
        methods = row["methods"]
        ends = [(len(m["curve"]), np.asarray(m["times"])[:, :2].sum(1).cumsum()[-1])
                for m in methods.values()]
        for arm, sign in ((left, 1), (right, -1)):
            m = methods[arm]
            ix = np.flatnonzero(np.diff(m["curve"], prepend=0))+1
            d = np.asarray(m["times"])[:, :2].sum(1).cumsum()[ix-1]
            lo, hi = np.full(len(ix), float(low)), np.full(len(ix), float(high))
            for n, total in ends:
                # d + ix*c <= total + n*c, equality is a completed query.
                pos, neg = ix < n, ix > n
                lo[pos] = np.maximum(lo[pos], (d[pos]-total)/(n-ix[pos]))
                hi[neg] = np.minimum(hi[neg], (total-d[neg])/(ix[neg]-n))
                hi[(ix == n) & (d > total)] = -np.inf
            for a, b in zip(lo, hi):
                if a <= b:
                    events[float(a)][0] += sign*scale//counts[row["scene"]]
                    events[float(b)][1] += sign*scale//counts[row["scene"]]
    value, last, wins, signs = 0, low, [], set()

    def segment(a, b, closed):
        signs.add((value > 0)-(value < 0))
        if value <= 0:
            return
        if wins and wins[-1][1] == a and (closed or wins[-1][3]):
            wins[-1][1], wins[-1][3] = b, closed
        else:
            wins.append([a, b, closed, closed])

    for x, (enter, leave) in sorted(events.items()):
        if x > last:
            segment(last, x, False)
        value += enter
        segment(x, x, True)
        value -= leave
        last = x
    status = {frozenset({1}): "始终领先", frozenset({0}): "始终持平", frozenset({-1}): "始终落后"}.get(
        frozenset(signs), "区间领先" if wins else "未翻正")
    return dict(status=status, intervals=wins, infimum=wins[0][0] if wins else None)


def payback(offline, baseline, saving):
    if offline is None or baseline is None or saving is None or saving <= 0:
        return None
    return max(0, math.ceil((offline-baseline)/saving))


def amortization(row, left, right):
    m, b = [row["methods"][a] for a in (left, right)]
    # Equal service: first attainment of the largest common positive number of hits.
    h = min(m["hits"], b["hits"])
    out = {}
    for key, c in (("mean", row["sim"]["mean"]), ("median", row["sim"]["median"]),
                   ("5", 5.), ("15", 15.), ("30", 30.)):
        saving = None
        if h:
            def cost(r):
                n = r["curve"].index(h)+1
                return float(np.asarray(r["times"])[:n, :2].sum()+n*c)
            saving = cost(b)-cost(m)
        offline = row["offline"]
        base = offline["kernel"] if right in ("embed_only", "CM-SPGP") else offline.get(right, 0.)
        out[key] = dict(hits=h, saving_s=saving, generations=payback(offline["kernel"], base, saving))
    return out


def missing_training(key):
    """Once per frozen history. Refit a checkpoint under the timing directory only."""
    from dataclasses import replace
    from testing_methods.history_transfer.training import Config
    from testing_methods.history_transfer.joint_learning import train_target, source_subset
    rq, lib, scene, ads, _ = key
    assert lib == "A"
    if rq == "RQ1":
        history, _ = histories(scene)
        path = JOINT / "models" / scene / "joint/target_kernel.pt"
    else:
        from experiments.comparisons.regression.matrix import scene_tasks
        _, _, _, _, _, _, history, path, _, _ = next(scene_tasks(POLICIES[ads], scene))
        if len(history) == 1:
            halves = np.split(np.random.default_rng(81001).permutation(len(history[0].scenarios)), 2)
            history = [replace(source_subset(history[0], ix), source_id=f"h0_training_fold_{i}")
                       for i, ix in enumerate(halves)]
    _, meta = load(path)
    assert meta["history_fingerprints"] == archive_fingerprints(history)
    config = Config(**meta["config"])
    folder = protected(ROOT / "training" / sha256_file(path))
    receipt = folder / "clock.json"
    if not receipt.exists():
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / f"repeat-{len(list(folder.glob('repeat-*.pt')))}.pt"
        t = synchronized_time(config.device)
        train_target(history, dest, config=config, lambda_r=meta["lambda_r"])
        elapsed = synchronized_time(config.device)-t
        atomic(receipt, dict(seconds=elapsed, device=config.device, sha256=sha256_file(dest)))
    return read_json(receipt)["seconds"]


def blocks(rows):
    result = defaultdict(list)
    for r in rows:
        result[r["lib"]+"/"+r["ads"]].append(r)
    return result


def block_mean(group, metric):
    scenes = defaultdict(list)
    for r in group:
        scenes[r["scene"]].append(metric(r))
    return float(np.mean([np.mean(v) for v in scenes.values()]))


def cuda_keys(keys):
    """Select 8 distinct RQ1 functional scenes (4A + 4B), keeping TARGETS[0] first."""
    rq1 = [k for k in keys if k[0] == "RQ1"]
    preferred = timing_bench.TARGETS[0]
    first = [k for k in rq1 if k[2:4] == preferred]
    chosen = [first[0]] if first else []
    seen = {(k[1], k[2]) for k in chosen}
    for lib in ("A", "B"):
        for k in sorted((x for x in rq1 if x[1] == lib), key=lambda x: (x[2], x[3])):
            if (k[1], k[2]) not in seen:
                chosen.append(k)
                seen.add((k[1], k[2]))
    return chosen


def same_runs(rows, *, shared_only=False):
    a, *others = rows
    for b in others:
        assert a["id"] == b["id"]
        if shared_only:
            assert b["methods"].keys() <= a["methods"].keys()
            assert a["methods"].keys() - b["methods"].keys() <= {"pooled"}
            arms = b["methods"].keys()
        else:
            assert a["methods"].keys() == b["methods"].keys()
            arms = a["methods"].keys()
        for arm in arms:
            one, two = a["methods"][arm], b["methods"][arm]
            for k in ("indices", "curve", "paid", "hits", "q90", "new100", "retained", "censored", "total",
                      "execution_s", "equivalent_s", "error"):
                assert one.get(k) == two.get(k), (a["id"], arm, k)


def summarize(rows):
    """Timing distributions use trajectories. Performance contrasts use equal-weight ADS blocks."""
    report = {}
    for rq in ROSTER:
        for lib in ("all", "A", "B"):
            group = [r for r in rows if r["rq"] == rq and lib in (r["lib"], "all")]
            if not group:
                continue
            arms = report[rq+"/"+lib] = {}
            focal = ROSTER[rq][0]
            for arm in dict.fromkeys(a for r in group for a in r["methods"]):
                valid = [r for r in group if arm in r["methods"]]
                values = [r["methods"][arm] for r in valid]
                item = arms[arm] = dict(n=len(valid), hits={}, contrasts={})
                for k in (*METRICS, "execution_s", "equivalent_s"):
                    item[k] = distribution([m[k] for m in values])
                if rq == "RQ2":
                    item["regression"] = dict(reach=sum(not m["censored"] for m in values),
                        **{k: float(np.mean([m[k] for m in values if m[k] is not None]))
                           for k in ("q90", "retained", "new100") if any(m[k] is not None for m in values)})
                for w in ("budget", *timing_bench.WINDOWS):
                    def hits(r, name):
                        if w == "budget":
                            return r["methods"][name]["hits"]
                        return r["windows"][w][name]["hits"]
                    paired = blocks(valid)
                    item["hits"][w] = float(np.mean([block_mean(g, lambda r: hits(r, arm))
                                                     for g in paired.values()]))
                    delta = {r["id"]: hits(r, focal)-hits(r, arm) for r in valid}
                    diff = [block_mean(g, lambda r: delta[r["id"]]) for g in paired.values()]
                    item["contrasts"][w] = dict(blocks=len(diff), mean=float(np.mean(diff)), worst=min(delta.values()),
                        wtl=[sum(int(np.sign(x)) == s for x in delta.values()) for s in (1, 0, -1)],
                        harmed={k: v for k, v in delta.items() if v < 0})
    return report


def projection(pilot, cuda_subset=None):
    """Single-slot service demand. Never sum overlapping historical intervals as elapsed time."""
    m = pilot["methods"]
    # Include process launches and auditing. Scale just the in-selector part for shorter B budgets.
    overhead = pilot["elapsed"] - sum(v["wall_s"] for v in m.values())
    assert overhead >= 0
    cpu = sum(m[a]["wall_s"] for a in ROSTER["RQ1"])
    cuda = m["pooled"]["wall_s"]
    cuda_a = sum(k[1] == "A" for k in cuda_subset) if cuda_subset is not None else 48
    cuda_b = sum(k[1] == "B" for k in cuda_subset) if cuda_subset is not None else 26
    estimates = {"RQ1/A": 48*(cpu+overhead) + cuda_a*cuda,
                 "RQ1/B": 26*(.9*cpu+overhead) + cuda_b*(.9*cuda)}
    costs = {}
    for lib, name in zip("AB", SOURCES[1:]):
        data = read_json(OUT / (name+".json.gz"))
        rows = [r for r in data["rows"] if r["seed"] == (81001 if lib == "A" else 11)]
        assert len(rows) == 18
        factors = defaultdict(list)
        for c in data["controlled"]:
            r, = [r for r in rows if (r["scene"], r["ads"], r["version"]) ==
                  (c["scene"], c["ads"], c["version"])]
            for arm, v in c["methods"].items():
                factors[arm].append(v["wall_s"]/r["methods"][arm]["wall_s"])
        ratio = {a: float(np.median(v)) for a, v in factors.items()}
        by_arm = {}
        for arm in ROSTER["RQ2"]:
            if arm in CORE[1:]:
                # Proxy only. Same horizon as manifold. Size-dependent work follows its archive profile.
                by_arm[arm] = by_arm["manifold"]*m[arm]["decision_s"]/m["manifold"]["decision_s"]
            elif arm not in ratio and arm in ("hyperbo", "huang_bo_rf"):
                by_arm[arm] = m[arm]["wall_s"]*sum(r["methods"][arm]["paid"] for r in rows)/200
            else:
                by_arm[arm] = sum(r["methods"][arm]["wall_s"]*ratio.get(arm, 1.) for r in rows)
        costs[lib] = dict(factors=ratio, service_s=by_arm)
        estimates["RQ2/"+lib] = sum(by_arm.values()) + 18*overhead
    seconds = sum(estimates.values())
    return dict(seconds=seconds, hours=seconds/3600, stop=seconds > LIMIT, parts=estimates,
                rq2=costs, overhead_s=overhead, cpu_s=cpu, cuda_s=cuda,
                cuda_counts=dict(A=cuda_a, B=cuda_b),
                uniform_sensitivity_s=110*pilot["elapsed"])


def attach_windows(row):
    methods = row["methods"]
    row["windows"] = {w: common_window(methods, None if w == "measured" else float(w))
                      for w in timing_bench.WINDOWS}
    return row


def job(args, prepared=None):
    key, mode, gpu_only, *rest = args
    resume_code = rest[0] if rest else None
    name = title(key)
    rq, lib, scene, ads, version = key
    folder = ROOT / "checkpoints" / mode / name
    done = protected(folder / ("device.json.gz" if gpu_only else "cpu.json.gz"))
    ref = registration()[key]
    code = sha256_file(Path(__file__))
    if done.exists():
        row = read_json(done)
        assert row["digest"] == ref["digest"] and row["code"] in allowed_codes(resume_code)
        return row
    started = perf_counter()
    task = prepare(key) if prepared is None else prepared
    row = dict(id=name, rq=rq, lib=lib, ads=ADS_NAMES.get(ads, ads),
               scene=name.split("/")[2], version=version, digest=ref["digest"], code=code,
               seed=task["seed"], prefix=task["prefix"], offline=task["offline"],
               sim=distribution([r["wall_s"] for r in task["rows"]]), methods={}, unavailable={})
    recovered = 0.
    for arm in (("pooled",) if gpu_only else ROSTER[rq]):
        if arm in task.get("missing", {}):
            row["unavailable"][arm] = task["missing"][arm]
            continue
        path = protected(folder / (arm+".json.gz"))
        spec = dict(arm=arm, task=name, mode=mode, seed=ref["seed"], digest=ref["digest"],
                    code=code, model=sha256_file(task["kernel"]), prefix=task["prefix"])
        if not path.exists():
            t0 = perf_counter()
            try:
                result = trajectory(task, arm, path.with_suffix(".journal"), spec)
            except (ImportError, FileNotFoundError, RuntimeError) as exc:
                if arm not in (*RANK, "huang_bo_rf", "hyperbo") or rq != "RQ2":
                    raise
                if not any(s in str(exc) for s in ("FileNotFoundError", "ModuleNotFoundError", "CUDA")):
                    raise
                row["unavailable"][arm] = repr(exc)
                continue
            result.update(spec=spec, service_s=perf_counter()-t0)
            atomic(path, result)
        else:
            result = read_json(path)
            recovered += result["service_s"]
        assert result["spec"] == spec and result["paid_feedback_hash"] == paid_feedback_hash(result["query_ledger"])
        assert result["indices"][:20] == task["prefix"]
        print(mode, name, arm, result["paid"], round(result["wall_s"], 4), result["error"], flush=True)
        row["methods"][arm] = {k: v for k, v in result.items() if k not in ("audit_trace", "query_ledger", "spec")}
    row.update(elapsed=perf_counter()-started+recovered, restored_service_s=recovered)
    atomic(done, row)
    return row


def combine(cpu, gpu):
    assert cpu["id"] == gpu["id"] and cpu["prefix"] == gpu["prefix"] and gpu["methods"].keys() == {"pooled"}
    return attach_windows(dict(cpu, methods={**cpu["methods"], **gpu["methods"]},
                               elapsed=cpu["elapsed"]+gpu["elapsed"]))


def pilot_run(key, resume_code=None):
    # Measure one complete serial unit, including a dedicated CUDA slot but loading the bank only once.
    path = ROOT / "pilot.json.gz"
    if path.exists():
        row = read_json(path)
        assert row["code"] in allowed_codes(resume_code) and row["digest"] == registration()[key]["digest"]
        return row
    start = perf_counter()
    task = prepare(key)
    setup = perf_counter()-start
    cpu = job((key, "w1", False), task)
    # Device checks use only disclosures already paid by the pilot GP50 selector.
    diag = ROOT / "pilot_device.json"
    if not diag.exists():
        receipt = read_json(ROOT / "checkpoints/w1" / title(key) / "gp50.json.gz")
        atomic(diag, dict(contract=cpu_contract(task["base"]), forecast=devices(task, receipt)))
    gpu = job((key, "w1", True), task)
    row = combine(cpu, gpu)
    row["elapsed"] += setup
    row["setup_s"] = setup
    row["diagnostics"] = read_json(diag)
    atomic(path, row)
    return row


def batch(keys, mode, workers, cuda_subset=None, resume_code=None):
    clock = protected(ROOT / "checkpoints" / mode / "batch.json")
    start = perf_counter()
    jobs = [(key, mode, False, resume_code) for key in keys]
    already = [key for key in keys if (ROOT / "checkpoints" / mode / title(key) / "cpu.json.gz").exists()]
    if workers == 1:
        rows = list(map(job, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=initialize_worker) as pool:
            rows = list(pool.map(job, jobs))
    cpu_elapsed = perf_counter()-start
    if workers == 1:
        cpu_elapsed += sum(r["elapsed"] for r, k in zip(rows, keys) if k in already)
    elif already:
        cpu_elapsed = None  # Lost overlap across an interrupted parallel batch.
    start = perf_counter()
    cuda_set = set(cuda_subset) if cuda_subset is not None else set()
    for i, k in enumerate(keys):
        if mode == "w1" and k in cuda_set:
            rows[i] = combine(rows[i], job((k, mode, True, resume_code)))
        else:
            attach_windows(rows[i])
    if not clock.exists():
        atomic(clock, dict(cpu_elapsed=cpu_elapsed, device_phase_s=perf_counter()-start,
                           cpu_trajectories=sum(len(r["methods"])-int("pooled" in r["methods"]) for r in rows),
                           workers=workers, restored=len(already),
                           cuda_trajectories=sum(k in cuda_set for k in keys) if mode == "w1" else 0))
    return rows, read_json(clock)


def diagnostics(keys):
    path = ROOT / "device_checks.json.gz"
    if not path.exists():
        records = read_json(ROOT / "pilot_device.json")["forecast"]
        for key in keys[1:]:
            t = prepare(key)
            receipt = read_json(ROOT / "checkpoints/w1" / title(key) / "gp50.json.gz")
            records.extend(devices(t, receipt))
        atomic(path, records)
    return read_json(path)


def complete(keys, representatives, data, cuda_subset, resume_code=None):
    rows, clocks = batch(keys, "w1", 1, cuda_subset, resume_code)
    data["forecast"] = diagnostics(cuda_subset)
    data["cuda_subset"] = [title(k) for k in cuda_subset]
    multi, concurrent = batch(keys, "w8", 8, None, resume_code)
    for a, b in zip(rows, multi, strict=True):
        same_runs([a, b], shared_only=True)
    rates = [v["cpu_trajectories"]/v["cpu_elapsed"] if v["cpu_elapsed"] else None for v in (clocks, concurrent)]
    data.update(clocks=[clocks, concurrent], rates=rates, speedup=rates[1]/rates[0] if all(rates) else None)
    for lib in "AB":
        options = sorted(k for k in keys if k[:2] == ("RQ2", lib))
        representatives.extend([options[0], options[len(options)//2]])
    repeated = [batch(representatives, f"repeat{i}", 1, None, resume_code)[0] for i in range(1, 4)]
    data["repeats"] = {}
    for group in zip(*repeated, strict=True):
        same_runs(group)
        data["repeats"][group[0]["id"]] = {
            a: {k: distribution([r["methods"][a][k] for r in group]) for k in METRICS}
            for a in group[0]["methods"]}
    data.update(serial=summarize(rows), parallel=summarize(multi), deployment={})
    data["variability"] = paired_variability(data["serial"], rows, multi)
    for r, key in zip(rows, keys):
        if "kernel" not in r["offline"]:
            r["offline"]["kernel"] = missing_training(key)
    for rq in ROSTER:
        for a in LIGHT:
            valid = [r for r in rows if r["rq"] == rq and a in r["methods"]]
            if not valid:
                continue
            focal = ROSTER[rq][0]
            scans = {name: break_even(g, focal, a) for name, g in blocks(valid).items()}
            found = [s["infimum"] for s in scans.values() if s["infimum"] is not None]
            data["deployment"][rq+"/"+a] = dict(
                blocks=scans, thresholds=distribution(found) if found else None,
                costs={r["id"]: r["offline"] for r in valid},
                payback={r["id"]: amortization(r, focal, a) for r in valid})
    data.update(status="complete", tasks=rows, concurrent_tasks=multi)
    return [*rows, *multi, *(r for rep in repeated for r in rep)]


def fmt(x):
    if x is None:
        return "—"
    return f"{x:.6g}" if isinstance(x, float) else str(x)


def table(lines, header, rows):
    lines.extend(["", "|"+header+"|", "|"+"---|"*(header.count("|")+1)])
    for row in rows:
        lines.append("|"+"|".join(map(fmt, row))+"|")
    lines.append("")


def full_report(lines, d):
    lines += ["## 单槽和八并发",
              "CPU 以批次实际起止计时，吞吐量单位为轨迹/秒。CUDA 独立串行，未计入 CPU 吞吐。",
              "Standardized Pooled GP（原版 `device='cuda'`）仅在单槽 `w1` 按 8 个功能场景（平台 A 4 项、平台 B 4 项）分层抽样覆盖（8/74），不纳入 `w8` 八并发重复。",
              "分层 CUDA 覆盖任务：" + "、".join(d.get("cuda_subset", [])) + "。",
              f"单槽与八并发吞吐分别为 {fmt(d['rates'][0])} 和 {fmt(d['rates'][1])}，加速比 {fmt(d['speedup'])}。"
              "并行批次中断且原起止不可核验时留空。时间单位为秒，主存与显存单位为 MiB。"]
    for mode in ("serial", "parallel"):
        for group, arms in d[mode].items():
            lines.append(f"### {group} · {mode}")
            table(lines, "方法|轨迹数|量|中位数|均值|IQR|p90|p95|最大值",
                  ([NAMES.get(a, a), r["n"], k, *(r[k][s] for s in
                    ("median", "mean", "iqr", "p90", "p95", "maximum"))]
                   for a, r in arms.items() for k in (*METRICS, "execution_s", "equivalent_s")))
            table(lines, "方法|预算命中|实测|0.5 s|5 s|15 s|30 s",
                  ([NAMES.get(a, a), *r["hits"].values()] for a, r in arms.items()))
            table(lines, "对照|窗口|块数|主方法平均增益|任务胜平负|最差差值|受损任务数",
                  ([NAMES.get(a, a), w, v["blocks"], v["mean"], "/".join(map(str, v["wtl"])),
                    v["worst"], len(v["harmed"])] for a, r in arms.items() for w, v in r["contrasts"].items()))
            if group.startswith("RQ2"):
                table(lines, "方法|达标数|达标 Q90 均值|残留命中|新增@100",
                      ([NAMES.get(a, a), *(r["regression"].get(k) for k in ("reach", "q90", "retained", "new100"))]
                       for a, r in arms.items()))
    lines.append("## 八并发与单槽配对墙钟比")
    table(lines, "队列|方法|中位数|均值|IQR|p95",
          ([g, NAMES.get(a, a), v["median"], v["mean"], v["iqr"], v["p95"]]
           for g, group in d["variability"].items() for a, v in group.items()))
    lines.append("## 三次独立串行重复")
    lines.append("查询序列与固定预算指标逐项一致。SD 采用样本标准差，零均值的 CV 留空。")
    table(lines, "任务|方法|量|均值|中位数|IQR|SD|CV",
          ([task, NAMES.get(a, a), k, v["mean"], v["median"], v["iqr"], v["sd"], v["cv"]]
           for task, arms in d["repeats"].items() for a, vals in arms.items() for k, v in vals.items()))
    lines += ["## 块级盈亏平衡和离线回本",
              "在 [0.1,1000] 秒内，逐次命中的完成时间与全部方法的终点分别求交，扫描所有闭端点与开区间。"
              "先按场景平均轮次，再在 ADS 内平均场景。报告严格正差区间及其首个下确界。"
              "区间汇总仅纳入出现正差的块。RQ1 主方法为 Ours v1，RQ2 为 lazy_nystrom。",
              "每代按相同任务首次达到双方共同可达的最大正命中数计时。净节省等于对照减主方法的累计决策和执行时间。"
              "G* 为离线耗时净差除以每代净节省后向上取整，下限为零。无共同正命中或节省非正记未回本。"
              "实测档取该任务封存候选池逐例墙钟的均值或中位数。共享核只扣一次，逐任务假设独立部署。",
              "平台 A 联合核元数据未登记秒数，按原配置复训一次。平台 B 读取联合核收据。"
              "HyperBO 和 ATSLG 读取离线收据，RGPE-Mean 计本轮历史拟合，CM-SPGP 与 embed_only 共用联合核，"
              "其余对照的在线训练计入决策。"]
    for key, entry in d["deployment"].items():
        lines.append("### "+key)
        s = entry["thresholds"]
        if s:
            lines.append("首个下确界的中位数、IQR、最小和最大值（秒）为 "+
                         "、".join(fmt(s[k]) for k in ("median", "iqr", "minimum", "maximum"))+"。")
        def interval(v):
            return " ∪ ".join(("[" if l else "(")+f"{a:.12g}, {b:.12g}"+("]" if r else ")")
                              for a, b, l, r in v["intervals"]) or "无"
        table(lines, "ADS|状态|正差区间（秒）", ([n, v["status"], interval(v)] for n, v in entry["blocks"].items()))
        table(lines, "任务|联合核 s|实测均值 G*|实测中位数 G*|5 s|15 s|30 s",
              ([n, entry["costs"][n]["kernel"], *(v["generations"] if v["generations"] is not None
               else "未回本" for v in vals.values())] for n, vals in entry["payback"].items()))
    lines += ["## 单步推理", "8 个分层功能场景（各取 t=20、60 共 16 组），同一 GP50 付费前缀，冻结参数，双精度，计时前后同步。"]
    table(lines, "任务|候选数|步数|概率最大差|概率平均差|参数最大差|CPU s|CUDA s|均小于 1e-12",
          ([r[k] for k in ("task", "pool", "t", "max_p", "mean_p", "max_theta", "cpu_s", "cuda_s", "pass")]
           for r in d["forecast"]))


def render(d):
    h, r, est = d["hardware"], d["pilot"], d["estimate"]
    stop = d["status"] == "stopped"
    lines = ["# P2-3 本机锁线程计时", "",
             ("**预检触发停止条件。** " if stop else "**预检通过。** ")+
             f"代表任务 {r['id']} 实测 {r['elapsed']:.3f} 秒，单槽全量（74 纯 CPU + {sum(est.get('cuda_counts', {}).values())} 分层 CUDA + 36 RQ2）外推 {est['hours']:.3f} 小时，门槛 {LIMIT/3600:.0f} 小时。",
             "外推仅用于预算裁决，不作为全量实测结果。", "", "## 硬件与环境", "",
             f"{h['time']}，{h['cpu']}，{h['physical']} 个物理核，{h['logical']} 个逻辑处理器。"
             f"{h['gpu']}，{h['gpu_mib']:.1f} MiB。{h['os']}。启动前 5 秒 CPU 平均占用 {h['cpu_before_pct']}%。",
             f"Python {h['python']}，PyTorch {h['torch']}，NumPy {h['numpy']}，SciPy {h['scipy']}，CUDA {h['cuda']}。",
             "，".join(f"{k}={v}" for k, v in h["env"].items())+f"，torch.get_num_threads()={h['torch_threads']}。",
             "", "## 单任务实测", "",
             f"RQ1，种子 {r['seed']}，付费共同前缀 20，预算 200，CPU 单槽单线程。CUDA 单槽同步。"
             "选择器墙钟包含建模和账本等待。隔离墙钟另含进程启动、传输和退出。任务用时另含输入准备、核验及保存。",
             "决策为逐笔适配与选例之和。执行为付费案例封存执行墙钟，等效为原生仿真时长，两者均未计入本轮墙钟。"
             "主存按 10 ms 采样，显存为 PyTorch 峰值分配。"]
    table(lines, "方法|设备|付费|命中|墙钟 s|适配 s|选例 s|决策 s|主存 MiB|显存 MiB|隔离墙钟 s|执行 s|等效 s|复算最大误差",
          ([NAMES.get(a, a), v["device"], v["paid"], v["hits"], *(v[k] for k in METRICS),
            v["isolation_wall_s"], v["execution_s"], v["equivalent_s"], v["error"]] for a, v in r["methods"].items()))
    lines += ["## 预检外推", "",
              f"RQ1 单项 CPU 选择器合计 {est['cpu_s']:.3f} 秒，CUDA {est['cuda_s']:.3f} 秒，"
              f"其余耗时 {est['overhead_s']:.3f} 秒。平台 B 按 180/200 缩放选择器时间。"
              "每项均沿用代表任务的非选择器耗时。",
              "RQ2 按封存的真实换权逐轨迹负载估计单槽服务时间。优先按同平台同臂串行与并行配对耗时比的中位数校正。"
              "缺少配对的 HyperBO 与 Huang-BO-RF 按本次每步耗时乘登记付费步数，排序臂沿用各自历史耗时。"
              "四个新增臂按本次相对 Ours v1 的决策耗时比近似，长序列的实际成本可能不同。"
              "估计不含八并发、额外重复、单步设备核验与离线补训。",
              f"若将代表任务总耗时直接乘 110，得到 {est['uniform_sensitivity_s']/3600:.3f} 小时。"]
    table(lines, "队列|任务数|估计秒|估计小时", ([k, n, v, v/3600] for (k, v), n in
          zip(est["parts"].items(), (48, 26, 18, 18))))
    lines += ["## 代表任务共同物理时间窗",
              "每条轨迹逐步累计决策和执行耗时，取所有臂最早终点。完成时间等于窗口边界时计入。"
              "实测列使用各自付费案例的封存执行墙钟。5 秒仅是离散测点，不能推断普遍净胜。"]
    table(lines, "方法|实测|0.5 s|5 s|15 s|30 s",
          ([NAMES.get(a, a), *(v[a]["hits"] for v in r["windows"].values())] for a in r["methods"]))
    lines += ["## 设备合同", "",
              "原版 Standardized Pooled GP 使用深层冻结模型，完整轨迹只允许 CUDA。"
              "实测 pooled=True 且 device 为 cpu 时抛出", "", f'> ValueError("{d["contract"]}")', ""]
    if stop:
        lines.append("仅预检首项，以同一 GP50 已付费前缀作双精度推理，计时前后同步。下表不参与预算外推。")
        table(lines, "候选数|步数|概率最大差|概率平均差|参数最大差|CPU s|CUDA s|均小于 1e-12",
              ([v[k] for k in ("pool", "t", "max_p", "mean_p", "max_theta", "cpu_s", "cuda_s", "pass")]
               for v in d["forecast"]))
        lines += ["本轮只完成 1/74 项 RQ1（含 1 条 CUDA 轨迹），RQ2 为 0/36。"
                  "未执行其余正式轨迹、八并发、三次重复或其余三项 CPU/CUDA 单步核验。"
                  "未计算全量耗时分布、块级 c_sim* 和离线 G*。"]
    else:
        full_report(lines, d)
    lines += ["", "## 逐笔审计与仓库核验", "",
              f"完成 {d['trajectories']} 条轨迹，共 {d['paid']} 次账本查询。"
              f"new_physical_calls={d['new_physical_calls']}，nonfinite={d['nonfinite']}，二值反馈 RSS 泄露 {d['leaks']} 次。"
              f"共同前缀、互斥、无重复及逐次揭示核对通过。独立 NumPy 复算最大绝对误差 {d['max_error']:.6g}。"
              "复算范围为已选分支矩、概率、门控和选例分数，空值表示该臂未做此项复算。",
              "自动驾驶文献基线包括 Huang-BO-RF、ATSLG 和回归排序方法，HyperBO 与 RGPE-Mean 为通用方法移植。"
              "CM-SPGP、Binary-Strict-GP、embed_only、strict、gp50 与标准化合并 GP 按工程对照列示。",
              f"pytest 退出码 {d['pytest']['exit_code']}，{d['pytest']['last']}。",
              "git diff --stat 启动前后"+("一致" if h["git"] == d["git"] else "有变化")+"。",
              "测量脚本 sha256："+"、".join(d["measurement_codes"])+"；汇总脚本 sha256："+d["report_code"]+"。"
              +("两者一致。" if d["measurement_codes"] == [d["report_code"]] else
                "两者不同：汇总阶段修复了 w1/w8 配对变异度的空臂处理，轨迹测量逻辑未变。"), "",
              "~~~", d["git"], "~~~", ""]
    for item in d.get("unavailable", []):
        lines.append(str(item))
    return "\n".join(lines)


def tests():
    cmd = [sys.executable, "-B", "-X", "utf8", "-m", "pytest", "-p", "no:cacheprovider",
           "tests/experiments/manifold_transfer/test_p2_3_timing.py"]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf8")
    print(result.stdout, result.stderr, flush=True)
    result.check_returncode()
    return dict(exit_code=result.returncode, last=result.stdout.strip().splitlines()[-1].strip(" ="),
                command=cmd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, default=ROOT/"summary.md")
    parser.add_argument("--allow-full", action="store_true")
    parser.add_argument("--resume-code", default=None,
                        help="sha256 of the earlier script that produced the checkpoints")
    args = parser.parse_args()
    output = protected(args.o)
    if output.parent != ROOT or output.suffix != ".md":
        parser.error("Only Markdown reports directly under the P2-3 folder are allowed")
    assert __debug__ and sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    assert Path(sys.executable).resolve() == Path(r"F:\anaconda3\envs\metadrive\python.exe")
    keys = list(registration())
    cuda_subset = cuda_keys(keys)
    assert len(cuda_subset) == 8 and Counter(k[1] for k in cuda_subset) == {"A": 4, "B": 4}
    representatives = [next(k for k in keys if k[0] == "RQ1" and k[2:4] == pair)
                       for pair in timing_bench.TARGETS]
    assert cuda_subset[0] == representatives[0]
    test = tests()
    hw = fingerprint()
    print("5 s CPU %", hw["cpu_before_pct"], flush=True)
    path = ROOT/"fingerprint.json"
    if not path.exists():
        atomic(path, hw)
    original = read_json(path)
    assert all(original[k] == hw[k] for k in ("cpu", "gpu", "python", "numpy", "scipy", "torch", "cuda", "env"))
    pilot = pilot_run(representatives[0], args.resume_code)
    estimate = projection(pilot, cuda_subset)
    print("Preflight", pilot["elapsed"], estimate, flush=True)
    data = dict(hardware=original, latest=hw, estimate=estimate, pilot=pilot, **pilot["diagnostics"],
                cuda_subset=[title(k) for k in cuda_subset],
                status="stopped", pytest=test, git=git_stat())
    rows = [pilot]
    if not estimate["stop"] or args.allow_full:
        rows = complete(keys, representatives, data, cuda_subset, args.resume_code)
        data.update(pytest=tests(), git=git_stat())
    methods = [m for r in rows for m in r["methods"].values()]
    data.update(trajectories=len(methods), paid=sum(m["paid"] for m in methods),
                max_error=max(m["error"] or 0. for m in methods),
                new_physical_calls=sum(m["new_physical_calls"] for m in methods),
                nonfinite=sum(m["nonfinite"] for m in methods), leaks=sum(m["rss_leaks"] or 0 for m in methods),
                unavailable=[(r["id"], r["unavailable"]) for r in rows if r["unavailable"]],
                measurement_codes=sorted({r["code"] for r in rows}), report_code=sha256_file(Path(__file__)))
    report = render(data)
    atomic(ROOT / "summary.json.gz", data)
    for path in {ROOT/"summary.md", output}:
        atomic(path, report)
    assert read_json(ROOT/"summary.json.gz")["paid"] == data["paid"]
    assert output.read_text(encoding="utf8") == report
    print(report if estimate["stop"] else data["status"], flush=True)


if __name__ == "__main__":
    main()
