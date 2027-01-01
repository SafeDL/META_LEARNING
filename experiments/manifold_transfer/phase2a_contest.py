"""History-only Phase 2A replay. Run with python -m experiments.manifold_transfer.phase2a_contest."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
import torch

from experiments.domain import Domain
from experiments.history import load_training_archives
from experiments.initialization import initial_indices
from experiments.scenarios import features
from experiments.schema import Scenario
from experiments.storage import read_json, sha256_file
from testing_methods.common.classification import torch_moments
from testing_methods.history_transfer.joint_likelihood import StandardizedJointKernel, MarginScale, build_sources
from testing_methods.manifold_transfer.posterior import Model
from testing_methods.manifold_transfer import u1_v2 as u1, u2_acquisition as u2

torch.set_num_threads(1)
ROOT = Path.cwd().resolve()
M = Path("results/manifold_transfer")
LOW = Path("results/low_rate")
HIGH = Path("results/k_shot_adaptation/data/history")
CACHE = Path("cache/colab_bundle")
EXP = "rmt-win-phase2a"
MANIFEST = CACHE/EXP/"manifest.json"
SMOKE = M/"p0_upgrade/phase2a_contest/smoke"
SEEDS = (11, 23, 37, 53, 71)
ARMS = ("A00", "A10", "A01_A", "A01_B", "A11_A", "A11_B", "embed_only")
RAMP = "ramp_arrival_strata"
BANKS = [LOW/"pilot"/RAMP]+[LOW/"confirmation/banks"/("two_vehicle_"+s) for s in (
    "unsignalized_intersection", "t_junction_merge", "unprotected_left_turn")]
ALLOWED = {M/n for n in ("calibration_frozen.json", "calibration_frozen.sha256",
                          "contest.json.gz", "antihijack.json.gz")}
ALLOWED.update(b/n for b in BANKS for n in ("registration.json", "models/safety.json.gz"))
HISTORY = (M/"history", HIGH, Path("results/k_shot_adaptation/physical/history"),
           *(b/"history" for b in BANKS))
_INSTALLED = False


def require(ok, message):
    if not ok:
        raise ValueError(message)


def history_only(event, args):
    if event not in ("open", "os.listdir", "os.scandir") or not isinstance(args[0], (bytes, str)):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    parts = [p.lower() for p in path.parts]
    if "natural_dataset" in parts:
        raise PermissionError(path)
    if "results" not in parts:
        return
    if not path.is_relative_to(ROOT):
        raise PermissionError(path)
    rel = path.relative_to(ROOT)
    if rel.is_relative_to(SMOKE):
        return
    writing = event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
    if not writing and not {"target", "targets", "paid", "evaluation", "measurements"}.intersection(parts):
        if rel in ALLOWED or any(rel.is_relative_to(d) for d in HISTORY):
            return
    raise PermissionError(path)


def isolate():
    global _INSTALLED
    torch.set_num_threads(1)
    if not _INSTALLED:
        sys.addaudithook(history_only)
        _INSTALLED = True


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(canonical(data)).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = data.encode() if isinstance(data, str) else canonical(data)
    if path.suffix == ".gz":
        raw = gzip.compress(raw, mtime=0)
    temp = path.with_name(path.name+".tmp")
    temp.write_bytes(raw)
    os.replace(temp, path)


@lru_cache(None)
def registry():
    lock = M/"calibration_frozen.json"
    require(sha256_file(lock) == lock.with_suffix(".sha256").read_text().strip(), "Calibration drift")
    spec = read_json(lock)
    path = M/"antihijack.json.gz"
    require(sha256_file(path) == spec["evidence"][path.name], "Historical evidence drift")
    data = read_json(path)
    require(data["protocol"]["arms"]["reducible_lq"] == spec["settings"] and
            tuple(data["protocol"]["seeds"]) == SEEDS, "Frozen settings differ")
    folds = {f["id"]: {k: f[k] for k in ("id", "scene", "platform", "held", "direction",
                                          "kernel", "total", "radius", "clusters", "outside")}
             for f in data["folds"]}
    require(len(folds) == 96 and sum(f["total"] >= 3 for f in folds.values()) == 91, "Fold census")
    return folds


@lru_cache(8)
def bank(scene, platform):
    if platform == "A":
        archives = load_training_archives(HIGH/scene/"manifest.json", scene)
        cases = archives[0].scenarios
        require(all(a.scenarios == cases for a in archives), "Unaligned historical coordinates")
        responses = {a.source_id: (a.collision, a.continuous_margin) for a in archives}
        return cases, responses, np.split(np.random.default_rng(1301).permutation(500), 2), scene
    folder = next(b for b in BANKS if b.name == scene)
    reg, file = folder/"registration.json", folder/"history/trials.json.gz"
    verification = read_json(folder/"history/verification.json")
    require(sha256_file(reg) == verification["registration"] and
            sha256_file(file) == verification["trials"], "Historical bank drift")
    spec, native = read_json(reg), read_json(file)
    coords = spec["design"]["history"]["coordinates"]
    require(list(native) == spec["roster"]["history"] and len(coords) == 800, "Historical roster")
    responses = {}
    for name, rows in native.items():
        require(all(row["ads"] == name and row["coordinate"] == x and
                    row["registration"] == verification["registration"] and row["error"] < 1e-12
                    for row, x in zip(rows, coords, strict=True)), "Historical record mismatch")
        responses[name] = (np.array([r["collision"] for r in rows], bool),
                           np.array([r["rss"] for r in rows], float))
    return coords, responses, spec["history_folds"], spec["scene"]


def subset(sources, ids):
    result = {k: np.asarray(sources[k])[ids] for k in ("means", "blocks", "support")}
    for k in ("names", "digests"):
        result[k] = [sources[k][i] for i in ids]
    return dict(result, weights=np.full(len(ids), 1/len(ids)))


@lru_cache(4)
def prepare(fid):
    f = registry()[fid]
    scene, held, direction = f["scene"], f["held"], f["direction"]
    folder = M/"history"/fid
    path = folder/"target_kernel.pt"
    receipt = read_json(folder/"training.json")
    require(sha256_file(path) == f["kernel"] == receipt["kernel"], "Frozen kernel mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    spec = checkpoint["specification"]
    require(spec["response_kernel"] == "StandardizedJointKernel", "Unexpected kernel")
    base = StandardizedJointKernel(checkpoint["dimension"]).double().eval().requires_grad_(False)
    base.load_state_dict(checkpoint["state_dict"])
    cases, rows, folds, kind = bank(scene, f["platform"])
    domain = None
    if f["platform"] == "B":
        domain = Domain.from_dict(spec["parameter_definition"])
        category, = domain.categories
        cases = [Scenario(f"{kind}/history/{i:04d}", kind, dict(zip(domain.bounds, x[1:], strict=True)),
                          {category: str(x[0])}) for i, x in enumerate(cases)]
    valid, train = map(np.asarray, (folds[direction], folds[1-direction]))
    require(sorted(np.r_[valid, train]) == list(range(len(cases))), "Fold overlap")
    public = [cases[i] for i in valid]
    require([s.scenario_id for s in public] == receipt["validation"], "Validation order")
    x, y = features(public, domain=domain), rows[held][0][valid]
    require(y.sum() == receipt["hits"] == f["total"], "Label drift")
    names = [a for a in rows if a != held]
    require(names == list(spec["history_fingerprints"]), "Held policy leaked into training")
    hx = [cases[i] for i in train]
    encoded = features(hx, domain=domain)
    archives = [SimpleNamespace(source_id=a, scenarios=hx, domain=domain, x=encoded,
                                collision=rows[a][0][train], continuous_margin=rows[a][1][train])
                for a in names]
    scale = MarginScale(**spec["margin_scale"])
    actual = MarginScale.historical(archives)
    u1.discrepancy([scale.mean, scale.std], [actual.mean, actual.std])
    sources = build_sources(base, archives, public, scale)
    sources.update(support=u1.support_scores(base, archives, sources),
                   digests=list(map(u1.canonical_archive_digest, archives)))
    positives = np.unique(np.concatenate([a.x[a.collision] for a in archives]), axis=0)
    radius = f["radius"]
    out = y.copy()
    if len(positives):
        out &= cdist(x, positives).min(1) > radius
    groups = []
    pos = np.flatnonzero(y)
    if radius is not None and len(pos) >= 2:
        _, ids = connected_components(cdist(x[pos], x[pos]) <= 1.5*radius, directed=False)
        groups = [set(pos[ids == i]) for i in np.flatnonzero(np.bincount(ids) >= 2)]
    require(out.sum() == f["outside"] and len(groups) == f["clusters"], "Endpoint mismatch")
    return SimpleNamespace(base=base, sources=sources, x=x, y=y, groups=groups, outside=out,
                           budget=200 if f["platform"] == "A" else 180)


class QueryLedger:
    """This capability returns one bit per previously unseen candidate."""
    def __init__(self, labels, budget):
        self.__bits = tuple(map(bool, labels))
        self.__budget = budget
        self.records = []
        self.__seen = set()

    def query(self, i):
        if (type(i) is not int or not 0 <= i < len(self.__bits) or i in self.__seen
                or len(self.records) >= self.__budget):
            raise ValueError("Unpaid or repeated feedback")
        self.__seen.add(i)
        bit = self.__bits[i]
        self.records.append([i, bit])
        return bit


class LegacyGate:
    def __init__(self, weights, budget):
        w = torch.as_tensor(weights, dtype=torch.double)
        self.prior = torch.cat((.5*w/w.sum(), w.new_tensor([.25, .25])))
        self.weights = self.prior
        self.eta = 4/min(budget, 200)

    def update(self, p, label):
        ll = (p if label else 1-p).log()
        self.weights = (1-self.eta)*(self.weights.log()+ll).softmax(0)+self.eta*self.prior


def update_trace(hasher, model, tensors):
    for part in getattr(model, "parts", (model,)):
        params = [part.theta] if hasattr(part, "theta") else [part.shared_params, part.raw_params]
        for p in params:
            hasher.update(p.detach().numpy().tobytes())
            if p.grad is not None:
                hasher.update(p.grad.numpy().tobytes())
    for x in tensors:
        hasher.update(x.detach().numpy().tobytes())


def select(query, base, x, sources, initial, budget, arm, *, forced=None, check_target=False,
           record_trace=False):
    """Numerical selector. Only query(index) can disclose an evaluation outcome."""
    start = perf_counter()
    legacy = arm.startswith("A0")
    if arm == "embed_only":
        sources = u1.empty_sources(len(x))
    if not legacy:
        sources = u1.canonical_sources(sources)
    model = Model(base, x, sources) if legacy else u1.U1Model(base, x, sources)
    gate = LegacyGate(sources["weights"], budget) if legacy else u1.U1Gate(sources["support"], budget)
    rule = arm[-1] if "_" in arm and arm != "embed_only" else None
    paid, labels, queries = [], [], []
    remaining = torch.ones(len(x), dtype=torch.bool)
    t0 = len(initial)
    seconds = perf_counter()-start
    if check_target:
        shadow = Model(base, x, u1.empty_sources(len(x)))
        target_gate = u1.U1Gate([], budget)
    err = target_err = 0.
    trace = hashlib.sha256()
    snapshot = None
    terminal = None
    for t in range(1, budget+1):
        start = perf_counter()
        state = model.fit(paid, labels, warmup=t0)
        ix = torch.tensor([initial[t-1]]) if t <= t0 else remaining.nonzero().flatten()
        mean, var = model.predict(ix, paid, state)
        extra = torch.nn.functional.pad(model.extra[:, ix], (0, 0, 0, 2))
        w = gate.weights
        decision = None
        if rule and t > t0:
            decision = u2.decide(rule, w, mean, var, extra, t, budget, t0,
                                 lambda local: u2.residual_covariance(model, state, paid, ix[local]))
            j, lq = decision["index"], decision["lq"]
            if t == budget:
                terminal = j == int(decision["p"].argmax())
        else:
            lq = u2.reducible_lq(mean, var, extra, w, t, budget, t0)
            j = int(lq.argmax())
        if t == t0+1:
            prob = w @ torch_moments(mean, var)[0].clamp(1e-15, 1-1e-15)
            snapshot = dict(indices=ix.tolist(), probabilities=prob.tolist())
        if forced is not None:
            j = int((ix == forced[t-1]).nonzero().item())
        i = int(ix[j])
        p = torch_moments(mean[:, j], var[:, j])[0].clamp(1e-15, 1-1e-15)
        probability = float(w @ p)
        seconds += perf_counter()-start
        require(torch.isfinite(lq).all() and remaining[i], "Invalid acquisition")
        if decision is not None:
            err = max(err, u2.audit_u2(decision, rule, w, mean, var, extra, t, budget, t0))
        if check_target:
            ref = shadow.predict(ix, paid, shadow.fit(paid, labels, warmup=t0))
            mass = gate.F_H
            gate.F_H = 0.
            target_err = max(target_err, u1.discrepancy(mean[-2:], ref[0]),
                             u1.discrepancy(var[-2:], ref[1]),
                             u1.discrepancy(gate.weights[-2:], target_gate.weights))
            gate.F_H = mass
        if record_trace:
            update_trace(trace, model, [w, mean, var, lq, p])
        label = query(i)
        require(type(label) is bool, "Non-binary feedback")
        start = perf_counter()
        gate.update(p, label)
        remaining[i] = False
        paid.append(i)
        labels.append(label)
        seconds += perf_counter()-start
        if check_target:
            target_gate.update(p[-2:], label)
        queries.append(dict(index=i, label=label, mu=mean[:, j].tolist(), var=var[:, j].tolist(),
                            extra=extra[:, j].tolist(), weights=w.tolist(), p=p.tolist(),
                            probability=probability, lq=float(lq[j]), after=gate.weights.tolist()))
    err = max(err, target_err, u1.audit_u1_v2(queries, sources.get("support", ()), budget,
                                             legacy=legacy, warmup=t0))
    return dict(queries=queries, indices=paid, snapshot=snapshot, seconds=seconds,
                terminal=terminal, max_error=err, target_error=target_err if check_target else None,
                trace=trace.hexdigest() if record_trace else None)


def endpoints(task, run):
    idx = run["indices"]
    y = task.y
    curve = y[idx].cumsum()
    snap = run["snapshot"]
    prob = np.asarray(snap["probabilities"])
    truth = y[snap["indices"]]
    mass = [sum(q["after"][:-2]) for q in run["queries"]]
    # First completed run of five low masses. Censor non-exits just beyond the budget.
    exit_time = next((i for i in range(5, len(mass)+1) if max(mass[i-5:i]) < .1), len(mass)+1)
    return dict(aurc=float(curve[20:].mean()/y.sum()) if y.any() else None,
                cluster100=(sum(not g.isdisjoint(idx[:100]) for g in task.groups)/len(task.groups)
                            if task.groups else None),
                uu100=float(task.outside[idx[:100]].sum()/task.outside.sum()) if task.outside.any() else None,
                nll=float(-np.log(np.where(truth, prob, 1-prob).clip(1e-15, 1)).mean()),
                brier=float(np.square(truth-prob).mean()), exit=exit_time, decision_s=run["seconds"],
                terminal=run["terminal"], trace=run["trace"], target_error=run["target_error"],
                snapshot_sha256=digest(snap), max_error=run["max_error"])


# Matched paradigms are cross-ADS proxies only. The lone B planner lacks a matched peer.
PROXY = {"history_idm_mobil": "history_fvdm_lane", "history_linear_mpc": "history_nonlinear_trajectory",
         "history_beam": "history_uct", "history_ppo": "history_dqn_native",
         "md_ppo_expert": "md_sac_hist"}
PROXY.update({v: k for k, v in PROXY.items()})
PROXY["copo_inter"] = "md_ppo_expert"


def mismatch(held):
    if held.startswith("history_"):
        return "history_linear_mpc" if held in ("history_ppo", "history_dqn_native") else "history_ppo"
    return "md_ppo_expert" if held == "target_linear_mpc" else "target_linear_mpc"


def design():
    folds = registry()
    low = set()
    for platform in ("A", "B"):
        pool = [f for f in folds.values() if f["platform"] == platform]
        def train_count(f):
            return sum(g["total"] for g in pool if g["scene"] == f["scene"]
                       and g["held"] != f["held"] and g["direction"] != f["direction"])
        low.update(f["id"] for f in sorted(pool, key=lambda f: (train_count(f), f["id"]))[:len(pool)//4])
    return [dict(fold=fid, low_support=fid in low, proxy=PROXY.get(f["held"]),
                 mismatch=mismatch(f["held"]), copies=[[1, 2, 4], [4, 1, 1]])
            for fid, f in folds.items()]


def manifest():
    jobs = design()
    shards = []
    for k in range(24):
        sid = f"{k:03d}"
        shards.append(dict(id=sid, command_or_module="experiments.manifold_transfer.phase2a_contest",
                           args=["run-shard", "--shard-id", sid, "--out-dir", "{out}"],
                           expected_outputs=[f"shard_{sid}.json.gz", "audit.json"], est_minutes=25,
                           tasks=jobs[k::24]))
    return dict(experiment=EXP, mount_base="history", arms=list(ARMS), seeds=list(SEEDS),
                history_sha256=sha256_file(M/"antihijack.json.gz"), folds=96, main_folds=91,
                trajectories_per_arm=480, duplicate_seed=11,
                support_slice="bottom quartile of training positive rates per platform, ties by fold ID",
                single_source="frozen representation, one conditioning archive per proxy or mismatch",
                exit_path="mismatch A00 path, first completed five, censor at T+1", shards=shards)


def run_cell(job, seed, smoke=False):
    fid = job["fold"]
    task = prepare(fid)
    sources, budget = task.sources, task.budget
    initial = initial_indices(len(task.x), 20, seed)
    methods, paid = {}, {}
    errors = []
    def replay(name, arm, prior=sources, forced=None, check=False, trace=False):
        ledger = QueryLedger(task.y, budget)
        run = select(ledger.query, task.base, task.x, prior, initial, budget, arm,
                     forced=forced, check_target=check, record_trace=trace)
        require(run["indices"][:20] == initial and len(ledger.records) == budget and
                all([q["index"], q["label"]] == r for q, r in zip(run["queries"], ledger.records,
                                                                  strict=True)), "Binary ledger")
        methods[name] = endpoints(task, run)
        paid[name] = ledger.records
        errors.append(run["max_error"])
        return run

    # Rotate starts to avoid a systematic first-arm timing penalty.
    offset = (SEEDS.index(seed)+list(registry()).index(fid)) % len(ARMS)
    reference = None
    for arm in ARMS[offset:]+ARMS[:offset]:
        run = replay(arm, arm, check=arm == "A10", trace=seed == 11 and arm == "A10")
        if arm == "A00":
            reference = run
    archived = read_json(M/"history"/fid/str(seed)/"antihijack.json.gz")["reducible_lq"]
    same = archived["indices"] == reference["indices"]
    # Cross-platform BLAS may differ. Equivalence to the live v1 kernel is tested separately.
    drift = float(np.max(np.abs(np.array(reference["snapshot"]["probabilities"])-
                                archived["snapshot"]["probabilities"])))
    if smoke:
        require(same and drift < 1e-12, f"Frozen A00 mismatch: order={same}, snapshot={drift}")
    if not smoke:
        for name in ("proxy", "mismatch"):
            source = job[name]
            if source is None:
                continue
            single = subset(sources, [sources["names"].index(source)])
            baseline = replay(name+"_A00", "A00", single)
            replay(name+"_A10", "A10", single)
            if name == "mismatch":
                replay("exit_A10", "A10", single, forced=baseline["indices"])
        if seed == 11:
            for i, pattern in enumerate(job["copies"]):
                counts = np.resize(pattern, len(sources["names"]))
                ids = np.repeat(np.arange(len(counts)), counts)[::-1]
                copies = subset(sources, ids)
                copies["names"] = [f"alias_{j}" for j in range(len(ids))]
                replay(f"copy_{i}", "A10", copies, trace=True)
    cell = dict(fold=fid, seed=seed, methods=methods, archived_order=same,
                archived_snapshot_error=drift, max_error=max(errors))
    return cell, dict(fold=fid, seed=seed, records=paid)


def worker(args):
    return run_cell(*args)


def payload(sid, rows):
    results, ledger = map(list, zip(*rows))
    return dict(id=sid, binary_only=True, nonfinite=0, new_physical_calls=0,
                max_error=max(r["max_error"] for r in results), results=results,
                query_ledger=ledger, paid_feedback_hash=digest(ledger))


def audit_info(data):
    return dict(id=data["id"], nonfinite=data["nonfinite"], new_physical_calls=data["new_physical_calls"],
                max_error=data["max_error"], binary_only=True, cells=len(data["results"]),
                history_only=True, result_sha256=digest(data))


def run_shard(sid, out, workers):
    shard, = [s for s in manifest()["shards"] if s["id"] == sid]
    jobs = [(j, seed) for j in shard["tasks"] for seed in SEEDS]
    require(workers >= 1, "Invalid concurrency")
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                             mp_context=multiprocessing.get_context("spawn"),
                             initializer=isolate) as pool:
        data = payload(sid, list(pool.map(worker, jobs)))
    write(out/f"shard_{sid}.json.gz", data)
    write(out/"audit.json", audit_info(data))
    print(audit_info(data), flush=True)


def smoke():
    start = perf_counter()
    job = next(j for j in design() if j["fold"] == RAMP+"/md_ppo_expert/0")
    data = payload("smoke", [run_cell(job, 11, smoke=True)])
    row = data["results"][0]
    report = dict(audit_info(data), fold=job["fold"], seed=11, elapsed_s=perf_counter()-start,
                  archived_order=row["archived_order"], archived_snapshot_error=row["archived_snapshot_error"],
                  paid_feedback_hash=data["paid_feedback_hash"],
                  decisions={a: v["decision_s"] for a, v in row["methods"].items()})
    write(SMOKE/"results.json.gz", data)
    write(SMOKE/"audit.json", report)
    print(json.dumps(report, indent=2), flush=True)



def validate_cell(job, seed, row, ledger):
    fid = job["fold"]
    f = registry()[fid]
    n, budget = (250, 200) if f["platform"] == "A" else (400, 180)
    prefix = initial_indices(n, 20, seed)
    names = set(ARMS) | {"mismatch_A00", "mismatch_A10", "exit_A10"}
    if job["proxy"]:
        names.update(["proxy_A00", "proxy_A10"])
    if seed == 11:
        names.update({"copy_0", "copy_1"})
    for item in (row, ledger):
        require((item["fold"], item["seed"]) == (fid, seed), "Cell identity")
    records, methods = ledger["records"], row["methods"]
    require(set(ledger) == {"fold", "seed", "records"}, "Unexpected feedback channel")
    require(names == methods.keys() == records.keys(), "Missing arms or slices")
    require(row["max_error"] == max(v["max_error"] for v in methods.values()), "Audit mismatch")
    _, bank_rows, partitions, _ = bank(f["scene"], f["platform"])
    labels = bank_rows[f["held"]][0][partitions[f["direction"]]]
    for arm, seq in records.items():
        indices = [i for i, _ in seq]
        require(len(seq) == len(set(indices)) == budget and indices[:20] == prefix, "Query path")
        for i, y in seq:
            require(type(i) is int and 0 <= i < n and type(y) is bool and labels[i] == y,
                    "Invalid paid observation")
        v = methods[arm]
        require(0 <= v["max_error"] < 1e-12 and v["decision_s"] > 0, "Decision audit")
        hits = np.cumsum([y for _, y in seq])
        if f["total"]:
            u1.discrepancy(v["aurc"], hits[20:].mean()/f["total"])
        else:
            require(v["aurc"] is None and not hits[-1], "Undefined recall")
        for key, denominator in (("cluster100", "clusters"), ("uu100", "outside")):
            require((v[key] is None) == (f[denominator] == 0), "Endpoint denominator")
    require(records["exit_A10"] == records["mismatch_A00"], "Unpaired exit")
    row.update(held=f["held"], scene=f["scene"], platform=f["platform"], total=f["total"],
               low_support=job["low_support"], proxy=job["proxy"] is not None, ledger_verified=True)
    if seed == 11:
        row["copies_match"] = all(records[k] == records["A10"] and
                                  methods[k]["trace"] == methods["A10"]["trace"] is not None
                                  for k in ("copy_0", "copy_1"))


def read_shards(folder):
    from scripts import colab_runner as runner

    spec = manifest()
    folder = folder/"shards" if (folder/"shards").is_dir() else folder
    names = {f"shard_{s['id']}.json.gz" for s in spec["shards"]}
    require({p.name for p in folder.glob("shard_*.json.gz")} == names, "Expected 24 shards")
    rows, hashes = [], {}
    origin = None
    for shard in spec["shards"]:
        sid = shard["id"]
        name = f"shard_{sid}.json.gz"
        path = folder/name
        data = read_json(path)
        hashes[sid] = sha256_file(path)
        if "metadata" in data:
            meta = data["metadata"]
            if origin is None:
                origin = {k: meta[k] for k in ("experiment", "manifest_sha256", "code_bundle_sha256",
                                               "base_manifests")}
                require(origin["experiment"] == EXP and origin["manifest_sha256"] == digest(spec)
                        and set(origin["base_manifests"]) == {"rmt-win-base-history"}, "Run provenance")
                for value in (origin["code_bundle_sha256"], *origin["base_manifests"].values()):
                    require(runner.HASH.fullmatch(value), "Origin hash")
                base = CACHE/"rmt-win-base-history/inputs_sha256.json"
                if base.exists():
                    require(sha256_file(base) == origin["base_manifests"]["rmt-win-base-history"],
                            "History base mismatch")
            runner.load_pair(folder, sid, dict(origin, shard_sha256=digest(shard)))
            outputs = data["outputs"]
            require(set(outputs) == set(shard["expected_outputs"]), "Output set")
            data = outputs[name]
            require(outputs["audit.json"] == audit_info(data), "Audit digest")
        else:
            require(origin is None and not list(folder.glob("*.done.json")), "Mixed checkpoint types")
        runner.check_metrics(data, False)
        require(data["id"] == sid and data["binary_only"] is True and data["new_physical_calls"] == 0
                and data["nonfinite"] == 0 and 0 <= data["max_error"] < 1e-12
                and data["paid_feedback_hash"] == digest(data["query_ledger"]), "Shard audit")
        jobs = [(j, seed) for j in shard["tasks"] for seed in SEEDS]
        for (job, seed), row, ledger in zip(jobs, data["results"], data["query_ledger"], strict=True):
            validate_cell(job, seed, row, ledger)
            row.update(nonfinite=data["nonfinite"], new_physical_calls=data["new_physical_calls"])
            rows.append(row)
        require(data["max_error"] == max(r["max_error"] for r in data["results"]), "Maximum drift")
    require(len(rows) == 480 and len({(r["fold"], r["seed"]) for r in rows}) == 480, "Fold coverage")
    return rows, hashes, origin


def contrast(rows, left, right="A00", metric="aurc"):
    """Matched seeds, directions, scenes, then equal ADS blocks. Recall deltas in pp."""
    tasks = defaultdict(list)
    for r in rows:
        a, b = (r["methods"][arm][metric] for arm in (left, right))
        if a is not None and b is not None:
            tasks[r["held"], r["scene"], r["fold"]].append(a-b)
    scenes, policies = defaultdict(list), defaultdict(list)
    for (ads, scene, _), vals in tasks.items():
        scenes[ads, scene].append(np.mean(vals))
    for (ads, _), vals in scenes.items():
        policies[ads].append(np.mean(vals))
    require(policies, "No valid comparison for "+metric)
    scale = 100 if metric in ("aurc", "cluster100", "uu100") else 1
    return float(scale*np.mean([np.mean(vals) for vals in policies.values()]))


def decision(rows):
    main = [r for r in rows if r["total"] >= 3]
    valid = [r for r in rows if r["total"] > 0]
    require(len(main) == 455 and len(valid) == 475, "Registered denominators")
    copies = [r for r in rows if r["seed"] == 11]
    err = max(r["max_error"] for r in rows)
    def check(value, op, threshold):
        ok = {">=": value >= threshold, ">": value > threshold, "<=": value <= threshold,
              "<": value < threshold, "==": value == threshold}[op]
        return dict(value=value, op=op, threshold=threshold, passed=bool(ok))

    def gain(arm, metric="aurc", subset=main):
        return contrast(subset, arm, metric=metric)

    g1 = gain("A10")
    u1_checks = {
        "D10_order_and_trace_fraction": check(sum(r["copies_match"] for r in copies)/len(copies), "==", 1),
        "D5_max_error": check(max(r["methods"]["A10"]["target_error"] for r in rows), "<", 1e-12),
        "mismatch_pp": check(contrast(main, "mismatch_A10", "mismatch_A00"), ">=", .50),
        "mismatch_vs_embed_pp": check(contrast(main, "mismatch_A10", "embed_only"), ">=", -.25),
        "aligned_proxy_pp": check(contrast([r for r in main if r["proxy"]],
                                           "proxy_A10", "proxy_A00"), ">=", -.50),
        "low_support_pp": check(gain("A10", subset=[r for r in main if r["low_support"]]), ">=", -.50),
        "main_pp": check(g1, ">=", -.25),
        "nll20": check(gain("A10", "nll"), "<=", .002),
        "cluster100_pp": check(gain("A10", "cluster100"), ">=", -1.),
        "uu100_pp": check(gain("A10", "uu100"), ">=", -1.),
        "matched_exit_steps": check(contrast(main, "exit_A10", "mismatch_A00", "exit"), "<", 0),
        "independent_max_error": check(err, "<", 1e-12),
        "nonfinite_leak_or_physical": check(sum(
            r["nonfinite"]+r["new_physical_calls"]+int(not r["ledger_verified"]) for r in rows), "==", 0),
    }
    u2_checks = {}
    for rule in ("A", "B"):
        arm = "A01_"+rule
        ratios = [r["methods"][arm]["decision_s"]/r["methods"]["A00"]["decision_s"] for r in rows]
        checks = {
            "main_pp": check(gain(arm), ">=", .25),
            "all_valid_pp": check(gain(arm, subset=valid), ">", 0),
            "sparse_pp": check(gain(arm, subset=[r for r in main if r["total"] <= 20]), ">=", -.50),
            "cluster100_pp": check(gain(arm, "cluster100"), ">=", -1.),
            "uu100_pp": check(gain(arm, "uu100"), ">=", -1.),
            "terminal_fraction": check(sum(r["methods"][arm]["terminal"] is True for r in rows)/len(rows),
                                       "==", 1),
            "median_time_ratio": check(float(np.median(ratios)), "<=", 1.20),
        }
        for platform in ("A", "B"):
            checks[platform+"_pp"] = check(gain(arm, subset=[r for r in main if r["platform"] == platform]),
                                           ">=", -.50)
        for key in ("nll", "brier"):
            checks[key+"_max_delta"] = check(max(abs(r["methods"][arm][key]-r["methods"]["A00"][key])
                                                  for r in rows), "<", 1e-12)
        u2_checks[rule] = checks
    passed = lambda tests: all(v["passed"] for v in tests.values())
    u1_ok = passed(u1_checks)
    candidates = [k for k in u2_checks if passed(u2_checks[k])]
    if len(candidates) == 2:
        diff = u2_checks["A"]["main_pp"]["value"]-u2_checks["B"]["main_pp"]["value"]
        if abs(diff) < .1:
            candidates.sort(key=lambda k: u2_checks[k]["median_time_ratio"]["value"])
        elif diff < 0:
            candidates.reverse()
    winner = candidates[0] if candidates else None
    interactions = {}
    for k in u2_checks:
        g2, both = gain("A01_"+k), gain("A11_"+k)
        interactions[k] = dict(vs_best_single_pp=check(both-max(g1, g2), ">=", -.10),
                               vs_A00_pp=check(both, ">", 0))
    combined = bool(u1_ok and winner and passed(interactions[winner]))
    selected = "A10" if u1_ok else "A00"
    if winner:
        if combined:
            selected = "A11_"+winner
        elif not u1_ok or gain("A01_"+winner) > g1:
            selected = "A01_"+winner
    return dict(U1=u1_checks, U2=u2_checks, interactions=interactions, U1_pass=u1_ok,
                U2_pass={k: passed(v) for k, v in u2_checks.items()}, U2_winner=winner,
                combined=combined, selected=selected, main_folds=len(main)//5, valid_folds=len(valid)//5,
                max_error=err, archived_order_matches=sum(r["archived_order"] for r in rows),
                max_archived_snapshot_error=max(r["archived_snapshot_error"] for r in rows))


def aggregate(folder, out):
    rows, hashes, origin = read_shards(folder)
    report = dict(decision(rows), shards=hashes, origin=origin, manifest_sha256=digest(manifest()),
                  criteria=manifest()["support_slice"], comparison=manifest()["exit_path"])
    report["sha256"] = digest(report)
    lines = ["# Phase 2A 历史留一裁决", "", f"入选 **{report['selected']}**。主折 91，全部有效折 95。",
             f"U1 通过 {report['U1_pass']}，U2 胜出 {report['U2_winner'] or '无'}，组合通过 {report['combined']}。",
             "单源使用冻结表征。高相关代理为跨 ADS 同范式配对，不含同谱系及 RQ2 回溯证据。",
             "低支持度取平台内训练正例率最低四分位。退出时间按错配 A00 同路径比较，未退出记 T+1。",
             "按种子、方向、场景和 ADS 逐层平均。pp 表示百分点。两个组件独立通过后才启用交互门槛。",
             f"冻结摘要 `{report['sha256']}`。", ""]
    for label, tests in [("U1", report["U1"]), *[("U2-"+k, v) for k, v in report["U2"].items()],
                         *[("交互 "+k, v) for k, v in report["interactions"].items()]]:
        lines += ["## "+label, "", "|项目|实测|门槛|通过|", "|---|---:|---|---|"]
        for key, v in tests.items():
            lines.append(f"|{key}|{v['value']:.10g}|{v['op']} {v['threshold']}|{'是' if v['passed'] else '否'}|")
        lines.append("")
    write(out/"phase2a_decision.json", report)
    write(out/"phase2a_decision.md", chr(10).join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("smoke")
    sub.add_parser("make-manifest")
    shard = sub.add_parser("run-shard")
    shard.add_argument("--shard-id", required=True)
    shard.add_argument("--out-dir", type=Path, default=os.environ.get("COLAB_OUT_DIR"))
    shard.add_argument("--workers", type=int, default=max(1, min(os.cpu_count() or 2, 8)))
    agg = sub.add_parser("aggregate")
    agg.add_argument("--shards-dir", type=Path, required=True)
    agg.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    isolate()
    if args.action == "smoke":
        smoke()
    elif args.action == "make-manifest":
        plan = manifest()
        write(MANIFEST, plan)
        print(MANIFEST.as_posix(), digest(plan))
    elif args.action == "run-shard":
        require(args.out_dir is not None, "Missing output directory")
        run_shard(args.shard_id, args.out_dir, args.workers)
    else:
        aggregate(args.shards_dir, args.out_dir)


if __name__ == "__main__":
    main()

