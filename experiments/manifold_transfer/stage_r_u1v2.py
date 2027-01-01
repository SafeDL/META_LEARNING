"""Stage R on sealed pools. Model inputs, paid interface and evaluator are separate."""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import hashlib
import os
import sys

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components

from experiments.domain import Domain
from experiments.history import load_training_archives
from experiments.initialization import initial_indices
from experiments.query import PaidExecution, QueryLedger
from experiments.rss import measurement_contract
from experiments.scenarios import features
from experiments.schema import Scenario
from testing_methods.common.classification import torch_moments
from testing_methods.common.response import ResponseArchive
from testing_methods.history_transfer.joint_likelihood import (
    StandardizedJointKernel, MarginScale, build_sources, raw_kernel)
from testing_methods.manifold_transfer import matched_controls as mc, u1_v2 as u1
from testing_methods.manifold_transfer.posterior import Model
from testing_methods.manifold_transfer.u2_acquisition import reducible_lq
from .phase2a_contest import LegacyGate, update_trace
from .phase2b_inputs import (INTERNAL, G, HIGH, JOINT, LOW, M, SEEDS, candidates, full_path,
                             check, read, refs, runner, sha256_file)

STAGE = "R_retrospective_frozen_u1v2"
U1_SHA = sha256_file(Path(u1.__file__))
COPIES = ((1, 2, 4), (4, 1, 1))
OURS, U1 = "Ours v1", "U1 v2"
CONTROLS = {v: k for k, v in mc.NAMES.items() if k in ("B0", "B1", "B2", "B5")}
BINARY = "binary_only"
_guard = False
_installed = False


def _deny(event, args):
    if _guard and event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes)):
        parts = Path(os.fsdecode(args[0])).resolve().parts
        if any(p.lower() in ("results", "natural_dataset", "colab_bundle", "colab_pull") for p in parts):
            raise PermissionError("Sealed path unavailable during selection")


@contextmanager
def isolated():
    # Only active during selection in the single-threaded worker. Never in aggregate.
    global _guard, _installed
    if not _installed:
        sys.addaudithook(_deny)
        _installed = True
    saved, _guard = _guard, True
    try:
        yield
    finally:
        _guard = saved


@lru_cache(8)
def frozen(path):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    spec = saved["specification"]
    check(spec["response_kernel"] == "StandardizedJointKernel" and spec["lambda_r"] == .1, str(path))
    model = StandardizedJointKernel(saved["dimension"]).double().eval().requires_grad_(False)
    model.load_state_dict(saved["state_dict"])
    return model, MarginScale(**spec["margin_scale"]), spec


def domain_cases(domain, scene, split, rows):
    cat, = domain.categories
    return [Scenario(f"{scene}/{split}/{i:04d}", scene, dict(zip(domain.bounds, row[1:], strict=True)),
                     {cat: str(row[0])}) for i, row in enumerate(rows)]


def archive(name, cases, rows, domain):
    return ResponseArchive(name, name, name, "history", cases, np.array([r["collision"] for r in rows]),
                           np.array([[r["min_clearance_m"], np.inf] for r in rows]), domain=domain,
                           rss_margin=np.array([r["rss"] for r in rows]), rss_contract=measurement_contract())


@lru_cache(4)
def wide(scene):
    if scene not in LOW:
        kernel = JOINT / "models" / scene / "joint/target_kernel.pt"
        return kernel, load_training_archives(HIGH / scene / "manifest.json", scene), None
    root = LOW[scene]
    kernel = root / "models/joint/target_kernel.pt"
    domain = Domain.from_dict(frozen(kernel)[2]["parameter_definition"])
    design = read(root / "registration.json")["design"]
    past, pool = [domain_cases(domain, scene, k, design[k]["coordinates"]) for k in ("history", "target")]
    x = domain.features(past)
    history = []
    for name, rows in read(root / "history/trials.json.gz").items():
        check([r["coordinate"] for r in rows] == design["history"]["coordinates"], "History order")
        history.append(SimpleNamespace(source_id=name, scenarios=past, domain=domain, x=x,
                                       collision=np.array([r["collision"] for r in rows]),
                                       continuous_margin=np.array([r["rss"] for r in rows])))
    return kernel, history, pool


@lru_cache(1)
def registration():
    return read(G / "bank_registration.json")


@lru_cache(3)
def natural(scene):
    reg = registration()
    path = G / "models" / scene / "m6/joint/target_kernel.pt"
    domain = Domain.from_dict(frozen(path)[2]["parameter_definition"])
    past, pool = [domain_cases(domain, scene, k, [s["row"] for s in reg["plans"][scene][k]["cases"]])
                  for k in ("history", "target")]
    h = []
    for name in reg["history"]:
        rows = read(G / "banks" / scene / "history" / name / "trials.json.gz")
        check([r["row"] for r in rows] == [s["row"] for s in reg["plans"][scene]["history"]["cases"]],
              "History order")
        h.append(archive(name, past, rows, domain))
    return path, h, pool


@lru_cache(2)
def low_rows(scene):
    return read(LOW[scene] / "target/trials.json.gz")


def truth(scene, ads, digest=None):
    if ads in INTERNAL:
        rows = read(G / "banks" / scene / "target" / INTERNAL[ads] / "trials.json.gz")
        check([r["row"] for r in rows] == [s["row"] for s in registration()["plans"][scene]["target"]["cases"]],
              "GMM target order")
    elif scene in LOW:
        if ads in ("md_idm_policy", "coptidice"):
            rows = read(M / "platform_b_expansion/native" / scene / ads / "trials.json.gz")
        else:
            rows = low_rows(scene)[ads]
        check([r["coordinate"] for r in rows] == read(LOW[scene] / "registration.json")["design"]["target"]["coordinates"],
              "Native target order")
    else:
        rows = read(M / "measurements" / (digest + ".json.gz"))
    check(all(type(r["collision"]) is bool for r in rows), "Non-Boolean truth")
    return np.array([r["collision"] for r in rows])


def source_metadata(base, history, sources):
    return dict(sources, support=u1.support_scores(base, history, sources),
                digests=list(map(u1.canonical_archive_digest, history)))


def model_inputs(base, scale, history, cases, x=None, sources=None):
    check(len({c.coordinate() for c in cases}) == len(cases), "Duplicate candidate")
    if x is None:
        x = features(cases, domain=history[0].domain)
    if sources is None:
        sources = build_sources(base, history, cases, scale)
    sources = source_metadata(base, history, sources)
    return dict(x=x, base=base, sources=sources)


def masks(history, x, y):
    hx = np.unique(np.concatenate([a.x[a.collision] for a in history]), axis=0)
    radius, groups, outside = None, [], y.copy()
    if len(hx):
        d = cdist(hx, hx)
        np.fill_diagonal(d, np.inf)
        radius = np.median(d.min(1)) if len(hx) > 1 else 0.
        outside &= cdist(x, hx).min(1) > radius
        pos = np.flatnonzero(y)
        if len(pos):
            _, group = connected_components(cdist(x[pos], x[pos]) <= 1.5*radius, directed=False)
            groups = [set(pos[group == j]) for j in np.flatnonzero(np.bincount(group) >= 2)]
    return groups, outside


@dataclass(frozen=True)
class Feedback:
    scenario_id: str
    collision: bool
    safety: object = None

    def to_dict(self):
        data = dict(scenario_id=self.scenario_id, collision=self.collision)
        if self.safety is not None:
            data["rss_margin"] = self.safety.rss_margin
        return data


class Client:
    def __init__(self, query):
        self._query, self.stopped = query, False

    def query(self, index, *, purpose):
        check(not self.stopped, "Query after stop")
        result, self.stopped = self._query(index, purpose)
        return result


def metered(cases, y, initial, budget, selector, *, regression=False, rss=None):
    ids = {c.scenario_id: i for i, c in enumerate(cases)}
    check(len(ids) == len(y) == len(cases) and y.dtype == bool, "Bank mismatch")

    def execute(case):
        i = ids[case.scenario_id]
        safety = None if rss is None else SimpleNamespace(rss_margin=float(rss[i]))
        return PaidExecution(Feedback(case.scenario_id, bool(y[i]), safety), [])

    ledger = QueryLedger(cases, budget, execute, allow_registration=False)
    hits, goal = 0, (9 * int(y.sum()) + 9) // 10

    def pay(i, purpose):
        nonlocal hits
        n = len(ledger.records)
        check((purpose == "initial" and i == initial[n]) if n < 20 else purpose == "target", "Prefix")
        f = ledger.query(i, purpose=purpose)
        hits += f.collision
        stop = n+1 == budget or (regression and n+1 >= 500 and hits >= goal > 0)
        return f, stop

    client = Client(pay)
    start = perf_counter()
    with isolated():
        result = selector(client)
    elapsed = perf_counter()-start
    order = [q["index"] for q in ledger.records]
    check(client.stopped and order[:20] == initial and len(set(order)) == len(order), "Unpaid or partial run")
    entry = dict(channel=BINARY if rss is None else "continuous", indices=order, labels=y[order].tolist(),
                 seconds=elapsed, budget=budget)
    if rss is not None:
        entry["rss_margin"] = np.asarray(rss)[order].tolist()
    entry.update(result)
    entry["max_error"] = audit(entry)
    return entry


def audit(entry):
    order, labels = entry["indices"], entry["labels"]
    check(len(set(order)) == len(order) == len(labels) and all(type(v) is bool for v in labels), "Ledger")
    if "queries" not in entry:
        return 0.
    queries = entry["queries"]
    check([q["index"] for q in queries] == order and [q["label"] for q in queries] == labels, "Paid bits")
    if entry["gate"] != "single":
        return u1.audit_u1_v2(queries, entry["support"], entry["budget"], legacy=entry["gate"] == "v1")
    mu, var, extra = [np.array([q[k][0] for q in queries]) for k in ("mu", "var", "extra")]
    nodes, weights = np.polynomial.hermite.hermgauss(32)
    p = ((.5+.5*np.tanh((mu[:, None]+np.sqrt(2*var.clip(1e-12))[:, None]*nodes)/2))
         @ (weights/np.sqrt(np.pi))).clip(1e-15, 1-1e-15)
    t = np.arange(1, len(mu)+1)
    end = min(500, entry["budget"])
    score = mu + .5*np.sqrt((end-t).clip(0)/(end-20)*(var-extra).clip(0))*(t > 20)
    return max(u1.discrepancy([q["probability"] for q in queries], p),
               u1.discrepancy([q["lq"] for q in queries], score))


def binary(client, *, base, x, sources, initial, budget, arm, prior=None, trace=False,
           backend=None, forced=None):
    # Each method sees public features and a one-way client only. No evaluation masks or stop targets.
    if arm in (U1, "embed_only"):
        src = u1.canonical_sources(sources) if arm == U1 else u1.empty_sources(len(x))
        model = u1.U1Model(base, x, src)
        support = list(map(float, src["support"]))
        gate, kind = u1.U1Gate(support, budget), "v2"
    elif arm in CONTROLS:
        model = mc.SingleKernel(CONTROLS[arm], raw_kernel(base, joint=False) if arm == "Binary-Strict-GP"
                                else base, x, prior)
        gate, kind, support = None, "single", []
    else:
        check(arm == OURS or backend is not None, "Unknown arm")
        model = Model(base, x, sources)
        gate, kind = LegacyGate(sources["weights"], budget), "v1"
        support = list(map(float, sources["support"]))
    paid, labels, queries = [], [], []
    remaining = torch.ones(len(x), dtype=torch.bool)
    h = hashlib.sha256()
    result = dict(queries=queries, support=support, gate=kind)
    for t in range(1, budget+1):
        ix = torch.tensor([initial[t-1]]) if t <= 20 else remaining.nonzero().flatten()
        w = gate.weights if gate else torch.ones(1, dtype=torch.double)
        if backend and t >= 202:
            mu, var = backend.predict(model, paid, labels, w, queries[-1], ix)
        else:
            state = model.fit(paid, labels, warmup=20)
            mu, var = model.predict(ix, paid, state)
        extra = model.extra[:, ix]
        if gate is not None:
            extra = torch.nn.functional.pad(extra, (0, 0, 0, 2))
        score = reducible_lq(mu, var, extra, w, t, budget, 20)
        check(torch.isfinite(score).all(), "Acquisition")
        if t == 21:
            pred = w @ torch_moments(mu, var)[0].clamp(1e-15, 1-1e-15)
            result["snapshot"] = pred.tolist()
        best = int(score.argmax())
        j = best if forced is None else int((ix == forced[t-1]).nonzero().item())
        i = int(ix[j])
        p = torch_moments(mu[:, j], var[:, j])[0].clamp(1e-15, 1-1e-15)
        if trace:
            update_trace(h, model, [w, mu, var, score, p])
        q = dict(index=i, preferred=int(ix[best]), probability=float(w @ p), weights=w.tolist(),
                 mu=mu[:, j].tolist(), var=var[:, j].tolist(), extra=extra[:, j].tolist(),
                 p=p.tolist(), lq=float(score[j]))
        bit = client.query(i, purpose="initial" if t <= 20 else "target").collision
        if gate:
            gate.update(p, bit)
        q.update(label=bit, after=gate.weights.tolist() if gate else [1.])
        queries.append(q)
        remaining[i] = False
        paid.append(i)
        labels.append(bit)
        if client.stopped:
            break
    if trace:
        result["trace"] = h.hexdigest()
    if backend:
        result.update(backend.info())
    return result


def replicate(src, pattern):
    ids = np.repeat(np.arange(len(src["names"])), np.resize(pattern, len(src["names"])))
    return {k: np.asarray(src[k])[ids] for k in ("names", "means", "blocks", "digests", "weights", "support")}


def discovery(entry, y, groups, outside, seed, window):
    idx = entry["indices"]
    hits, total = y[idx].cumsum(), int(y.sum())
    n = len(idx)
    available = np.ones(len(y), bool)
    available[idx[:20]] = False
    test = available.copy()
    test[initial_indices(len(y), window, seed)] = False
    prob = np.array(entry["snapshot"])[test[available]]
    actual = y[test]
    mass = [sum(q["after"][:-2]) for q in entry["queries"]]
    exit_at = next((j for j in range(5, n+1) if max(mass[j-5:j]) < .10), n+1)
    metrics = dict(total=total, hits=int(hits[-1]), hits100=int(hits[99]), paid=n,
                   r100=float(hits[99]/total) if total else None,
                   aurc=float(hits[20:].mean()/total) if total else None,
                   cluster100=sum(not g.isdisjoint(idx[:100]) for g in groups)/len(groups) if groups else None,
                   uu100=float(outside[idx[:100]].sum()/outside.sum()) if outside.any() else None,
                   nll20=float(-np.log(np.where(actual, prob, 1-prob).clip(1e-15, 1)).mean()),
                   brier20=float(np.square(actual-prob).mean()), exit=exit_at)
    if total:
        err = u1.discrepancy(metrics["aurc"], sum(n-max(20, i) for i, b in enumerate(entry["labels"]) if b)
                             / ((n-20)*total))
        entry["max_error"] = max(entry["max_error"], err)
    return metrics


def compare_anchor(values, ref):
    diffs = {}
    for k, v in ref.items():
        key = k+"20" if k in ("nll", "brier") else k
        if key in values and not (k in ("nll", "brier") and key in ref):
            if v is None or values[key] is None:
                check(v == values[key], "Anchor denominator drift")
            else:
                diffs[key] = values[key]-v
    archived = {k: v for k, v in ref.items() if k != "selected_indices"}
    for key in ("nll", "brier"):
        if key in archived:
            archived.setdefault(key+"20", archived[key])
    return dict(archived=archived, delta=diffs,
                agrees=all(np.isclose(values[k], archived[k], rtol=1e-4, atol=1e-4) for k in diffs))


def units():
    seen = set()
    for cohort in ("full", "mismatch", "gmm"):
        for (scene, ads, _), records in sorted(refs(cohort).items()):
            lib = records[11].get("library", "B")
            stratum = (cohort, lib, len(records[11].get("sources", [])) == 1)
            for seed in SEEDS:
                yield dict(cohort=cohort, scene=scene, ads=ads, seed=seed, replicate=stratum not in seen)
                seen.add(stratum)


def run(job, smoke=False):
    cohort, scene, ads, seed = (job[k] for k in ("cohort", "scene", "ads", "seed"))
    ref = refs(cohort)[scene, ads, ""][seed]
    path, all_history, pool = natural(scene) if cohort == "gmm" else wide(scene)
    if pool is None:
        pool = [Scenario(**r) for r in read(candidates()[ref["digest"]])["scenarios"]]
    if cohort == "mismatch":
        path = M / "mismatch/models" / scene / ref["removed"] / "target_kernel.pt"
    base, scale, spec = frozen(path)
    by_name = {a.source_id: a for a in all_history}
    history = [by_name[n] for n in spec["history_fingerprints"]]
    check([a.source_id for a in history] == ref.get("sources", list(by_name)), "Source order")
    public = model_inputs(base, scale, history, pool)
    y = truth(scene, ads, ref.get("digest"))
    groups, outside = masks(all_history, public["x"], y)
    check(int(y.sum()) == ref["baseline"]["total"] and len(groups) == ref["clusters"], "Task identity")
    budget, initial = ref["budget"], initial_indices(len(y), 20, seed)
    check(initial == ref["initial"], "Registration prefix")
    window = 200 if len(y) == 2000 else 100
    ledger, arms = {}, {}

    def replay(arm, inputs, forced=None):
        return metered(pool, y, initial, budget, lambda c: binary(
            c, **inputs, arm=arm, initial=initial, budget=budget, trace=job["replicate"], forced=forced))

    for name in (U1, OURS):
        entry = ledger[name] = replay(name, public)
        arms[name] = discovery(entry, y, groups, outside, seed, window)
    if cohort == "mismatch":
        paired = ledger["A00_same_path"] = replay(OURS, public, ledger[U1]["indices"])
        arms[OURS]["own_path_exit"] = arms[OURS]["exit"]
        arms[OURS]["exit"] = discovery(paired, y, groups, outside, seed, window)["exit"]
    copies = []
    if job["replicate"]:
        for pattern in COPIES:
            other = replay(U1, dict(public, sources=replicate(public["sources"], pattern)))
            check(all(other[k] == ledger[U1][k] for k in ("indices", "trace", "queries")), "D10")
            copies.append(dict(pattern=list(pattern), trace=other["trace"], D10=1.0))
            ledger["copy_"+"".join(map(str, pattern))] = other
    anchor = compare_anchor(arms[OURS], ref["baseline"])
    if cohort == "full":
        from experiments.resume import paid_feedback_hash
        receipt = read(full_path(scene, ads, seed))
        digest = receipt["paid_feedback_hash"]
        check(paid_feedback_hash(receipt["query_ledger"]) == digest, "Archived receipt")
        order = receipt["result"]["selected_indices"]
        check(order[:20] == initial and y[order].tolist() ==
              [r["feedback"]["collision"] for r in receipt["query_ledger"]], "Anchor labels")
        anchor["identical_order"] = order == ledger[OURS]["indices"]
    else:
        digest = ref["anchor_hash"]
        if cohort == "gmm":
            anchor["identical_order"] = ref["baseline"]["selected_indices"] == ledger[OURS]["indices"]
    return dict(stage=STAGE, u1_v2_sha256=U1_SHA, arms=arms, channel=BINARY, copies=copies,
                anchor=anchor, sealed_hash=digest,
                sources=len(history), library=ref.get("library", "B"), model=sha256_file(path)), ledger
