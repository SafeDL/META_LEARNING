"""Real revisions only. The supplementary protocol never overwrites the registered one."""
from functools import lru_cache
from types import SimpleNamespace
import math

import numpy as np
import torch

from experiments.schema import QueryFeedback, Scenario
from experiments.rss import measurement_contract
from testing_methods.baselines import recent
from testing_methods.baselines.birchler_greedy.method import prioritize as birchler
from testing_methods.baselines.detour.method import prioritize as detour
from testing_methods.baselines.sdc_scissor import method as scissor
from testing_methods.baselines.spectre import method as spectre
from testing_methods.common.response import ResponseArchive, archive_fingerprints
from testing_methods.manifold_transfer import scaling
from testing_methods.manifold_transfer.posterior import mode
from . import stage_r_u1v2 as stage
from .phase2b_inputs import (B, BANKS, POLICY, SEEDS, VERSIONS, a_paths, check, history_paths,
                             read, refs, sha256_file)

SUPPLEMENT = "platform_a_rq2_5seed_supplement"
RANKS = (64, 128, 160, 256)
CONTINUOUS = ("HyperBO", "Huang-BO-RF", "SPECTRE")
EXTERNAL = ("HyperBO", "Huang-BO-RF", "SDC-Scissor", "SPECTRE", "DETOUR", "Birchler")
CORE = (stage.OURS, stage.U1, *stage.CONTROLS)
ALL = (*CORE, "lazy_nystrom", *EXTERNAL)
DIAGONAL = "c(x)=max(k(x,x)-||z(x)||^2,0), added on paid and predictive diagonals, plus source variance. Jitter on paid only"


def activation():
    details, late = [], set()
    for task, group in refs("B").items():
        for seed, r in group.items():
            base, low = r["baseline"], r["lazy"]
            first = r["exact_decisions"]+1
            check(first == 202 and low["paid"] == base["paid"] == 500 and low["refresh"] > 0, "Activation")
            if base["q90"] > 200:
                late.add(task)
            details.append(dict(task=list(task), seed=seed, first=first, refresh=low["refresh"],
                                exact=base["q90"], lazy=low["q90"], paid=low["paid"],
                                receipt=r["receipts"]["lazy_nystrom"]))
    counts = [sum(d["paid"] >= d["first"] for d in details), sum(d["exact"] > 200 for d in details),
              sum(d["lazy"] >= d["first"] for d in details), sum(d["exact"] != d["lazy"] for d in details)]
    check(counts == [90, 5, 4, 3] and len(late) == 1, "Platform B activation drift")
    return dict(counts=counts, details=details, evidence="sealed per-trajectory rows, exact_decisions and refresh")


def a_history(scene, ads, version):
    root, _, recent_dir = a_paths(scene, ads, version)
    policy = POLICY[ads]
    archives = []
    for name, paths in history_paths(root, ads == "SAC", version):
        records = [read(p) for p in paths]
        cases = [Scenario(**r["scenario"]) for r in records]
        f = [QueryFeedback.from_dict(r["feedback"]) for r in records]
        check(all(s.scenario_id == v.scenario_id for s, v in zip(cases, f, strict=True)), "History alignment")
        archives.append(ResponseArchive(
            name, "learning", policy if ads != "持续训练 DQN" else "dqn", "history", cases,
            np.array([v.collision for v in f]), np.array([[v.safety.min_clearance_m, v.safety.min_ttc_s] for v in f]),
            rss_margin=np.array([v.safety.rss_margin for v in f]), rss_contract=measurement_contract()))
    meta = read(recent_dir/"hyperbo.json")
    check(archive_fingerprints(archives) == meta["history"] and
          sha256_file(recent_dir/"hyperbo.pt") == meta["sha256"], "Fixed-suite history mismatch")
    return archives


def b_bank(scene, ads, version, split):
    return read(B / scene / ads / f"v{version}" / split / "trials.json.gz")


@lru_cache(3)
def targets(lib, scene, ads, version):
    i = int(version[1:])
    if lib == "A":
        root, _, folder = a_paths(scene, ads, version)
        before, after = [read(root / "truth" / v / "sealed.json") for v in VERSIONS[i:i+2]]
        check(before["checkpoint_sha256"] != after["checkpoint_sha256"], "Fixed weights")
        margins = read(folder/"margins.json.gz")
        check(margins["digest"] == refs(lib)[scene, ads, version][81001]["digest"], "RSS bank")
        old, new, rss = before["feedback"], after["feedback"], margins["rss"]
        ids = [c["scenario_id"] for c in read(root/"registration.json")["candidates"]]
        check(all([r["scenario_id"] for r in rows] == ids for rows in [old, new]), "Suite identity")
    else:
        old, new = [b_bank(scene, ads, j, "target") for j in [i, i+1]]
        raw = read(BANKS[int(scene[-1])-1]/"registration.json")["design"]["target"]["coordinates"]
        check(all([r["coordinate"] for r in rows] == raw for rows in [old, new]), "Suite identity")
        rss = None
    y, previous = [np.array([r["collision"] for r in rows]) for rows in (new, old)]
    check(y.dtype == previous.dtype == bool, "Nonbinary labels")
    return y, previous, rss


@lru_cache(2)
def prepare(lib, scene, ads, version):
    if lib == "A":
        root, path, folder = a_paths(scene, ads, version)
        reg = read(root/"registration.json")
        cases = [Scenario(**r) for r in reg["candidates"]]
        history = a_history(scene, ads, version)
        prior = torch.load(folder/"hyperbo.pt", weights_only=True, map_location="cpu")
        check(reg["initial_indices"] == refs(lib)[scene, ads, version][81001]["initial"], "Original prefix")
    else:
        path = B / "models" / scene / ads / "kernel.pt"
        _, h, cases = stage.wide(BANKS[int(scene[-1])-1].name)
        past, domain = h[0].scenarios, h[0].domain
        history, prior = [], None
        for j in range(int(version[1:])+1):
            rows = b_bank(scene, ads, j, "history")
            check([r["coordinate"] for r in rows] ==
                  read(BANKS[int(scene[-1])-1]/"registration.json")["design"]["history"]["coordinates"],
                  "History order")
            history.append(SimpleNamespace(source_id=f"v{j}", scenarios=past, domain=domain, x=h[0].x,
                                           collision=np.array([r["collision"] for r in rows]),
                                           continuous_margin=np.array([r["rss"] for r in rows])))
    base, scale, _ = stage.frozen(path)
    return cases, history, prior, scale, stage.model_inputs(base, scale, history, cases)


@torch.no_grad()
def external(client, arm, x, cases, initial, history, seed, prior):
    if arm == "SDC-Scissor" or arm == "DETOUR":
        paired = [(s, bool(y)) for h in history for s, y in zip(h.scenarios, h.collision, strict=True)]
        if arm == "SDC-Scissor":
            result = scissor.select(cases, client, history=paired, initial_indices=initial)
            return dict(ranking_s=result["ranking_s"])
    if arm in ("SPECTRE", "DETOUR", "Birchler"):
        observed = [(i, client.query(i, purpose="initial")) for i in initial]
        if arm == "SPECTRE":
            order = spectre.prioritize(cases, history, observed)
        elif arm == "DETOUR":
            order = detour(paired, cases, observed, len(cases)-len(initial))
        else:
            order = birchler(cases, initial)
        for i in order:
            if client.stopped:
                break
            client.query(int(i), purpose="target")
        return {}
    # Same online calls as regression_recent.select, without importing the collection pipeline.
    rf = arm == "Huang-BO-RF"
    x = np.asarray(x, dtype=np.float32 if rf else np.float64)
    gp = None if rf else recent.frozen_gp("hyperbo", torch.from_numpy(x), prior)
    remaining = np.ones(len(x), bool)
    idx, labels, margins = [], [], []
    for t in range(len(x)):
        if t < 20:
            i = initial[t]
        else:
            pool = np.flatnonzero(remaining)
            if rf:
                state = recent.forest(x, idx, labels, margins, seed, t == 20)
                scores, p = recent.rf_predict(state, x[pool])
            else:
                state = recent.condition(gp, idx, labels, margins)
                scores, p = recent.predict(gp, state, idx, pool)
                scores = scores.numpy()
            check(np.isfinite(scores).all(), arm)
            if t == 20:
                snapshot = p.tolist()
            i = int(pool[scores.argmax()])
        f = client.query(i, purpose="initial" if t < 20 else "target")
        idx.append(i)
        remaining[i] = False
        labels.append(f.collision)
        margins.append(f.safety.rss_margin)
        if client.stopped:
            break
    return dict(snapshot=snapshot)


class Backend:
    """After decision 201 either freeze theta only or use the registered diagonal-corrected LongFit."""
    def __init__(self, rank=None, lazy=False):
        self.rank, self.lazy = rank, lazy
        self.fitted, self.schedule = None, []

    @torch.no_grad()
    def predict(self, model, paid, labels, w, last, ix):
        n = len(paid)
        if self.rank is None:
            ids = torch.tensor(paid)
            mean, extra = model.prior(ids)
            k = model.covariance(model.distance[:, ids[:, None], ids])[model.group]+torch.diag_embed(extra)
            state = mode(mean, k, mean.new_tensor(labels), model.initial)
            model.initial = state[0]
            return model.predict(ix, paid, state)
        # Each worker runs a single selector at a time. Restore the module default even on failure.
        previous = scaling.RANK
        try:
            if self.fitted is None or n % 100 == 0:
                self.schedule.append([n, min(self.rank, 200 if n == 201 else n)])
            scaling.RANK = self.schedule[-1][1]
            if self.fitted is None:
                self.fitted = scaling.LongFit(model, paid, False, self.lazy)
            self.fitted.update(paid, labels, w, last)
            return self.fitted.mu[:, ix], self.fitted.var[:, ix]
        finally:
            scaling.RANK = previous

    def info(self):
        return dict(rank=self.rank, effective_ranks=self.schedule, lazy=self.lazy,
                    refresh=getattr(self.fitted, "refresh", 0), diagonal=DIAGONAL if self.rank else None)


def metrics(entry, y, previous, smoke=False):
    idx = entry["indices"]
    total = int(y.sum())
    hits = y[idx].cumsum()
    events = np.flatnonzero(y[idx])+1
    goal = math.ceil(.9*total)
    q = int(events[goal-1]) if 0 < goal <= len(events) else None
    n = len(idx)
    if not smoke:
        check(n == min(len(y), max(500, q or len(y))), "Offline stopping rule")
    m = dict(total=total, q90=q, censored=int(q is None), paid=n, hits100=int(hits[min(100,n)-1]),
             auc500=float(hits[:500].mean()/total) if total else None)
    err = 0.
    if total:
        end = min(n, 500)
        err = stage.u1.discrepancy(m["auc500"], sum(end-j for j, b in enumerate(entry["labels"][:end]) if b)
                                   / (total*end))
    for name, subset in (("retained", y & previous), ("new", y & ~previous)):
        denom = int(subset.sum())
        curve = subset[idx].cumsum()
        m[name] = denom
        m["R_"+name] = (curve/denom).tolist() if denom else None
        for k in (50, 100, 500):
            if k <= n:
                m[f"{name}{k}"] = int(curve[k-1])
                m[f"R_{name}{k}"] = float(curve[k-1]/denom) if denom else None
    if "snapshot" in entry:
        test = np.ones(len(y), bool)
        test[idx[:20]] = False
        p = np.asarray(entry["snapshot"])
        m.update(nll20=float(-np.log(np.where(y[test], p, 1-p).clip(1e-15, 1)).mean()),
                 brier20=float(np.square(y[test]-p).mean()))
    entry["max_error"] = max(entry["max_error"], err)
    return m


def units():
    yield dict(cohort="activation", library="B")
    for lib in ("A", "B"):
        for (scene, ads, version), group in sorted(refs(lib).items()):
            task = dict(scene=scene, ads=ads, version=version, library=lib)
            for seed in group:
                for arm in CORE:
                    yield dict(**task, cohort="registered", seed=seed, arm=arm)
            if lib == "A":
                for rank in RANKS:
                    yield dict(**task, cohort="rank", seed=81001, arm=f"rank_{rank}", rank=rank)
                for seed in SEEDS:
                    for arm in ALL:
                        yield dict(**task, cohort=SUPPLEMENT, seed=seed, arm=arm)


def differences(left, right):
    check(left["indices"] == right["indices"], "Different prefixes")
    pairs = list(zip(left["queries"][201:], right["queries"][201:], strict=True))
    out = dict(decisions=len(pairs), disagreements=sum(a["preferred"] != b["preferred"] for a, b in pairs))
    for k in ("probability", "lq"):
        d = np.array([a[k]-b[k] for a, b in pairs])
        out[k] = dict(mae=float(abs(d).mean()), maximum=float(abs(d).max()), rmse=float(np.sqrt((d*d).mean())))
    return out


def run(job, smoke=False):
    if job["cohort"] == "activation":
        return activation(), {}
    key = tuple(job[k] for k in ("library", "scene", "ads", "version"))
    lib, scene, ads, version = key
    cases, history, prior, scale, public = prepare(*key)
    y, prev, rss = targets(*key)
    seed = job["seed"]
    original = job["cohort"] != SUPPLEMENT
    ref = refs(lib)[scene, ads, version][81001 if lib == "A" else seed]
    check(int(y.sum()) == ref["baseline"]["total"], "Regression total")
    initial = ref["initial"] if original else stage.initial_indices(len(y), 20, seed)
    budget = 24 if smoke else len(y)
    ledger, arms = {}, {}
    out = dict(protocol_id=job["cohort"], arms=arms)

    def replay(arm, backend=None, forced=None):
        if arm in EXTERNAL:
            def select(c):
                return external(c, arm, public["x"], cases, initial, history, seed, prior)
        else:
            pooled = None
            if arm == "Pooling-Only":
                pooled = stage.mc.pooled_moments(public["base"], history, public["x"], scale)

            def select(c):
                return stage.binary(c, **public, initial=initial, budget=budget, arm=arm,
                                    prior=pooled, backend=backend, forced=forced)
        entry = stage.metered(cases, y, initial, budget, select, regression=True,
                              rss=rss if arm in CONTINUOUS else None)
        ledger[arm] = entry
        arms[arm] = dict(metrics(entry, y, prev, smoke), channel=entry["channel"])
        return entry

    arm = job["arm"]
    if smoke:
        replay("Binary-Strict-GP")
        replay("HyperBO")
    elif job["cohort"] == "rank":
        replay(arm, Backend(job["rank"], True))
    else:
        exact = replay(arm, Backend(160, True) if arm == "lazy_nystrom" else None)
        if arm == stage.OURS and original:
            out["anchor"] = stage.compare_anchor(arms[arm], ref["baseline"])
            out["anchor"]["sealed_receipt"] = ref["receipts"]["manifold"]
            if lib == "A":
                # Predictions along the exact route. Forced scores are never reported as autonomous recalls.
                frozen = replay("frozen_exact", Backend(), exact["indices"])
                out["errors"] = dict(freeze=differences(exact, frozen))
                del arms["frozen_exact"]
                for rank in RANKS:
                    label = f"matched_{rank}"
                    low = replay(label, Backend(rank), exact["indices"])
                    out["errors"][label] = differences(frozen, low)
                    del arms[label]
    return out, ledger
