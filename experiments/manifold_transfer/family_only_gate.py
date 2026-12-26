"""Isolated family-only Fixed-Share replays and paired comparisons on frozen banks."""
import argparse
import json
import os
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait


def selector_io(event, args):
    if event in ("open", "os.listdir", "os.scandir") and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0])
        for name in (path, os.path.realpath(path)):
            if {"results", "natural_dataset"} & set(name.casefold().replace("\\", "/").split("/")):
                raise PermissionError("Selector cannot open private data")


if __name__ == "__mp_main__":
    sys.addaudithook(selector_io)


import numpy as np
import torch
from scipy.special import expit, softmax

from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import read_json, write_json, write_json_text
from testing_methods.common.classification import NODES, WEIGHTS, torch_moments
from testing_methods.manifold_transfer import selection
from testing_methods.manifold_transfer.posterior import Model

from . import mechanism_calibration as mc
from . import mechanism_calibration_report as report
from . import paired_reports, study_replay
from .banks import orders
from .folds import OUT, SEEDS
from .lock import CONFIG
from .receipts import replay_receipt
from .reports import report_path

ARM = "family_only_gate"
FROZEN = "frozen_init_gate"
OURS = "manifold_mismatch"
ROOT = mc.ROOT / ARM
RELEASE = OUT / "mechanism_calibration.json.gz"
METRICS = ("aurc", "r100", "uu100", "cluster100", "nll20")
TRACE = ("weights", "component_p", "probability", "center", "within", "dis", "score")
COUNTS = dict(low=215, mismatch=370, gmm=240)


def isolated(oracle, calls):
    sys.addaudithook(selector_io)
    return study_replay.batch(oracle, calls)


def source_count(sources):
    weights = np.asarray(sources["weights"], dtype=float)
    m = len(weights)
    assert m >= 1 and weights.shape == (m,) and weights.sum() > 0
    np.testing.assert_allclose(weights / weights.sum(), 1 / m, atol=1e-12, rtol=0)
    return m


def select_family_only(oracle, x, base, sources, initial, budget, cfg):
    torch.set_num_threads(1)
    assert len(initial) == 20 and cfg == CONFIG and budget > 20
    m = source_count(sources)
    model = Model(base, x, sources)
    assert model.m == m
    prior = torch.tensor([.5, .25, .25], dtype=torch.double)
    family = prior.clone()
    eta = cfg.k / min(budget, 200)
    remaining = torch.ones(len(x), dtype=torch.bool)
    paid, labels, queries = [], [], []
    for t in range(1, budget + 1):
        state = model.fit(paid, labels, warmup=20)
        ix = torch.tensor([initial[t - 1]]) if t <= 20 else remaining.nonzero().flatten()
        mean, var = model.predict(ix, paid, state)
        w = torch.cat((family[0].expand(m) / m, family[1:]))
        moments = selection.decompose(w[:, None], mean, var)
        center, within, dis = moments
        if t == 21:
            snapshot = dict(indices=ix.tolist(), probabilities=mc.predict_mix(w, mean, var).tolist())
        score = selection.acquire(cfg, t, budget, w[:, None], var, moments, model.extra[:, ix], t0=20)
        assert torch.isfinite(score).all()
        j = int(score.argmax())
        i = int(ix[j])
        assert remaining[i]
        p = torch_moments(mean[:, j], var[:, j])[0].clamp(1e-15, 1 - 1e-15)
        q = dict(query=t, index=i, hits=sum(labels), probability=float(w @ p), center=float(center[j]),
                 within=float(within[j]), dis=float(dis[j]), score=float(score[j]), weights=w.tolist(),
                 family_weights=family.tolist(), component_p=p.tolist(), component_mean=mean[:, j].tolist(),
                 component_var=var[:, j].tolist())
        f = oracle.query(i, purpose="initial" if t <= 20 else "target")
        p_hist = p[:m].mean().clamp(1e-15, 1 - 1e-15)
        p_fam = torch.stack((p_hist, p[m], p[m + 1]))
        ll = (p_fam if f.collision else 1 - p_fam).log()
        family = (1 - eta) * (family.log() + ll).softmax(0) + eta * prior
        remaining[i] = False
        paid.append(i)
        labels.append(f.collision)
        queries.append(dict(q, feedback=f.to_dict()))
    return dict(queries=queries, selected_indices=paid, snapshot=snapshot)


def audit_family_gate(entry, account, public):
    """Rebuild the entire pre-query weight path from moments and paid binary labels."""
    mc.check(entry)
    budget = public["budget"]
    assert len(public["initial"]) == 20 and entry["specification"]["arm"] == ARM
    result = study_replay.verify(entry, account, public["initial"], entry["specification"])
    qs, order = result["queries"], result["selected_indices"]
    assert len(qs) == budget and all("rss_margin" not in q["feedback"]["safety"] for q in qs)
    m = source_count(public["sources"])

    def column(k):
        return np.asarray([q[k] for q in qs])

    mean, v = column("component_mean"), column("component_var")
    assert mean.shape == v.shape == (budget, m + 2) and np.all(v >= 0)
    samples = expit(mean[..., None] + np.sqrt(2 * v.clip(1e-12))[..., None] * NODES)
    p = (samples @ WEIGHTS).clip(1e-15, 1 - 1e-15)
    y = np.array([r["feedback"]["collision"] for r in entry["query_ledger"]], bool)
    assert np.array_equal(column("hits"), y.cumsum() - y)
    probabilities = np.column_stack((p[:, :m].mean(1).clip(1e-15, 1 - 1e-15), p[:, m:]))
    prior = np.array([.5, .25, .25])
    eta = 4 / min(budget, 200)
    family = np.empty_like(probabilities)
    mass = prior
    for t, ll in enumerate(np.log(np.where(y[:, None], probabilities, 1 - probabilities))):
        family[t] = mass
        mass = (1 - eta) * softmax(np.log(mass) + ll) + eta * prior
    weights = np.column_stack((np.repeat(family[:, :1] / m, m, axis=1), family[:, 1:]))
    center = (weights * mean).sum(1)
    within = (weights * v).sum(1)
    dis = (weights * (mean - center[:, None]) ** 2).sum(1)
    residual = v.copy()
    residual[:, :m] -= np.asarray(public["sources"]["blocks"])[:, order, 0, 0].T.clip(0)
    end = min(500, budget)
    z = .5 * np.sqrt(np.maximum(0, end - np.arange(1, budget + 1)) / max(1, end - 20))
    z[:20] = 0
    score = center + z * np.sqrt((weights * residual.clip(0)).sum(1) + dis)
    expected = dict(family_weights=family, weights=weights, component_p=p, probability=(weights * p).sum(1),
                    center=center, within=within, dis=dis, score=score)
    errors = {}
    for key, values in expected.items():
        recorded = column(key)
        assert recorded.shape == values.shape
        errors[key] = float(np.max(np.abs(recorded - values)))
    assert all(e < 1e-12 for e in errors.values()), errors
    return errors


def public_inputs(task, seed):
    return dict(x=task["x"], base=task["base"], sources=task["sources"], initial=orders(task, seed)[0],
                budget=task["budget"], cfg=CONFIG)


def replay(task, selector, public, spec):
    calls = [(selector, public, False)]
    transport = study_replay.Transport(task, task["budget"], calls)
    result, = run_isolated(isolated, dict(calls=[(selector, public)]), transport)["rows"]
    account, = transport.ledgers
    return mc.LOCK | replay_receipt(spec, result, account)


def compare_identity(family, ours, reference):
    """Check selected cases and every pre-disclosure prediction in sequence."""
    a, b = family["result"], ours["result"]
    spec = family["specification"]
    assert a["selected_indices"] == b["selected_indices"], spec
    peak = 0.
    for key in TRACE:
        x, y = (np.array([q[key] for q in r["queries"]]) for r in (a, b))
        assert x.shape == y.shape
        diff = np.abs(x - y)
        err = float(diff.max())
        assert err < 1e-12, (spec, key, np.unravel_index(diff.argmax(), diff.shape), err)
        peak = max(peak, err)
    metrics = 0.
    for k in METRICS:
        x, y = family["metrics"][k], reference[k]
        if x is None or y is None:
            assert x is y, (spec, k)
            continue
        assert abs(x - y) < 1e-12, (spec, k, x, y)
        metrics = max(metrics, abs(x - y))
    return dict(exact_indices=True, max_trajectory_diff=peak, max_metric_diff=metrics)


def inventory():
    paths = sorted(ROOT.rglob("*.json.gz"))
    assert len(paths) == sum(COUNTS.values()), f"Expected 825 ledgers, found {len(paths)}"
    for cohort, count in COUNTS.items():
        assert len(list((ROOT / cohort).glob("*/*/*.json.gz"))) == count, cohort
    return paths


def statistics():
    """Read only paired ledgers and the registered strict comparator, without selectors or models."""
    cohorts = {c: [] for c in COUNTS}
    strict = mc.references("mismatch")
    identities = []
    peak = 0.
    for path in inventory():
        rel = path.relative_to(ROOT)
        cohort, scene, ads, filename = rel.parts
        seed = int(filename.removesuffix(".json.gz"))
        saved = mc.check(read_json(path))
        old = mc.check(read_json(mc.ROOT / "mechanism_isolation" / rel))
        spec = saved["identity"]
        assert spec == old["identity"] and spec["cohort"] == cohort
        assert mc.key(spec) == (scene, report.ADS[ads], seed) and seed in SEEDS
        assert saved["reference"] == old["reference"] and set(saved["arms"]) == {ARM}
        e = mc.check(saved["arms"][ARM])
        assert e["specification"] == dict(spec, arm=ARM)
        assert e["paid_feedback_hash"] == paid_feedback_hash(e["query_ledger"])
        assert set(e["errors"]) == {*TRACE, "family_weights"}
        assert all(0 <= err < 1e-12 for err in e["errors"].values())
        assert saved["max_error"] == max(e["errors"].values())
        peak = max(peak, saved["max_error"])
        methods = {"manifold": old["reference"], ARM: e["metrics"], FROZEN: old["arms"][FROZEN]["metrics"]}
        row = dict(scene=scene, ads=spec["ads"], seed=seed, methods=methods)
        if cohort == "mismatch":
            ref = strict[scene, ads][seed]
            methods["strict"] = ref["methods"]["strict"]
            row.update(library=ref["library"], removed=ref["removed"])
            single = len(ref["sources"]) == 1
            assert single == (row["library"] == "B" and row["removed"] == "learning")
            assert single == ("m1_identity" in saved)
            if single:
                identities.append(saved["m1_identity"])
        cohorts[cohort].append(row)

    gmm = cohorts["gmm"]
    positive = [r for r in gmm if r["methods"]["manifold"]["total"] > 0]
    sparse = [r for r in positive if r["methods"]["manifold"]["total"] < mc.ng.BUDGET]
    assert (len(positive), len(sparse)) == (210, 100)
    raw_mismatch = mc.mismatch_layers(cohorts["mismatch"])
    multi = [r for r in cohorts["mismatch"] if not (r["library"] == "B" and r["removed"] == "learning")]
    assert len(multi) == 56 * 5
    mismatch = {
        "mismatch": raw_mismatch["mismatch"],
        "mismatch_multi": multi,
        "mismatch_a": raw_mismatch["mismatch_a"],
        "mismatch_b_planning": raw_mismatch["mismatch_b_planning"],
        "mismatch_b_learning": raw_mismatch["mismatch_b_learning"],
    }
    layers = dict(low=cohorts["low"], **mismatch, all=gmm, positive=positive, sparse=sparse)

    def contrasts(left, right):
        return {name: {k: report.compare(rows, left, right, k) for k in METRICS}
                for name, rows in layers.items()}

    vs_strict = {}
    for name, rows in mismatch.items():
        group = vs_strict[name] = {}
        for arm in ("manifold", ARM, FROZEN):
            s = group[arm] = report.compare(rows, arm, "strict")
            s["loss_rate"] = s["wtl"][2] / s["tasks"]
    identity = dict(trajectories=len(identities), exact_indices=sum(i["exact_indices"] for i in identities),
                    original=sum(i["origin"] == "original" for i in identities),
                    replay=sum(i["origin"] == "replay" for i in identities),
                    max_trajectory_diff=max(i["max_trajectory_diff"] for i in identities),
                    max_metric_diff=max(i["max_metric_diff"] for i in identities))
    assert identity["exact_indices"] == identity["trajectories"] == 90
    assert identity["original"] + identity["replay"] == 90
    assert all(0 <= i[k] < 1e-12 for i in identities for k in ("max_metric_diff", "max_trajectory_diff"))
    return dict(**mc.LOCK, trajectories=sum(COUNTS.values()), bootstrap=dict(draws=10000, seed=202, unit="ADS"),
                ours_minus_family=contrasts("manifold", ARM), family_minus_frozen=contrasts(ARM, FROZEN),
                ours_minus_frozen=contrasts("manifold", FROZEN),
                vs_strict=vs_strict, m1_identity=identity, max_error=peak)


def check_json(data):
    report.safe(json.dumps(data, ensure_ascii=False, allow_nan=False))


def verify_m1_identity(task, seed, saved, account):
    """Check Ours against the frozen task measurements before comparing both selectors."""
    ref = mc.references("mismatch")[task["scene"], task["ads"]][seed]
    assert len(task["sources"]["weights"]) == len(ref["sources"]) == 1
    assert ref["library"] == "B" and ref["removed"] == "learning"
    assert ref["initial"] == orders(task, seed)[0]
    path = paired_reports.receipt(ref, OURS)
    if "ours_replay" in saved:
        ours = mc.check(saved["ours_replay"])
        assert ours["specification"] == dict(saved["identity"], arm=OURS, origin="replay")
        origin = "replay"
    else:
        ours = read_json(path)
        assert ours["paid_feedback_hash"] == ref["paid_feedback_hash"][OURS]
        assert mc.reference_metrics(task, seed, "mismatch") == saved["reference"]
        origin = "original"
    result = study_replay.verify(ours, account, ref["initial"], ours["specification"])
    trace = np.array([q["weights"] for q in result["queries"]])
    archived = np.array(ref["weights"][OURS])
    assert trace.shape == archived.shape == (task["budget"], 3)
    assert np.max(np.abs(trace - archived)) < 1e-12, saved["identity"]
    values = mc.metrics(task, seed, result)
    for key in METRICS:
        expected = ref["methods"][OURS]["nll" if key == "nll20" else key]
        for v in (expected, saved["reference"][key]):
            assert values[key] == v or abs(values[key] - v) < 1e-12, (saved["identity"], key)
    diff = compare_identity(saved["arms"][ARM], ours, values)
    return dict(diff, origin=origin)


def trajectory(task, seed, cohort, *, read_only=False):
    path = mc.seed_path(task, seed, ARM, cohort)
    old = mc.check(read_json(mc.seed_path(task, seed, "mechanism_isolation", cohort)))
    identity = dict(mc.identity(task, seed), cohort=cohort)
    assert identity == old["identity"]
    spec = dict(identity, arm=ARM)
    public = public_inputs(task, seed)
    single = cohort == "mismatch" and source_count(task["sources"]) == 1
    account, = study_replay.Transport(task, task["budget"], [(None, None, False)]).ledgers
    creating = not path.exists()
    if creating:
        assert not read_only, path
        entry = replay(task, select_family_only, public, spec)
        entry["errors"] = audit_family_gate(entry, account, public)
        entry["metrics"] = mc.metrics(task, seed, entry["result"])
        saved = dict(**mc.LOCK, identity=identity, reference=old["reference"], arms={ARM: entry},
                     max_error=max(entry["errors"].values()))
        if single:
            ref = mc.references(cohort)[task["scene"], task["ads"]][seed]
            if not paired_reports.receipt(ref, OURS).exists():
                # A separate closed selector and ledger, never written to the archive path.
                selector, args, rss = study_replay.inputs(task, OURS, public["initial"], task["budget"], seed)
                assert not rss
                saved["ours_replay"] = replay(task, selector, args, dict(identity, arm=OURS, origin="replay"))
            saved["m1_identity"] = verify_m1_identity(task, seed, saved, account)
        check_json(saved)
        write_json(path, saved)
    else:
        saved = mc.check(read_json(path))
        assert saved["identity"] == identity and saved["reference"] == old["reference"]
        assert set(saved["arms"]) == {ARM}
        entry = saved["arms"][ARM]
        assert entry["specification"] == spec
        assert audit_family_gate(entry, account, public) == entry["errors"]
        assert saved["max_error"] == max(entry["errors"].values()) < 1e-12
        assert entry["metrics"] == mc.metrics(task, seed, entry["result"])
        assert single == ("m1_identity" in saved)
        if single:
            assert saved["m1_identity"] == verify_m1_identity(task, seed, saved, account)
        check_json(saved)
    return saved["max_error"], saved.get("m1_identity")


def smoke():
    low = next(mc.cohort_tasks("low"))
    multi = next(t for t in mc.cohort_tasks("mismatch") if source_count(t["sources"]) > 1)
    single = next(t for t in mc.expansion_ablations.expansion() if "removed" in t and source_count(t["sources"]) == 1)
    gmm = next(mc.cohort_tasks("gmm"))
    for cohort, task in (("low", low), ("mismatch", single), ("mismatch", multi), ("gmm", gmm)):
        error, identity = trajectory(task, 11, cohort)
        assert error < 1e-12 and (identity is not None) == (task is single)
        print(cohort, task["scene"], report.ADS[task["ads"]], "M", source_count(task["sources"]),
              "max error", error, identity or "", flush=True)


def jobs():
    for cohort in mc.COHORTS:
        for task in mc.cohort_tasks(cohort):
            for seed in SEEDS:
                yield task, seed, cohort


def run(workers):
    # Limit outstanding work so that a failed equivalence check stops scheduling immediately.
    pending = set()
    stream = jobs()
    count, exact, peak = 0, 0, 0.
    with ThreadPoolExecutor(workers) as pool:
        for _ in range(workers):
            pending.add(pool.submit(trajectory, *next(stream)))
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for job in done:
                error, identity = job.result()
                count += 1
                peak = max(peak, error)
                exact += int(identity is not None)
                if count % 25 == 0:
                    print("Audited", count, "max error", peak, "M=1", exact, flush=True)
            for _ in done:
                args = next(stream, None)
                if args is not None:
                    pending.add(pool.submit(trajectory, *args))
    assert count == 825 and exact == 90 and peak < 1e-12
    inventory()


def collect():
    inventory()
    previous = mc.check(read_json(RELEASE))
    base = {k: v for k, v in previous.items() if k != ARM}
    assert base["arms"] == list(mc.ARMS)
    peak = 0.
    for n, args in enumerate(jobs(), 1):
        error, _ = trajectory(*args, read_only=True)
        peak = max(peak, error)
        if n % 100 == 0:
            print("Re-audited", n, "max error", peak, flush=True)
    family = statistics()
    assert family["max_error"] == peak and mc.ng.check_lock() == CONFIG
    updated = dict(base, family_only_gate=family)
    check_json(updated)
    text = report.markdown(updated)
    assert {k: v for k, v in read_json(RELEASE).items() if k != ARM} == base
    assert all(updated[k] == v for k, v in base.items())
    assert set(updated) == set(base) | {ARM}
    if previous != updated:
        write_json(RELEASE, updated)
    assert read_json(RELEASE) == updated
    md = report_path("mechanism_calibration")
    write_json_text(md, text)
    assert md.read_text(encoding="utf-8") == report.markdown(updated)
    print("Trajectories", family["trajectories"], "max error", peak, "M=1", family["m1_identity"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke")
    commands.add_parser("run").add_argument("--workers", type=int, default=14)
    commands.add_parser("report")
    args = parser.parse_args()
    assert sys.dont_write_bytecode and os.environ.get("PYTHONDONTWRITEBYTECODE") == "1"
    initialize_worker()
    assert mc.ng.check_lock() == CONFIG
    if args.command == "smoke":
        smoke()
    elif args.command == "run":
        run(args.workers)
    else:
        collect()
    assert mc.ng.check_lock() == CONFIG


if __name__ == "__main__":
    main()
