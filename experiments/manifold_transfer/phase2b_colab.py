"""Unified offline Phase 2B shards for colab_runner. Run from the repository root."""
import argparse
import gzip
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
from time import perf_counter
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.manifold_transfer"

import torch
torch.set_num_threads(1)

from . import stage_r_u1v2 as stage, p2_1_naturalistic as natural, p2_2_regression as rq
from .phase2b_inputs import BASES, CACHE, M, SOURCES, check, coverage, read, refs, runner, sha256_file

EXP = "rmt-win-phase2b"
MANIFEST = CACHE / EXP / "manifest.json"
OUTPUT = M / "p0_upgrade"
SMOKE = OUTPUT / "phase2b_smoke"
SUITES = dict(u1r=stage, p21=natural, p22=rq)


def lock():
    torch.set_num_threads(1)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    cal = M/"calibration_frozen.json"
    check(sha256_file(cal) == cal.with_suffix(".sha256").read_text().strip() and
          read(cal)["settings"] == dict(w0=[.5,.25,.25], share_target=[.5,.25,.25],
                                         k=4, acquisition="reducible_lq", kappa=.5), "A00 drift")


def implementation():
    paths = [Path(__file__).with_name(name+".py") for name in (
        "phase2b_colab", "phase2b_inputs", "phase2b_summary", "stage_r_u1v2", "p2_1_naturalistic",
        "p2_2_regression", "phase2a_contest", "naturalistic_gmm")]
    paths.extend(Path("testing_methods/manifold_transfer")/(name+".py") for name in (
        "u1_v2", "u2_acquisition", "matched_controls", "posterior", "scaling"))
    return runner.digest({path.name: sha256_file(path) for path in paths})


def worker(item):
    prefix, job, smoke = item
    start = perf_counter()
    out, ledger = SUITES[prefix].run(job, smoke)
    return dict(job=job, result=out, elapsed_s=perf_counter()-start), ledger


def write_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = runner.canonical(data)
    if path.name.endswith(".gz"):
        raw = gzip.compress(raw, compresslevel=4, mtime=0)
    if path.exists() and path.read_bytes() == raw:
        return
    with path.open("xb") as f:
        f.write(raw)


def emit(sid, results, out, smoke=False):
    rows, ledgers = map(list, zip(*results))
    errors = [entry["max_error"] for ledger in ledgers for entry in ledger.values()]
    errors.extend(r["result"]["max_error"] for r in rows if "max_error" in r["result"])
    data = dict(id=sid, smoke=smoke, rows=rows, query_ledger=ledgers, implementation_sha256=implementation(),
                paid_feedback_hash=runner.digest(ledgers),
                nonfinite=0, new_physical_calls=0, max_error=max(errors, default=0.), u1_v2_sha256=stage.U1_SHA)
    if not any(e["channel"] == "continuous" for ledger in ledgers for e in ledger.values()):
        data["binary_only"] = True
    if sid.startswith("u1r"):
        data.update(stage=stage.STAGE, channel="binary_only")
    runner.check_metrics(data, False)
    audit = {k: data[k] for k in ("id", "nonfinite", "new_physical_calls", "max_error")}
    audit.update(check_metrics=True, units=len(rows), elapsed_s=sum(r["elapsed_s"] for r in rows),
                 queries=sum(len(e["indices"]) for ledger in ledgers for e in ledger.values()))
    check(runner.feedback(dict(data=data, audit=audit)) == data["paid_feedback_hash"], "Digest")
    write_new(out / f"shard_{sid}.json.gz", data)
    write_new(out / "audit.json", audit)
    print(json.dumps(audit), flush=True)
    return audit


def smoke(out):
    lock()
    if any((out / key / "audit.json").exists() for key in SUITES):
        from tempfile import mkdtemp
        out = Path(mkdtemp(prefix="repeat_", dir=out))
    print(out.as_posix(), flush=True)
    # One target, one seed per suite. Only the regression unit uses a short horizon.
    examples = dict(u1r=next(j for j in stage.units() if j["scene"] in stage.LOW and j["replicate"]),
                    p21=next(j for j in natural.units() if j["cohort"] == "D3"),
                    p22=next(j for j in rq.units() if j["cohort"] == rq.SUPPLEMENT and j["ads"] == "SAC"))
    for prefix, job in examples.items():
        sid = prefix+"_smoke"
        emit(sid, [worker((prefix, job, True))], out / prefix, True)
        checked_data(read(out / prefix / f"shard_{sid}.json.gz"), prefix, sid, [job], True)


# Fixed once after the 1-thread smoke, so cloud workers rebuild the same plan without the local cache.
CALIBRATION = dict(u1r_720_calls_s=18.890382, p21_180_calls_s=4.967976, p22_48_calls_s=4.599095,
                   workers=8, startup_s=30, cloud_factor=1.35, target_minutes=15)


def cost(prefix, j):
    c = CALIBRATION
    if prefix == "u1r":
        runs = 2 + (j["cohort"] == "mismatch") + 2*j["replicate"]
        return c["u1r_720_calls_s"]/4 * runs * (1.65 if j["ads"].startswith("target_") or
                                             j["scene"] not in stage.LOW and j["cohort"] != "gmm" else 1.)
    if prefix == "p21":
        if j["cohort"] == "HDR":
            return 120
        return 20*c["p21_180_calls_s"] + (35 if j["count"] else 0)
    if j["cohort"] == "activation":
        return 1
    # The short smoke captures setup, not long-horizon cubic cost. Use the archived
    # serial 500 and 1068-query controls as anchors, with a power-law interpolation.
    lib = j["library"]
    reg = refs(lib)[j["scene"], j["ads"], j["version"]]
    paid = next(iter(reg.values()))["baseline"]["paid"]
    ratio = paid/500
    exact = 24*ratio**2.55
    name = j["arm"]
    if j["cohort"] == "registered" and name == stage.OURS and lib == "A":
        # Registered same-prefix runs use the measured A controls (lazy_nystrom_scaling.controlled).
        # Frozen updates skip optimizer steps after N=200. Low-rank refits scale near linearly here.
        exact_a = 26.60*ratio**(math.log(168.73/26.60)/math.log(1068/500))
        return 1.75*exact_a + 4*12.14*ratio**(math.log(24.71/12.14)/math.log(1068/500))
    weights = {stage.U1: 1.15, stage.OURS: 1., "Pooling-Only": .48,
               "CM-SPGP": .4, "Binary-Strict-GP": .4, "embed_only": .6}
    return c["p22_48_calls_s"] + (weights[name]*exact if name in weights else {
        "SPECTRE": 28, "Birchler": 1, "DETOUR": 6, "SDC-Scissor": 4*ratio,
        "HyperBO": 3*ratio**3, "Huang-BO-RF": 96*ratio}.get(name, 8*ratio**1.4))


def schedule(prefix):
    c = CALIBRATION
    estimates = [(cost(prefix, j)*c["cloud_factor"], j) for j in SUITES[prefix].units()]
    n = max(1, round(sum(v for v, _ in estimates)/8/(60*c["target_minutes"]-c["startup_s"])))
    bins = [([], [0.]*8) for _ in range(n)]
    for seconds, job in sorted(estimates, key=lambda pair: -pair[0]):
        jobs, lanes = min(bins, key=lambda b: (min(b[1]), sum(b[1])))
        lanes[lanes.index(min(lanes))] += seconds
        jobs.append(job)
    for i, (jobs, lanes) in enumerate(bins):
        name = f"{prefix}_{i:03d}"
        minutes = round((max(lanes)+c["startup_s"])/60, 2)
        spec = dict(id=name, command_or_module="experiments.manifold_transfer.phase2b_colab",
                    args=["run-shard", "--shard-id", name, "--out-dir", "{out}", "--workers", "8"],
                    expected_outputs=[f"shard_{name}.json.gz", "audit.json"], est_minutes=minutes)
        yield spec, jobs


def make_manifest():
    lock()
    evidence = coverage()
    shards, sizes, fingerprints = [], {}, {}
    for prefix in SUITES:
        for spec, jobs in schedule(prefix):
            shards.append(spec)
            sizes[spec["id"]] = len(jobs)
            fingerprints[spec["id"]] = runner.digest(jobs)
    manifest = dict(experiment=EXP, mount_base="history+targets", shards=shards, **evidence,
                    u1_v2_sha256=stage.U1_SHA, calibration=CALIBRATION, units_per_shard=sizes,
                    job_sha256=fingerprints, shard_counts=dict(Counter(s["id"][:3] for s in shards)),
                    estimated_total_minutes_8core=round(sum(s["est_minutes"] for s in shards), 2))
    runner.plan(manifest, "0/1")
    write_new(MANIFEST, manifest)
    print(MANIFEST.as_posix(), sha256_file(MANIFEST), manifest["shard_counts"],
          manifest["estimated_total_minutes_8core"], flush=True)


def run_shard(sid, out, workers):
    lock()
    prefix = runner.check_id(sid).split("_")[0]
    check(prefix in SUITES and workers >= 1, "Shard or worker count")
    matches = [jobs for spec, jobs in schedule(prefix) if spec["id"] == sid]
    check(len(matches) == 1, "Unknown shard")
    items = [(prefix, j, False) for j in matches[0]]
    if workers == 1:
        return emit(sid, map(worker, items), out)
    with ProcessPoolExecutor(max_workers=workers, initializer=lock,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        return emit(sid, pool.map(worker, items, chunksize=1), out)


def checked_data(data, prefix, sid, jobs, smoke=False, expected_impl_sha256=None):
    from .phase2b_summary import validate_row
    runner.check_metrics(data, False)
    rows, ledgers = data["rows"], data["query_ledger"]
    expected_impl = implementation() if expected_impl_sha256 is None else expected_impl_sha256
    check(data["implementation_sha256"] == expected_impl, "Source drift")
    check(data["smoke"] is smoke and data["id"] == sid and [r["job"] for r in rows] == jobs and
          len(rows) == len(ledgers) and data["u1_v2_sha256"] == stage.U1_SHA and
          data["paid_feedback_hash"] == runner.digest(ledgers), "Job or ledger drift")
    pure = not any(e["channel"] == "continuous" for ledger in ledgers for e in ledger.values())
    check(data.get("binary_only", False) == pure and (pure or prefix == "p22"), "Scope drift")
    peak = max(validate_row(prefix, r, l, smoke) for r, l in zip(rows, ledgers, strict=True))
    check(peak < 1e-12 and peak <= data["max_error"]+1e-15, "Independent audit drift")
    return rows, peak


def save_summary(prefix, rows, out, origin, peak, smoke=False):
    from .phase2b_summary import summarize
    report = summarize(prefix, rows, origin, peak, smoke)
    destination = out / SUITES[prefix].__name__.split(".")[-1] / "summary.json.gz"
    write_new(destination, report)
    print(destination.as_posix(), "units", len(rows), "max_error", report["max_error"], flush=True)
    return destination


def aggregate(folder, out, suite=None, code_sha256=None, expected_impl_sha256=None):
    lock()
    if expected_impl_sha256 is not None:
        check(bool(runner.HASH.fullmatch(expected_impl_sha256)), "Invalid impl sha256")
    manifest = read(MANIFEST)
    ids, specs = runner.plan(manifest, "0/1")
    evidence = coverage()
    check(all(manifest[k] == v for k, v in evidence.items()) and manifest["u1_v2_sha256"] == stage.U1_SHA,
          "Base or frozen code drift")
    status = read(folder/"progress.json")
    runner.validate_isolation(folder, EXP)
    check(status["ids"] == ids and status["manifest_sha256"] == runner.digest(manifest)
          and status["experiment"] == EXP and status["base_manifests"] == evidence["base_manifests"]
          and runner.HASH.fullmatch(status["code_bundle_sha256"]), "Unexpected pull")
    if code_sha256:
        check(status["code_bundle_sha256"] == code_sha256, "Code bundle mismatch")
    origin = {k:status[k] for k in ("experiment","manifest_sha256","code_bundle_sha256","base_manifests")}
    extra = dict(aggregator_implementation_sha256=implementation())
    if expected_impl_sha256 is not None:
        extra["shard_implementation_sha256"] = expected_impl_sha256
    if not suite:
        runner.verify_pull(folder, expected_code_sha256=code_sha256, expected_base_manifest=BASES)
    reports = []
    for prefix in ([suite] if suite else SUITES):
        rows, peak, receipts = [], 0., {}
        planned = [s for s in specs if s["id"].startswith(prefix+"_")]
        needed = {f'shard_{s["id"]}.{ext}' for s in planned for ext in ("json.gz", "done.json")}
        check(needed == {p.name for p in (folder/"shards").glob("shard_"+prefix+"_*")
                         if not p.name.endswith(".tmp")}, "Incomplete suite")
        for expected, (spec, jobs) in zip(planned, schedule(prefix), strict=True):
            sid = spec["id"]
            check(expected == spec and manifest["job_sha256"][sid] == runner.digest(jobs), sid)
            pair = runner.load_pair(folder/"shards", sid, dict(origin, shard_sha256=runner.digest(spec)))
            receipts[sid] = pair["metadata"]
            outputs = pair["outputs"]
            check(set(outputs) == set(spec["expected_outputs"]), "Shard outputs")
            runner.check_metrics(outputs, False)
            data = outputs[f"shard_{sid}.json.gz"]
            audit = outputs["audit.json"]
            check(all(audit[k] == data[k] for k in ("nonfinite","new_physical_calls","id","max_error"))
                  and audit["units"] == len(jobs) and "paid_feedback_hash" not in audit, "Audit conflict")
            part, error = checked_data(data, prefix, sid, jobs, expected_impl_sha256=expected_impl_sha256)
            rows.extend(part)
            peak = max(peak, error)
            del part, data, pair, outputs
        reports.append((prefix, rows, dict(origin, **extra, receipts=receipts), peak))
    return [save_summary(prefix, rows, out, provenance, peak) for prefix, rows, provenance, peak in reports]


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("make-manifest")
    run = sub.add_parser("run-shard")
    run.add_argument("--shard-id", required=True)
    run.add_argument("--out-dir", required=True, type=Path)
    run.add_argument("--workers", type=int, default=8)
    mini = sub.add_parser("smoke")
    mini.add_argument("--out-dir", type=Path, default=SMOKE)
    agg = sub.add_parser("aggregate")
    agg.add_argument("--shards-dir", type=Path, required=True)
    agg.add_argument("--out-root", type=Path, default=OUTPUT)
    agg.add_argument("--suite", choices=SUITES)
    agg.add_argument("--code-sha256")
    agg.add_argument("--expected-impl-sha256", default=None)
    args = parser.parse_args(argv)
    if args.action == "smoke":
        smoke(args.out_dir)
    elif args.action == "make-manifest":
        make_manifest()
    elif args.action == "run-shard":
        run_shard(args.shard_id, args.out_dir, args.workers)
    else:
        aggregate(args.shards_dir, args.out_root, args.suite, args.code_sha256, args.expected_impl_sha256)


if __name__ == "__main__":
    main()
