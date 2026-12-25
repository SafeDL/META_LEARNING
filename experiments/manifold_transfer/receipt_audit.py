"""Verify original comparison evidence without running selectors or substituting repeat measurements."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.protocol import ROOT
from experiments.storage import read_json, sha256_file

from . import expansion_report as tables
from . import platform_b_expand as physical
from . import summarize_all as summary
from .banks import controls
from .evaluate import RECENT
from .folds import BANKS, OUT
from .ledger import costs
from .report import ADS_NAMES

GP = {"gp50": "target_only_unfrozen_50", "pooled": "standardized_pooled_gp"}


def original_paths(row, mode):
    """Original artifact names are used only for provenance, never as a replay destination."""
    key = Path(row["scene"]) / row["ads"] / f"seed_{row['seed']}"
    release = Path("results/unified_ablation")
    directory = ROOT / release / "comparative_evaluation/highway/paid" / mode / key
    for arm, stem in GP.items():
        yield arm, directory / (stem + ".json.gz"), True
    stem = "rgpe_mean" if mode == "discovery" else "rgpe_prediction"
    yield "rgpe_mean", release / "rgpe/highway/paid" / key / (stem + ".json.gz"), False


def crosscheck(rows, files):
    """Match discovery receipts independently recorded by the exposure study and GP cost audit."""
    evidence = read_json(OUT / "naturalistic_exposure.json.gz")
    assert evidence["calibration"] == physical.FROZEN
    exposure = {(r["ads"], r["scene"], r["seed"]): r for r in evidence["rows"] if r["library"] == "A"}
    audit = Path("results/low_rate/audit")
    index = read_json(audit / "index.json")
    receipts = {}
    for name, digest in index["artifacts"].items():
        if name.startswith("highway/"):
            assert sha256_file(audit / name) == digest
            receipts.update(read_json(audit / name)["receipts"])
    fixed = defaultdict(list)
    seen = set()
    for row in rows:
        if row["library"] != "A":
            continue
        key = ADS_NAMES[row["ads"]], row["scene"], row["seed"]
        other = exposure[key]
        assert key not in seen
        seen.add(key)
        assert all(row[k] == other[k] for k in ("digest", "initial", "budget"))
        for mode in ("discovery", "prediction"):
            for arm, path, separate in original_paths(row, mode):
                if mode == "discovery":
                    assert files[str(path)] == other["receipts"][arm]
                    assert row["methods"][arm]["aurc"] == other["methods"][arm]["aurc"]
                if separate:
                    entry = receipts[path.relative_to(ROOT).as_posix()]
                    assert entry["sha256"] == files[str(path)]
                    assert entry["ledger_sha256"] == files[str(ledger_path(path))]
                    if mode == "prediction":
                        fixed[arm].append(entry)
    assert seen == exposure.keys() and len(seen) == 240
    measured = summary.fixed_costs()["原固定预测 A"]
    for arm in GP:
        records, stats = fixed[arm], measured[arm]
        assert len(records) == stats["runs"] == len(seen)
        actual = [
            sum(r["equivalent_simulated_s"] for r in records),
            mean(r["paid_physical_wall_s"] for r in records),
            mean(r["selector_wall_s"] for r in records),
            mean(r["query_selection_adaptation_s"] for r in records),
            max(r["peak_cpu_bytes"] for r in records) / 2**20,
            max(r["peak_cuda_bytes"] for r in records) / 2**20,
        ]
        expected = [stats[k] for k in ("equivalent_s", "execution_s", "wall_s")]
        expected.extend([stats["selection_s"] + stats["adaptation_s"], stats["cpu_mb"], stats["gpu_mb"]])
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    print("Matched 720 discovery references and 960 GP run/ledger digest pairs.", flush=True)


def ledger_path(path):
    return path.with_name(path.name.removesuffix(".json.gz") + "_ledger.json.gz")


def coverage(rows, available):
    """Match full-file hashes. The separate exposure arm stores a feedback hash instead."""
    verified, absent = Counter(), Counter()
    for row in rows:
        for arm, digest in row["receipts"].items():
            if arm != "exposure":
                counts = verified if digest in available else absent
                counts[arm] += 1
    return verified, absent


def trajectory_audit(available):
    """Some active trajectories were registered only in follow-up studies, outside inputs.json.gz."""
    folders = ("A", "B", "strict_A", *RECENT, "regression", "regression_recent",
               "regression_scaling", "lazy_nystrom_scaling", "metadrive_regression")
    for folder in folders:
        available.update(sha256_file(p) for p in (OUT / "paid" / folder).rglob("*.json.gz"))
    for row in read_json(OUT / "regression_recent.json.gz")["rows"]:
        for path in map(Path, row["receipts"]):
            if path.is_file():
                available.add(sha256_file(path))

    gaps = {}
    for name, expected in (
        ("naturalistic_exposure", {"rows": 370}),
        ("lazy_nystrom_scaling", {"rows": 18, "controlled": 3}),
        ("metadrive_regression", {"rows": 90, "controlled": 3}),
    ):
        study = read_json(OUT / (name + ".json.gz"))
        assert study["calibration"] == physical.FROZEN
        for group, size in expected.items():
            rows = study[group]
            assert len(rows) == size
            assert all(r["receipts"].keys() == r["methods"].keys() for r in rows)
            found, missing = coverage(rows, available)
            assert found["manifold"] + missing["manifold"] == size
            print(name, group, "original trajectories", sum(found.values()), "Ours", found["manifold"],
                  "of", size, "missing by method", dict(missing), flush=True)
            if missing:
                gaps[name, group] = sum(missing.values())
    return gaps


def audit():
    manifest = read_json(OUT / "inputs.json.gz")
    assert manifest["calibration"] == physical.FROZEN
    files = manifest["files"]
    rows = tables.source("evaluation.json.gz")["rows"]
    crosscheck(rows, files)
    ext = OUT / "platform_b_expansion.json.gz"
    assert sha256_file(ext) == summary.SOURCES[ext.name]
    available = set()
    for filename, digest in read_json(ext)["receipts"].items():
        assert sha256_file(physical.OUT / filename) == digest, filename
        available.add(digest)

    missing, checked = Counter(), Counter()
    stats = defaultdict(lambda: defaultdict(list))
    durations = {}
    for r in rows:
        lib = r["library"]
        if lib not in ("A", "B"):
            continue
        task = dict(r)
        if lib == "B":
            task["root"] = next(b for b in BANKS if b.name == r["scene"])
            path = task["root"] / "target/trials.json.gz"
        else:
            path = OUT / "measurements" / (r["digest"] + ".json.gz")
        if path not in durations:
            assert sha256_file(path) == files[str(path)]
            records = read_json(path)
            if lib == "A":
                records = {r["ads"]: records}
            durations[path] = {a: np.asarray([m["seconds"] for m in bank]) for a, bank in records.items()}
        seconds = durations[path][r["ads"]]
        for mode in ("discovery", "prediction"):
            paths = list(controls(task, r["seed"], mode))
            if lib == "A":
                paths.extend(original_paths(r, mode))
            for arm, path, separate in paths:
                name = tables.REMAP.get(arm, arm)
                artifacts = [path, ledger_path(path)] if separate else [path]
                for p in artifacts:
                    digest = files[str(p)]
                    if not p.is_file():
                        missing[lib, name, mode] += 1
                    else:
                        assert sha256_file(p) == digest, p
                        available.add(digest)
                        checked[lib] += 1
                if mode == "prediction" and path.is_file():
                    result = read_json(path)["result"]
                    idx = result["selected_indices"]
                    assert idx[:20] == r["initial"]
                    metrics, _ = costs(result, seconds)
                    stats[lib][name].append(dict(metrics, paid=len(idx)))
    for stage, published in summary.fixed_costs().items():
        lib = stage[-1]
        actual = summary.resource_stats(stats[lib])
        assert actual.keys() <= published.keys()
        for arm, data in published.items():
            if not missing[lib, arm, "prediction"]:
                assert actual[arm] == data, (stage, arm)
    print("Original control files checked", dict(checked), "missing", dict(missing), flush=True)
    gaps = trajectory_audit(available)
    if missing or gaps:
        raise FileNotFoundError(
            f"{sum(missing.values())} original comparison files unavailable in inputs.json.gz. "
            f"Missing trajectories by study (overlapping counts): {gaps}"
        )


if __name__ == "__main__":
    try:
        audit()
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
