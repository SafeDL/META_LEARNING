"""Independent file, cohort, bootstrap and paired endpoint audit after replay."""

import gzip
import json
import math
import re
from collections import defaultdict
from statistics import mean

import numpy as np

from experiments.manifold_transfer.reports import report_path
from experiments.parallel import initialize_worker
from experiments.resume import paid_feedback_hash
from experiments.storage import read_json

from .evaluate import frozen
from .folds import OUT, SEEDS
from .robustness_reports import ANCHOR, FORBIDDEN

SIZES = dict(
    regression_scaling=(18, 3, 66),
    naturalistic_exposure=(370, 20, 215),
    noise_robustness=(215, 17, 4515),
    high_dim_stress=(130, 8, 1820),
)


def validate(obj):
    if isinstance(obj, dict):
        assert obj.get("new_physical_calls", 0) == 0
        for v in obj.values():
            validate(v)
    elif isinstance(obj, list):
        for v in obj:
            validate(v)
    elif isinstance(obj, float):
        assert math.isfinite(obj)


def check_pair(rows, pair, key, summary):
    a, b = pair.split(" vs ")
    tasks = defaultdict(list)
    for r in rows:
        x, y = [r["methods"].get(method, {}).get(key) for method in (a, b)]
        if x is not None and y is not None:
            tasks[r["ads"], r["scene"], r["version"]].append((x, y, x - y))
    assert (
        len(tasks) == summary["tasks"]
        and sum(map(len, tasks.values())) == summary["pairs"]
    )
    cells = defaultdict(list)
    errors = []
    for task, values in sorted(tasks.items()):
        v = [mean(col) for col in zip(*values)]
        errors.append(abs(v[2] - summary["deltas"]["/".join(filter(None, task))]))
        cells[task[:2]].append(v)
    blocks = defaultdict(list)
    for (ads, _), v in cells.items():
        blocks[ads].append([mean(col) for col in zip(*v)])
    z = np.array([[mean(col) for col in zip(*v)] for v in blocks.values()], dtype=float)
    assert len(z) == summary["n_ads"]
    errors.extend(
        abs(mean(col) - summary[k])
        for col, k in zip(z.T, ("ours", "reference", "estimate"))
    )
    if len(z) > 1:
        draws = np.random.default_rng(202).choice(z[:, 2], size=(10000, len(z)))
        errors.extend(
            abs(np.quantile(draws.mean(1), [0.025, 0.975]) - summary["interval"])
        )
    return max(errors)


def statistics(name):
    """Recompute contrasts and intervals from complete task-level records."""
    n, blocks, _ = SIZES[name]
    md = report_path(name).read_text(encoding="utf8")
    raw = gzip.decompress((OUT / (name + ".json.gz")).read_bytes()).decode()
    assert all(token not in md and token not in raw for token in FORBIDDEN)
    assert not re.search(r"(?<![a-z])(?:nan|[+-]?inf(?:inity)?)(?![a-z])", md, re.I)
    data = json.loads(raw)
    validate(data)
    rows = data["rows"]
    assert data["calibration"] == frozen()[0] == ANCHOR and data["nonfinite"] == 0
    assert len(rows) == n and len({r["ads"] for r in rows}) == blocks
    cohorts = defaultdict(list)
    for r in rows:
        cohorts[r["ads"], r["scene"], r["version"]].append(r["seed"])
        assert len(r["initial"]) == 20
    assert all(sorted(v) == ([81001] if n == 18 else SEEDS) for v in cohorts.values())
    if n != 18:
        b = [r for r in rows if r["library"] == "B"]
        assert len(b) == 130 and len(set(r["ads"] for r in b)) == 8
    err = data["max_error"]
    for label, group in data["groups"].items():
        sub = rows
        if label == "受控串行计时":
            sub = data["controlled"]
        elif label.startswith("有新增"):
            sub = [r for r in rows if r["methods"]["manifold"]["new"]]
        elif "43 项" in label and n == 370:
            sub = [r for r in rows if r["low"]]
        elif "平台 A" in label:
            sub = [r for r in rows if r["library"] == "A"]
        elif "平台 B8" in label:
            sub = [r for r in rows if r["library"] == "B"]
        for pair, stats in group.items():
            for key, v in stats.items():
                err = max(err, check_pair(sub, pair, key, v))
    assert err < 1e-12, err
    return err


def audit(name):
    n, blocks, runs = SIZES[name]
    err = statistics(name)
    paths = list((OUT / "paid" / name).rglob("*.json.gz"))
    assert len(paths) == runs, (name, len(paths), runs)
    count = 0
    for path in paths:
        receipt = read_json(path)
        ledger = receipt["query_ledger"]
        result = receipt["result"]
        assert (
            receipt["new_physical_calls"] == 0
            and paid_feedback_hash(ledger) == receipt["paid_feedback_hash"]
        )
        assert len(set(result["selected_indices"])) == len(ledger)
        assert result["selected_indices"][:20] == receipt["specification"]["initial"]
        for t, (r, q, i) in enumerate(
            zip(ledger, result["queries"], result["selected_indices"], strict=True), 1
        ):
            assert r["call"] == t == q["query"] and r["index"] == q["index"] == i
            assert r["feedback"] == q["feedback"] and r["status"] == "complete"
            assert r["purpose"] == ("initial" if t <= 20 else "target")
        count += len(ledger)
    print(
        name,
        dict(
            pairs=n,
            blocks=blocks,
            runs=runs,
            paid=count,
            coords=0,
            nonfinite=0,
            max_phys_calls=0,
            max_err=float(err),
        ),
        flush=True,
    )


if __name__ == "__main__":
    initialize_worker()
    print(frozen()[0], flush=True)
    missing = {}
    for experiment, (_, _, expected) in SIZES.items():
        found = sum(1 for _ in (OUT / "paid" / experiment).rglob("*.json.gz"))
        if found == expected:
            audit(experiment)
        else:
            missing[experiment] = (found, expected)
            print(experiment, "statistics only, max error", statistics(experiment), flush=True)
    if missing:
        raise SystemExit(f"Incomplete original receipts (found, expected): {missing}")
    assert sorted(p.name for p in OUT.glob("*.txt")) == ["decision_summary.txt"]
