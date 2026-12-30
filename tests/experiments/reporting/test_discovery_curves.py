"""Cross-check Fig. 5 against the Fig. 4 cohort and official paired estimates."""
import csv
from collections import Counter, defaultdict

import numpy as np

from experiments.low_rate.paired import effect
from experiments.manifold_transfer.report import ADS_NAMES
from experiments.plotting.manuscript import AUDITS_DIR
from experiments.plotting.manuscript.discovery_data import (
    CHECKPOINTS,
    STATISTICS,
    discovery_data,
)
from experiments.plotting.manuscript.discovery_traces import ARMS, COSTS, TRACE_PATH
from experiments.plotting.manuscript.theme import _find_forbidden_hits
from experiments.storage import read_json


def test_discovery_evidence():
    tasks = read_json(AUDITS_DIR / "closed_loop_evaluation_tasks_data.json")["tasks"]
    cohort = {(t["ads"], t["scene"]): t for t in tasks}
    traces = read_json(TRACE_PATH)
    assert Counter((r["ads"], r["scene"]) for r in traces) == {key: 5 for key in cohort}
    sources = Counter()
    for row in traces:
        task = cohort[row["ads"], row["scene"]]
        for k in ("C_tot", "truth_sha256", "platform"):
            assert task[k] == row[k]
        methods = row["methods"]
        assert set(methods) == set(ARMS)
        assert len({v["collisions"][:20] for v in methods.values()}) == 1
        for arm, trace in methods.items():
            sources[trace["source"]] += 1
            assert len(trace["collisions"]) == task["T"]
            if trace["source"] == "archived counts":
                assert (arm, task["platform"]) == ("pooled", "HighwayEnv")
            if trace["source"] == "replay":
                idx = trace["indices"]
                assert len(set(idx)) == len(idx) == task["T"]
                assert 0 <= min(idx) <= max(idx) < task["pool_size"]
    assert sources == {"receipt": 1060, "replay": 920, "archived counts": 240}


def test_discovery_statistics():
    data = read_json(STATISTICS)
    assert data == discovery_data()
    assert _find_forbidden_hits(STATISTICS.read_text("utf-8")) == []
    for platform, budget in (("HighwayEnv", 200), ("MetaDrive", 180)):
        curves = data["curves"][platform]["methods"]
        for series in curves.values():
            recall = series["recall"]
            assert len(recall) == budget + 1 and recall[0] == 0 and recall[-1] <= 1
            assert np.all(np.diff(recall) >= 0)
            assert recall[:21] == curves["random"]["recall"][:21]
            np.testing.assert_allclose(np.mean(recall[21:]), series["aurc"], rtol=0, atol=1e-12)
    with CHECKPOINTS.open(encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 90
    both = {r["method"]: float(r["mean_hits"]) for r in rows
            if r["cohort"] == "Both platforms" and r["tests"] == "100"}
    assert both == {k: round(v["hits100"], 8) for k, v in data["benchmark"].items() if k != "Static prior"}
    assert not any(r["cohort"] != "HighwayEnv" and int(r["tests"]) > 180 for r in rows)
    for key, expected in (("all", [2.03, 2.93, 3.42, 4.42, 5.75, 5.82]),
                          ("sparse", [2.65, 3.63, 5.59, 5.38, 6.70, 7.66])):
        assert [round(g[key]["estimate"], 2) for g in data["aurc_gain_pp"]] == expected


def test_equal_time_uses_original_window():
    """Read hits at the original stopping counts, then bootstrap whole ADS blocks."""
    traces = read_json(TRACE_PATH)
    names = {v: k for k, v in ADS_NAMES.items()}
    for cost, summary in zip(COSTS, read_json(STATISTICS)["equal_time_hits"], strict=True):
        tasks = defaultdict(list)
        for row in traces:
            ours, ref = (row["methods"][key] for key in ("manifold", "hyperbo"))
            a, b = (s["collisions"][:s["completed"][cost]].count("1") for s in (ours, ref))
            tasks[names[row["ads"]], row["scene"]].append(a - b)
        blocks = defaultdict(list)
        for (ads, _), delta in tasks.items():
            blocks[ads].append(np.mean(delta))
        out = effect([(np.mean(blocks[k]), 1) for k in sorted(blocks)])
        assert cost == summary["cost"]
        np.testing.assert_allclose([out["estimate"], *out["interval"]],
                                   [summary[k] for k in ("estimate", "ci_lo", "ci_hi")], atol=1e-12, rtol=0)


def test_published_discovery_readouts():
    from experiments.storage import sha256_file

    data = read_json(STATISTICS)
    published = read_json(AUDITS_DIR / "discovery_and_efficiency_data.json")
    assert published["statistics_sha256"] == sha256_file(STATISTICS)
    for field in ("curves", "aurc_gain_pp", "equal_time_hits", "sources", "traces_sha256"):
        assert published[field] == data[field]
    for name, budget in (("HighwayEnv", 200), ("MetaDrive", 180)):
        assert published["readout_tests"][name] == [20, 50, 100, 150, budget]
        actual = {v["method"]: v["hits"] for v in published["curves"][name]["methods"].values()}
        for row in data["checkpoints"]:
            if row["cohort"] == name:
                np.testing.assert_allclose(actual[row["method"]][row["tests"]], row["mean_hits"],
                                           atol=1e-12, rtol=0)
