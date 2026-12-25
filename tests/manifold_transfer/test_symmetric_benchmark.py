"""Gates and evidence isolation for the new independent panels."""

from itertools import product

import numpy as np
import pytest

from experiments.manifold_transfer import symmetric_benchmark as bench
from experiments.manifold_transfer import symmetric_benchmark_admission as gate
from experiments.manifold_transfer.standard_benchmark import margins_error
from experiments.storage import read_json, sha256_file, write_json


def test_admission_panels_read_only_their_own_records(tmp_path):
    from experiments.manifold_transfer.standard_benchmark_collect import execute

    for stage, single, rss in (("empty", False, None), ("evaluation", True, 0.5)):
        mode = "single" if single else "native"
        for root, collision in (("standard", False), ("symmetric", True)):
            path = tmp_path / root / mode / stage / "LVD/base/ads/000000.json.gz"
            write_json(path, dict(registration=root, row=[1], ads="ads", collision=collision,
                                  background_contact=False, offroad=False, seconds=1, wall_s=0.1,
                                  trace=[{}], error=0, rss=rss))
        for root, collision in (("standard", False), ("symmetric", True)):
            job = (root, "LVD", "base", "ads", stage, 0, [1], None, single)
            summary = execute(job, root=tmp_path / root)
            assert summary["collision"] is collision
            assert ("quality" in summary) == (stage == "evaluation")
            with pytest.raises(AssertionError):
                execute(("other", *job[1:]), root=tmp_path / root)


@pytest.mark.parametrize("lib,h,t,total", [
    ("B", 3, 3, 24), ("B", 3, 2, 16), ("B", 2, 2, 16), ("A", 8, 8, 24), ("A", 6, 6, 18)])
def test_complete_rectangles(lib, h, t, total):
    sources = next(gate.rosters(lib, h, True))
    targets = next(gate.rosters(lib, t, False))
    cells = list(product(gate.names(targets), bench.SCENES[lib]))
    assert gate.rectangle(lib, sources, targets, cells) == total
    for broken in (cells[1:], cells[1:] + [cells[1]]):
        with pytest.raises(ValueError):
            gate.rectangle(lib, sources, targets, broken)
    for k in sources:
        with pytest.raises(ValueError):
            gate.rectangle(lib, dict(sources, **{k: sources[k][1:]}), targets, cells)


def synthetic(lib):
    names = sorted(set(gate.names(bench.HISTORY[lib]) + gate.names(bench.CANDIDATES[lib])))
    return {s: {level: {a: dict(empty_ok=True, stage="screen", n=150, hits=3,
                                 mask=[0, 1, i+2], background=0) for i, a in enumerate(names)}
                for level in bench.LEVELS} for s in bench.SCENES[lib]}


def test_lvd_sets_and_search_fallback():
    panel = synthetic("A")
    assert gate.decision("A", dict(screen=panel))["selected"]["cells"] == 24
    for rows in panel["Cut-In"].values():
        rows["target_beam"]["hits"] = 2
    assert gate.decision("A", dict(screen=panel))["selected"]["cells"] == 18
    for rows in panel["LVD"].values():
        for name in gate.names(bench.HISTORY["A"]):
            rows[name]["mask"] = [1, 4, 5]
    assert gate.decision("A", dict(screen=panel))["selected"] is None


def test_roundabout_fallback_condition_and_symmetry():
    panel = synthetic("B")
    assert gate.decision("B", dict(screen=panel))["selected"]["cells"] == 24
    for rows in panel["Roundabout"].values():
        for a in bench.CANDIDATES["B"]["learning"]:
            rows[a]["hits"] = 34
    assert gate.decision("B", dict(screen=panel))["retry"]
    single = {"Roundabout": synthetic("B")["Roundabout"]}
    assert gate.decision("B", dict(screen=panel, single=single))["selected"]["single"]
    for rows in panel["SCP"].values():
        for a in bench.HISTORY["B"]["learning"]:
            rows[a]["mask"] = [2, 3, 6]
    assert gate.decision("B", dict(screen=panel))["selected"] is None


def test_new_designs_and_sealed_native_separation():
    if not bench.REG.exists():
        pytest.skip("New designs have not been registered")
    from experiments.manifold_transfer.symmetric_benchmark_geometry import GEOMETRY
    from experiments.manifold_transfer.symmetric_benchmark_report import separation
    reg, prior = bench.effective_registration(), read_json(bench.first.REG)
    assert reg["geometry"] == sha256_file(GEOMETRY)
    assert all(not x["shared_with_previous"] and not x["shared_across_splits"]
               for x in separation(reg).values())
    assert reg["original_stop"] == sha256_file(bench.first.AUDIT)
    assert reg["observations"] == sha256_file(bench.OBS)
    assert bench.disjoint(*reg["recordings"]["rounD"]) == 24
    for scene, spec in reg["designs"].items():
        old = bench.old_keys(scene, prior)
        keys = []
        for i, level in enumerate(bench.LEVELS):
            plan = spec["levels"][level]
            assert plan["strata"] == bench.strata(scene, i)
            for part, count in (("screen", 150), ("history", 600), ("evaluation", 1000)):
                assert len(plan[part]) == count
                keys.extend(bench.identity(scene, row) for row in plan[part])
        assert None not in keys and bench.disjoint(old, keys) == spec["old_count"] + 5250
        if scene == "Roundabout":
            assert bench.disjoint([key[:5] for key in old], [key[:5] for key in keys]) == len(old)+5250


def test_density_and_margin():
    rng = np.random.default_rng(202)
    records = np.repeat(np.arange(24), 18)
    split = np.choose(np.minimum(records % 5, 2), [2, 1, 0])
    data = np.column_stack((records, split, rng.random((len(records), 4))))
    pool = rng.random((120, 6))
    bounds = np.array([[0., 1.]]*6)
    w, stats = bench.exposure("Roundabout", pool, bounds, {"Roundabout": data})
    assert 0 < stats["ess"] <= 120 and abs(1/(w@w)-stats["ess"]) < 1e-12
    for i in range(3):
        bounds[2] = bench.strata("Cut-Out", i)[0][2]
        pool[:, 2] = rng.uniform(*bounds[2], len(pool))
        source = {"Cut-Out": data[:, :5]}
        w, stats = bench.exposure("Cut-Out", pool[:, :4], bounds[:4], source)
        assert stats["uniform_obstacle_density"] == 1/np.ptp(bounds[2])
        pool[:, 2] = bounds[2, 0]
        other, _ = bench.exposure("Cut-Out", pool[:, :4], bounds[:4], source)
        np.testing.assert_array_equal(w, other)
    assert margins_error(.1, .1+2e-15) < 1e-12
    with pytest.raises(ValueError):
        margins_error(0., 1e-12)


def test_admission_and_paid_isolation():
    if not bench.AUDIT.exists():
        pytest.skip("Native screening has not started")
    audit = read_json(bench.AUDIT)
    assert audit["method_scores_read"] == 0 and audit["max_error"] < 1e-12
    for lib, stored in audit["decisions"].items():
        assert gate.decision(lib, audit) == stored
        selected = stored["selected"]
        if selected:
            assert all(len(v) >= 2 for v in selected["sources"].values())
            assert not set(gate.names(selected["sources"])) & set(gate.names(selected["targets"]))
    path = bench.ROOT.parent / "standard_benchmark.json.gz"
    if path.exists():
        report = read_json(path)
        assert report["new_physical_calls"] == 0 and report["max_error"] < 1e-12


def test_gate_does_not_open_scores_or_paid_files(monkeypatch):
    import builtins
    from pathlib import Path

    audit = dict(screen=synthetic("B"))

    def forbidden(*args, **kwargs):
        pytest.fail("Admission may only consume supplied physical counts and hit masks")

    with monkeypatch.context() as isolated:
        isolated.setattr(builtins, "open", forbidden)
        isolated.setattr(Path, "open", forbidden)
        state = gate.decision("B", audit)
    assert state["selected"]["cells"] == 24


def test_stop_evidence_and_report_bounds():
    from experiments.manifold_transfer import symmetric_benchmark_report as report

    if not report.JSON.exists():
        pytest.skip("No published stop decision")
    data = read_json(report.JSON)
    check = read_json(bench.ROOT / "verification.json")
    assert check["admission"] == data["admission"] == sha256_file(bench.AUDIT)
    assert check["registration"] == sha256_file(bench.REG) == data["registration"]
    assert check["calibration"] == bench.FROZEN
    assert check["max_error"] == data["max_error"] < 1e-12
    assert check["checked"] == data["native_verified"] == 59475
    assert data["tasks"] == data["paired_blocks"] == data["bootstrap"]["executed"] == 0
    assert all(v is None for v in data["evaluation"].values())
    assert data["paid_error"] is data["paired_error"] is None
    assert not any((bench.ROOT.parent / "paid" / bench.ROOT.name).rglob("*.json.gz"))
    assert data["platform"]["A"]["lvd_distinct"] == [2, 3, 2]
    assert data["diagnostics"]["Roundabout"]["feasible"][0] > 0
    assert not any(data["diagnostics"]["SCP"]["feasible"])
    assert not any(data["diagnostics"]["Cut-Out"]["feasible"])
    assert bench.disjoint(*data["natural"]["Roundabout"]["recordings"]) == 24
    for level in bench.LEVELS:
        assert data["natural"]["Roundabout"]["levels"][level]["ess"] > 0
    import json
    for text in (report.MD.read_text(encoding="utf-8"), json.dumps(data, allow_nan=False)):
        assert not report.COORDS.search(text)
        assert all(tag not in text for tag in report.FORBIDDEN)


def test_symmetric_report_uses_the_registered_observations():
    from experiments.manifold_transfer import symmetric_benchmark_report as report

    if not report.JSON.exists():
        pytest.skip("No published stop decision")
    reg = bench.effective_registration()
    assert sha256_file(bench.OBS) == reg["observations"] == read_json(bench.first.REG)["observations"]
    assert report.natural_table([], reg) == read_json(report.JSON)["natural"]
