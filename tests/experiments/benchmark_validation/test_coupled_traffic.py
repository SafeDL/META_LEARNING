"""P3-3 public design, channel, statistics and optional native checks."""
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_validation import coupled_traffic_design as design
from experiments.benchmark_validation import coupled_traffic as runner
from experiments.benchmark_validation.coupled_traffic_env import ROLES, profile, rollout
from scripts.colab_runner import check_metrics


BASE_HASHES = {
    "H1": "35a74797a94d09542bcd274ae2b2d04c0d711b682392e49a90808ad0d9ecf956",
    "H2": "fd13d66c4710262653e5e97b1f2a49a1bb3dbea85cc39ae8e8a60bd102989d5d",
}
TIGHT_HASHES = {
    "H1": "08ec42f1cdf1ceb5388525069b814f6260064bb1cd0124f0ff29a5a128b59c95",
    "H2": "28ad993593ee6999158f936014e5a166ba5243924f597cd534d00809f5e71e05",
}


@pytest.mark.parametrize("scene", design.SCENES)
def test_pools(scene):
    pools, report = runner.design(scene)
    assert pools == design.generate_pools(scene) == design.generate_pools(scene, level="base")
    assert report["sha256"] == BASE_HASHES[scene]
    assert set(report) == {"pools", "sha256"}
    assert design.BOUNDS_BY_LEVEL["base"] == design.BOUNDS
    assert report == design.verify_disjoint_pools(scene, **pools)
    assert len(report["sha256"]) == 64
    for name, rows in pools.items():
        assert np.shape(rows) == (design.COUNTS[name], 12)
        assert (np.std(rows, axis=0) > 0).all()
        assert {row[0] for row in rows} == {0, 1}
        assert all(design.feasible(scene, row) for row in rows)
        assert report["pools"][name]["count"] == len(rows)
        assert report["pools"][name]["min_clearance0_m"] > .6
    domain, pool = runner.cases(scene, "target")
    assert domain.features(pool).shape == (1200, 12)
    assert pools["screen"] == design.sample(scene, 150, np.int64(design.SEEDS[scene]))


@pytest.mark.parametrize("scene", design.SCENES)
def test_tight_pools(scene):
    pools, report = runner.design(scene, level="tight")
    assert report == design.verify_disjoint_pools(scene, **pools, level="tight")
    assert report["level"] == "tight"
    assert report["sha256"] == design.digest(["tight", scene, *pools.values()])
    assert report["sha256"] == TIGHT_HASHES[scene]
    base, _ = runner.design(scene)
    seen = {design.design_key(scene, row) for rows in base.values() for row in rows}
    bounds = design.BOUNDS_BY_LEVEL["tight"][scene]
    low, high = np.array(bounds).T
    for i, (name, count) in enumerate(design.COUNTS.items()):
        rows = pools[name]
        assert np.shape(rows) == (count, 12)
        seed = design.SEEDS[scene] + 1000 + 100*i
        assert rows[:5] == design.sample(scene, 5, seed, level="tight")
        assert (np.std(rows, axis=0) > 0).all()
        assert np.all(low <= rows) and np.all(rows <= high)
        assert report["pools"][name]["min_clearance0_m"] > .6
        for row in rows:
            assert design.feasible(scene, row)
            key = design.design_key(scene, row, level="tight")
            assert key == design.design_key(scene, row) and key not in seen
            seen.add(key)
        if scene == "H2":
            assert np.all(np.max(np.asarray(rows)[:, 4::3], axis=0) > 2.5)
            for row in rows:
                stations = np.array(design.placements(scene, row))[1:, 0]
                assert np.all(stations >= 0)
                assert np.all(stations <= np.array(design.STATIONS[row[0]])[:, 1] - 6)
                assert stations[2-row[0]] <= 35
    domain, pool = runner.cases(scene, "target", level="tight")
    assert domain.bounds == dict(zip(design.FIELDS[scene], bounds))
    assert domain.features(pool).shape == (1200, 12)
    with pytest.raises(ValueError, match="Invalid P3-3"):
        design.verify_disjoint_pools(scene, **pools, level="base")
    a, b = pools["screen"][:2]
    with pytest.raises(ValueError, match="overlapping"):
        design.verify_disjoint_pools(scene, [a], [b], [a], level="tight")
    for i in range(12):
        for invalid in (low[i] - .0001, high[i] + .0001):
            other = a.copy()
            other[i] = invalid
            with pytest.raises(ValueError, match="Invalid P3-3"):
                design.design_key(scene, other, level="tight")


def test_level_cli_and_shard_isolation(monkeypatch):
    # Exercise the CLI and collection manifest without running any screen trial.
    outputs = {}
    monkeypatch.setattr(runner, "freeze", lambda path, data: outputs.update({path.name: data}))
    monkeypatch.setattr(runner, "execute", lambda job: dict(error=0., coordinate=job[3]))
    args = ["--stage", "screen", "--scenes", "H1", "--ads", "cbf_qp",
            "--shard-total", "150", "--shard-index", "1", "--out-dir", "mock-p33"]
    name = "screen-H1-cbf_qp-0001-of-0150.json.gz"
    for flags, level, filename in (([], "base", name), (["--level", "tight"], "tight", "tight-"+name)):
        runner.main(args + flags)
        pools, manifest = runner.design("H1", level)
        assert outputs[filename]["manifest"] == manifest
        assert outputs[filename]["rows"][0]["coordinate"] == pools["screen"][1]
    assert set(outputs) == {name, "tight-"+name}
    # Even a renamed legacy shard must fail before any of its records are read.
    monkeypatch.setattr(Path, "rglob", lambda self, pattern: [Path("tight-"+name)])
    monkeypatch.setattr(runner, "read_json", lambda path: outputs[name])
    with pytest.raises(ValueError, match="tight-screen-H1"):
        runner.load_bank(Path("mock-p33"), "screen", "H1", "cbf_qp", level="tight")


def test_keys_and_exclusions():
    a, b = design.sample("H1", 2, 10)
    other = a.copy()
    other[4] += 1e-6
    assert design.design_key("H1", a) == design.design_key("H1", other)
    assert design.sample("H1", 1, 10, [design.design_key("H1", a)]) == [b]
    with pytest.raises(ValueError, match="overlapping"):
        design.verify_disjoint_pools("H1", [a], [b], [other])
    with pytest.raises(ValueError, match="Duplicate"):
        design.verify_disjoint_pools("H1", [a, a], [], [])
    with pytest.raises(ValueError):
        design.sample("H2", 2, None)
    assert len(set(design.HISTORY + design.TARGETS)) == 12


def test_highway_profiles():
    row = [0, 14., 20., 12., 2., 10., 9., 1., 2., 20., 15., 2.]
    assert profile("H1", row, 1.) == ((12., 9., 15.), 0.)
    assert profile("H1", row, 2.)[1] == .5
    assert profile("H1", row, 3.)[1] == 1.
    for i, component in ((4, 0), (11, 2)):
        delayed = row.copy()
        delayed[i] += 1.
        assert profile("H1", row, 3.)[0][component] < profile("H1", delayed, 3.)[0][component]
    for i in (7, 8):
        delayed = row.copy()
        delayed[i] += 1.
        assert profile("H1", delayed, 2.)[1] < .5


@pytest.mark.parametrize("actor", range(3))
def test_intersection_pulses(actor):
    row = [1, 30., 9.] + [8., 0., 1.]*3
    before = profile("H2", row, 2.)[0]
    row[5+3*actor] = 3.
    after = profile("H2", row, 2.)[0]
    assert np.flatnonzero(np.subtract(after, before)).tolist() == [actor]
    assert 2 <= before[actor] < after[actor] <= 15


def test_admission_and_channel():
    rows = [dict(collision=i < 10, background_contact=False, noncollision_offroad=False) for i in range(150)]
    empty = [dict(collision=False, noncollision_offroad=False, progress_m=40.) for _ in range(2)]
    assert runner.assess(rows, empty)["admitted"]
    rows[0]["background_contact"] = True
    assert not runner.assess(rows, empty)["admitted"]
    check_metrics(runner.payload(binary=True), False)
    with pytest.raises(ValueError, match="leakage"):
        check_metrics(runner.payload(binary=True, rss_margin=1.), False)
    with pytest.raises(ValueError):
        runner.payload(error=1e-12)
    with pytest.raises(ValueError):
        runner.payload(prediction=float("nan"))


def test_scoring_uses_paid_prefix_and_fixed_holdout():
    from experiments.low_rate.matrix import paid
    from experiments.query import QueryLedger

    pool = runner.cases("H1", "target")[1]
    idx = runner.initial_indices(len(pool), runner.BUDGET, 11)
    rows = [dict(key=c.scenario_id, collision=False, wall_s=.01) for c in pool]
    for i in (idx[0], idx[99], idx[100]):
        rows[i]["collision"] = True
    by_id = {r["key"]: r for r in rows}
    ledger = QueryLedger(pool, runner.BUDGET, lambda c: paid(c, by_id[c.scenario_id], "binary"),
                         allow_registration=False)
    for t, i in enumerate(idx):
        ledger.query(i, purpose="initial" if t < 20 else "target")
    remain = sorted(set(range(len(pool))) - set(idx[:20]))
    snap = dict(indices=remain, probabilities=[.5]*len(remain))
    run = runner.payload(binary=True, query_ledger=ledger.records, wall_s=1., rss_leak=0,
                         paid_feedback_hash=design.digest(ledger.records),
                         result=dict(queries=ledger.records, selected_indices=idx, snapshot=snap))
    y = np.array([r["collision"] for r in rows])
    values, err = runner.score(run, rows, 11, "ATSLG", [set(idx[99:101])], y)
    assert err < 1e-12
    assert values["aurc"] == pytest.approx((160+81+80)/480)
    assert values["r100"] == values["uu100"] == 2/3
    assert values["cluster100"] == 1 and values["brier"] == .25
    assert values["nll"] == pytest.approx(np.log(2))
    ledger.records[0]["feedback"]["safety"]["rss_margin"] = 0.
    with pytest.raises(ValueError, match="binary disclosure"):
        runner.validate_paid(ledger.records, rows, 11, "ATSLG")


def test_paired_blocks():
    entries = [dict(ads=ads, scene=scene, version="", seed=seed,
                    methods={"manifold": dict(aurc=val), "ATSLG": dict(aurc=0.)})
               for ads, scene, val in (("a", "H1", .2), ("a", "H2", .4), ("b", "H1", .7))
               for seed in runner.SEEDS]
    result = runner.comparisons(entries, ("Ours", "ATSLG"))["AURC"]["ATSLG"]
    assert result["n_ads"] == 2 and result["tasks"] == 3 and result["pairs"] == 15
    assert result["estimate"] == pytest.approx(.5)
    assert result["interval"] == pytest.approx([.3, .7])
    assert result["p"] == result["holm"] == .5
    assert result["wtl"] == [3, 0, 0]


native = pytest.mark.skipif(any(find_spec(pkg) is None for pkg in ("metadrive", "seaborn", "panda3d")),
                            reason="MetaDrive or a required runtime dependency is unavailable")


@native
@pytest.mark.skipif(find_spec("fsrl") is None, reason="COptiDICE requires fast-safe-rl")
def test_coptidice_staged_checkout(monkeypatch):
    # Reproduce the sim bundle without the editable OSRL path from the local venv.
    source = Path(__file__).resolve().parents[3] / "cache/metadrive_agents/OSRL"
    if not (source / "osrl/__init__.py").is_file():
        pytest.skip("No staged OSRL checkout")
    monkeypatch.setattr(sys, "path", [p for p in sys.path if Path(p).resolve() != source])
    row = design.sample("H1", 1, 97201)[0]
    for empty in (True, False):
        r = rollout("H1", "coptidice", row, empty=empty)
        assert r["progress_m"] > 0 and not r["background_contact"] and r["error"] < 1e-12
        if empty:
            assert not r["collision"] and not r["noncollision_offroad"]


@native
@pytest.mark.parametrize("level", ["base", "tight"])
@pytest.mark.parametrize("scene,ads", [("H1", "cbf_qp"), ("H2", "md_idm_policy")])
def test_native(scene, ads, level):
    row = design.sample(scene, 1, 93501+int(scene[1])+design.SEED_OFFSET[level], level=level)[0]
    r = rollout(scene, ads, row)
    assert r["versions"]["metadrive"] == "0.4.3" and r["versions"]["panda3d"] == "1.10.13"
    assert r["error"] < 1e-12 and r["clearance0_m"] > .6 and not r["background_contact"]
    assert r["clearance0_m"] == pytest.approx(design.initial_clearance(scene, [row]), abs=3e-5)
    assert 0 < r["steps"] <= 150 and r["seconds"] == r["steps"]/10
    assert len(r["trace"]) == r["steps"]+1 == len(r["actions"])+1
    assert r["steps"] == 150 or r["events"][-1][0] == r["steps"]
    assert tuple(r["margins"]) == ROLES[scene]
    assert r["rss"] == min(r["margins"].values())
    hits = [t for t, flags in r["events"] if "crash_vehicle" in flags]
    assert hits == [t for t, partners, _ in r["contacts"] if partners]
    assert r["collision"] == bool(hits)
    check_metrics(runner.payload(calls=1, error=r["error"], row=r), True)
