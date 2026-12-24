"""Physical registration, adapter, admission and fail-closed resume checks."""
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.manifold_transfer import platform_b_expand as expansion
from experiments.manifold_transfer.reports import report_path
from experiments.storage import read_json, sha256_file


@pytest.mark.parametrize("adapter,kind", [(expansion.ExpansionRamp, None),
                                          (expansion.ExpansionJunction, "two_vehicle_highway_weaving")])
@pytest.mark.parametrize("name", expansion.ROUND1)
def test_adapter(monkeypatch, adapter, kind, name):
    events = []

    def create(config):
        events.append(("config", config.copy()))
        def step(action):
            events.append(("action", action))
            return "obs", -2.0, True, False, {"cost": 0.1}
        return SimpleNamespace(step=step, agent=SimpleNamespace(speed_km_h=37.0))

    detail = SimpleNamespace(feedback=lambda *args: events.append(("feedback", args)))
    monkeypatch.setitem(sys.modules, "metadrive", SimpleNamespace(MetaDriveEnv=create))
    monkeypatch.setattr(expansion.Ramp, "make_policy", lambda self: (None, detail))
    sim = adapter(name, kind)
    config = events[0][1]
    assert config["map"] == ("SSrS" if kind else "SrS")
    assert config.get("crash_vehicle_penalty") == (0.0 if name == "md_cdt" else None)
    sim.make_policy()
    assert sim.env.step(123) == ("obs", -2.0, True, False, {"cost": 0.1})
    expected = [("action", 123)]
    if name == "md_cdt":
        expected.append(("feedback", ("obs", 37.0, -2.0, 0.1)))
    assert events[1:] == expected


def test_close_on_error(monkeypatch):
    closed = []
    class Broken:
        def __init__(self, *args):
            pass

        def run(self, *args):
            raise RuntimeError("step failed")

        def close(self):
            closed.append(True)
    monkeypatch.setattr(expansion, "ExpansionRamp", Broken)
    with pytest.raises(RuntimeError, match="step failed"):
        expansion.episode("md_cdt", None, [], (), False)
    assert closed == [True]


def test_banks_and_roster():
    assert expansion.ROUND1 == ("md_cdt", "md_cpq_hist", "ts2c_bc_teacher")
    assert expansion.ROUND2 == ("coptidice", "bcql", "bearl", "md_idm_policy",
                                "route_idm_mobil", "route_fvdm_lane", "route_beam")
    reg2 = read_json(expansion.OUT / "registration_round2.json")
    screens = reg2["screens"]
    assert screens["two_vehicle_t_junction_merge"]["kind"] == "two_vehicle_highway_weaving"
    for bank in expansion.BANKS:
        spec = read_json(bank / "registration.json")
        assert sha256_file(bank / "registration.json") == screens[bank.name]["bank"]
        h = spec["design"]["history"]["coordinates"]
        t = spec["design"]["target"]["coordinates"]
        assert (len(h), len(t)) == (800, 1200)
        assert len(set(map(tuple, h + t))) == screens[bank.name]["unique_history_and_target"] == 2000
    jobs = dict(expansion.isolated_jobs("md_cdt", read_json(expansion.ISO)["rows"], "reg"))
    assert len(jobs) == 21 and jobs[0,"dual"][4] == jobs[0,"reverse"][4][::-1]
    assert expansion.WORKERS <= 8


@pytest.mark.parametrize("count,passed", [(5,False), (6,True), (19,True), (20,True), (32,True), (33,False)])
def test_screen_limits(count, passed):
    name = expansion.CANDIDATES[0]
    rows = [dict(ads=name, coordinate=[i], collision=i<count,
                 first_collision_s=2 if i<count else None, contacts=[[20, ["ramp_merger"], []]] if i<count else [],
                 first_visible=dict.fromkeys(expansion.ROLES, 0), deviations=dict.fromkeys(expansion.ROLES, .1),
                 noncollision_offroad=False, background_contact=False, error=0, size=1,
                 peak_rss=1, seconds=2, elapsed=1) for i in range(200)]
    original = {a:[dict(r, ads=a) for r in rows] for a in expansion.MD_H}
    assert expansion.blind(name, None, rows, original)["passed"] == passed
    for r in rows[-10:]:
        r["noncollision_offroad"] = True
    assert "noncollision departure" in expansion.blind(name, None, rows, original)["reasons"]
    rows[0]["deviations"]["adj_passer"] = 2
    assert "deviation >= 2 m" in expansion.blind(name, None, rows, original)["reasons"]


def test_native_lock_and_identity(monkeypatch, tmp_path):
    name = "md_cdt"
    row = dict(ads=name, coordinate=[1], contacts=[], events=[], background_contact=False,
               collision=False, first_collision_s=None, trace=[{"ego":0}]*2, steps=1, actions=[[0,0]],
               seconds=.1, first_visible={}, deviations={}, rss_recompute_error=0, error=0)
    monkeypatch.setattr(expansion, "episode", lambda *args: row.copy())
    path = tmp_path/"0.json.gz"
    job = (path, name, None, [1], (), "reg", "isolated")
    assert expansion.case(job)["file_sha256"] == sha256_file(path)
    monkeypatch.setattr(expansion, "episode", lambda *args: pytest.fail("unexpected replay"))
    assert expansion.case(job)["steps"] == 1
    for bad in (dict(error=1e-12, rss_recompute_error=1e-12), dict(background_contact=True),
                dict(events=[[1, ["crash_vehicle"]]]), dict(steps=2), dict(error=float("nan"))):
        with pytest.raises(ValueError):
            expansion.validate(dict(row, registration="reg", **bad), name, [1], (), "reg")
    with pytest.raises(ValueError):
        expansion.case((*job[:5], "changed", job[-1]))
    path.with_suffix(".sha256").write_text("0"*64)
    with pytest.raises(ValueError):
        expansion.case(job)


@pytest.mark.parametrize("passing", [(), (0,), (0,1), (1,2)])
def test_admission_order_and_stop(monkeypatch, tmp_path, passing):
    monkeypatch.setattr(expansion, "OUT", tmp_path)
    previous = dict(candidates={a: dict(admitted=False) for a in expansion.ROUND1})
    monkeypatch.setattr(expansion, "round_one", lambda inputs: previous)
    (tmp_path/"admission_audit.json").write_text("{}")
    monkeypatch.setattr(expansion, "ROUND1_SHA", sha256_file(tmp_path/"admission_audit.json"))
    monkeypatch.setattr(expansion, "capability", lambda cases: dict(qualified=True, reasons=[]))
    monkeypatch.setattr(expansion, "collect", lambda *args: ([], "hash"))
    monkeypatch.setattr(expansion, "blind", lambda name, *args:
                        dict(passed=expansion.ROUND2.index(name) in passing))
    pool = SimpleNamespace(map=lambda f, jobs: [None]*len(jobs))
    result = expansion.admit(pool, {b:({"kind":None}, [], {}) for b in expansion.BANKS}, "reg", {})
    assert result["early_stop"] == (len(passing)<2)
    assert result["admitted"] == [expansion.ROUND2[i] for i in passing]
    assert result["round1"] == previous
    for i, name in enumerate(expansion.ROUND2):
        assert ("skipped" in result["candidates"][name]) == (len(passing)==2 and i>passing[-1])
    assert not (tmp_path/"native").exists()


@pytest.mark.parametrize("name", expansion.OSRL + ("md_idm_policy",))
def test_fresh_policy(monkeypatch, name):
    from experiments.collection.metadrive import verify_candidates
    calls = []
    env = SimpleNamespace(agent=object())
    monkeypatch.setitem(sys.modules, "metadrive", SimpleNamespace(
        MetaDriveEnv=lambda cfg: (calls.append(cfg["vehicle_config"]["lidar"]["num_others"]), env)[1]))

    def load(profile):
        calls.append(profile)
        return lambda obs: obs.shape

    def idm(agent, seed):
        assert agent is env.agent and seed == expansion.SEED
        calls.append("md_idm_policy")
        return SimpleNamespace(act=lambda: (259,))

    monkeypatch.setattr(verify_candidates, "load_osrl", load)
    monkeypatch.setitem(sys.modules, "metadrive.policy.idm_policy", SimpleNamespace(IDMPolicy=idm))
    sim = expansion.ExpansionRamp(name)
    act, policy = sim.make_policy()
    assert act(np.zeros(259), 0) == (259,)
    assert sim.make_policy()[1] is not policy
    assert calls == [0, name, name]
    assert expansion.PARADIGM[name] == ("planning" if name == "md_idm_policy" else "learning")


@pytest.mark.parametrize("kind", [None, expansion.WEAVE, "two_vehicle_unsignalized_intersection",
                                   "two_vehicle_unprotected_left_turn"])
@pytest.mark.parametrize("name", expansion.ROUTE)
def test_route_control(monkeypatch, kind, name):
    from controllers.highway.decision_interface import DecisionInterface
    ego = SimpleNamespace(position=(0, 0), heading_theta=0., speed=10., LENGTH=4., WIDTH=2.,
                          FRONT_WHEELBASE=1., REAR_WHEELBASE=2., max_steering=40.)
    monkeypatch.setitem(sys.modules, "metadrive", SimpleNamespace(
        MetaDriveEnv=lambda cfg: SimpleNamespace(config=cfg, agent=ego)))
    monkeypatch.setattr(expansion.NeighborsMPC, "__init__", lambda self, env: None)
    sim = (expansion.ExpansionJunction if kind else expansion.ExpansionRamp)(name, kind)
    assert sim.env.config["vehicle_config"]["lidar"]["num_others"] == 2
    act, policy = sim.make_policy()
    assert isinstance(policy.driver, DecisionInterface)
    assert expansion.PARADIGM[name] == "planning"
    point = SimpleNamespace(s_m=5., lateral_m=0., heading_error=0.)
    policy.route = SimpleNamespace(projection=lambda *args: point, curvature_at_s=lambda s: .01*s)
    worlds, limits = [], []

    def limited(speed, length):
        limits.append((speed, length))
        return SimpleNamespace(acceleration=-4 if len(limits)==1 else 1.5, steering=.1)

    def drive(world):
        worlds.append(world)
        return SimpleNamespace(limited=limited)

    policy.driver.policy.act = drive
    obs = np.zeros(267)
    steer = (.1+math.atan(.18))/math.radians(40)
    for tick, throttle in enumerate([-.5, -.5, .5]):
        np.testing.assert_allclose(act(obs, tick), [steer, throttle])
    assert limits == [(10., 4.)]*2
    assert [w.time_s for w in worlds] == [0., .2]
    expected = (0., 3.5, 7.) if kind in (None, expansion.WEAVE) else (-7., -3.5, 0.)
    assert all(w.lane_centers == expected and w.speed_limit_mps == 30 for w in worlds)


def test_hash_overlap(monkeypatch):
    evidence = expansion.hashes()
    known = set(evidence["platform_a"].values()) | set(evidence["platform_b"].values())
    for name in (*expansion.ROUND1, *expansion.OSRL):
        digests = set(evidence["candidates"][name].values())
        assert digests and known.isdisjoint(digests)
        known.update(digests)
    duplicate = next(iter(evidence["platform_a"].values()))
    original = expansion.read_json

    def catalog(path):
        data = original(path)
        if path.name == "osrl_candidates.json":
            data["coptidice"]["checkpoint"]["sha256"] = duplicate
        return data

    monkeypatch.setattr(expansion, "read_json", catalog)
    monkeypatch.setattr(expansion, "checked_file", lambda item: expansion.CACHE/item["path"])
    monkeypatch.setattr(expansion, "sha256_file", lambda p: duplicate if p.parent.name == "coptidice"
                        and p.name == "model.pt" else sha256_file(p))
    with pytest.raises(ValueError, match="coptidice"):
        expansion.hashes()


def test_paper_labels_and_separate_ledgers():
    from experiments.manifold_transfer import expansion_replay as replay
    from experiments.manifold_transfer import summarize_all as summary
    row = dict(calibration=expansion.FROZEN, error=0, methods=dict(
        joint={}, target_only_fair_joint={}, static_prior={}, manifold={}))
    paper, = summary.tables.paper([row])
    assert set(paper["methods"]) == {"manifold", "target_only_fair", "static"}
    summary.clean_tables(paper)
    assert "joint" in row["methods"]
    for unsupported in ("joint", "Joint", "坐标", float("nan"), float("inf")):
        with pytest.raises(ValueError):
            summary.clean_tables({"test":unsupported})
    assert len(replay.MAIN) == 11 and len(replay.STUDIES["prediction"]) == 6
    assert len(replay.STUDIES["cold_start"]) == 6
    assert set(replay.STUDIES["mismatch"]) == {"manifold_mismatch", "full_var_lq_mismatch",
                                              "hyperbo_mismatch", "atslg_mismatch"}
    assert all("joint" not in names for names in replay.STUDIES.values())
    assert len(replay.MAIN) == len(set(replay.MAIN))


def test_both_holm_families():
    from experiments.manifold_transfer import expansion_report as tables
    rows = list(tables.paper(tables.source("evaluation.json.gz")["rows"]))
    b = [r for r in rows if r["library"]=="B"]
    # Two extra positive blocks on synthetic data exercise the second exact enumeration.
    new = [dict(b[0], ads=a, methods={"manifold":{"aurc":.6},
           "strict":{"aurc":.3}, "gp50":{"aurc":.4}}) for a in ("extra1","extra2")]
    groups = {"A":[r for r in rows if r["library"]=="A"], "B6":b, "B8":b+new}
    result = tables.sign_tests(groups, tables.source("paired.json.gz"))
    for key in ("B/strict", "B/gp50"):
        assert result["B6"]["raw"][key] == 2/64
        assert result["B6"]["holm"][key] == 4/64
        assert result["B8"]["raw"][key] == 2/256
        assert result["B8"]["holm"][key] == 4/256


def test_summary_resource_units():
    from experiments.manifold_transfer import summarize_all as summary
    values = [dict(paid=10, wall_s=s, equivalent_s=s, cpu_mb=s) for s in (1, 3)]
    result = summary.resource_stats({"test":values})["test"]
    assert result["wall_s"] == 2 and result["cpu_mb"] == 3
    assert result["equivalent_s"] == 4 and result["paid"] == 20


def test_round_one_preserved_and_reporting():
    from experiments.manifold_transfer import summarize_all as summary
    gate = read_json(expansion.OUT/"admission_audit.json")
    if "round1" in gate:
        archived = expansion.OUT/"admission_audit_round1.json"
        assert sha256_file(archived) == expansion.ROUND1_SHA
        assert read_json(archived) == gate["round1"]
        for a in expansion.ROUND1:
            assert gate["candidates"][a] == gate["round1"]["candidates"][a]
    for name in ("benchmark_summary", "platform_b_expansion"):
        path = report_path(name)
        text = path.read_text(encoding="utf-8")
        assert "坐标" not in text and "joint" not in text.lower()
        assert "清理候选" not in text
        raw = summary.OUT / "benchmark_summary.json"
        if name == "benchmark_summary" and raw.is_file():
            data = read_json(raw)
            summary.clean_tables(data)
            assert "Risk-UCB" not in str(data)
            assert text == summary.markdown(data)


def test_relocated_receipts_bind_every_source_and_task_field():
    from experiments.manifold_transfer.study_replay import matches_receipt
    from experiments.source_registration import SOURCE_REORGANIZATION

    keys = {
        "joint_selection.py": "testing_methods/history_transfer/joint_selection.py",
        "study_replay.py": "experiments/manifold_transfer/study_replay.py",
        "canonical": "experiments/low_rate/selection.py",
    }
    moved = read_json(SOURCE_REORGANIZATION)["relocated_source_files"]
    saved = {name: moved[path]["before_sha256"] for name, path in keys.items()}
    current = {name: moved[path]["after_sha256"] for name, path in keys.items()}
    receipt = {"code": saved, "seed": 11, "budget": 180}
    expected = {**receipt, "code": current}
    assert matches_receipt(receipt, expected)
    for field in ("seed", "budget"):
        assert not matches_receipt(receipt, {**expected, field: 0})
    for name in current:
        assert not matches_receipt(receipt, {**expected, "code": {**current, name: "modified"}})
        assert not matches_receipt({**receipt, "code": {**saved, name: "modified"}}, expected)
