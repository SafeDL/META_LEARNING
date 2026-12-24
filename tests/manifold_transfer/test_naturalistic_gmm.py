"""Numerical, geometry, native evidence and offline isolation contracts."""
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from driving_envs.metadrive.scenario.route_geometry import RoutePolyline
from experiments.manifold_transfer import naturalistic_gmm as gmm
from experiments.manifold_transfer import naturalistic_gmm_bank as bank
from experiments.manifold_transfer import naturalistic_gmm_models as models
from experiments.manifold_transfer import naturalistic_gmm_scenes as scenes
from experiments.storage import read_json, sha256_file


def test_recording_partition_rejects_leaks():
    groups = [list(range(14)), list(range(14, 19)), list(range(19, 24))]
    a = np.array([[0, 0], [0, 0], [16, 1], [20, 2]], dtype=float)
    np.testing.assert_array_equal(gmm.check_rows(groups, "rounD", a), a[:, 1])
    a[1, 1] = 2
    with pytest.raises(ValueError, match="leakage"):
        gmm.check_rows(groups, "rounD", a)
    groups[2][1] = 0
    with pytest.raises(ValueError, match="whole-recording"):
        gmm.recording_split(groups, "rounD", [0])


@pytest.mark.parametrize("domain,recording", [("inD", 32), ("rounD", 23)])
def test_raw_urban_triplets_use_recording_center_and_wide_window(tmp_path, monkeypatch, domain, recording):
    monkeypatch.setattr(gmm, "DATA", tmp_path)
    folder = tmp_path / domain / "data"
    folder.mkdir(parents=True)
    (folder / f"{recording}_recordingMeta.csv").write_text(f"recordingId,frameRate\n{recording},25\n")
    (folder / f"{recording}_tracksMeta.csv").write_text("trackId,class\n1,car\n2,car\n3,car\n4,car\n")
    # All four rays meet at (100, 200). Equal-speed opposing vehicles are
    # 10 and 50 m away. Their arrival times differ by 8 s, even at equal speed.
    actors = ["1,90,200,5,0", "2,150,200,-5,0", "3,100,155,0,5", "4,100,235,0,-5"]
    lines = [f"{frame},{actor}" for frame in (0, 25, 50) for actor in actors]
    # A pair in a separate frame must not complete a triplet from other frames.
    lines.extend([f"75,{actors[0]}", f"75,{actors[2]}"])
    tracks = folder / f"{recording}_tracks.csv"
    tracks.write_text("frame,trackId,xCenter,yCenter,xVelocity,yVelocity\n" + "\n".join(lines))
    n, held = gmm.RECORDINGS[domain]
    groups = [list(range(n - held - 1)), [n - held - 1], list(range(n - held, n))]
    data, meta = gmm.simultaneous(domain, recording, groups)
    for rows in data.values():
        assert np.all(rows[:, :2] == [recording, 2])
    if domain == "inD":
        assert meta == {"center_xy": [100., 200.], "n_cross": 26}
        left = data[gmm.LEFT]
        assert len(left) == 24
        np.testing.assert_allclose(left[left[:, 2] == 10, 5], [8.] * 6)
        assert sorted(left[left[:, 2] == 10, 7]) == [5.] * 3 + [7.] * 3
        assert len(data[gmm.SCP]) == 12
        tracks.write_text("\n".join(tracks.read_text().splitlines()[:9]))
        with pytest.raises(ValueError, match="Too few inD intersections"):
            gmm.simultaneous(domain, recording, groups)
    else:
        assert meta is None
        rows = data[gmm.ROUND]
        assert len(rows) == 12 and (rows[:, 5] < rows[:, 7]).all()
        assert np.count_nonzero(rows[:, 7] == 7) == 3


def test_full_covariance_density_and_determinism():
    rng = np.random.default_rng(71)
    z = rng.normal(size=(420, 6))
    z[:, 3] = 2 * z[:, 0]
    model = gmm.fit_em(z, 4)
    assert model == gmm.fit_em(z, 4)
    cov = np.array(model["covariances"])
    assert np.all(np.linalg.eigvalsh(cov) >= .05**2 - 1e-12)
    assert (abs(cov[:, 0, 3]) > .1).all()
    scores = gmm.log_components(z, model["weights"], model["means"], cov)
    oracle = np.column_stack([np.log(w) + multivariate_normal.logpdf(z, mu, c)
                              for w, mu, c in zip(model["weights"], model["means"], cov, strict=True)])
    np.testing.assert_allclose(scores, oracle, atol=1e-10, rtol=1e-12)
    model.update(center=[1.] * 6, scale=[2.] * 6)
    assert gmm.likelihood(2 * z + 1, model) == pytest.approx(logsumexp(oracle, axis=1).mean() - 6 * np.log(2))


def test_scaling_and_support_use_the_prescribed_splits():
    rng = np.random.default_rng(21)
    train, val = rng.normal(size=(160, 6)), rng.normal(3., 1., (36, 6))
    model = gmm.fit_scene(gmm.MERGE, train, val)
    np.testing.assert_allclose(model["center"], train.mean(0))
    np.testing.assert_allclose(model["scale"], train.std(0))
    np.testing.assert_allclose(model["support"], np.quantile(np.vstack((train, val)), [.005, .995], axis=0))
    assert model["components"] == max(model["candidates"], key=lambda r: r["val_ll"])["components"]
    assert "test_ll" not in model


def fake_straight():
    class Lane:
        def __init__(self, index):
            self.offset = 7 - index[-1] * 3.5
            self.length = 40 if index[0] == ">>" else (305.1647262573242 - 40) / 4
            self.start = sum(40 if j == 0 else self.length for j in range(scenes.NODES.index(index[0])))

        def position(self, s, lateral):
            return np.array([self.start + s, self.offset + lateral])

    return SimpleNamespace(current_map=SimpleNamespace(road_network=SimpleNamespace(get_lane=Lane)))


def test_straight_projections_and_variants():
    env = fake_straight()
    paths = scenes.straight(env)
    assert paths[1].length_m == pytest.approx(305.16, abs=.005)
    assert [paths[1].projection(p.position_at_s(100), 0).lateral_m for p in paths[::-1]] == [-3.5, 0, 3.5]
    for v in (0, 1):
        cut = scenes.geometry(env, gmm.CUT, v)
        lead = scenes.geometry(env, gmm.LVD, v)
        assert [p.lane_indices[0][2] for p in cut.paths] == [1, v * 2, 2 - v * 2]
        assert [p.lane_indices[0][2] for p in lead.paths] == [1, 1, v * 2]


def test_refresh_lane_tracks_road_changes_and_cut_in(monkeypatch):
    class Navigation:
        def reset(self, lane):
            self.current_lane = lane

    class Traffic:
        navigation = None
        lane = property(lambda self: self.navigation.current_lane)
        lane_index = property(lambda self: self.lane.index)

    monkeypatch.setitem(sys.modules, "metadrive.component.navigation_module.base_navigation",
                        SimpleNamespace(BaseNavigation=Navigation))
    indices = [(">>>", "1S0_0_", 0), ("1S0_0_", "2S0_0_", 0), ("1S0_0_", "2S0_0_", 1)]
    lanes = {idx: SimpleNamespace(index=idx) for idx in indices}
    network = SimpleNamespace(get_closest_lane_index=lambda pos: (indices[pos], .02), get_lane=lanes.get)
    env = SimpleNamespace(current_map=SimpleNamespace(road_network=network))
    car = Traffic()
    for car.position, idx in enumerate(indices):
        scenes.refresh_lane(env, car)
        assert car.lane is lanes[idx] and car.lane_index == idx
        assert car.navigation.current_ref_lanes is None


@pytest.mark.parametrize("speed,decel,cruise", [(12., 2., 8.), (7., 4., 2.5)])
def test_brake_pulse_matches_nominal_and_holds_speed(monkeypatch, speed, decel, cruise):
    path = scenes.straight(fake_straight())[1]
    row = [0, 12., 15., speed, decel, -10., 11.]
    times = np.array([0., .5, .8, 1.65, 2.65, 3., 15.])
    expected = np.array([speed, speed, speed - .15 * decel, speed - decel, cruise, cruise, cruise])
    trace, _ = scenes.nominal(path, 55., speed, "lead_braker", row, times)
    np.testing.assert_allclose(np.diff(trace[:, 0]) / np.diff(times), (expected[:-1] + expected[1:]) / 2)
    monkeypatch.setattr(scenes, "traffic_action", lambda *_: np.zeros(2))
    car = SimpleNamespace(speed=speed, MASS=1000., config={"max_brake_force": 200.})
    for tick, desired in ((7, speed - .15 * decel), (26, cruise), (149, cruise)):
        car.speed = desired + .2
        action = scenes.scripted_action(car, path, speed, "lead_braker", row, tick)
        assert action[1] == pytest.approx(-.05)
        car.speed = desired
        action = scenes.scripted_action(car, path, speed, "lead_braker", row, tick)
        assert action[1] == pytest.approx(0.)


@pytest.mark.parametrize("scene,lanes", [
    (gmm.LVD, (-3.5, 0., 3.5)), (gmm.CUT, (-3.5, 0., 3.5)), (gmm.MERGE, (0., 3.5, 7.)),
    (gmm.SCP, (0.,)), (gmm.LEFT, (0.,)), (gmm.ROUND, (0.,)),
])
def test_planner_lane_sets(monkeypatch, scene, lanes):
    def driver(env, profile, lanes):
        return SimpleNamespace(lanes=lanes)

    monkeypatch.setitem(sys.modules, "experiments.manifold_transfer.platform_b_expand",
                        SimpleNamespace(ROUTE=("route_idm_mobil", "route_fvdm_lane"), RouteDriver=driver))
    monkeypatch.setitem(sys.modules, "experiments.low_rate.planner_checks", SimpleNamespace(RoutePlanner=driver))
    native = object.__new__(scenes.Native)
    native.scene, native.kind, native.env = scene, None, None
    for native.profile in ("route_idm_mobil", "route_fvdm_lane", "cbf_qp", "frenet_lattice"):
        _, policy = native.make_policy()
        assert policy.lanes == lanes


@pytest.mark.parametrize("scene", [gmm.SCP, gmm.LEFT, gmm.ROUND])
@pytest.mark.parametrize("native_stop,expected", [
    (None, "conflict_cleared"), ("out_of_road", "out_of_road"), ("max_step", "max_step"),
])
def test_conflict_cleared_records_last_frame_and_respects_native_stop(monkeypatch, scene, native_stop, expected):
    monkeypatch.setitem(sys.modules, "metadrive.component.vehicle.vehicle_type",
                        SimpleNamespace(TrafficDefaultVehicle=object))
    monkeypatch.setattr(scenes, "spawn_on_route", lambda *_: {"spawn_lane_index": ("a", "b", 0)})
    row = [0, 20., 7., 6., 1., 5., 3.]
    path = SimpleNamespace(projection=lambda pos, yaw: SimpleNamespace(s_m=pos[0]))
    design = scenes.Geometry((path,) * 3, ((50., 50.), (50., 50.)))
    ego = SimpleNamespace(config={"spawn_lane_index": ("a", "b", 0)}, position=(30., 0.),
                          velocity=(7., 0.), heading_theta=0., LENGTH=4.515, WIDTH=1.852,
                          chassis=SimpleNamespace(node=lambda: "ego"))
    obs = np.zeros(259)
    progress = iter((41.99, 42.))

    def step(action):
        distance = next(progress)
        ego.position = (30. + distance, 0.)
        flag = native_stop if distance == 42. else None
        info = {"crash_vehicle": False, "out_of_road": flag == "out_of_road", "max_step": flag == "max_step"}
        return obs, 0., info["out_of_road"], info["max_step"], info

    world = SimpleNamespace(contactTest=lambda *_: SimpleNamespace(getContacts=lambda: []))
    native = object.__new__(scenes.Native)
    native.scene, native.profile, native.dim = scene, "md_idm_policy", 259
    native.vehicles, native.pairs, native.design = {}, set(), design
    native.setup = lambda _: None
    native.make_policy = lambda: (lambda *_: [0., 0.], None)
    native.env = SimpleNamespace(config={"agent_configs": {"default_agent": {}}}, agent=ego,
                                 reset=lambda **kw: None, step=step,
                                 observations={"default_agent": SimpleNamespace(observe=lambda _: obs)},
                                 engine=SimpleNamespace(physics_world=SimpleNamespace(dynamic_world=world)))
    record = native.run(row, empty=True)
    assert record["steps"] == len(record["actions"]) == len(record["trace"]) - 1 == 2
    assert record["progress_m"] == 42. and record["trace"][-1]["ego"][0] == 72.
    assert record["events"] == [[2, [expected]]]
    assert record["offroad"] == (native_stop == "out_of_road")
    gmm.validate_events(record)
    if not native_stop:
        for change in (dict(progress_m=41.99), dict(scene=gmm.MERGE), dict(collision=True),
                       dict(events=[[1, ["conflict_cleared"]]])):
            with pytest.raises(ValueError, match="conflict_cleared"):
                gmm.validate_events(record | change)


def test_highd_mapping_and_motion():
    row = gmm.physical(gmm.LVD, [.5, 1., .15, 2., -1.5, .1])
    np.testing.assert_allclose(row, [12.75, 12.75, 10.8375, 2., -19.125, 14.025])
    assert gmm.physical(gmm.LVD, [0., .35, .15, 2., 0., .1]) is None
    assert gmm.physical(gmm.CUT, [.5, 1., .1, 2., -3., 0.]) is None
    np.testing.assert_allclose(scenes.braking_time(np.array([.1, .5, .8, 1.65])), [0., 0., .15, 1.])
    y, vy, ay = scenes.cut_motion(np.array([0., .4, 1.4, 2.4, 15.]), 2., -3.5)
    np.testing.assert_allclose(y, [0, 0, -1.75, -3.5, -3.5])
    np.testing.assert_allclose(vy[[0, 1, 3, 4]], 0.)
    np.testing.assert_allclose(ay, 0., atol=1e-12)


def test_spawn_and_late_background_contact_are_rejected():
    def car(x, y):
        return [x, y, 0., 0., 0., 4.515, 1.852]

    good = [car(0, 0), car(20, 3.5), car(-15, 3.5)]
    paths = np.repeat(np.array(good[1:])[:, None], 751, axis=1)
    assert scenes.clearance_check(good, paths)["background_m"] > .8
    assert scenes.clearance_check([car(15, 3.5), *good[1:]], paths) == "spawn"
    paths[1, :, 0] += np.linspace(0, 31, 751)
    assert scenes.clearance_check(good, paths) == "background"
    design = scenes.Geometry([SimpleNamespace(length_m=50)] * 3, ())
    assert scenes.gate(None, design, gmm.LVD, [0, 12., 8., 12., 2., 3., 13.]) == "route"


def test_rss_recomputed_per_role(monkeypatch):
    path = RoutePolyline((("a", "b", 1),), np.array([[0., 0.], [100., 0.]]), np.array([0., 100.]), (100.,))
    roles = scenes.ROLES[gmm.LVD]
    frames = [{"ego": [t, 0., 10., 0., 0., 4.515, 1.852],
               roles[0]: [15 + t * .5, 0., 5., 0., 0., 4.515, 1.852],
               roles[1]: [3 + t, 3.5, 10., 0., 0., 4.515, 1.852]} for t in range(13)]
    result = scenes.margins(frames, roles, path)
    assert result["rss"] == min(result["margins"].values())
    assert 0 <= result["error"] < 1e-12
    monkeypatch.setattr(scenes, "recompute", lambda *args: np.nan)
    with pytest.raises(ValueError, match="RSS"):
        scenes.margins(frames, roles, path)


def test_rss_uses_first_tangent_at_shared_roundabout_vertex():
    # The follower is far from the ego route. Subtracting segment start and
    # displacement separately used to round the first distance one ULP higher.
    points = np.array([[135.24974428765864, 14.301926422989478],
                       [135.07485652455898, 14.427596029318217],
                       [134.90129433565377, 14.555090132002448]])
    arc = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    path = RoutePolyline((("a", "b", 0),), points, arc, (arc[-1],))
    ego = [136.59352111816406, 14.338032722473145, -5.193763256072998, 6.487332344055176,
           2.3870634567035625, 4.515, 1.852]
    following = [105.61558532714844, -26.31773567199707, 5.243084907531738, 5.644476413726807,
                 .8698384128693455, 4.515, 1.852]
    projection = path.projection(following[:2], following[4])
    assert projection.s_m == pytest.approx(arc[1])
    np.testing.assert_allclose(projection.tangent, (points[1] - points[0]) / arc[1])
    result = scenes.margins([dict(ego=ego, following=following)], ["following"], path)
    assert result["rss"] == pytest.approx(-.11328656404967785, abs=1e-12)
    assert result["error"] < 1e-12


@pytest.mark.skipif(not gmm.MODELS.exists(), reason="Local recording models unavailable")
def test_recorded_models_and_partitions():
    bundle = read_json(gmm.MODELS)
    assert bundle["reg_covar"] == .05**2
    assert bundle["recordings"] == read_json(gmm.NATURAL / "recordings.json")
    centers = bundle["inD_centers"]
    assert set(centers) == {f"{i:02d}" for i in range(33)}
    for info in centers.values():
        assert info["n_cross"] >= 20 and np.isfinite(info["center_xy"]).all() and len(info["center_xy"]) == 2
    for domain in ("inD", "rounD"):
        for i in range(gmm.RECORDINGS[domain][0]):
            for suffix in ("tracks", "tracksMeta", "recordingMeta"):
                key = (gmm.DATA / domain / "data" / f"{i:02d}_{suffix}.csv").as_posix()
                assert len(bytes.fromhex(bundle["inputs"][key])) == 32
    for domain, (total, held_out) in gmm.RECORDINGS.items():
        groups = bundle["recordings"][domain]
        assert sum(map(len, groups)) == len(set(sum(groups, []))) == total
        assert len(groups[2]) == held_out
    for scene in gmm.SCENES:
        model = bundle["models"][scene]
        groups = bundle["recordings"][scene.split("_")[0]]
        for ids, split in zip(model["observed_recordings"], groups, strict=True):
            assert ids and set(ids).issubset(split)
        assert np.isfinite([model["train_ll"], model["val_ll"], model["test_ll"]]).all()
        assert [c["components"] for c in model["candidates"]] == list(gmm.COMPONENTS)
        assert model["val_ll"] == max(c["val_ll"] for c in model["candidates"])
        assert np.isclose(sum(model["weights"]), 1.)
        assert np.linalg.cholesky(model["covariances"]).shape == (model["components"], 6, 6)


@pytest.mark.skipif(not gmm.REG.exists(), reason="Local pilot registration unavailable")
def test_registration_and_empty_road_accounting():
    reg = gmm.protocol()
    assert reg["physics_hz"] == 50 and reg["control_hz"] == 10 and reg["horizon"] == 150
    assert (len(reg["history"]), len(reg["targets"])) == (6, 8)
    audit = read_json(gmm.AUDIT)
    empty = gmm.empty_summary(audit)
    assert empty["n"] == 504 and empty["crashes"] == 0 and empty["min_progress_m"] > 0
    assert empty["topologies"]["SSSS"]["offroad"] == 0
    assert empty["offroad"] == sum(row["offroad"] for row in empty["topologies"].values())
    assert empty["passed"] == (empty["offroad"] == empty["collisions"] == 0)
    assert all(r["n"] == 126 for r in empty["topologies"].values())
    for topo, stats in empty["topologies"].items():
        assert (stats["conflict_cleared"] > 0) == (topo in ("SX", "O"))
    assert len({tuple(c["physical_key"]) for plan in reg["plans"].values() for c in plan["cases"]}) == 900
    for s, plan in reg["plans"].items():
        assert len(plan["cases"]) == len({tuple(c["physical_key"]) for c in plan["cases"]}) == 150
        assert plan["overlap"] == 0 and plan["old_rows"] > 0
        assert plan["attempts"] == 150 + sum(plan["rejected"].values())
        for case in plan["cases"]:
            assert case["row"][0] in range(scenes.VARIANTS[s])
            np.testing.assert_allclose(gmm.physical(s, np.array(case["features"])), case["row"][1:])
            evidence = case["clearance"]
            assert min(evidence["spawn_m"]) > .6
            assert evidence["background_m"] - evidence["between_samples_bound_m"] > .8


@pytest.mark.skipif(not gmm.REG.exists(), reason="Local pilot registration unavailable")
def test_resume_checks_identity_without_stepping(monkeypatch):
    name = "target_linear_mpc"
    path = gmm.native_path(gmm.LVD, name, 0)
    if not path.exists():
        pytest.skip("No local execution to resume")
    before = sha256_file(path)
    monkeypatch.setattr(scenes, "execute", lambda *_: pytest.fail("Existing case was rerun"))
    row = read_json(gmm.REG)["plans"][gmm.LVD]["cases"][0]["row"]
    job = (sha256_file(gmm.REG), gmm.LVD, 0, row, name)
    assert 0 <= gmm.pilot_case(job) < 1e-12
    with pytest.raises(ValueError, match="Invalid native"):
        gmm.pilot_case(("incorrect", *job[1:]))
    assert sha256_file(path) == before


@pytest.mark.skipif(not gmm.REPORT.exists(), reason="Local pilot not yet summarized")
def test_native_evidence_and_canonical_report():
    summary = read_json(gmm.SUMMARY)
    assert summary["registration_sha256"] == sha256_file(gmm.REG)
    assert summary["inD_centers"] == read_json(gmm.MODELS)["inD_centers"]
    assert summary["empty"] == gmm.empty_summary(read_json(gmm.AUDIT))
    total = summary["pilot"]
    assert total["n"] == 12600 and total["background_contact"] == total["nonfinite"] == 0
    assert 0 <= total["max_error"] < 1e-12
    for field in ("n", "offroad", "collisions", "conflict_cleared"):
        assert total[field] == sum(r[field] for r in summary["scenes"].values())
    for scene in gmm.SCENES:
        row = summary["scenes"][scene]
        assert row["n"] == 2100 and list(row["ads"]) == list(gmm.ADS)
        assert row["collisions"] == row["history"]["collisions"] + row["targets"]["collisions"]
        assert (row["conflict_cleared"] > 0) == (scene in scenes.CLEARANCE_SCENES)
        assert row["conflict_cleared"] == sum(c["conflict_cleared"] for c in row["ads"].values())
        for cell in row["ads"].values():
            assert cell["n"] == 150 and cell["collision_rate"] == cell["collisions"] / 150
            assert 0 <= cell["steering_flip_rate"] <= 1 and np.all(np.diff(cell["rss_quantiles"]) >= 0)
    for scene in (gmm.LVD, gmm.CUT):
        record = read_json(gmm.native_path(scene, "target_linear_mpc", 0))
        trace = record["trace"]
        offsets = sorted(set(round(car[1] - trace[0]["ego"][1], 5) for car in trace[0].values()))
        if scene == gmm.CUT:
            assert offsets == list(scenes.LANES)
        else:
            assert len(offsets) == 2 and 0 in offsets and max(map(abs, offsets)) == 3.5
        path = scenes.straight(fake_straight())[1]
        path.points[:, 0] += 10.
        result = scenes.margins(trace, scenes.ROLES[scene], path)
        assert abs(result["rss"] - record["rss"]) < 1e-12
    report = gmm.REPORT.read_text(encoding="utf-8")
    assert report == gmm.markdown(summary)
    assert "RQ5-S1b" in report and "conflict_cleared" in report
    assert ("空路零出界验收未通过" in report) == (not summary["empty"]["passed"])
    assert all(label in report for label in (*gmm.ADS.values(), *gmm.TITLES.values()))
    for term in ("HRT-JF", "Risk-UCB", "target_", "md_", "_hist", "_round", "_inter", "坐标"):
        assert term not in report


@pytest.fixture(scope="module")
def registration():
    if not gmm.MODELS.exists():
        pytest.skip("Local naturalistic bank unavailable")
    return bank.validate_registration(read_json(bank.REG))


def test_bank_exclusions_and_public_features(registration):
    pilot, old = gmm.protocol(), gmm.existing_cases()
    assert registration["pilot_sha256"] == sha256_file(gmm.REG)
    assert registration["models_sha256"] == sha256_file(gmm.MODELS)
    saved = registration["code_sha256"]
    current = bank.code_hashes()
    assert bank.source_contract_matches(saved, current)
    for key in current:
        assert not bank.source_contract_matches(saved, {**current, key: "tampered"})
    assert registration["history"] == list(gmm.ADS)[:6]
    assert registration["targets"] == list(gmm.ADS)[6:]
    seen = {tuple(c["physical_key"]) for p in pilot["plans"].values() for c in p["cases"]}
    assert len(seen) == 900
    for j, scene in enumerate(gmm.SCENES):
        plan = registration["plans"][scene]
        designs = {int(i): scenes.Geometry((), v["stations"])
                   for i, v in plan["routes"]["variants"].items()}
        excluded = {gmm.exclusion_key(scene, r, designs[0 if scene in (gmm.LVD, gmm.CUT) else r[0]], True)
                    for r in old[scene]}
        assert len(excluded) == plan["excluded"]["existing"] > 0
        excluded.update(gmm.exclusion_key(scene, c["row"], designs[c["row"][0]])
                        for c in pilot["plans"][scene]["cases"])
        for stage, seed, n in (("history", 54020, 600), ("target", 55020, 1200)):
            batch = plan[stage]
            assert batch["seed"] == seed + j and batch["accepted"] == len(batch["cases"]) == n
            keys = {gmm.exclusion_key(scene, c["row"], designs[c["row"][0]]) for c in batch["cases"]}
            assert len(keys) == n and keys.isdisjoint(excluded)
            excluded.update(keys)
            physical = {tuple(c["physical_key"]) for c in batch["cases"]}
            assert len(physical) == n and seen.isdisjoint(physical)
            seen.update(physical)
            domain, cases = models.public(registration, scene, stage)
            x = domain.features(cases)
            assert x.shape == (n, 6 + scenes.VARIANTS[scene]) and np.isfinite(x).all()
            assert 0 <= x.min() <= x.max() <= 1 and np.all(x[:, 6:].sum(1) == 1)
            for case, design in zip(cases, batch["cases"], strict=True):
                assert [int(case.categories["variant"]), *case.parameters.values()] == design["row"]
            for variant in designs:
                case = next(c for c in cases if c.categories["variant"] == str(variant))
                graph = models.naturalistic_graph(case, plan["routes"])
                assert graph.x.shape[1] == 8 and graph.x.isfinite().all()
                assert graph.edge_attr.shape == (graph.edge_index.shape[1], 3)
                assert graph.edge_attr.isfinite().all() and graph.edge_index.max() < len(graph.x)
                assert 0 <= graph.edge_graph_index.min() <= graph.edge_graph_index.max() < len(graph.edge_attr)
    assert len(seen) == 11700
    assert registration["plans"][gmm.LVD]["target"]["rejected"]["nominal_route_end"] == 1


def test_shard_resume_and_replay_ranking(registration, tmp_path, monkeypatch):
    monkeypatch.setattr(bank, "BANKS", tmp_path)
    monkeypatch.setattr(bank, "cells", lambda: [(gmm.LVD, "history", bank.HISTORY[0])])
    cell = tmp_path / gmm.LVD / "history" / bank.HISTORY[0]
    cell.mkdir(parents=True)
    bank.shard_path(cell, 200).touch()
    assert [job[3] for job in bank.pending(registration)] == [0, 400]
    (cell / "resources.json").touch()
    assert not list(bank.pending(registration))
    rows = [dict(index=i, collision=i in (1, 13), offroad=i in (0, 13),
                 steering_flip_rate=0. if i in (0, 10, 11) else .1) for i in range(14)]
    assert bank.replay_indices(rows) == [1, 2, 3, 4, 5, 6, 7, 10, 11, 13]


def test_history_only_audit_hook(registration):
    # Audit hooks are permanent. Exercise real opens inside a disposable interpreter.
    code = """
import gzip
import os
import sys
from functools import partial
from experiments.manifold_transfer import naturalistic_gmm_models as m
scene = m.gmm.LVD
allowed = m.training_inputs(scene, 'm4')
reads = set()
sys.addaudithook(partial(m.historical_io, allowed=allowed, output=m.MODELS/scene/'m4', reads=reads))
assert m.read_json(m.bank.REG)['n_eval'] == 1200
assert len(m.read_json(m.bank.BANKS/scene/'history'/'md_ppo_expert'/'trials.json.gz')) == 600
assert len(reads) == 2
for name in m.gmm.SCENES:
    root = m.bank.BANKS/name
    target = root/'history'/'..'/'target'/m.bank.TARGETS[0]
    for path in (target/'trials.json.gz', target/'replays.json.gz', target/'resources.json',
                 root/'history'/'route_idm_mobil'/'trials.json.gz', m.bank.SUMMARY, m.gmm.SUMMARY,
                 m.gmm.REG, m.bank.COST, m.bank.BANKS/scene/'history'/'md_ppo_expert'/'replays.json.gz'):
        for op in (lambda: path.open('rb'), lambda: gzip.open(path.resolve(), 'rb'),
                   lambda: os.open(os.fsencode(path), os.O_RDONLY), lambda: os.scandir(path.parent)):
            try:
                op()
            except PermissionError:
                continue
            raise AssertionError(path)
assert len(reads) == 2
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True, cwd=bank.ROOT)


def test_compact_trial_rejects_corruption(registration):
    scene, stage, name = gmm.LVD, "history", "md_ppo_expert"
    trial = read_json(bank.BANKS / scene / stage / name / "trials.json.gz")[0]
    args = (sha256_file(bank.REG), scene, stage, name, 0, registration["plans"][scene][stage]["cases"][0])
    bank.check_trial(trial, *args)
    for injury in (dict(index=1), dict(background_contact=True), dict(nonfinite=1), dict(error=-1e-15),
                   dict(error=1e-12), dict(spawn_gaps=[.6, 1., 2.]), dict(min_clearance_m=np.nan),
                   dict(physical_key=[]), dict(trace_sha256="")):
        with pytest.raises(ValueError):
            bank.check_trial(trial | injury, *args)


def test_bank_summary_and_all_sealed_cells(registration):
    summary = read_json(bank.SUMMARY)
    token = sha256_file(bank.REG)
    assert summary["registration_sha256"] == token and summary["collection_sha256"] == sha256_file(bank.COST)
    assert summary["executions"] == {"history": 21600, "target": 57600}
    assert summary["workers"] == 16 and list(summary["scenes"]) == list(gmm.SCENES)
    assert summary["runs"] == read_json(bank.COST)["runs"]
    assert not list(bank.pending(registration)) and not list(bank.BANKS.rglob("shard_*"))
    all_cells = []
    for scene, row in summary["scenes"].items():
        assert list(row) == list(gmm.ADS)
        for stage, names in bank.ROSTER.items():
            for name in names:
                cell = bank.verify_cell(registration, token, scene, stage, name)
                assert cell == row[name] and cell["n"] == (600 if stage == "history" else 1200)
                assert cell["collision_rate"] == cell["collisions"] / cell["n"]
                assert cell["background_contact"] == cell["nonfinite"] == 0 and cell["min_spawn_m"] > .6
                assert 0 <= cell["max_error"] < 1e-12 and 0 <= cell["replays"] - cell["collisions"] <= 8
                assert cell["simulation_s"] > 0 and cell["peak_worker_bytes"] > 0
                all_cells.append(cell)
    total = summary["total"]
    assert len(all_cells) == 84 and total["n"] == 79200
    assert total["background_contact"] == total["nonfinite"] == 0
    assert total["max_error"] == max(c["max_error"] for c in all_cells) < 1e-12
    assert total["pool_wall_s"] > 0 and total["sampled_peak_rss_bytes"] > 0
    for key in ("n", "collisions", "offroad", "conflict_cleared", "worker_s", "simulation_s", "replays"):
        assert total[key] == pytest.approx(sum(c[key] for c in all_cells))


def test_invalid_covariance_or_mean_rejected():
    prior = dict(names=["a"], weights=[1.], means=np.zeros((1, 1200, 2)),
                 blocks=np.zeros((1, 1200, 2, 2)))
    assert models.validate_prior(prior, ["a"]) == 0
    prior["blocks"][0, -1, 1, 1] = -1.1e-10
    with pytest.raises(ValueError, match="Indefinite"):
        models.validate_prior(prior, ["a"])
    prior["means"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid prior"):
        models.validate_prior(prior, ["a"])


@pytest.mark.parametrize("scene", gmm.SCENES)
@pytest.mark.parametrize("subset", ["m6", "m4"])
def test_offline_models_and_receipts(registration, scene, subset):
    import torch

    from testing_methods.baselines import recent
    from testing_methods.common.response import archive_fingerprints
    from testing_methods.history_transfer.joint_learning import load

    models.initialize_worker()
    summary = read_json(models.SUMMARY)
    assert summary["bank"] == sha256_file(bank.REG) and summary["new_physical_calls"] == 0
    saved = summary["scenes"][scene][subset]
    folder = models.MODELS / scene / subset
    history = models.archives(registration, scene, subset)
    names = list(gmm.ADS)[:6] if subset == "m6" else [
        "target_linear_mpc", "md_ppo_expert", "copo_inter", "ippo_inter"]
    assert [a.source_id for a in history] == names
    assert all(a.role == "history" and len(a.collision) == 600 and np.isfinite(a.continuous_margin).all()
               and np.isfinite(a.safety[:, 0]).all() and np.isposinf(a.safety[:, 1]).all() for a in history)
    spec = read_json(folder / "registration.json")
    expected = models.protocol(registration, history, subset)
    assert models.matches_protocol(spec, expected)
    assert not models.matches_protocol(spec, {**expected, "code": {}})
    assert not models.matches_protocol(spec, {**expected, "bank": "changed"})
    assert spec["config"]["budget"] == 180 and spec["lambda_r"] == .1
    fingerprints = archive_fingerprints(history)
    assert spec["history"] == fingerprints
    for run in saved["runs"]:
        assert run["audit"] == "sys.addaudithook" and run["wall_s"] > 0
        assert run["registration"] == sha256_file(folder / "registration.json")
        assert {bank.ROOT / p for p in run["reads"]} == models.training_inputs(scene, subset)
        assert all("/target/" not in p and "replays" not in p for p in run["reads"])
        path = folder / ("scenario_fuzz" if run["job"] == "graph" else "") / "run.json"
        assert run == read_json(path)
    assert {r["job"] for r in saved["runs"]} == ({"m6", "graph"} if subset == "m6" else {"m4"})
    domain, cases = models.public(registration, scene, "target")
    x = domain.features(cases)
    for branch in (["joint", "collision"] if subset == "m6" else ["joint"]):
        directory = folder / branch
        receipt = read_json(directory / "receipt.json")
        assert receipt == saved["models"][branch]
        assert receipt["model"] == sha256_file(directory / "target_kernel.pt")
        assert receipt["prior"] == sha256_file(directory / "prior.json.gz")
        assert receipt["training_s"] > 0 and receipt["prior_s"] > 0
        _, state = load(directory / "target_kernel.pt")
        assert state["history_fingerprints"] == fingerprints
        assert state["config"]["historical_rss"] == (branch == "joint")
        assert (state["margin_scale"] is None) == (branch == "collision")
        prior = read_json(directory / "prior.json.gz")
        assert prior["names"] == names and np.isfinite(prior["means"]).all()
        blocks = np.asarray(prior["blocks"])
        assert blocks.shape == (len(names), 1200, 2, 2) and np.isfinite(blocks).all()
        np.testing.assert_allclose(blocks, blocks.swapaxes(-1, -2), rtol=0, atol=1e-12)
        assert np.linalg.eigvalsh(blocks).min() == receipt["min_eigenvalue"] >= -1e-10
    for arm in ("hyperbo", "atslg"):
        receipt = read_json(folder / f"{arm}.json")
        assert receipt == saved["models"][arm]
        assert receipt["model"] == sha256_file(folder / f"{arm}.pt")
        assert receipt["history"] == fingerprints and receipt["training_s"] > 0
        state = torch.load(folder / f"{arm}.pt", weights_only=True, map_location="cpu")
        gp = recent.frozen_gp(arm, torch.from_numpy(x[:16]), state)
        assert all(t.isfinite().all() for t in gp if t is not None)
    receipt = read_json(folder / "cache_receipt.json")
    assert receipt == saved["models"]["cache"] and receipt["history"] == fingerprints
    assert receipt["rgpe"] == sha256_file(folder / "rgpe.json.gz")
    assert receipt["static"] == sha256_file(folder / "static.json.gz")
    assert len(models.load_rgpe(folder)[2]) == len(names)
    p = np.asarray(read_json(folder / "static.json.gz")["probabilities"])
    assert p.shape == (1200,) and np.all((p >= 0) & (p <= 1))
    if subset == "m6":
        from testing_methods.baselines.scenario_fuzz import model, pool

        graph = folder / "scenario_fuzz"
        receipt = read_json(graph / "receipt.json")
        assert receipt == saved["models"]["scenario_fuzz"]
        assert receipt["model"] == sha256_file(graph / "risk.pt")
        assert receipt["routes"] == sha256_file(graph / "routes.json.gz")
        routes = read_json(graph / "routes.json.gz")
        assert routes == registration["plans"][scene]["routes"]
        classifier, checkpoint = model.load(graph / "risk.pt")
        assert checkpoint["history_fingerprints"] == fingerprints
        assert checkpoint["graph_definition"]["routes"] == receipt["routes"]
        assert checkpoint["training_rows"] == 2880 and checkpoint["validation_rows"] == 720
        assert len(checkpoint["curve"]) == model.DEFAULT.epochs
        prob = pool.probabilities(classifier, cases[:8], graph_fn=lambda c: models.naturalistic_graph(c, routes))
        assert prob.shape == (8,) and np.all((prob >= 0) & (prob <= 1))


def test_frozen_isolated_protocol():
    from experiments.manifold_transfer import naturalistic_gmm_eval as replay
    from experiments.manifold_transfer.evaluate import frozen

    digest, cfg = frozen()
    assert digest == replay.ANCHOR == "05755dd67dbec6cf14c5da093aed877fb79da63dc682ed6b4da9f2f27057001a"
    assert replay.check_lock() == cfg
    assert cfg.w0 == cfg.share_target == (.5, .25, .25)
    assert (cfg.k, cfg.acquisition, cfg.kappa) == (4, "reducible_lq", .5)
    assert replay.BUDGET == 180 and replay.SEEDS == [11, 23, 37, 53, 71]
    assert tuple(map(len, replay.PROTOCOLS.values())) == (20, 9, 7)
    for event in ("open", "os.scandir", "os.listdir"):
        for path in (bank.SUMMARY, replay.PAID, bank.BANKS / gmm.LVD / "target", gmm.DATA):
            with pytest.raises(PermissionError):
                replay.selector_io(event, (str(path.resolve()),))


@pytest.mark.parametrize("t0", [5, 20])
def test_censored_and_undefined_endpoints(t0):
    from experiments.manifold_transfer.naturalistic_gmm_eval import outcome

    labels = np.zeros(1200, bool)
    task = dict(labels=labels, outside=np.ones_like(labels), groups=[])
    order = list(range(180))
    v, counts, error = outcome(task, order, t0)
    assert not counts.any() and error == 0 and v["hits180"] == 0
    for k in ("aurc", "efficiency", "r100", "uu100", "cluster100", "q50", "q90",
              "reach50", "reach90", "restricted50", "restricted90", "censor50", "censor90"):
        assert v[k] is None
    labels[[4, 9, 179, 181]] = True
    v, counts, error = outcome(task, order, t0)
    assert error < 1e-12 and v["aurc"] == pytest.approx(np.mean(counts[t0:]) / 4)
    assert v["hits10"] == v["hits100"] == 2 and v["hits180"] == 3
    assert v["q50"] == v["restricted50"] == 10 and v["reach50"] == 1
    assert v["q90"] is None and v["restricted90"] == 180 and v["censor90"] == 1


def test_held_out_recordings_and_density():
    from experiments.manifold_transfer import naturalistic_gmm_eval as replay

    test, ref = read_json(replay.TEST), read_json(gmm.MODELS)
    assert test["split"] == 2 and test["seed"] == 202 and test["reg_covar"] == .05 ** 2
    assert test["source"] == sha256_file(gmm.MODELS) and test["new_physical_calls"] == 0
    for domain, ids in test["recordings"].items():
        groups = ref["recordings"][domain]
        assert ids == groups[2] and len(ids) == gmm.RECORDINGS[domain][1]
        assert set(ids).isdisjoint(groups[0] + groups[1])
    for scene in gmm.SCENES:
        mix, model = test["models"][scene], ref["models"][scene]
        assert mix["n"] == model["samples"][2]
        assert mix["recordings"] == model["observed_recordings"][2]
        assert mix["components"] == model["components"]
        assert np.linalg.eigvalsh(mix["covariances"]).min() >= .05**2 - 1e-12
        lo, hi = np.array(models.BOUNDS[scene]).T
        sample = np.random.default_rng(202).uniform(lo, hi, (64, 6))
        x = replay.recorded_features(scene, sample, mix)
        scores = replay.test_scores(scene, sample, mix)
        assert scores[:, 0].mean() == pytest.approx(gmm.likelihood(x, mix))
        np.testing.assert_allclose(scores[:, 1] - scores[:, 0], np.log(mix["scale"]).sum(), atol=1e-11)
        assert (scores[:, 2] <= scores[:, 3]).all()
        for column, box in enumerate(("box95", "box99"), 2):
            lower, upper = mix[box]
            np.testing.assert_array_equal(scores[:, column], ((lower <= x) & (x <= upper)).all(1))


@pytest.fixture(scope="module")
def benchmark():
    from experiments.manifold_transfer import naturalistic_gmm_report as report

    return read_json(report.RESULT)


def test_complete_paid_ledgers_and_numpy_audits(benchmark):
    from experiments.manifold_transfer import naturalistic_gmm_eval as replay

    # Re-open every sealed receipt, verify each hash and native disclosure,
    # then independently replay the pre-disclosure recursion for all manifold arms.
    rows, files = replay.evaluation()
    assert files == benchmark["files"] and rows == benchmark["rows"]
    assert benchmark["ledgers"] == 8640 and benchmark["paid_queries"] == 1420800
    assert benchmark["calibration"] == replay.ANCHOR and benchmark["new_physical_calls"] == 0
    assert 0 <= benchmark["max_error"] < 1e-9
    total = audits = 0
    for mode, batch in rows.items():
        assert len(batch) == len({(r["ads"], r["scene"], r["seed"]) for r in batch}) == 240
        for r in batch:
            assert r["new_physical_calls"] == 0 and r["calibration"] == replay.ANCHOR
            assert r["error"] == max(r["errors"].values()) < 1e-9
            assert set(r["methods"]) == set(replay.PROTOCOLS[mode]) == set(r["paid_feedback_hash"])
            assert all(len(bytes.fromhex(h)) == 32 for h in r["paid_feedback_hash"].values())
            total += sum(m["paid"] for m in r["methods"].values())
            audits += len(set(replay.MANIFOLD).intersection(r["errors"]))
    assert total == benchmark["paid_queries"] and audits == 2160


def test_all_tasks_and_zero_collision_accounting(benchmark):
    from experiments.manifold_transfer import naturalistic_gmm_report as report

    for mode, t0 in (("discovery", 20), ("cold_start", 5)):
        rows = benchmark["rows"][mode]
        assert sum(r["total_collisions"] == 0 for r in rows) == 6 * 5
        for r in rows:
            order = np.random.default_rng(r["seed"]).permutation(1200).tolist()
            assert r["initial"] == order[:t0]
            assert r["methods"]["random"]["selected_indices"] == order[:180]
            for arm, values in r["methods"].items():
                idx = values["selected_indices"]
                assert idx[:t0] == order[:t0] and len(set(idx)) == len(idx) == 180
                assert values["hits180"] == len(values["hits_at"]) == values["hits"]
                assert values["execution_s"] > 0 and values["wall_s"] > 0
                if arm != "random":
                    assert np.isfinite(values["nll"]) and 0 <= values["brier"] <= 1
                if r["total_collisions"] == 0:
                    assert all(values[k] is None for k in (*report.RECALL, *report.CENSORED))
                    assert all(values[k] == 0 for k in report.HITS)
                else:
                    assert 0 <= values["aurc"] <= values["efficiency"] <= 1 + 1e-12
                    for k in (50, 90):
                        assert (values[f"q{k}"] is None) == values[f"censor{k}"]
                        assert values[f"reach{k}"] + values[f"censor{k}"] == 1
        groups = benchmark["groups"][mode]
        for name, n, blocks in (("positive", 42, 8), ("sparse", 20, 7), ("low", 26, 8)):
            assert groups[name]["positive"] == n and groups[name]["blocks"] == blocks
            for pair in groups[name]["manifold"].values():
                assert pair["aurc"]["n_ads"] == blocks
                assert pair["aurc"]["tasks"] == sum(pair["aurc"]["wtl"]) == n
        assert groups["all"]["manifold"]["strict"]["nll"]["tasks"] == 48
        assert groups["all"]["manifold"]["random"]["hits180"]["tasks"] == 48


def test_whole_ads_replicates_and_sensitivities(benchmark):
    from experiments.manifold_transfer import naturalistic_gmm_report as report

    assert benchmark["bootstrap"] == {"draws": 10000, "seed": 202, "unit": "ADS"}
    groups = benchmark["groups"]["discovery"]
    assert [groups[k]["blocks"] for k in ("no_idm", "planning", "learning")] == [7, 3, 5]
    assert groups["clean"] == groups["no_cl_roundabout"] and groups["clean"]["positive"] == 41
    assert set(groups["positive"]["manifold_m4"]) == set(report.M4_REFERENCES)
    for name in ("positive", "sparse", "no_idm", "clean"):
        group = groups[name]
        rows = [r for r in benchmark["rows"]["discovery"] if [r["ads"], r["scene"]] in group["cells"]]
        for ref in ("hyperbo", "manifold_m4", "prob_ucb"):
            pair = group["manifold"][ref]["aurc"]
            delta = []
            for ads in sorted({r["ads"] for r in rows}, key=report.ADS.get):
                tasks = [np.mean([r["methods"]["manifold"]["aurc"] - r["methods"][ref]["aurc"]
                                  for r in rows if r["ads"] == ads and r["scene"] == s])
                         for s in {r["scene"] for r in rows if r["ads"] == ads and r["total_collisions"]}]
                if tasks:
                    delta.append(np.mean(tasks))
            rng = np.random.default_rng(202)
            boot = rng.choice(delta, size=(10000, len(delta))).mean(1)
            assert pair["estimate"] == pytest.approx(np.mean(delta))
            np.testing.assert_allclose(pair["interval"], np.quantile(boot, [.025, .975]), atol=1e-12)


def test_naturalistic_benchmark_provenance_and_terminology(benchmark):
    from experiments.manifold_transfer import naturalistic_gmm_report as report
    from experiments.plotting.manuscript.theme import _find_forbidden_hits

    text = report.REPORT.read_text(encoding="utf-8")
    assert text == report.markdown(benchmark) and _find_forbidden_hits(text) == []
    assert all(s in text for s in (*report.ADS, *report.METHOD.values(), *report.SCENE.values()))
    reality = benchmark["reality"]
    assert len(reality["matched_cells"]) == 21
    assert reality["pooled"]["uniform"]["n"] == reality["pooled"]["candidates"]["n"] == 7200
    assert reality["pooled"]["wide_pool"]["n"] == 1882
    for arm in report.METHOD:
        scores = reality["pooled"][arm]
        assert scores["n"] == sum(r["methods"][arm]["hits"] for r in benchmark["rows"]["discovery"])
        assert 0 <= scores["box95"] <= scores["box99"] <= 1
