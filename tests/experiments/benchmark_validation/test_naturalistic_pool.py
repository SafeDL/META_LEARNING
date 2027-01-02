"""Small sealed-design checks, synthetic replay and pinned one-case diagnostics."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys

import pytest

from experiments.benchmark_validation import naturalistic_pool_design as d, naturalistic_pool as r
from experiments.storage import freeze, read_json

PINNED = Path("cache/metadrive_agents/runtime").resolve()
native_only = pytest.mark.skipif(
    Path(sys.prefix).resolve() != PINNED or not (PINNED.parent/"metadrive/metadrive").is_dir(),
    reason="Requires pinned MetaDrive 0.4.3 and Panda3D 1.10.13")


def test_public_exclusions_and_seeds():
    assert len(d.HISTORY) == 6 and len(d.EXISTING_TARGETS) == 8
    assert d.SEEDS == dict(screen=63020, history=64020, target=65020)
    seeds, physical = set(), set()
    for scene in d.SCENES:
        plan = d.generate_pool_specs(scene, dict.fromkeys(d.COUNTS, 4))
        excluded = d.load_existing_exclusions(scene)
        sizes = plan["audit"]["excluded"]
        assert len(excluded) == sum(sizes.values()) == sizes["legacy"]+1950
        assert plan["audit"]["overlap"] == 0
        assert d.verify_disjoint_pools(scene, plan, shared=physical) == plan["audit"]
        for split in d.COUNTS:
            seeds.add(plan[split]["seed"])
            assert excluded.isdisjoint(tuple(c["exclusion_key"]) for c in plan[split]["cases"])
        plan["history"]["cases"][1] = plan["target"]["cases"][0]
        with pytest.raises(ValueError, match="Overlapping"):
            d.verify_disjoint_pools(scene, plan)
    assert len(seeds) == 18 and len(physical) == 72


def test_thresholds_and_statistics():
    assert d.GATE == r.coupled_traffic.GATE == dict(
        min_hits=5, max_hits=24, max_noncollision_offroad=7, max_background=0,
    )
    assert d.COUNTS == dict(screen=150, history=600, target=1200)
    empty = dict(collision=False, offroad=False, progress_m=1., background_contact=False)
    for hits, off, passed in [(4, 0, False), (5, 7, True), (24, 0, True), (25, 0, False), (10, 8, False)]:
        rows = [dict(empty, collision=i<hits, offroad=i>=150-off) for i in range(150)]
        assert d.assess(rows, [empty])["passed"] == passed
    rows = [dict(empty, collision=i<10) for i in range(150)]
    for change in (dict(progress_m=0), dict(collision=True), dict(offroad=True)):
        assert not d.assess(rows, [dict(empty, **change)])["passed"]
    rows[-1]["background_contact"] = True
    assert not d.assess(rows, [empty])["passed"]
    assert d.paired_block_stats(range(1, 13))["p"] == 2**-11
    for x in ([1, -2, 4, 3], [0, 0], [1, 1, -1]*4):
        v = d.paired_block_stats(x)
        assert v["p_min"] == 2**(1-len(x))
        assert v["max_error"] < 1e-12
        assert v["p"] == sum(abs(sum(a*b for a, b in zip(s, x))) >= abs(sum(x))
                             for s in product([-1, 1], repeat=len(x)))/2**len(x)


@pytest.mark.parametrize("ads,route", list(zip(d.NEW_NONLEARNING, ("beam", "nonlinear_trajectory", "uct"))))
def test_route_defaults(ads, route):
    policy = r.ExtendedRouteDriver(None, ads).driver.policy
    assert policy.route == route and policy.parameters == r.PARAMS[ads]
    assert all(value > 0 for value in policy.parameters.values())


def synthetic(scene, ads, row, empty, root):
    value = int(100000*row[1])
    collision = not empty and value % 11 == 0
    rss = (value % 17 - 7)/10
    return dict(scene=scene, ads=ads, row=row, collision=collision, background_contact=False,
                offroad=False, progress_m=12., error=0., wall_s=.1, trace_sha256=r.digest(row),
                contacts=[[1, ["a"], []]] if collision else [], clearance=.5,
                margins={} if empty else dict(a=rss, b=rss+1), rss=None if empty else rss)


def test_partial_admission_and_fallback(tmp_path, monkeypatch):
    scenes = d.SCENES[:2]
    reg = dict(plans=dict.fromkeys(scenes), sha256="unit", new_targets=d.DEFAULT_NEW_TARGETS,
               allow_partial=False)
    good = dict(collision=False, offroad=False, progress_m=2., background_contact=False)
    failure = set(r.CACHED)

    def bank(root, reg, scene, split, ads, status):
        assert split == status == "screen"
        bad = scene == scenes[1] and (ads == "route_beam" or ads in failure)
        return ([dict(good, collision=i<8) for i in range(150)], [dict(good, offroad=bad)],
                dict(failures=[]))

    monkeypatch.setattr(r, "bank", bank)
    matrix = r.admission_matrix(tmp_path, reg)
    assert matrix["learning_status"] == "train_learning_required"
    assert matrix["cells"][scenes[0]]["route_beam"] == "skipped_not_admitted"
    assert matrix["reports"]["bcql"][scenes[1]]["reasons"] == ["empty_road"]
    reg["allow_partial"] = True
    matrix = r.admission_matrix(tmp_path, reg)
    assert matrix["cells"][scenes[0]]["route_beam"] == "external_validity"
    assert matrix["cells"][scenes[1]]["route_beam"] == "skipped_not_admitted"
    failure.difference_update(("md_cpq_hist", "md_cdt"))
    matrix = r.admission_matrix(tmp_path, reg)
    assert matrix["slots"][-1] == "md_cdt"
    assert matrix["cells"][scenes[0]]["md_cdt"] == "primary"


@pytest.mark.parametrize("options, save_matrix", [
    ([], True),
    (["--ads", d.EXISTING_TARGETS[0]], False),
    (["--scenes", d.SCENES[0]], False),
    (["--shard-total", "2"], False),
])
def test_full_batch_matrix(tmp_path, monkeypatch, options, save_matrix):
    scenes = d.SCENES[:2]
    matrix = dict(slots=[], cells={s: dict.fromkeys(d.EXISTING_TARGETS, "primary") for s in scenes})

    def registration(args):
        args.scenes = args.scenes or scenes
        return dict(plans=dict.fromkeys(scenes), versions={}, weights={})

    monkeypatch.setattr(r, "registration", registration)
    monkeypatch.setattr(r, "runtime", dict)
    monkeypatch.setattr(r, "policy_pins", dict)
    monkeypatch.setattr(r, "admission_matrix", lambda root, reg: matrix)
    monkeypatch.setattr(r, "collect", lambda *args: None)
    r.main(["--stage", "collect_target", "--out-dir", str(tmp_path), *options])
    path = tmp_path / "admission_matrix.json"
    assert path.exists() == save_matrix
    if save_matrix:
        assert read_json(path) == matrix


def test_td3_on_synthetic_transitions(tmp_path, monkeypatch):
    import numpy as np
    import torch
    from types import SimpleNamespace

    class Sim:
        def __init__(self, config):
            assert config["vehicle_config"]["lidar"]["num_others"] == 2

        def reset(self, seed):
            return np.zeros(267, np.float32), {}

        def step(self, action):
            assert np.abs(action).max() <= 1
            return np.ones(267, np.float32), .5, False, False, {}

        def close(self):
            pass

    monkeypatch.setattr(r, "runtime", lambda: None)
    monkeypatch.setitem(sys.modules, "metadrive", SimpleNamespace(MetaDriveEnv=Sim))
    torch.set_num_threads(1)
    r.train_learning(SimpleNamespace(out_dir=tmp_path, steps=3, seed=123, device="cpu"))
    actor = r.td3_actor(267)
    actor.load_state_dict(torch.load(tmp_path/"td3_fresh/actor.pt", weights_only=True))
    assert r.checkpoint(tmp_path) and actor(torch.zeros(267)).shape == (2,)
    assert read_json(tmp_path/"td3_fresh/metadata.json")["actor_updates"] == 2


def test_synthetic_both_slices(tmp_path, monkeypatch):
    from experiments import query
    from testing_methods.baselines import recent
    scene, ads = d.SCENES[0], d.EXISTING_TARGETS[0]
    args = ["--out-dir", str(tmp_path), "--scenes", scene]

    def run(stage, *options):
        r.main(["--stage", stage, *args, *options])

    def plan(s, counts):
        return d.generate_pool_specs(s, counts, gate=lambda row: dict(
            spawn_m=[3., 5., 6.], background_m=3., between_samples_bound_m=.5))

    monkeypatch.setattr(r, "runtime", lambda: {"synthetic": True})
    monkeypatch.setattr(r, "gated_plan", plan)
    monkeypatch.setattr(r, "native", synthetic)
    monkeypatch.setattr(r, "SEEDS", (11,))
    fit = r.fit_joint
    monkeypatch.setattr(r, "fit_joint", lambda h, c: fit(h, replace(c, steps=6)))
    monkeypatch.setattr(recent, "STEPS", 3)
    # Exercise an actual spawn and audit hook for U1. Avoid fifteen more Windows
    # interpreter startups while retaining every selector, ledger and forecast.
    spawn, spawned = query.run_isolated, []

    def dispatch(selector, public, ledger):
        assert not ledger.allow_registration and selector is r.coupled_traffic.isolated
        if public["public"].get("arm") == "U1 v2" and not spawned:
            spawned.append(True)
            return spawn(selector, public, ledger)
        from types import SimpleNamespace
        client = SimpleNamespace(stopped=False, query=ledger.query)
        return public["selector"](oracle=client, **public["public"])

    monkeypatch.setattr(query, "run_isolated", dispatch)
    run("register", "--counts", "150,32,184")
    run("screen")
    for i in range(2):
        run("collect_hist", "--shard-total", "2", "--shard-index", str(i))
    run("train")
    outputs = {}
    for path in tmp_path.glob("train-*.json.gz"):
        outputs[path.name] = read_json(path)
        path.unlink()
    assert sorted(len(v["history"]) for v in outputs.values()) == [1, 6]
    freeze(tmp_path/"shard_0.json.gz", dict(outputs=outputs))
    for i in range(2):
        run("collect_target", "--ads", ads, "--shard-total", "2", "--shard-index", str(i))
    assert not (tmp_path/"admission_matrix.json").exists()
    for layer in r.SLICES:
        run("replay", "--ads", ads, "--slice", layer)
    run("aggregate", "--ads", ads)
    result = read_json(tmp_path/"summary.json.gz")
    targets = list(tmp_path.glob("collect-*-target-*.json.gz"))
    assert len(targets) == 2
    assert {read_json(p)["admission"] for p in targets} == {r.digest(result["admission_matrix"])}
    assert spawned and result["paired_prefixes"] == 2 and result["paid_feedback_hash"]
    assert result["nonfinite"] == result["rss_leak"] == result["new_physical_calls"] == 0
    assert result["max_error"] < 1e-12
    for layer in r.SLICES:
        assert result["primary_tests"][layer]["holm"] == 1.
        assert result["contrasts"][layer]["all"]["U1_v2 - Ours"]["NLL@20"]["B"] == 1
    data = read_json(next(tmp_path.glob("replay-*.json.gz")))
    assert set(data["runs"]) == set(r.ARMS)
    run_data = data["runs"]["U1_v2"]
    assert run_data["result"]["gate"] == "v2"
    run_data["query_ledger"][0]["feedback"]["safety"]["rss_margin"] = 1.
    run_data["paid_feedback_hash"] = r.digest(run_data["query_ledger"])
    _, cases = r.public(read_json(tmp_path/r.REG), scene, "target")
    truth = [dict(key=c.scenario_id, **synthetic(scene, ads, v["row"], False, tmp_path))
             for c, v in zip(cases, read_json(tmp_path/r.REG)["plans"][scene]["target"]["cases"])]
    with pytest.raises(ValueError, match="Forbidden"):
        r.measures(data["runs"], truth, 11)


@pytest.fixture(scope="module")
def registered(tmp_path_factory):
    folder = tmp_path_factory.mktemp("native")
    r.main(["--stage", "register", "--out-dir", str(folder), "--scenes", "highD_LVD", "inD_SCP",
            "--counts", "4", "4", "4"])
    return read_json(folder/r.REG)


@native_only
def test_native_gate(registered):
    assert registered["versions"]["metadrive"] == "0.4.3"
    assert len(registered["plans"]) == 2
    for scene, plan in registered["plans"].items():
        assert d.verify_disjoint_pools(scene, plan, dict.fromkeys(d.COUNTS, 4), gated=True)["overlap"] == 0


@native_only
@pytest.mark.parametrize("ads", d.NEW_NONLEARNING)
def test_native_planners(registered, ads):
    scene = "inD_SCP"
    row = registered["plans"][scene]["screen"]["cases"][0]["row"]
    for empty in (True, False):
        v = r.native(scene, ads, row, empty)
        print(ads, empty, v["steps"], v["error"], v["progress_m"])
        assert v["steps"] and v["observation_dim"] == 267
        assert not v["background_contact"] and v["error"] < 1e-12
        if not empty:
            assert min(v["margins"].values()) == v["rss"]


@native_only
@pytest.mark.parametrize("ads", r.CACHED)
def test_cached_diagnostic(registered, ads):
    scene = "highD_LVD"
    row = registered["plans"][scene]["screen"]["cases"][0]["row"]
    try:
        v = r.native(scene, ads, row, True)
    except Exception as exc:
        pytest.xfail(f"{ads} empty-road load/rollout failure: {type(exc).__name__} {exc}")
    print(ads, "empty", {k: v[k] for k in ("steps", "collision", "offroad", "progress_m", "error")})
    assert not v["background_contact"] and v["error"] < 1e-12
