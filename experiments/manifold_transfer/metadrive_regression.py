"""Native same-lineage revision study. Collect and admit before importing replay code."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import json

from . import platform_b_expand as platform

import numpy as np
import psutil
import torch

from controllers.metadrive.published import LegacyObservation, legacy_navigation, ppo_history_actor
from experiments.low_rate.metadrive import COPO, Ramp, ROLES
from experiments.low_rate.junction_conflicts import Junction
from experiments.metadrive_transfer.audit_feedback import recompute
from experiments.metadrive_transfer.feedback import minimum_envelope_clearance
from experiments.parallel import initialize_worker
from experiments.storage import freeze, read_json, sha256_file, write_json

OUT = platform.OUT.parent / "p2_metadrive_regression"
CHECK = OUT / "checkpoints"
TS, SB = "PPO-TS2C", "SB3-PPO"
FAMILIES = (TS, SB, "CCPPO", "CL-PPO", "IPPO")
WORKERS = 12
SEED = 202
ACTORS = {("CCPPO", 1): "ccppo_round", ("CL-PPO", 0): "cl_inter", (SB, 0): "md_ppo_hist"}


def checkpoints():
    saved = platform.CACHE / "TS2C/egpo_utils/saved_expert"
    sb = platform.CACHE / "AIM/aim/experiments/metadrive/metadrive_ppo_20m_steps.zip"
    return {
        TS: [saved / f"ppo_expert_{i}.npz" for i in (30, 70, 80)],
        SB: [sb, CHECK / "v1.zip", CHECK / "v2.zip"],
        **{a: [COPO / "best_checkpoints" / f"{key}_{name}.npz" for name in ("inter", "round")]
           for a, key in zip(FAMILIES[2:], ("ccppo", "cl", "ippo"), strict=True)}
    }


@lru_cache(None)
def network(family, index):
    path = checkpoints()[family][index]
    if family == SB:
        return 259, ppo_history_actor(path)
    with np.load(path, allow_pickle=False) as data:
        if family == "CCPPO":
            names = ("_hidden_layers.0", "_hidden_layers.1", "_logits")
            layers = [(data[k+"._model.0.weight"].T, data[k+"._model.0.bias"]) for k in names]
        else:
            group = "default_policy" if family == TS else "default"
            layers = [(data[f"{group}/{k}/kernel"], data[f"{group}/{k}/bias"])
                      for k in ("fc_1", "fc_2", "fc_out")]
    size = 259 if family == TS else 91
    assert layers[0][0].shape[0] == size and layers[-1][0].shape[1] == 4

    def act(x):
        assert x.shape == (size,)
        z = x[None, :]
        for kernel, bias in layers[:-1]:
            z = np.tanh(z @ kernel + bias)
        return (z @ layers[-1][0] + layers[-1][1])[0, :2]

    return size, act


def actor(family, index, view="legacy"):
    size, predict = network(family, index)
    transform = LegacyObservation() if view == "legacy" else legacy_navigation
    rays = 19 + np.rint(np.arange(72) * 240 / 72).astype(int)

    def policy(obs, tick):
        assert obs.shape == (259,) and obs.dtype == np.float32 and np.isfinite(obs).all()
        x = obs if family == SB else transform(obs)
        if size == 91:
            x = np.r_[x[:19], np.minimum(1, x[rays]*50/40)]
        a = predict(x)
        assert a.shape == (2,) and np.isfinite(a).all()
        return np.clip(a, -1, 1)

    return policy


def fine_tune():
    from metadrive import MetaDriveEnv
    import stable_baselines3 as sb3

    assert sb3.__version__ == "2.3.0"
    paths = checkpoints()[SB]
    record = CHECK / "training.json"
    if record.exists():
        meta = read_json(record)
        assert [sha256_file(p) for p in paths] == meta["sha256"]
        return meta
    CHECK.mkdir(parents=True, exist_ok=True)
    config = platform.road_config("SC", 300)
    config.update(traffic_density=.1, start_seed=SEED, num_scenarios=32)
    env = MetaDriveEnv(config)
    start = perf_counter()
    try:
        # Restore the actor, critic and Adam state from the original pre-Gymnasium archive.
        with ZipFile(paths[0]) as old:
            data = json.loads(old.read("data"))
            model = sb3.PPO("MlpPolicy", env, seed=SEED, device="cpu", n_steps=1000, batch_size=250,
                            **{k: data[k] for k in ("learning_rate", "n_epochs", "gamma", "gae_lambda",
                                                     "ent_coef", "vf_coef", "max_grad_norm")})
            for obj, key in [(model.policy, "policy"), (model.policy.optimizer, "policy.optimizer")]:
                obj.load_state_dict(torch.load(BytesIO(old.read(key + ".pth")), map_location="cpu",
                                               weights_only=True))
        model.num_timesteps = data["num_timesteps"]
        model._n_updates = data["_n_updates"]
        model.set_random_seed(SEED)
        logs = []
        for path in paths[1:]:
            before = torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach().double()
            n, started = model.num_timesteps, perf_counter()
            model.learn(20000, reset_num_timesteps=False)
            delta = torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach().double() - before
            assert model.num_timesteps == n + 20000 and torch.isfinite(delta).all() and delta.norm() > 0
            model.save(path)
            logs.append(dict(steps=model.num_timesteps-n, end=model.num_timesteps, l2=float(delta.norm()),
                             wall_s=perf_counter()-started, sha256=sha256_file(path)))
            print("trained", logs[-1], flush=True)
    finally:
        env.close()
    return freeze(record, dict(seed=SEED, base_steps=data["num_timesteps"], sb3=sb3.__version__,
                               updates=logs, sha256=[sha256_file(p) for p in paths], config=config,
                               rollout=1000, batch=250, training_wall_s=perf_counter()-start,
                               decisions=40000, simulated_s=4000, peak_bytes=psutil.Process().memory_info().peak_wset))


def runtime():
    initialize_worker()
    return platform.runtime()


def rss_error(trace, margins, route):
    return max((abs(recompute([[f["ego"], f[role]] for f in trace], route) - value)
                for role, value in margins.items()), default=0.)


def native(job):
    path, family, index, view, kind, row, token, empty = job
    roles = () if empty else (platform.JUNCTION_ROLES[kind] if kind else ROLES)
    if not path.exists():
        start = perf_counter()
        sim = Junction(family, kind) if kind else Ramp(family)
        try:
            sim.make_policy = lambda: (actor(family, index, view), None)
            r = sim.run(row, roles)
            if not kind:
                r["error"] = 0. if empty else rss_error(r["trace"], r["margins"], sim.routes[row[0]].ego)
            if not empty:
                r["clearance"] = min(minimum_envelope_clearance([[f["ego"], f[k]] for f in r["trace"]])
                                     for k in roles)
        finally:
            sim.close()
        r.update(elapsed=perf_counter()-start, peak_rss=psutil.Process().memory_info().peak_wset,
                 registration=token, rss_recompute_error=r["error"], version=index, view=view)
        platform.validate(r, family, row, roles, token)
        write_json(path, r)
    r = read_json(path)
    assert (r["version"], r["view"]) == (index, view)
    platform.validate(r, family, row, roles, token)
    for k in ("trace", "actions"):
        del r[k]
    return dict(**r, file_sha256=sha256_file(path), size=path.stat().st_size)


def empty_tests(pool, token):
    rows = read_json(platform.ISO)["rows"]
    assert len(rows) == 9
    tests = {}
    for family, files in checkpoints().items():
        for v in range(len(files)):
            for view in (("legacy", "navigation") if family == TS else ("raw" if family == SB else "legacy",)):
                label = f"{family}/v{v}/{view}"
                jobs = [(OUT / "empty" / label / f"{i}.json.gz", family, v, view, None, row, token, True)
                        for i, row in enumerate(rows)]
                cases = list(pool.map(native, jobs))
                crossed = [c["progress_m"] >= r[1]+5 for c, r in zip(cases, rows)]
                early = sum(c["noncollision_offroad"] and not passed for c, passed in zip(cases, crossed))
                tests[label] = dict(crossings=sum(crossed), early=early, passed=sum(crossed) >= 5 and not early,
                                    **platform.resources(cases), files=[r["file_sha256"] for r in cases])
                print("empty", label, sum(crossed), early, flush=True)
    # One observation convention across all three checkpoints, chosen on empty roads only.
    view = max(("legacy", "navigation"), key=lambda v: (
        sum(t["passed"] for k, t in tests.items() if k.endswith(v) and k.startswith(TS)),
        sum(t["crossings"] for k, t in tests.items() if k.endswith(v) and k.startswith(TS))))
    return freeze(OUT / "empty.json", dict(tests=tests, selected=view))


def pools(bank):
    from experiments.low_rate import confirmation_bank, ramp_models

    spec = read_json(bank / "registration.json")
    maker = ramp_models if bank == platform.BANKS[0] else confirmation_bank
    domain, h = maker.public(spec, "history")
    _, t = maker.public(spec, "target")
    assert len(h) == 800 and len(t) == 1200
    assert len({s.coordinate() for s in h+t}) == 2000
    return domain, h, t


def reusable(bank, family, version, sealed):
    key = ACTORS.get((family, version))
    if key not in sealed:
        return None
    spec = read_json(bank / "registration.json")
    source = platform.ISO.parents[1] / "registration.json"
    registration = read_json(source)
    assert read_json(platform.ISO)["parent"] == sha256_file(source)
    assert all(sha256_file(platform.ROOT / k) == v for k, v in registration["code"].items())
    pinned = spec["weights"][key]
    qualification = platform.ISO.parent / key / "qualification.json"
    assert sha256_file(qualification) == (pinned if isinstance(pinned, str) else pinned["qualification"])
    old = registration["actors"][key]
    if old["sha256"] != sha256_file(checkpoints()[family][version]) or (old["view"], old["frequency"]) != (259, 10):
        return None
    if isinstance(pinned, dict):
        assert old == pinned["actor"]
    from experiments.low_rate.metadrive import adapted
    from controllers.metadrive.published import load_profile_for_audit
    predict = actor(family, version)
    legacy = adapted(key) if family == "CL-PPO" else load_profile_for_audit(key)
    for i, x in enumerate(np.random.default_rng(SEED).random((32, 259), dtype=np.float32)):
        ref = legacy(x, i) if family == "CL-PPO" else legacy(x)
        np.testing.assert_array_equal(predict(x, i), np.clip(ref, -1, 1))
    for i, r in enumerate(sealed[key]):
        assert sha256_file(bank / "target/native" / key / f"{i:04d}.json.gz") == r["file_sha256"]
        assert not r["background_contact"] and not any(c[2] for c in r["contacts"])
        assert r["collision"] == any(c[1] for c in r["contacts"]) and 0 <= r["error"] < 1e-12
    return sealed[key]


def admission(history, previous, current, empty):
    h = sum(r["collision"] for r in history)
    old, new = [np.array([r["collision"] for r in seq], bool) for seq in (previous, current)]
    k, diff = int(new.sum()), int((old != new).sum())
    reasons = [name for name, bad in (("空路未通过", not empty), ("历史碰撞不足 5", h < 5),
                                      ("本轮碰撞不足 15", k < 15), ("变化不足 10", diff < 10)) if bad]
    return dict(empty=empty, history=h, previous=int(old.sum()), current=k, hamming=diff,
                added=int((new & ~old).sum()), retained=int((new & old).sum()),
                admitted=not reasons, reasons=reasons)


def collect():
    from experiments.low_rate.ramp_models import checked_split

    start = perf_counter()
    versions = runtime()
    training = fine_tune()
    inputs = {}
    for i, bank in enumerate(platform.BANKS, 1):
        pools(bank)
        inputs[f"MD-S{i}"] = platform.screen_inputs(bank)[0]
    weights = {a: list(map(sha256_file, files)) for a, files in checkpoints().items()}
    assert len({v for files in weights.values() for v in files}) == 12
    plan = OUT / "protocol.json"
    freeze(plan, dict(inputs=inputs, weights=weights, runtime=versions, workers=WORKERS,
                      tests=sha256_file(platform.ISO), gate=[5, 15, 10], subset=5,
                      observations="empty road, maximum passes then crossings, legacy first on ties",
                      history="single h0 two folds, append earlier versions; no suite feedback",
                      demand="short ego range, fast ego, fast first vehicle, close first arrival; domain midpoints"))
    token = sha256_file(plan)
    audit_file = OUT / "admission_audit.json"
    if audit_file.exists():
        data = read_json(audit_file)
        assert data["protocol"] == token
        return data
    summary, decisions = {}, []
    with ProcessPoolExecutor(WORKERS, initializer=runtime) as pool:
        empty = empty_tests(pool, token)
        for j, bank in enumerate(platform.BANKS, 1):
            scene = f"MD-S{j}"
            kind = inputs[scene]["kind"]
            spec = read_json(bank / "registration.json")
            sealed = checked_split(bank, "target", spec)
            for a in FAMILIES:
                view = empty["selected"] if a == TS else ("raw" if a == SB else "legacy")
                count = len(weights[a])
                ok = [empty["tests"][f"{a}/v{v}/{view}"]["passed"] for v in range(count)]
                records = {}
                for v in range(count):
                    for split in (("history", "target") if v < count-1 else ("target",)):
                        key = f"{scene}/{a}/v{v}/{split}"
                        folder = OUT / key
                        index = folder / "trials.json.gz"
                        design = spec["design"][split]["coordinates"]
                        started = perf_counter()
                        rows = reusable(bank, a, v, sealed) if split == "target" else None
                        reused = rows is not None
                        if not reused:
                            jobs = [(folder / f"{i:04d}.json.gz", a, v, view, kind, x, token, False)
                                    for i, x in enumerate(design)]
                            rows = list(pool.map(native, jobs))
                        assert [r["coordinate"] for r in rows] == design
                        assert all(r["wall_s"] > 0 and np.isfinite(r["rss"]) for r in rows)
                        freeze(index, rows)
                        records[v, split] = rows
                        summary[key] = dict(sha256=sha256_file(index), reused=reused,
                                            wall_s=perf_counter()-started, **platform.resources(rows))
                        print(key, "reused" if reused else "collected", len(rows),
                              round(summary[key]["wall_s"], 2), flush=True)
                for v in range(count-1):
                    values = admission(records[v, "history"], records[v, "target"],
                                       records[v+1, "target"], ok[v] and ok[v+1])
                    decisions.append(dict(ads=a, version=f"R{v}", scene=scene, **values))
    accepted = [r for r in decisions if r["admitted"]]
    blocks = len({r["ads"] for r in accepted})
    fresh = [s for s in summary.values() if not s["reused"]]
    calls = sum(s["executions"] for s in fresh)
    isolated = sum(s["executions"] for s in empty["tests"].values())
    assert len(decisions) == 28 and sum(s["executions"] for s in summary.values()) == 80000
    return freeze(audit_file, dict(protocol=token, rows=decisions, accepted=len(accepted), blocks=blocks,
                  stop=len(accepted) < 8 or blocks < 3, banks=summary, empty=empty, training=training,
                  fresh=calls, isolated=isolated, reused=80000-calls, native_calls=calls+isolated,
                  elapsed_s=perf_counter()-start, background_contacts=0,
                  error=max(s["max_error"] for s in summary.values())))


if __name__ == "__main__":
    collect()
