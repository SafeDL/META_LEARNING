"""MetaDrive 无头确定性冒烟与本机/Colab 对齐比对。Python >= 3.10.

运行：python scripts/colab_sim_smoke.py [--out-dir DIR]       -> DIR/sim_smoke.json（默认取 COLAB_OUT_DIR）
比对：python scripts/colab_sim_smoke.py --compare local.json colab.json
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

REPO = Path(os.environ.get("COLAB_REPO_ROOT") or Path(__file__).resolve().parents[1])
SEED = 19
HORIZON = 60
RTOL = ATOL = 1e-4
# 逐回合定义：(名称, 策略, 地图, 交通密度)。全部无头、固定种子。
EPISODES = (
    ("idm_SC_d0.1", "idm", "SC", 0.1),
    ("md_ppo_expert_SC", "md_ppo_expert", "SC", 0.0),
    ("md_ppo_expert_X_d0.2", "md_ppo_expert", "X", 0.2),
    ("full_throttle_SC_d0.6", "full_throttle", "SC", 0.6),
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint():
    import metadrive
    from metadrive.version import VERSION, asset_version
    from panda3d.core import PandaSystem

    return dict(metadrive=VERSION, metadrive_assets=asset_version(),
                metadrive_path=str(Path(metadrive.__file__).resolve().parent),
                panda3d=PandaSystem.getVersionString(), numpy=np.__version__,
                python=platform.python_version(), os=platform.system(), os_release=platform.release(),
                machine=platform.machine(), cpu=platform.processor() or platform.machine(),
                cores=os.cpu_count())


def audit_weights(repo):
    """sources.json 已登记权重：SHA-256 核对 + 能否加载。缺失者如实标注。"""
    sys.path.insert(0, str(repo))
    from controllers.metadrive import published as pub

    catalog = json.loads(pub.MANIFEST.read_text(encoding="utf8"))
    records = catalog["profiles"] | catalog["candidates"]
    report = {}
    for pid in sorted(records):
        ck = records[pid].get("checkpoint")
        if not ck:
            continue
        path = pub.CACHE / ck["path"]
        row = dict(path=ck["path"], registered_sha256=ck["sha256"])
        if not path.is_file():
            row.update(status="missing", loadable=False)
        else:
            row["actual_sha256"] = sha256_file(path)
            row["status"] = "ok" if row["actual_sha256"] == ck["sha256"] else "sha_mismatch"
            row["loadable"] = False
            if row["status"] == "ok" and pid in ("md_ppo_expert", "copo_inter", "ccppo_round", "ts2c_bc_teacher"):
                try:
                    pub.load_profile_for_audit(pid)
                    row["loadable"] = True
                except Exception as exc:  # 如实记录失败原因
                    row["load_error"] = f"{type(exc).__name__}: {exc}"[:300]
            elif row["status"] == "ok":
                row["loadable"] = None  # 本冒烟不加载（依赖 torch/osrl 等）
        report[pid] = row
    return report


def make_config(map_spec, density, official, idm):
    from experiments.collection.metadrive.gate_zero import road_config

    cfg = road_config(map_spec, HORIZON, official)
    cfg["traffic_density"] = density
    if idm:
        from metadrive.policy.idm_policy import IDMPolicy

        cfg["agent_policy"] = IDMPolicy
    return cfg


def run_episode(name, kind, map_spec, density, policies):
    import metadrive

    idm = kind == "idm"
    env = metadrive.MetaDriveEnv(make_config(map_spec, density, kind == "md_ppo_expert", idm))
    speeds, crash, out_of_road, steps, wall = [], False, False, 0, 0.0
    try:
        obs, info = env.reset(seed=SEED)
        while True:
            if idm:
                action = [0.0, 0.0]  # IDMPolicy 由环境内部接管动作
            elif kind == "full_throttle":
                action = [0.0, 1.0]
            else:
                action = policies[kind](obs)
            t = time.perf_counter()
            obs, _, terminated, truncated, info = env.step(action)
            wall += time.perf_counter() - t
            steps += 1
            crash |= bool(info["crash"])
            out_of_road |= bool(info["out_of_road"])
            speeds.append(float(env.agent.speed_km_h))
            if terminated or truncated or steps >= HORIZON:
                break
        x, y = (float(v) for v in env.agent.position)
        completion = float(info["route_completion"])
    finally:
        env.close()
    return dict(name=name, policy=kind, map=map_spec, traffic_density=density, seed=SEED, crash=bool(crash),
                out_of_road=bool(out_of_road), steps=steps, end_xy=[x, y], route_completion=completion,
                speeds_kmh=speeds, step_wall_s=wall)


def count_nonfinite(obj):
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(count_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(count_nonfinite(v) for v in obj)
    return 0


def smoke(repo, out_dir):
    sys.path.insert(0, str(repo))
    finger = fingerprint()
    print("[FINGERPRINT]", json.dumps(finger, ensure_ascii=False), flush=True)
    weights = audit_weights(repo)
    for pid, row in weights.items():
        print("[WEIGHT]", pid, row["status"], row.get("loadable"), row.get("load_error", ""), flush=True)
    from controllers.metadrive.published import load_profile_for_audit

    policies = {"md_ppo_expert": load_profile_for_audit("md_ppo_expert")}
    np.random.seed(SEED)
    episodes = []
    for name, kind, map_spec, density in EPISODES:
        ep = run_episode(name, kind, map_spec, density, policies)
        print("[EPISODE]", name, "crash", ep["crash"], "out_of_road", ep["out_of_road"], "steps", ep["steps"],
              "end_xy", [round(v, 3) for v in ep["end_xy"]], flush=True)
        episodes.append(ep)
    total_steps = sum(e["steps"] for e in episodes)
    wall = sum(e["step_wall_s"] for e in episodes)
    result = dict(schema="rmt-win-sim-smoke-v1", fingerprint=finger, weights=weights, episodes=episodes,
                  steps_per_s=total_steps / wall if wall > 0 else 0.0, total_steps=total_steps,
                  new_physical_calls=len(episodes), nonfinite=0)
    result["nonfinite"] = count_nonfinite(result)
    if result["nonfinite"]:
        raise ValueError("Nonfinite values in smoke output")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out/"sim_smoke.json").write_text(json.dumps(result, sort_keys=True, indent=1, ensure_ascii=False) + "\n",
                                      encoding="utf8", newline="\n")
    print(f"[OK] {len(episodes)} episodes, {total_steps} steps, {result['steps_per_s']:.1f} steps/s", flush=True)
    return result


def compare(local, colab, rtol=RTOL, atol=ATOL):
    """布尔/整数字段严格一致；浮点序列 np.allclose(rtol, atol)。返回对齐报告。"""
    rows, ok = [], True
    a = {e["name"]: e for e in local["episodes"]}
    b = {e["name"]: e for e in colab["episodes"]}
    if a.keys() != b.keys():
        return dict(ok=False, reason="episode sets differ", local=sorted(a), colab=sorted(b), rows=[])
    for name in a:
        x, y = a[name], b[name]
        row = dict(name=name, crash=(x["crash"], y["crash"]), out_of_road=(x["out_of_road"], y["out_of_road"]),
                   steps=(x["steps"], y["steps"]))
        row["bool_match"] = all(type(v) is bool for v in (*row["crash"], *row["out_of_road"])) \
            and row["crash"][0] == row["crash"][1] and row["out_of_road"][0] == row["out_of_road"][1]
        row["steps_match"] = x["steps"] == y["steps"]
        if row["steps_match"] and len(x["speeds_kmh"]) == len(y["speeds_kmh"]):
            sp = np.allclose(x["speeds_kmh"], y["speeds_kmh"], rtol=rtol, atol=atol)
            row["max_speed_diff"] = float(np.max(np.abs(np.subtract(x["speeds_kmh"], y["speeds_kmh"])))) \
                if x["speeds_kmh"] else 0.0
        else:
            sp = False
            row["max_speed_diff"] = None
        xy = np.allclose(x["end_xy"], y["end_xy"], rtol=rtol, atol=atol)
        rc = np.allclose(x["route_completion"], y["route_completion"], rtol=rtol, atol=atol)
        row["end_xy_diff"] = float(np.max(np.abs(np.subtract(x["end_xy"], y["end_xy"]))))
        row["float_match"] = bool(sp and xy and rc)
        row["ok"] = bool(row["bool_match"] and row["steps_match"] and row["float_match"])
        ok &= row["ok"]
        rows.append(row)
    for k in ("nonfinite", "new_physical_calls"):
        ok &= local[k] == (0 if k == "nonfinite" else len(local["episodes"])) and \
            colab[k] == (0 if k == "nonfinite" else len(colab["episodes"]))
    return dict(ok=bool(ok), rtol=rtol, atol=atol, rows=rows,
                local_steps_per_s=local.get("steps_per_s"), colab_steps_per_s=colab.get("steps_per_s"),
                local_fingerprint=local.get("fingerprint"), colab_fingerprint=colab.get("fingerprint"))


def print_report(report):
    print(f"对齐报告：rtol={report.get('rtol')} atol={report.get('atol')}")
    if not report["rows"]:
        print("  ", report.get("reason"))
    for r in report["rows"]:
        print(f"  {r['name']:<24} crash={r['crash']} oor={r['out_of_road']} steps={r['steps']} "
              f"bool={'OK' if r['bool_match'] else 'FAIL'} float={'OK' if r['float_match'] else 'FAIL'} "
              f"max|Δv|={r['max_speed_diff']} |Δxy|={r['end_xy_diff']}")
    print("  本机吞吐 steps/s:", report.get("local_steps_per_s"), " Colab 吞吐 steps/s:", report.get("colab_steps_per_s"))
    print("[ALIGNED]" if report["ok"] else "[MISMATCH]")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=Path(os.environ["COLAB_OUT_DIR"]) if "COLAB_OUT_DIR" in os.environ else None)
    p.add_argument("--repo", type=Path, default=REPO)
    p.add_argument("--compare", nargs=2, metavar=("LOCAL_JSON", "COLAB_JSON"))
    args = p.parse_args(argv)
    if args.compare:
        load = lambda f: json.loads(Path(f).read_text(encoding="utf8"))
        report = compare(load(args.compare[0]), load(args.compare[1]))
        print_report(report)
        return 0 if report["ok"] else 1
    if args.out_dir is None:
        p.error("--out-dir or COLAB_OUT_DIR required")
    smoke(args.repo.resolve(), args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
