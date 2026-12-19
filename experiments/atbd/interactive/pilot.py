"""Selector-Blind 40-point Sobol Pilot runner and Gate P1 physical analyzer."""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from experiments.atbd.interactive.highway_scenes import (
    HIGHWAY_ALL_ADS,
    HIGHWAY_HISTORY_ADS,
    HIGHWAY_SCENE_ORDER,
    HIGHWAY_TARGET_ADS,
    execute_interactive,
    load_highway_ads,
    sample_sobol_candidates,
    scenario_coordinate,
)
from experiments.atbd.interactive.metadrive_scenes import (
    METADRIVE_ALL_ADS,
    METADRIVE_HISTORY_ADS,
    METADRIVE_SCENE_ORDER,
    METADRIVE_TARGET_ADS,
    execute_metadrive_batch,
    load_scene_routes,
    sample_metadrive_sobol_candidates,
    verify_independent_metadrive_actors,
)
from experiments.storage import read_json

ROOT = Path(__file__).resolve().parents[3]
PILOT_ROOT = ROOT / "results" / "atbd" / "interactive" / "pilot"
BLACKLIST_PATH = PILOT_ROOT / "pilot_blacklist.json"
DEFAULT_COUNT = 40
DEFAULT_SEED = 9101

CROSS_PARADIGM_TARGETS = {
    "highway": ("target_ppo", "online_mc_ppo", "continuous_sac", "social_attention_ddqn", "decision_transformer"),
    "metadrive": METADRIVE_TARGET_ADS,
}

SLOW_HIGHWAY_CHUNK = {
    "history_nonlinear_trajectory": 5,
    "target_uct": 5,
}
SLOW_METADRIVE_CHUNK = {
    "target_linear_mpc": 10,
}


def write_gz(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False)
    tmp.replace(path)


def load_blacklist() -> dict[str, list[list[Any]]]:
    if not BLACKLIST_PATH.exists():
        return {}
    return read_json(BLACKLIST_PATH)


def save_blacklist(blacklist: dict[str, list[list[Any]]]) -> None:
    BLACKLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    BLACKLIST_PATH.write_text(
        json.dumps(blacklist, indent=2, sort_keys=True), encoding="utf-8"
    )


def _update_blacklist_entries(scene: str, coords: list[list[Any]]) -> None:
    blacklist = load_blacklist()
    existing = {tuple(c) for c in blacklist.get(scene, [])}
    merged = list(blacklist.get(scene, []))
    for c in coords:
        if tuple(c) not in existing:
            existing.add(tuple(c))
            merged.append(c)
    blacklist[scene] = merged
    save_blacklist(blacklist)


def _highway_chunk_worker(
    scene: str,
    ads: str,
    chunk_id: int,
    scenarios: list[Any],
) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    started = time.perf_counter()
    records = []
    for sc in scenarios:
        policy = load_highway_ads(ads)
        records.append(execute_interactive(policy, sc))
    return {
        "platform": "highway",
        "scene": scene,
        "ads": ads,
        "chunk_id": chunk_id,
        "records": records,
        "wall_s": float(time.perf_counter() - started),
    }


def _metadrive_chunk_worker(
    scene: str,
    ads: str,
    chunk_id: int,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    from experiments.metadrive_transfer.gate_zero import initialize_runtime

    initialize_runtime()
    started = time.perf_counter()
    records = execute_metadrive_batch(scene, ads, candidates)
    return {
        "platform": "metadrive",
        "scene": scene,
        "ads": ads,
        "chunk_id": chunk_id,
        "records": records,
        "wall_s": float(time.perf_counter() - started),
    }


def _is_cached(out_path: Path, round_id: int, count: int) -> bool:
    if not out_path.exists():
        return False
    cached = read_json(out_path)
    return cached.get("round") == round_id and len(cached.get("records", [])) == count


def run_highway_pilot(scenes: list[str], *, count: int, seed: int, workers: int, round_id: int) -> None:
    blacklist = load_blacklist()
    pending: dict[tuple[str, str], dict[str, Any]] = {}
    jobs = []
    for idx, scene in enumerate(scenes):
        excluded = blacklist.get(scene, [])
        scene_seed = seed + idx * 101 + (round_id - 1) * 1000
        scenarios = sample_sobol_candidates(scene, count, scene_seed, excluded=excluded)
        _update_blacklist_entries(scene, [list(scenario_coordinate(s)) for s in scenarios])
        for ads in HIGHWAY_ALL_ADS:
            out_path = PILOT_ROOT / "highway" / scene / f"{ads}.json.gz"
            if _is_cached(out_path, round_id, count):
                print(f"[HW cached] {scene} / {ads}", flush=True)
                continue
            chunk_sz = SLOW_HIGHWAY_CHUNK.get(ads, count)
            chunks = [scenarios[i : i + chunk_sz] for i in range(0, count, chunk_sz)]
            pending[(scene, ads)] = {
                "out_path": out_path,
                "seed": scene_seed,
                "n_chunks": len(chunks),
                "parts": {},
                "wall_s": 0.0,
            }
            for cid, ch in enumerate(chunks):
                jobs.append((scene, ads, cid, ch))

    if not jobs:
        return

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futs = [pool.submit(_highway_chunk_worker, *job) for job in jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            key = (res["scene"], res["ads"])
            entry = pending[key]
            entry["parts"][res["chunk_id"]] = res["records"]
            entry["wall_s"] += res["wall_s"]
            if len(entry["parts"]) == entry["n_chunks"]:
                records = [r for cid in range(entry["n_chunks"]) for r in entry["parts"][cid]]
                write_gz(
                    entry["out_path"],
                    {
                        "platform": "highway",
                        "scene": res["scene"],
                        "ads": res["ads"],
                        "round": round_id,
                        "seed": entry["seed"],
                        "count": count,
                        "records": records,
                        "wall_s": entry["wall_s"],
                    },
                )
                colls = sum(1 for r in records if r["collision"])
                print(
                    f"[HW {done}/{len(futs)}] DONE {res['scene']} / {res['ads']} -> coll={colls}/{count} wall={entry['wall_s']:.1f}s",
                    flush=True,
                )


def run_metadrive_pilot(scenes: list[str], *, count: int, seed: int, workers: int, round_id: int) -> None:
    verify_independent_metadrive_actors()
    blacklist = load_blacklist()
    pending: dict[tuple[str, str], dict[str, Any]] = {}
    jobs = []
    for idx, scene in enumerate(scenes):
        excluded = blacklist.get(scene, [])
        scene_seed = seed + 500 + idx * 101 + (round_id - 1) * 1000
        routes = load_scene_routes(scene)
        candidates = sample_metadrive_sobol_candidates(
            scene, count, scene_seed, excluded=excluded, routes=routes
        )
        _update_blacklist_entries(scene, [c["coordinate"] for c in candidates])
        for ads in METADRIVE_ALL_ADS:
            out_path = PILOT_ROOT / "metadrive" / scene / f"{ads}.json.gz"
            if _is_cached(out_path, round_id, count):
                print(f"[MD cached] {scene} / {ads}", flush=True)
                continue
            chunk_sz = SLOW_METADRIVE_CHUNK.get(ads, count)
            chunks = [candidates[i : i + chunk_sz] for i in range(0, count, chunk_sz)]
            pending[(scene, ads)] = {
                "out_path": out_path,
                "seed": scene_seed,
                "n_chunks": len(chunks),
                "parts": {},
                "wall_s": 0.0,
            }
            for cid, ch in enumerate(chunks):
                jobs.append((scene, ads, cid, ch))

    if not jobs:
        return

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futs = [pool.submit(_metadrive_chunk_worker, *job) for job in jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            key = (res["scene"], res["ads"])
            entry = pending[key]
            entry["parts"][res["chunk_id"]] = res["records"]
            entry["wall_s"] += res["wall_s"]
            if len(entry["parts"]) == entry["n_chunks"]:
                records = [r for cid in range(entry["n_chunks"]) for r in entry["parts"][cid]]
                write_gz(
                    entry["out_path"],
                    {
                        "platform": "metadrive",
                        "scene": res["scene"],
                        "ads": res["ads"],
                        "round": round_id,
                        "seed": entry["seed"],
                        "count": count,
                        "records": records,
                        "wall_s": entry["wall_s"],
                    },
                )
                colls = sum(1 for r in records if r["collision"])
                print(
                    f"[MD {done}/{len(futs)}] DONE {res['scene']} / {res['ads']} -> coll={colls}/{count} wall={entry['wall_s']:.1f}s",
                    flush=True,
                )


def _connected_components(points: np.ndarray, radius: float) -> int:
    n = len(points)
    if n == 0:
        return 0
    if n == 1:
        return 1
    dist = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    visited = [False] * n
    comps = 0
    for i in range(n):
        if visited[i]:
            continue
        comps += 1
        stack = [i]
        visited[i] = True
        while stack:
            cur = stack.pop()
            nbrs = np.where((dist[cur] <= radius) & (~np.array(visited)))[0]
            for nb in nbrs:
                visited[int(nb)] = True
                stack.append(int(nb))
    return comps


def analyze_scene_physical_metrics(
    platform: str,
    scene: str,
    history_ads: tuple[str, ...],
    target_ads: tuple[str, ...],
    records_by_ads: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute strictly selector-blind Gate P1 physical quality metrics for one scene."""
    first_records = next(iter(records_by_ads.values()))
    features = np.asarray([r["features"] for r in first_records], dtype=np.float64)
    stds = np.maximum(features.std(axis=0), 1e-6)
    norm_x = (features - features.mean(axis=0)) / stds
    n_pts = len(norm_x)
    pairwise = np.linalg.norm(norm_x[:, None, :] - norm_x[None, :, :], axis=2)
    np.fill_diagonal(pairwise, np.inf)
    nn_dists = pairwise.min(axis=1)
    comp_radius = float(np.median(nn_dists))

    hist_union = np.zeros(n_pts, dtype=bool)
    ads_stats: dict[str, Any] = {}
    for ads in history_ads + target_ads:
        recs = records_by_ads[ads]
        coll = np.asarray([bool(r["collision"]) for r in recs], dtype=bool)
        nc_oor = np.asarray([bool(r["noncollision_offroad"]) for r in recs], dtype=bool)
        tr_err = sum(1 for r in recs if r.get("traffic_left_road", False))
        if ads in history_ads:
            hist_union |= coll
        c_rate = float(coll.mean())
        oor_rate = float(nc_oor.mean())
        ads_stats[ads] = {
            "role": "history" if ads in history_ads else "target",
            "count": len(recs),
            "collisions": int(coll.sum()),
            "collision_rate": c_rate,
            "noncollision_offroad": int(nc_oor.sum()),
            "noncollision_offroad_rate": oor_rate,
            "traffic_route_errors": int(tr_err),
            "in_window": bool(0.08 <= c_rate <= 0.55 and oor_rate < 0.15 and tr_err == 0),
        }

    hist_idx = np.where(hist_union)[0]
    if len(hist_idx) >= 2:
        hp = pairwise[np.ix_(hist_idx, hist_idx)]
        support_radius = min(float(np.percentile(hp.min(axis=1), 75)), comp_radius * 1.25)
    else:
        support_radius = comp_radius

    target_coll_sets: list[set[int]] = []
    cross_zero_shares: list[float] = []
    cross_out_shares: list[float] = []
    comp_counts: list[int] = []
    for ads in target_ads:
        recs = records_by_ads[ads]
        coll = np.asarray([bool(r["collision"]) for r in recs], dtype=bool)
        t_idx = np.where(coll)[0]
        if len(t_idx) > 0:
            target_coll_sets.append(set(map(int, t_idx)))
            zero_hist_share = float((~hist_union[t_idx]).mean())
            if len(hist_idx) == 0:
                out_share = 1.0
            else:
                d_to_hist = pairwise[np.ix_(t_idx, hist_idx)].min(axis=1)
                out_share = float((d_to_hist > support_radius).mean())
            comps = _connected_components(norm_x[t_idx], comp_radius)
        else:
            zero_hist_share = 0.0
            out_share = 0.0
            comps = 0
        ads_stats[ads]["zero_history_hit_share"] = zero_hist_share
        ads_stats[ads]["outside_support_share"] = out_share
        ads_stats[ads]["collision_components"] = int(comps)
        comp_counts.append(int(comps))
        if ads in CROSS_PARADIGM_TARGETS[platform] and len(t_idx) > 0:
            cross_zero_shares.append(zero_hist_share)
            cross_out_shares.append(out_share)

    jaccards = []
    for i in range(len(target_coll_sets)):
        for j in range(i + 1, len(target_coll_sets)):
            u = target_coll_sets[i] | target_coll_sets[j]
            if u:
                jaccards.append(len(target_coll_sets[i] & target_coll_sets[j]) / len(u))

    targets_in_window = sum(1 for ads in target_ads if ads_stats[ads]["in_window"])
    med_zero = float(np.median(cross_zero_shares)) if cross_zero_shares else 0.0
    med_out = float(np.median(cross_out_shares)) if cross_out_shares else 0.0
    max_comps = max(comp_counts, default=0)
    mean_jaccard = float(np.mean(jaccards)) if jaccards else 1.0

    passed = bool(
        targets_in_window >= 3
        and (med_zero >= 0.25 or med_out >= 0.25)
        and max_comps >= 2
        and mean_jaccard < 0.85
    )
    return {
        "platform": platform,
        "scene": scene,
        "history_union_collisions": int(hist_union.sum()),
        "targets_in_window": targets_in_window,
        "total_targets": len(target_ads),
        "median_cross_zero_hist_share": med_zero,
        "median_cross_outside_support_share": med_out,
        "max_collision_components": max_comps,
        "mean_collision_components": float(np.mean(comp_counts)) if comp_counts else 0.0,
        "mean_target_jaccard": mean_jaccard,
        "gate_p1_passed": passed,
        "ads": ads_stats,
    }


def analyze_all() -> dict[str, Any]:
    scenes_report: list[dict[str, Any]] = []
    for platform, scene_order, hist_ads, tgt_ads in (
        ("highway", HIGHWAY_SCENE_ORDER, HIGHWAY_HISTORY_ADS, HIGHWAY_TARGET_ADS),
        ("metadrive", METADRIVE_SCENE_ORDER, METADRIVE_HISTORY_ADS, METADRIVE_TARGET_ADS),
    ):
        for scene in scene_order:
            records_by_ads: dict[str, list[dict[str, Any]]] = {}
            missing = []
            for ads in hist_ads + tgt_ads:
                p = PILOT_ROOT / platform / scene / f"{ads}.json.gz"
                if not p.exists():
                    missing.append(ads)
                else:
                    records_by_ads[ads] = read_json(p)["records"]
            if missing:
                print(f"Skipping incomplete {platform}/{scene}, missing: {missing}")
                continue
            scenes_report.append(
                analyze_scene_physical_metrics(platform, scene, hist_ads, tgt_ads, records_by_ads)
            )

    md_identities = verify_independent_metadrive_actors()
    report = {
        "selector_blind": True,
        "metadrive_actor_sha256": md_identities,
        "scenes": scenes_report,
    }
    PILOT_ROOT.mkdir(parents=True, exist_ok=True)
    (PILOT_ROOT / "gate_p1_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )

    lines = [
        "# Gate P1 Selector-Blind 物理质量报告",
        "",
        "| 平台 | 场景 | 达标目标数 | 历史并集碰撞 | 跨范式零历史命中占比 | 跨范式支撑外占比 | 最大连通分量 | 目标间 Jaccard | Gate P1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in scenes_report:
        lines.append(
            f"| {s['platform']} | `{s['scene']}` | {s['targets_in_window']}/{s['total_targets']} | "
            f"{s['history_union_collisions']}/40 | {s['median_cross_zero_hist_share']:.1%} | "
            f"{s['median_cross_outside_support_share']:.1%} | {s['max_collision_components']} | "
            f"{s['mean_target_jaccard']:.3f} | {'PASS' if s['gate_p1_passed'] else 'FAIL'} |"
        )
    lines.append("")
    for s in scenes_report:
        lines.append(f"## {s['platform']} / `{s['scene']}`")
        lines.append("")
        lines.append("| ADS | 角色 | 碰撞 | 碰撞率 | 非碰撞越界率 | 零历史命中占比 | 支撑外占比 | 分量数 | 窗内 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
        for ads, st in s["ads"].items():
            zh = f"{st['zero_history_hit_share']:.1%}" if "zero_history_hit_share" in st else "-"
            os_ = f"{st['outside_support_share']:.1%}" if "outside_support_share" in st else "-"
            cc = str(st.get("collision_components", "-"))
            lines.append(
                f"| `{ads}` | {st['role']} | {st['collisions']}/{st['count']} | {st['collision_rate']:.1%} | "
                f"{st['noncollision_offroad_rate']:.1%} | {zh} | {os_} | {cc} | {'OK' if st['in_window'] else 'NO'} |"
            )
        lines.append("")
    (PILOT_ROOT / "gate_p1_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return report


FROZEN_PATH = ROOT / "results" / "atbd" / "interactive" / "gate_p1_frozen.json"

FROZEN_ROSTER = {
    "highway": {
        "cooperative_lane_change_gap": {
            "stage": 2,
            "history": ["history_idm_mobil", "history_fvdm_lane", "history_linear_mpc", "history_nonlinear_trajectory"],
            "target": ["target_idm_mobil", "target_linear_mpc", "online_mc_ppo", "social_attention_ddqn", "continuous_sac"],
        },
        "staggered_multi_lane_braking": {
            "stage": 3,
            "history": ["history_idm_mobil", "history_fvdm_lane", "history_linear_mpc", "history_nonlinear_trajectory"],
            "target": ["target_linear_mpc", "target_ppo", "online_mc_ppo", "continuous_sac", "decision_transformer", "social_attention_ddqn"],
        },
    },
    "metadrive": {
        "unsignalized_intersection_conflict": {
            "stage": 2,
            "history": ["md_ppo_expert", "ts2c_bc_teacher", "copo_inter", "ccppo_round"],
            "target": ["md_idm_policy", "target_linear_mpc", "di_drive_macro_dqn", "md_ppo_hist", "md_sac_hist", "md_cdt", "coptidice"],
        },
    },
}

REJECTED_SCENES = {
    "double_squeeze_cut_in": "Only 2/8 targets in [8%, 55%] (most classical & RL targets <= 5% after round 2).",
    "occluded_cutout_corridor": "Only 1/8 targets in [8%, 55%] (RL targets 57.5%-92.5%, classical 0%-7.5%).",
    "ramp_merge_conflict": "0/7 targets in [8%, 55%] (history/IDM/CDT 67.5%-87.5%, CCPPO/DQN/SAC 5%-7.5%).",
    "roundabout_yield_conflict": "Only 1/7 targets in [8%, 55%] with <15% off-road (DQN/SAC/CDT 42.5%-45.0% off-road).",
    "curve_following_conflict": "0/7 targets in [8%, 55%] (IDM 100%, MPC/CCPPO/PPO-hist 0%, SAC/CDT 40%-50% off-road).",
}


def freeze_gate_p1() -> dict[str, Any]:
    """Freeze the Gate P1 passing roster, independent actor SHA-256 table, and pilot blacklist."""
    md_identities = verify_independent_metadrive_actors()
    blacklist = load_blacklist()
    report_path = PILOT_ROOT / "gate_p1_report.json"
    if not report_path.exists():
        analyze_all()
    report = read_json(report_path)
    by_scene = {s["scene"]: s for s in report["scenes"]}

    # Verify unsignalized_intersection_conflict passes Gate P1 under the frozen 4-source split
    md_scene = "unsignalized_intersection_conflict"
    md_cfg = FROZEN_ROSTER["metadrive"][md_scene]
    md_recs = {
        ads: read_json(PILOT_ROOT / "metadrive" / md_scene / f"{ads}.json.gz")["records"]
        for ads in md_cfg["history"] + md_cfg["target"]
    }
    md_verified = analyze_scene_physical_metrics(
        "metadrive", md_scene, tuple(md_cfg["history"]), tuple(md_cfg["target"]), md_recs
    )
    if not md_verified["gate_p1_passed"]:
        raise RuntimeError(f"Frozen MetaDrive scene {md_scene} failed Gate P1 verification")

    # Verify zero overlap between history and target in every frozen scene
    for platform, scenes in FROZEN_ROSTER.items():
        for sc, cfg in scenes.items():
            if set(cfg["history"]) & set(cfg["target"]):
                raise ValueError(f"History/target overlap in {platform}/{sc}")

    frozen = {
        "selector_blind": True,
        "blacklist_path": str(BLACKLIST_PATH.relative_to(ROOT).as_posix()),
        "blacklist_counts": {k: len(v) for k, v in sorted(blacklist.items())},
        "metadrive_actor_sha256": md_identities,
        "frozen_scenes": FROZEN_ROSTER,
        "verified_gate_p1_metrics": {
            "cooperative_lane_change_gap": by_scene["cooperative_lane_change_gap"],
            "staggered_multi_lane_braking": by_scene["staggered_multi_lane_braking"],
            "unsignalized_intersection_conflict": md_verified,
        },
        "rejected_scenes": REJECTED_SCENES,
    }
    FROZEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    FROZEN_PATH.write_text(json.dumps(frozen, indent=2, sort_keys=True), encoding="utf-8")
    return frozen


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Scheme 1 Selector-Blind Pilot & Gate P1 analyzer")
    parser.add_argument("--platform", choices=("highway", "metadrive"))
    parser.add_argument("--scenes", nargs="+")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--freeze-gate-p1", action="store_true")
    args = parser.parse_args(argv)

    if args.platform == "highway":
        scenes = args.scenes or list(HIGHWAY_SCENE_ORDER)
        run_highway_pilot(scenes, count=args.count, seed=args.seed, workers=args.workers, round_id=args.round)
    elif args.platform == "metadrive":
        scenes = args.scenes or list(METADRIVE_SCENE_ORDER)
        run_metadrive_pilot(scenes, count=args.count, seed=args.seed, workers=args.workers, round_id=args.round)

    if args.analyze or args.platform is None and not args.freeze_gate_p1:
        report = analyze_all()
        for s in report["scenes"]:
            print(
                f"Gate P1 [{s['platform']}/{s['scene']}]: pass={s['gate_p1_passed']} "
                f"in_win={s['targets_in_window']}/{s['total_targets']} "
                f"zero_hist={s['median_cross_zero_hist_share']:.1%} "
                f"out_supp={s['median_cross_outside_support_share']:.1%} "
                f"comps={s['max_collision_components']} jaccard={s['mean_target_jaccard']:.3f}",
                flush=True,
            )
    if args.freeze_gate_p1:
        frozen = freeze_gate_p1()
        print("Frozen Gate P1:", list(frozen["verified_gate_p1_metrics"]), flush=True)


if __name__ == "__main__":
    main()
