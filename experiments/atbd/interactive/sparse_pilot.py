"""Run the selector-blind Phase S Pilot and publish the Gate S1 decision."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from experiments.parallel import COLLECTION_WORKERS, prepare_processes
from experiments.storage import freeze, read_json, sha256_file, write_json, write_json_text

from .highway_scenes import HIGHWAY_HISTORY_ADS, HIGHWAY_SPECS, HIGHWAY_TARGET_ADS
from .metadrive_scenes import (
    METADRIVE_HISTORY_ADS,
    METADRIVE_TARGET_ADS,
    verify_independent_metadrive_actors,
)
from .pilot import load_blacklist
from .sparse_scenes import (
    ACTIVE_SCENES,
    OUTPUT,
    SCENES,
    W1,
    W2B,
    collision_components,
    execute_chunk,
    normalized,
    passes_prefilter,
    physical_key,
    support_geometry,
)

PILOT_COUNT = 200
PILOT_SEEDS = {
    W1: 16101, "wide_occluded_cutout_corridor": 16202, "wide_ramp_merge": 16303, W2B: 16404,
}
EARLY_S = 1.0
EARLY_LIMIT = 0.02
OFFROAD_LIMIT = 0.05
SPARSE_WINDOW = (0.015, 0.20)
LEARNED_TARGETS = {"target_ppo", "online_mc_ppo", "continuous_sac",
                   "social_attention_ddqn", "decision_transformer"}
ROSTER = {
    "highway": (HIGHWAY_HISTORY_ADS, HIGHWAY_TARGET_ADS),
    "metadrive": (METADRIVE_HISTORY_ADS, METADRIVE_TARGET_ADS),
}
DESIGN = OUTPUT / "pilot_design.json"
BLACKLIST = OUTPUT / "pilot_blacklist.json"
GATE = OUTPUT / "gate_s1.json"


def verify_actors() -> dict:
    from controllers.highway.catalog import BY_ID
    from controllers.highway.continuous_sac import CHECKPOINT as SAC_CHECKPOINT
    from controllers.highway.contracts import runtime_contract
    from controllers.highway.public_agents import CHECKPOINTS, weight_bytes
    from controllers.metadrive.macro_dqn import WEIGHT
    from controllers.metadrive.published import checked_file

    highway = {}
    for ads in (*HIGHWAY_HISTORY_ADS, *HIGHWAY_TARGET_ADS):
        if ads == "continuous_sac":
            highway[ads] = hashlib.sha256(SAC_CHECKPOINT.read_bytes()).hexdigest()
        elif ads == "online_mc_ppo":
            highway[ads] = hashlib.sha256(weight_bytes(ads)).hexdigest()
        elif ads in ("social_attention_ddqn", "decision_transformer"):
            highway[ads] = hashlib.sha256((CHECKPOINTS / ads / "policy.pt").read_bytes()).hexdigest()
        else:
            contract = runtime_contract(BY_ID[ads])
            highway[ads] = contract.get("checkpoint_sha256", f"analytic:{ads}")
    actors = {"highway": highway, "metadrive": verify_independent_metadrive_actors()}
    checked_file(WEIGHT)
    for platform, members in actors.items():
        if len(set(members.values())) != len(members):
            raise ValueError(f"Duplicate actor SHA-256 in the {platform} roster")
    return actors


def legacy_keys(scene: str, old: dict) -> set[tuple]:
    base = "cooperative_lane_change_gap" if scene == W2B else SCENES[scene].base
    return {physical_key(scene, tuple(c), legacy=True) for c in old[base]}


def prepare_pilot() -> dict:
    old = load_blacklist()
    design = read_json(DESIGN)
    blacklist = read_json(BLACKLIST)
    if (not design["selector_blind"] or design["actor_identities"] != verify_actors()
            or design["seeds"] != PILOT_SEEDS or set(design["coordinates"]) != set(SCENES)
            or blacklist["legacy_scene_coordinates"] != old):
        raise ValueError("The archived Pilot design, blacklist or ADS identities changed")
    points = design["coordinates"]
    seen_highway = {tuple(c) for base, rows in old.items() if base in HIGHWAY_SPECS for c in rows}
    for scene, rows in points.items():
        if SCENES[scene].platform == "highway":
            seen_highway.update(map(tuple, rows))
    for scene, rows in points.items():
        current = {physical_key(scene, tuple(c)) for c in rows}
        legacy = legacy_keys(scene, old)
        blocked = {tuple(c) for c in blacklist["phase_s_physical_keys"][scene]}
        if len(rows) != PILOT_COUNT or len(current) != PILOT_COUNT or current & legacy:
            raise ValueError(f"Pilot coordinates are repeated or overlap the old Pilot for {scene}")
        if scene in ACTIVE_SCENES:
            if not all(passes_prefilter(scene, tuple(row)) for row in rows):
                raise ValueError(f"Infeasible registered Pilot coordinate for {scene}")
            legacy |= {key for key in seen_highway if len(key) == len(rows[0])}
        if not (legacy | current) <= blocked:
            raise ValueError(f"Archived blacklist is incomplete for {scene}")
    return design


def check_rows(coords: list, rows: list) -> None:
    if [tuple(row["coordinate"]) for row in rows] != [tuple(c) for c in coords]:
        raise ValueError("Physical rows differ from their registered coordinates")
    for row in rows:
        if bool(row["collision"]) != (row["first_collision_s"] is not None):
            raise ValueError("Native collision flag differs from its recorded first event")


def run_block(scene: str, ads: str, coords: list, path: Path) -> int:
    rows = execute_chunk(scene, ads, [tuple(c) for c in coords])
    check_rows(coords, rows)
    write_json(path, rows)
    return len(rows)


def collect(root: Path, designs: dict, roster: dict, workers: int) -> dict:
    """Collect registered shared coordinates across ADSs, resuming validated blocks."""
    prepare_processes()
    pending = []
    archives = {}
    cached = 0
    total = 0
    for scene, coords in designs.items():
        platform = SCENES[scene].platform
        for ads in roster[scene]:
            path = root / platform / scene / f"{ads}.json.gz"
            total += len(coords)
            if path.exists():
                check_rows(coords, read_json(path))
                cached += len(coords)
                continue
            size = {"history_nonlinear_trajectory": 5, "target_uct": 5,
                    "target_linear_mpc": 10}.get(ads, 20)
            blocks = []
            for start in range(0, len(coords), size):
                block = path.parent / "blocks" / ads / f"{start:04d}.json.gz"
                blocks.append(block)
                batch = coords[start:start + size]
                if block.exists():
                    check_rows(batch, read_json(block))
                    cached += len(batch)
                else:
                    pending.append((scene, ads, batch, block))
            archives[path] = (coords, blocks)
    print(f"[{root.name}] {cached}/{total} validated native executions", flush=True)
    # Schedule the slow planners first while keeping the other scenes in the same pool.
    cost = {"history_nonlinear_trajectory": 3, "target_uct": 2, "target_linear_mpc": 1}
    pending.sort(key=lambda job: -cost.get(job[1], 0))
    if pending:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(run_block, *job) for job in pending]
            done = cached
            for completed, future in enumerate(as_completed(futures), 1):
                done += future.result()
                if completed % 20 == 0 or completed == len(futures):
                    print(f"[{root.name}] {done}/{total} validated native executions", flush=True)
    for path, (coords, blocks) in archives.items():
        records = [row for block in blocks for row in read_json(block)]
        check_rows(coords, records)
        write_json(path, records)
        for block in blocks:
            block.unlink()
        blocks[0].parent.rmdir()
        if not any(blocks[0].parent.parent.iterdir()):
            blocks[0].parent.parent.rmdir()
    return {"executions": total, "cached_executions": cached}


def read_w1_pilot(coords: list) -> dict:
    records = {}
    for ads in (*HIGHWAY_HISTORY_ADS, *HIGHWAY_TARGET_ADS):
        rows = read_json(OUTPUT / "pilot" / "highway" / W1 / f"{ads}.json.gz")
        check_rows(coords, rows)
        records[ads] = rows
    return records


def w1_actor_digests(identities: dict) -> dict:
    from controllers.highway.catalog import BY_ID
    from controllers.highway.contracts import runtime_contract

    digests = {}
    for ads, identity in identities["highway"].items():
        if identity.startswith("analytic:"):
            contract = runtime_contract(BY_ID[ads])
            contract.pop("sut_id")
            identity = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
        digests[ads] = identity
    if len(set(digests.values())) != len(digests):
        raise ValueError("W1 contains duplicate controller configurations or checkpoints")
    return digests


def assess_scene(scene: str, coords: list, records: dict) -> dict:
    platform = SCENES[scene].platform
    history, targets = ROSTER[platform]
    count = len(coords)
    x = normalized(scene, coords)
    hit = {ads: np.asarray([r["collision"] for r in rows], dtype=bool)
           for ads, rows in records.items()}
    hist_hit = np.logical_or.reduce([hit[ads] for ads in history])
    component_radius, support_radius, outside = support_geometry(x, x[hist_hit])
    stats = {}
    qualifying = []
    for ads in history + targets:
        rows = records[ads]
        check_rows(coords, rows)
        n = int(hit[ads].sum())
        early = sum(r["first_collision_s"] is not None and r["first_collision_s"] <= EARLY_S for r in rows)
        offroad = sum(r["noncollision_offroad"] for r in rows)
        stats[ads] = row = {
            "role": "history" if ads in history else "target", "collisions": n,
            "early_collisions": early, "noncollision_offroad": offroad,
            "traffic_route_errors": sum(r.get("traffic_left_road", False) for r in rows),
            "collision_partners": dict(Counter(str(r.get("collision_partner") or "unknown")
                                               for r in rows if r["collision"])),
        }
        flags = {"early_collision_limit": early / count < EARLY_LIMIT,
                 "noncollision_offroad_limit": offroad / count < OFFROAD_LIMIT}
        row["checks"] = flags
        if ads in targets:
            components, _ = collision_components(x[hit[ads]], component_radius)
            row["collision_components"] = components
            row["outside_support_share"] = float(outside[hit[ads]].mean()) if n else None
            row["zero_history_collision_share"] = float((~hist_hit[hit[ads]]).mean()) if n else None
            flags.update(sparse_collision_window=SPARSE_WINDOW[0] <= n / count <= SPARSE_WINDOW[1],
                         at_least_two_components=components >= 2)
            if all(flags.values()):
                qualifying.append(ads)
    history_with_signal = [a for a in history if stats[a]["collisions"] >= 3 and all(stats[a]["checks"].values())]
    mean_outside = float(np.mean([stats[a]["outside_support_share"] for a in qualifying])) if qualifying else None
    mean_components = float(np.mean([stats[a]["collision_components"] for a in qualifying])) if qualifying else None
    checks = {"two_history_sources_with_at_least_three_collisions": len(history_with_signal) >= 2,
              "four_admitted_targets": len(qualifying) >= 4,
              "mean_target_outside_support_at_least_35_percent": mean_outside is not None and mean_outside >= 0.35}
    uu_targets = [a for a in qualifying if a in LEARNED_TARGETS and stats[a]["outside_support_share"] > 0.5]
    return {"platform": platform, "count": count, "history": list(history), "target": qualifying,
            "history_with_signal": history_with_signal, "mean_outside_support": mean_outside,
            "history_union_collisions": int(hist_hit.sum()), "component_radius": component_radius,
            "support_radius": support_radius, "mean_components": mean_components,
            "unknown_unknown_targets": uu_targets, "checks": checks,
            "passed": all(checks.values()), "ads": stats}


def w1_mechanisms(scene: dict, coords: list, records: dict) -> None:
    uu = scene["unknown_unknown_targets"]
    ku = [ads for ads in scene["target"] if ads not in uu]
    scene["known_unknown_targets"] = ku
    x = normalized(W1, coords)
    fields = HIGHWAY_SPECS[SCENES[W1].base].continuous_fields
    for ads in scene["target"]:
        rows = records[ads]
        hit = np.asarray([r["collision"] for r in rows], dtype=bool)
        num_hit, num_safe = int(hit.sum()), int((~hit).sum())
        ranks = rankdata(-np.asarray([r["rss_margin"] for r in rows]))
        stats = scene["ads"][ads]
        stats["rss_auroc"] = float((ranks[hit].sum() - num_hit * (num_hit + 1) / 2) / (num_hit * num_safe))
        stats["collision_coordinate_mean_shift"] = dict(zip(
            fields, (x[hit, :len(fields)].mean(axis=0) - x[:, :len(fields)].mean(axis=0)).tolist(), strict=True,
        ))
    scene["checks"]["six_targets_with_registered_pilot_mechanisms"] = (
        len(ku) == len(uu) == 3
        and all(scene["ads"][ads]["collision_partners"] == {"cut_in": scene["ads"][ads]["collisions"]}
                and scene["ads"][ads]["outside_support_share"] == 0.0 for ads in ku)
        and all(scene["ads"][ads]["collision_partners"] == {"escape_rear": scene["ads"][ads]["collisions"]}
                for ads in uu)
    )
    scene["passed"] = all(scene["checks"].values())


def publish_gate(design: dict, records: dict) -> dict:
    scene = assess_scene(W1, design["coordinates"][W1], records)
    w1_mechanisms(scene, design["coordinates"][W1], records)
    prior_report = read_json(GATE)
    archived = {**prior_report.get("retired_scenes", {}),
                **{s: row for s, row in prior_report["scenes"].items() if s not in ACTIVE_SCENES}}
    fields = ("platform", "history", "target", "known_unknown_targets", "unknown_unknown_targets")
    frozen = {W1: {field: scene[field] for field in fields}} if scene["passed"] else {}
    w1_executions = sum(len(rows) for rows in records.values())
    retired_executions = sum(row["count"] * len(row["ads"]) for row in archived.values())
    report = {"passed": scene["passed"], "selector_blind": True, "physical_executions": w1_executions + retired_executions,
              "new_pilot_executions": 0, "w1_evaluated_executions": w1_executions,
              "pilot_design_sha256": sha256_file(DESIGN), "pilot_blacklist_sha256": sha256_file(BLACKLIST),
              "w1_actor_sha256": w1_actor_digests(design["actor_identities"]),
              "rules": {"early_s": EARLY_S, "early_limit": EARLY_LIMIT, "offroad_limit": OFFROAD_LIMIT,
                        "collision_window": list(SPARSE_WINDOW), "uu_learned_outside_share_min_exclusive": 0.5},
              "scenes": {W1: scene}, "frozen": frozen, "retired_scenes": archived}
    if set(prior_report["scenes"]) == set(ACTIVE_SCENES):
        freeze(GATE, report)
    else:
        write_json(GATE, report)
    write_gate_summary(report)
    return report


def write_gate_summary(report: dict) -> None:
    scene = report["scenes"][W1]
    share = scene["mean_outside_support"]
    lines = ["# Phase S · Gate S1（W1）", "",
             "Gate S1 通过，自动进入 Step S2。" if report["passed"] else "Gate S1 未通过，按计划停止。",
             "", f"本次复核 W1 的 {report['w1_evaluated_executions']:,} 条原生闭环记录，"
             f"四场景历史采集总计 {report['physical_executions']:,} 条，本次复算新增 0 次物理执行。",
             f"W1 历史碰撞并集占 {scene['history_union_collisions'] / PILOT_COUNT:.1%}。"
             f"达标历史源 {len(scene['history_with_signal'])}/4，达标目标 {len(scene['target'])}/8，"
             f"目标平均支撑外占比 {f'{share:.2%}' if share is not None else '—'}。",
             "", "| 布尔验收 | 结果 |", "|---|---|"]
    for label, passed in scene["checks"].items():
        lines.append(f"| `{label}` | {'通过' if passed else '未通过'} |")
    lines.extend(["", "| ADS | 碰撞 | ≤1 秒碰撞 | 非碰撞越界 | 支撑外占比 | 连通分量 | 碰撞对象及次数 | RSS AUROC | 队列 |",
                  "|---|---:|---:|---:|---:|---:|---|---:|---|"])
    for ads, stats in scene["ads"].items():
        fraction = stats.get("outside_support_share")
        pct = f"{fraction:.1%}" if fraction is not None else "—"
        partners = "，".join(f"`{name}` {count}" for name, count in sorted(stats["collision_partners"].items()))
        auc = f"{stats['rss_auroc']:.3f}" if "rss_auroc" in stats else "—"
        group = ("历史" if stats["role"] == "history" else "UU" if ads in scene["unknown_unknown_targets"]
                 else "KU" if ads in scene["known_unknown_targets"] else "未准入")
        lines.append(f"| `{ads}` | {stats['collisions']}/{PILOT_COUNT} | {stats['early_collisions']} | "
                     f"{stats['noncollision_offroad']} | {pct} | {stats.get('collision_components', '—')} | "
                     f"{partners or '—'} | {auc} | {group} |")
    lines.extend(["", "## 归档场景", "",
                  "- W2 的闭环测试包含静态障碍物，公开学习策略碰撞率为 48%–93.5%。",
                  "- W3 历史碰撞并集覆盖候选的 90%，目标碰撞率呈两极分化。",
                  "- W2b 达标目标 2 个，平均支撑外占比 15.83%。五个学习目标的碰撞率为 49.0%–75.5%。"
                  "这五个目标共发生 612 次碰撞，与侧后车碰撞 322 次，与前车碰撞 290 次。",
                  "", "归档场景逐 ADS 统计见 [门控回执](gate_s1.json)。全部已查看坐标见 [黑名单](pilot_blacklist.json)。", ""])
    write_json_text(OUTPUT / "gate_s1.md", "\n".join(lines))


def run() -> dict:
    design = prepare_pilot()
    return publish_gate(design, read_w1_pilot(design["coordinates"][W1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=COLLECTION_WORKERS)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--s1-only", action="store_true")
    stage.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    gate = run()
    print(f"Gate S1 passed={gate['passed']} "
          f"{ {scene: row['passed'] for scene, row in gate['scenes'].items()} }", flush=True)
    if gate["passed"] and not args.s1_only:
        from .sparse_benchmark import prepare_banks, run_confirmation

        if args.collect_only:
            prepare_banks(gate, args.workers)
        else:
            run_confirmation(gate, args.workers)


if __name__ == "__main__":
    main()
