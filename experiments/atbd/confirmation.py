"""Publish the Stage A gate from the completed paired replays and checkpoint attribution."""

from itertools import product

from filelock import FileLock

from experiments.atbd import evidence_attribution as attribution
from experiments.atbd import seed_check, stage_a
from experiments.paired_statistics import json_ready
from experiments.storage import read_json, write_json

STALL_START = 200


def audited_rows(summary, attribution_report):
    if (summary["new_physical_calls"] != 0 or tuple(summary["seeds"]) != stage_a.SEEDS
            or attribution_report["new_physical_calls"] != 0):
        raise ValueError("The Stage A gate requires zero-call replays on the registered seeds")
    fixed = {tuple(row["task"]): row["arms"] for row in summary["fixed_suite"]}
    crossed = {tuple(row["task"]): row for row in attribution_report["rows"]}
    if (len(fixed) != len(summary["fixed_suite"]) or fixed.keys() != set(stage_a.CASES)
            or len(crossed) != len(attribution_report["rows"]) or crossed.keys() != set(stage_a.CASES[1:])):
        raise ValueError("Incomplete fixed-suite or attribution cases")
    for case, row in crossed.items():
        for role in stage_a.CHECKPOINT_ROLES:
            cell = row["arms"][role]
            if cell["conditional_off"] != fixed[case][f"{role}/clean_global"]:
                raise ValueError(f"The attribution arm does not use the Stage A receipt for {case}/{role}")
            previous, current = (stage_a.verify_file(cell[setting]["receipt"])
                                 for setting in ("conditional_off", "conditional_on"))
            spec_before, spec_after = (read_json(path)["specification"] for path in (previous, current))
            if spec_after != {**spec_before, "settings": {**spec_before["settings"], "conditional_evidence": True}}:
                raise ValueError(f"The conditional-evidence comparison is unpaired for {case}/{role}")
        if row["effects"] != attribution.q90_effects(row["arms"]):
            raise ValueError(f"Incorrect checkpoint effects for {case}")
    for arms in fixed.values():
        for row in arms.values():
            stage_a.verify_file(row["receipt"])
    replay = {tuple(row["task"]): row["arms"] for row in summary["replay"]}
    targets = {p: sorted({task[2] for task in replay if task[0] == p}) for p in stage_a.SCENES}
    roster = {task for platform, scenes in stage_a.SCENES.items()
              for task in product((platform,), scenes, targets[platform], stage_a.SEEDS, stage_a.EXPERIMENTS)}
    if (len(summary["replay"]) != len(replay) or replay.keys() != roster
            or {p: len(ids) for p, ids in targets.items()} != {"highway": 12, "metadrive": 6}):
        raise ValueError("Incomplete paired discovery and prediction matrix")
    references, _, _, _ = stage_a.load_references()
    for task, arms in replay.items():
        roles = stage_a.CHECKPOINT_ROLES if task[0] == "highway" and task[1] in stage_a.ATTRIBUTION_SCENES else (
            "retrained",
        )
        clean_arms = {f"{role}/{arm}" for role, arm in product(roles, stage_a.ARMS)}
        if arms.keys() != {*clean_arms, *stage_a.REFERENCE_ARMS}:
            raise ValueError(f"The clean base matrix is incomplete for {task}")
        for arm, row in arms.items():
            if arm in stage_a.REFERENCE_ARMS and row["receipt"] != references[(*task, arm)]:
                raise ValueError(f"Unexpected sealed comparison at {task}/{arm}")
            saved = read_json(stage_a.verify_file(row["receipt"]))
            if (saved["new_physical_calls"] != 0 or stage_a.scores(saved, task[4]) != row["scores"]
                    or stage_a.pairing(saved) != arms["full_hrt_jf"]["pairing"]):
                raise ValueError(f"Invalid paired replay scores at {task}/{arm}")
            if arm in clean_arms and not 0 <= row["max_weight_error"] < 1e-12:
                raise ValueError(f"Independent weight audit failed at {task}/{arm}")
    return replay, fixed, crossed


def audit_seed_check(path):
    report = read_json(path)
    if report["new_physical_calls"] != 0 or report["seed"] != seed_check.SEED:
        raise ValueError("Invalid third-seed replay registration")
    references, _, _, _ = stage_a.load_references()
    expected = {
        (platform, scene, target, seed, experiment)
        for platform, scene, target, seed, experiment, arm in references
        if arm == "full_hrt_jf" and seed == seed_check.SEED and scene in seed_check.SCENES.get(platform, ())
    }
    records = {tuple(row["task"]): row["arms"] for row in report["replay"]}
    if len(records) != len(report["replay"]) or len(records) != 96 or records.keys() != expected:
        raise ValueError("Incomplete third-seed coverage")
    for task, arms in records.items():
        if arms.keys() != {*stage_a.REFERENCE_ARMS, seed_check.MODE}:
            raise ValueError(f"Incomplete third-seed pair for {task}")
        for arm, row in arms.items():
            if arm in stage_a.REFERENCE_ARMS and row["receipt"] != references[(*task, arm)]:
                raise ValueError(f"Unexpected third-seed reference for {task}/{arm}")
            saved = read_json(stage_a.verify_file(row["receipt"]))
            if (saved["new_physical_calls"] != 0 or stage_a.scores(saved, task[4]) != row["scores"]
                    or stage_a.pairing(saved) != arms["full_hrt_jf"]["pairing"]):
                raise ValueError(f"Invalid third-seed receipt for {task}/{arm}")
        if not 0 <= arms[seed_check.MODE]["max_weight_error"] < 1e-12:
            raise ValueError(f"Independent third-seed weight audit failed for {task}")
    recomputed = {
        platform: {reference: {
            metric: statistic
            for experiment in stage_a.EXPERIMENTS
            for metric, statistic in stage_a.effect(records, platform, (seed_check.SEED,), experiment,
                                                     seed_check.MODE, reference, scenes=scenes).items()
        } for reference in stage_a.REFERENCE_ARMS} for platform, scenes in seed_check.SCENES.items()
    }
    if report["results"] != json_ready(recomputed):
        raise ValueError("The third-seed summary differs from its paired receipts")
    return report["results"]


def decide(profiles, fixed):
    report = {}
    for profile, row in profiles.items():
        base, checks = row["base"], row["checks"]
        long_tail = {}
        for case in stage_a.CASES[1:]:
            arms = fixed[case]
            clean = stage_a.profile_record(arms, base)["metrics"]["q90"]
            full = arms["full_hrt_jf"]["metrics"]["q90"]
            original = arms["sealed_hrt_jf"]["metrics"]["q90"]
            long_tail["/".join(case)] = {
                "q90": clean, "delta_vs_full": clean - full, "delta_vs_sealed_hrt_jf": clean - original,
                "before_reported_stall": clean <= STALL_START,
            }
        passed = all((*checks["discovery_and_nll_vs_full"].values(),
                      *checks["rss_gain_vs_collision_only"].values(), checks["ppo_q90_at_most_515"],
                      checks["ppo_new_at_100_at_least_18"],
                      *(entry["before_reported_stall"] for entry in long_tail.values())))
        report[profile] = {"base": base, "passes_plan": passed, "passes_with_exact_sealed_sac_q90": row["passed"],
                           "checks": checks, "long_tail": long_tail}
    winner = next((row["base"] for row in report.values() if row["passes_plan"]), None)
    return {"decision": "Go" if winner else "No-Go", "locked_base": winner, "profiles": report,
            "reported_stall_starts_after_queries": STALL_START}


def run():
    replay_path = stage_a.OUTPUT / "summary.json"
    attribution_path = attribution.OUTPUT / "summary.json"
    seed_path = seed_check.OUTPUT / "summary.json"
    summary, crossed = read_json(replay_path), read_json(attribution_path)
    replay, fixed, attributed = audited_rows(summary, crossed)
    recomputed = json_ready(stage_a.summarize(replay, fixed, stage_a.SEEDS))
    if any(summary[key] != value for key, value in recomputed.items()):
        raise ValueError("The Stage A decision metrics differ from the paired receipts")
    gate = decide(recomputed["profiles"], fixed)
    gate.update(new_physical_calls=0, paired_replay=stage_a.file_entry(replay_path),
                checkpoint_attribution=stage_a.file_entry(attribution_path),
                third_seed={"receipt": stage_a.file_entry(seed_path), "effects": audit_seed_check(seed_path)},
                conditional_evidence_effects=[{"task": case, **attributed[case]["effects"]}
                                              for case in stage_a.CASES[1:]])
    write_json(stage_a.OUTPUT / "gate.json", gate)
    print("Stage A", gate["decision"], flush=True)


if __name__ == "__main__":
    with FileLock(stage_a.OUTPUT / "gate.lock", timeout=0):
        run()
