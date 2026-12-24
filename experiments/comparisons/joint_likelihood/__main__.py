"""Verify the HRT-JF release and reproduce the published summary tables."""

import argparse

import numpy as np

from experiments.comparisons.regression.statistics import summarize
from experiments.paired_statistics import paired_summary
from experiments.plotting import PNG_DPI
from experiments.protocol import ROOT
from experiments.storage import read_json, sha256_file, write_json

RELEASE = ROOT / "results/unified_ablation"
MANIFEST = RELEASE / "completion.json"
SEEDS = [11, 23, 37, 53, 71]
SOURCES = (
    "five_seed_confirmation/gate.json", "five_seed_confirmation/timing.json", "blind_validation/blind_target.json",
    "blind_validation/policy_regression/paired_results.json", "blind_validation/timing/summary.json",
    "metadrive_extension/paired_results.json", "comparative_evaluation/rss_gate.json", "comparative_evaluation/highway/paired_results.json",
    "comparative_evaluation/metadrive/paired_results.json", "comparative_evaluation/metadrive/sensitivity.json",
    "fixed_suite_regression/paired_results.json", "manuscript_evidence/discovery_curves.json.gz", "manuscript_evidence/online_mc_case_trajectory.json",
    "manuscript_evidence/highway_regions.json", "manuscript_evidence/scene_replay_cases.json",
)
FIGURES = (
    "motivation_schematic", "scenario_rss_geometry", "risk_prediction", "metadrive_risk_prediction",
    "highway_discovery", "metadrive_discovery", "highway_regional_discovery", "metadrive_ramp_merge",
    "metadrive_roundabout_yield", "metadrive_unsignalized_intersection", "metadrive_curve_following",
    "external_controls", "joint_feedback_ablation", "weight_and_nll_evolution",
    "online_mc_case_trajectory", "fixed_suite_regression", "reactive_traffic_and_scaling",
    "coverage_attribution", "highway_collision_scenes", "metadrive_collision_scenes",
    "collision_keyframes",
)


def sealed_receipts(highway, metadrive, extension, sensitivity, regression):
    rows = [
        (receipt["file"], receipt["sha256"])
        for report in (highway, metadrive, extension)
        for receipt in report["receipts"]
    ]
    rows.extend((receipt["file"], receipt["sha256"]) for receipt in sensitivity["static_receipts"])
    rows.extend(
        (receipt["path"], receipt["sha256"])
        for row in regression["rows"]
        for receipt in row["receipts"].values()
    )
    paths = {}
    for path, digest in rows:
        if paths.setdefault(path, digest) != digest:
            raise ValueError(f"Conflicting published digests for {path}")
    return len(rows), paths


def verify_highway_control_models(report):
    models = RELEASE / "comparative_evaluation/highway/models"
    controls = {
        "scenario_fuzz": "scenario_fuzz/classifier.pt",
        "paired_system_active_evaluation": "paired_proxy.json",
    }
    for scene in report["scenes"]:
        for method, name in controls.items():
            receipt = next(
                row for row in report["receipts"]
                if row["method"] == method and f"/discovery/{scene}/" in row["file"]
            )
            expected = read_json(ROOT / receipt["file"])["specification"]["legacy_contract"]["model"]
            path = models / scene / name
            if sha256_file(path) != expected:
                raise ValueError(f"HighwayEnv baseline model differs from its registered digest at {path}")


def verify_matrix(report, acquisition, comparisons, metrics):
    values = np.asarray(report["task_metrics"], dtype=float)
    roster = report["targets"]
    if values.shape != (len(roster), 4, 5, len(report["methods"]), len(report["metrics"])):
        raise ValueError("Unexpected shape of the registered five-seed matrix")
    base = report["methods"].index(acquisition)
    for name, expected in comparisons.items():
        comparator = report["methods"].index(name)
        pair = values[:, :, :, [base, comparator], :len(metrics)]
        actual = paired_summary(pair, ads_ids=roster, ads_families=roster, methods=(acquisition, name),
                                baseline=name, lower_better=metrics)["paired"]
        for key in ("gain", "gain_ci_low", "gain_ci_high", "valid_tasks", "valid_seed_runs", "valid_ads"):
            if not np.allclose(actual[key], np.asarray(expected[key], dtype=float),
                               rtol=0, atol=1e-12, equal_nan=True):
                raise ValueError(f"Failed to reproduce {report['platform']}/{acquisition}/{name}/{key}")


def verify_results(*, check_ledgers=False):
    high, meta = [read_json(RELEASE / "comparative_evaluation" / p / "paired_results.json")
                  for p in ("highway", "metadrive")]
    gate = read_json(RELEASE / "comparative_evaluation/rss_gate.json")
    stage2 = read_json(RELEASE / "metadrive_extension/paired_results.json")
    if (gate["decision"] != "retain_joint" or read_json(RELEASE / "five_seed_confirmation/gate.json")["decision"] != "No-Go"
            or not read_json(RELEASE / "blind_validation/blind_target.json")["passed"]
            or not stage2["complete"] or stage2["missing"] or len(stage2["receipts"]) != 1680):
        raise ValueError("A registered prerequisite or archived decision differs")
    for report, count, receipt_count in ((high, 12, 5040), (meta, 6, 1560)):
        platform = report["platform"]
        if (len(report["targets"]) != count or len(report["scenes"]) != 4 or report["seeds"] != SEEDS
                or len({r["file"] for r in report["receipts"]}) != receipt_count
                or not report["rss_gate"]["passes"] or report["rss_gate"] != gate["platforms"][platform]
                or sha256_file(RELEASE / "comparative_evaluation" / platform / "paired_results.json") != gate["report_sha256"][platform]
                or report["new_physical_calls"] or report["models_retrained"]):
            raise ValueError(f"Wrong registered tasks, gate or data identity on {platform}")
        verify_matrix(report, "joint", report["comparisons"],
                      (False, False, True, True, True, False))
        greedy = report["greedy_vs_fair_gp_discovery"]
        verify_matrix(report, "joint_greedy", greedy, (False, False))
    sensitivity = read_json(RELEASE / "comparative_evaluation/metadrive/sensitivity.json")
    if (sensitivity["cohorts"]["full"]["tasks"] != 24 or sensitivity["cohorts"]["clean"]["tasks"] != 19
            or len(sensitivity["static_receipts"]) != 120
            or sensitivity["stage2_report_sha256"] != sha256_file(RELEASE / "metadrive_extension/paired_results.json")):
        raise ValueError("Wrong MetaDrive paired sensitivity cohort")
    regression = read_json(RELEASE / "fixed_suite_regression/paired_results.json")
    policies = ("ppo", "dqn_continual", "social_attention_ddqn", "continuous_sac")
    controls = ("detour", "birchler", "sdc_scissor", "spectre")
    if (regression != summarize(regression["rows"], policies, high["scenes"], ("R0", "R1", "R2"), controls)
            or regression["groups"]["updated"]["tasks"] != 18 or regression["groups"]["fixed"]["tasks"] != 30):
        raise ValueError("Failed to reproduce the four-policy regression report")
    if check_ledgers:
        registrations, receipts = sealed_receipts(high, meta, stage2, sensitivity, regression)
        for path, digest in receipts.items():
            if sha256_file(ROOT / path) != digest:
                raise ValueError(f"Sealed ledger differs from the published digest at {path}")
        verify_highway_control_models(high)
        print(f"Verified {registrations:,} registered receipts across {len(receipts):,} distinct ledger files")
    return {"highway_discovery_tasks": 48, "metadrive_discovery_tasks": 24,
            "fixed_suite_tasks": 48, "seeds": SEEDS, "updated": 18, "fixed": 30}


def completion(*, check_ledgers=False):
    registration = verify_results(check_ledgers=check_ledgers)
    artifacts = [RELEASE / name for name in SOURCES]
    for name in FIGURES:
        path = ROOT / "figures/manuscript" / f"{name}.png"
        audit = RELEASE / "manuscript_evidence/figure_audits" / f"{name}.json"
        data = read_json(audit)
        if (data["export_contract"] != f"{PNG_DPI} dpi PNG" or data["raster"]["dpi"] != PNG_DPI
                or data["collision_audit"]["verdict"] != "PASS"
                or (data["alignment"]["applicable"] and data["alignment"]["verdict"] != "PASS")):
            raise ValueError(f"Unaccepted rendered figure {name}")
        artifacts.extend((path, audit))
    replays = read_json(RELEASE / "manuscript_evidence/scene_replay_cases.json")
    for platform in ("highway", "metadrive"):
        scenes = read_json(RELEASE / "comparative_evaluation" / platform / "paired_results.json")["scenes"]
        expected = [f"figures/scene_replays/{platform}/{scene}.gif" for scene in scenes]
        if [case["gif"] for case in replays[platform]["cases"]] != expected:
            raise ValueError(f"Wrong registered scene replay assets for {platform}")
        artifacts.extend(ROOT / path for path in expected)
    return {"method": "HRT-JF", "formal_experiments": ["E01", "E02", "E03", "E04"],
            "stage5_new_physical_calls": 0, "stage5_models_retrained": 0,
            "registered_cohorts": registration, "historical_gate_u2": "No-Go", "rss_gate": "retain_joint",
            "artifacts": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in artifacts}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-ledgers", action="store_true", help="also verify every referenced full ledger")
    parser.add_argument("--write-manifest", action="store_true", help="build the manifest after regenerating figures")
    args = parser.parse_args()
    expected = completion(check_ledgers=args.check_ledgers)
    if args.write_manifest:
        write_json(MANIFEST, expected)
    elif read_json(MANIFEST) != expected:
        raise ValueError("Release artifact identities differ from completion.json")
    print(f"Verified both five-seed discovery cohorts, 48 regression tasks and {len(FIGURES)} figures.")


if __name__ == "__main__":
    main()
