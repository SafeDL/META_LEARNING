"""Read-only checks of published effects from task records. No selection, training or native calls."""

from collections import defaultdict

from experiments.parallel import initialize_worker
from experiments.storage import read_json, sha256_file

from . import (
    antihijack_report,
    family_only_gate,
    mechanism_calibration,
    naturalistic_gmm_report,
    paired_reports,
    robustness_audit,
    robustness_reports,
    route_screen,
    summarize_all,
    upgrade_contest,
)
from .folds import OUT
from .reports import report_path


def compare_groups(name, data, subsets, *, robustness=False):
    """Use the registered pairs and endpoints, recomputing each estimate and interval."""
    assert data["calibration"] == paired_reports.ANCHOR
    assert data["new_physical_calls"] == data["nonfinite"] == 0
    assert subsets.keys() == data["groups"].keys(), name
    for label, group in data["groups"].items():
        rows = subsets[label]
        for pair, expected in group.items():
            left, right = pair.split(" vs ")
            if robustness:
                actual = {key: robustness_reports.paired(rows, left, right, key) for key in expected}
            else:
                actual = paired_reports.contrast(rows, left, right, tuple(expected))
            assert actual == expected, (name, label, pair)
    print(name, len(data["rows"]), "rows verified", flush=True)


def regression():
    data = read_json(OUT / "regression_recent.json.gz")
    rows = data["rows"]
    compare_groups("regression_recent", data, {
        "真实换权": rows, "确有新增碰撞": [r for r in rows if r["methods"]["manifold"]["new"]],
    })
    data = read_json(OUT / "regression_novelty.json.gz")
    subsets = {"历史留一池": data["proxy"]}
    for library, minimum, label in (("A", 1, "有新增"), ("B", 5, "新增至少 5 例")):
        rows = [r for r in data["rows"] if r["library"] == library]
        subsets[library + " 全体"] = rows
        subsets[library + " " + label] = [r for r in rows if r["methods"]["manifold"]["new"] >= minimum]
    compare_groups("regression_novelty", data, subsets, robustness=True)
    for name, minimum, all_rows, added, timing in (
        ("lazy_nystrom_scaling", 1, "真实换权 18 项", "有新增碰撞 15 项", "三条受控轨迹"),
        ("metadrive_regression", 5, "全部准入任务", "新增至少 5 例", "受控串行三轨迹"),
    ):
        data = read_json(OUT / (name + ".json.gz"))
        rows = data["rows"]
        compare_groups(name, data, {
            all_rows: rows, added: [r for r in rows if r["methods"]["manifold"]["new"] >= minimum],
            timing: data["controlled"],
        }, robustness=True)


def interventions():
    data = read_json(OUT / "platform_b_ablations.json.gz")
    layers = paired_reports.layers(data["rows"])
    layers["平台 B 去 MD-S2"] = data["sensitivity"]
    compare_groups("platform_b_ablations", data, layers)
    data = read_json(OUT / "mismatch_gating.json.gz")
    compare_groups("mismatch_gating", data, paired_reports.mismatch_layers(data["rows"]))
    data = read_json(OUT / "dilution_stress.json.gz")
    subsets = defaultdict(list)
    for row in data["rows"]:
        intervention = "在线门控" if row["layer"] == "online" else "端到端"
        platform = "A 未饱和" if row["library"] == "A" else "B"
        subsets[f"{intervention} · {platform} · {row['group']} · M={row['size']}"].append(row)
    compare_groups("dilution_stress", data, subsets)
    contest = read_json(OUT / "contest.json.gz")
    groups, ranks = route_screen.summaries(contest["folds"])
    assert groups == contest["groups"] and ranks == contest["ranks"]
    data = read_json(OUT / "antihijack.json.gz")
    folds = data["folds"]
    strata = antihijack_report.strata(folds)
    assert {k: antihijack_report.summarize(v) for k, v in strata.items()} == data["groups"]
    data = read_json(OUT / "upgrade_contest.json.gz")
    stats = upgrade_contest.statistics(data["rows"], {f["id"]: f for f in folds}, data["selection"])
    assert stats == data["groups"]
    print("History-only acquisition and gate contrasts verified", flush=True)
    data = mechanism_calibration.sealed("mechanism_calibration")
    for name, result in mechanism_calibration.statistics().items():
        assert result == data[name], name
    print("Mechanism contrasts, source ratios and calibration verified", flush=True)
    family = family_only_gate.statistics()
    assert family == data["family_only_gate"]
    print("Family-only gate", family["trajectories"], "max error", family["max_error"],
          "M=1", family["m1_identity"], flush=True)


def exposure():
    data = read_json(OUT / "exposure_tilt.json.gz")
    compare_groups("exposure_tilt", data, {
        "低碰撞率 43 项 / 17 块": data["rows"], "历史留一 96 折": data["history"],
    }, robustness=True)
    data = mechanism_calibration.benchmark()
    assert naturalistic_gmm_report.aggregate(data["rows"]) == data["groups"]
    stopped = mechanism_calibration.sealed("standard_benchmark")
    for field, path in (
        ("registration", "symmetric_benchmark/registration.json"),
        ("original_stop", "standard_benchmark/admission_audit.json"),
        ("admission", "symmetric_benchmark/admission_audit.json"),
        ("geometry", "symmetric_benchmark/spawn_clearance.json.gz"),
    ):
        assert stopped[field] == sha256_file(OUT / path), field
    assert stopped["status"] == "both_stopped" and not any(stopped["evaluation"].values())
    assert stopped["tasks"] == stopped["paired_blocks"] == stopped["method_scores_read"] == 0
    print("Naturalistic GMM and both stopping decisions verified", flush=True)


def main():
    initialize_worker()
    data = summarize_all.build()
    assert data == read_json(OUT / "benchmark_summary.json")
    assert summarize_all.markdown(data) == report_path("benchmark_summary").read_text(encoding="utf-8")
    print("Main tables and original cost aggregates match", flush=True)
    regression()
    for name in robustness_audit.SIZES:
        print(name, "max error", robustness_audit.statistics(name), flush=True)
    interventions()
    exposure()
    print("RQ1–RQ5 statistical checks passed. Original receipts require separate audits.")


if __name__ == "__main__":
    main()
