"""Summarize recorded HRT-JF compute costs without running any models."""

from collections import defaultdict
from statistics import median

from experiments.protocol import RESULTS_ROOT, ROOT
from experiments.storage import read_json, sha256_file, write_json

RELEASE = RESULTS_ROOT / "unified_ablation"
SUPPLEMENT = RELEASE / "supplement"


def summarize():
    sources = {}

    def load(path):
        sources[path.relative_to(ROOT).as_posix()] = sha256_file(path)
        return read_json(path)

    training = []
    curve = RELEASE / "metadrive_extension/models/curve_following/models.json"
    for mode, model in load(curve).items():
        training.append({"stage": "HRT-JF stage one", "scene": "curve_following",
                         "method": mode, **model["training_resources"]})
    for path in sorted((RESULTS_ROOT / "metadrive_transfer/models").rglob("target_kernel.json")):
        data = load(path)
        training.append({
            "stage": "previous MetaDrive study", "scene": data["specification"]["scenario"],
            "method": "collision_only" if "collision_only" in path.parts else "joint",
            "wall_s": data["training_s"],
        })
    registry = load(RESULTS_ROOT / "lifelong_transfer/joint_likelihood/models.json")
    missing = [{"platform": r["platform"], "scene": r["scene"], "method": r["mode"]}
               for r in registry if not r.get("training_resources")]
    for row in registry:
        if row.get("training_resources"):
            training.append({
                "stage": "HRT-JF stage one", "scene": row["scene"],
                "method": row["mode"], **row["training_resources"],
            })

    online = {}
    for platform in ("highway", "metadrive"):
        report = load(RELEASE / f"comparative_evaluation/{platform}/paired_results.json")
        by_method = defaultdict(list)
        for row in report["receipts"]:
            if row["experiment"] != "discovery":
                continue
            result = read_json(ROOT / row["file"])["result"]
            queries = result["queries"]
            budget = len(queries)
            if budget != {"highway": 200, "metadrive": 100}[platform]:
                raise ValueError(f"Unexpected discovery budget in {row['file']}")
            selection = [q["selection_s"] for q in queries if "selection_s" in q]
            adaptation = [q["adaptation_s"] for q in queries if "adaptation_s" in q]
            by_method[row["method"]].append({
                **row, "paid_queries": budget, "selection": selection, "adaptation": adaptation,
            })
        online[platform] = {}
        for method, rows in by_method.items():
            decisions = sum(r["query_selection_adaptation_s"] for r in rows)
            simulated = sum(r["equivalent_simulated_s"] for r in rows)
            count = sum(r["paid_queries"] for r in rows)
            summary = {
                "runs": len(rows), "paid_queries": count,
                "equivalent_simulated_s": simulated, "decision_s": decisions,
                "decision_over_equivalent_simulated": decisions / simulated,
                "decision_s_per_query": decisions / count,
                "median_selector_wall_s": median(r["selector_wall_s"] for r in rows),
                "max_sampled_peak_cpu_bytes": max(r["peak_cpu_bytes"] for r in rows),
                "max_peak_cuda_allocated_bytes": max(r["peak_cuda_bytes"] for r in rows),
            }
            for phase in ("adaptation", "selection"):
                observations = [value for row in rows for value in row[phase]]
                summary[f"{phase}_samples"] = len(observations)
                summary[f"{phase}_s_per_logged_query"] = (
                    sum(observations) / len(observations) if observations else None
                )
            online[platform][method] = summary

    original = load(RELEASE / "five_seed_confirmation/timing.json")
    independent = load(RELEASE / "blind_validation/timing/summary.json")
    timing = {}
    for mode, values in independent["summary"].items():
        samples = independent["protocol"]["samples_per_arm"]
        timing[mode] = {
            "samples_per_arm_per_repeat": samples,
            "paired_repetitions": independent["paired_repetitions"],
            "median_total_wall_ratio": values["median_paired_ratio"]["total"]["wall_s"],
            "median_wall_s_per_query": {
                arm: {phase: median(r["totals"][arm][phase]["wall_s"] / samples
                                   for r in values["rounds"])
                      for phase in ("adaptation", "selection")}
                for arm in ("unified", "two_stage")
            },
        }
    return {
        "offline_training": training, "unmetered_stage_one_registry_rows": missing,
        "discovery": online, "independent_timing": timing,
        "historical_gate_u2": {"pass": original["pass"], "ratio": original["ratio"],
                               "threshold": original["threshold"]},
        "sources": sources, "new_physical_calls": 0, "models_retrained": 0,
    }


def publish():
    report = summarize()
    lines = [
        "# Recorded compute resources", "",
        "All online rows use the sealed five-seed discovery cohort. Fractions divide total "
        "decision time by equivalent native simulation time for those paid queries. CPU RSS "
        "is sampled and CUDA memory is peak PyTorch allocation.", "",
        "| Platform | Method | Runs | Adaptation s/query | Selection s/query | "
        "Decision / simulated time | Peak CPU MiB | Peak CUDA MiB |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for platform, methods in report["discovery"].items():
        for method, row in methods.items():
            adaptation, selection = [
                "—" if row[f"{phase}_s_per_logged_query"] is None
                else f"{row[f'{phase}_s_per_logged_query']:.4f}"
                for phase in ("adaptation", "selection")
            ]
            lines.append(
                f"| {platform} | {method} | {row['runs']} | {adaptation} | {selection} | "
                f"{row['decision_over_equivalent_simulated']:.2%} | "
                f"{row['max_sampled_peak_cpu_bytes'] / 2**20:.1f} | "
                f"{row['max_peak_cuda_allocated_bytes'] / 2**20:.1f} |"
            )
    lines.extend(["", "## Offline fitting", "", "| Study | Scene | Method | Wall seconds |",
                  "|:---|:---|:---|---:|"])
    lines.extend(f"| {r['stage']} | {r['scene']} | {r['method']} | {r['wall_s']:.2f} |"
                 for r in report["offline_training"])
    count = len(report["unmetered_stage_one_registry_rows"])
    lines.extend([
        "", f"The base model registry entries without saved wall time total {count}. "
        "The previous MetaDrive study is listed under its own name.", "",
        "## Independent timing and original gate", "",
    ])
    for mode, row in report["independent_timing"].items():
        lines.append(f"- {mode.title()} median paired total wall-time ratio "
                     f"{row['median_total_wall_ratio']:.4f}.")
    old = report["historical_gate_u2"]
    lines.append(f"- Original Gate U2 ratio {old['ratio']:.4f} with threshold "
                 f"{old['threshold']:.2f} and result {'Pass' if old['pass'] else 'No-Go'}.")
    write_json(SUPPLEMENT / "resource_summary.json", report)
    (SUPPLEMENT / "resource_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summarized {len(report['offline_training'])} measured offline fits and "
          f"{sum(r['runs'] for p in report['discovery'].values() for r in p.values()):,} discovery runs",
          flush=True)


if __name__ == "__main__":
    publish()
