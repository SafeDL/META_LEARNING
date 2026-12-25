"""Serial isolated CPU benchmark. Never open an existing paid receipt for writing."""

from time import perf_counter

from experiments.manifold_transfer.reports import report_path

TARGETS = (
    ("cut_in_onset", "target_linear_mpc"),
    ("cut_in_onset", "target_ppo"),
    ("two_vehicle_unsignalized_intersection", "cbf_qp"),
    ("two_vehicle_unsignalized_intersection", "md_ppo_hist"),
)
WINDOWS = ("measured", "0.5", "5", "15", "30")


def single(oracle, selector, args):
    from experiments.parallel import initialize_worker

    initialize_worker()
    return selector(oracle=oracle, **args)


def trajectory(task, arm):
    import numpy as np

    from experiments.query import run_isolated
    from experiments.resume import paid_feedback_hash
    from experiments.storage import compact_feedback

    from .ledger import audit, costs
    from .study_replay import Transport, inputs, verify

    prefix = task["refs"][11]["initial"]
    selector, args, rss = inputs(task, arm, prefix, task["budget"], 11)
    if arm == "gp50":
        args["snapshot_counts"] = ()
    (ledger,) = Transport(task, task["budget"], [(selector, args, rss)]).ledgers
    start = perf_counter()
    result = run_isolated(single, dict(selector=selector, args=args), ledger)
    elapsed = perf_counter() - start
    # Match the on-disk feedback representation without writing to a paid cache.
    result["queries"] = compact_feedback(result["queries"])
    ledger.records = compact_feedback(ledger.records)
    fingerprint = paid_feedback_hash(ledger.records)
    data = dict(
        new_physical_calls=0,
        specification=arm,
        query_ledger=ledger.records,
        paid_feedback_hash=fingerprint,
        result=result,
    )
    verify(data, ledger, prefix, arm)
    peak = audit(result, ledger.records, task["cases"], ledger.execute, args) if arm == "manifold" else 0.0
    row, times = costs(result, task["durations"])
    idx = result["selected_indices"]
    curve = task["labels"][idx].cumsum()
    assert np.isfinite(times).all() and len(idx) == len(curve) == task["budget"]
    row.update(
        hits=int(curve[-1]),
        indices=idx,
        curve=curve.tolist(),
        times=times.tolist(),
        decision_s=row["selection_s"] + row["adaptation_s"],
        initialization_s=result.get("model_inference_s"),
        paid_feedback_hash=fingerprint,
        isolation_wall_s=elapsed,
        error=peak,
        new_physical_calls=0,
    )
    return row, times, curve


def statistics(rows):
    from statistics import mean

    from .study_report import contrast

    arms = list(rows[0]["methods"])
    contrast_keys = ["wall_s", "adaptation_s", "selection_s", "hits", *("hits_" + k for k in WINDOWS)]
    stats = {a: contrast(rows, "manifold", a, contrast_keys) for a in arms[1:]}
    peak = max(m["error"] for r in rows for m in r["methods"].values())
    assert peak < 1e-12
    totals = {
        a: {
            k: mean(r["methods"][a][k] for r in rows)
            for k in [*contrast_keys, "decision_s", "execution_s", "cpu_mb", "gpu_mb"]
        }
        for a in arms
    }
    for a in arms:
        for k in ("wall_s", "decision_s"):
            totals[a]["speedup_" + k] = totals[a][k] / totals["manifold"][k]
    return totals, stats, peak


def write_report(rows, elapsed, idle):
    from experiments.storage import write_json

    from .evaluate import frozen
    from .folds import OUT
    from .report import NAMES

    totals, stats, peak = statistics(rows)
    path = OUT / "controlled_timing.json"
    if path.exists():
        from .expansion_report import source

        registered = source(path.name)
        originals = {(r["scene"], r["ads"]): r for r in registered["rows"]}
        assert len(rows) == len(originals) and {(r["scene"], r["ads"]) for r in rows} == originals.keys()
        for row in rows:
            original = originals[row["scene"], row["ads"]]
            assert row["digest"] == original["digest"]
            assert row["methods"].keys() == original["methods"].keys()
            for arm, metrics in row["methods"].items():
                expected = original["methods"][arm]
                assert metrics["indices"] == expected["indices"] and metrics["curve"] == expected["curve"]
        print("Repeated CPU timing (s), original clocks preserved", {a: v["wall_s"] for a, v in totals.items()})
        return
    write_json(
        path,
        dict(
            interrupted=[],
            rows=rows,
            mean=totals,
            comparisons=stats,
            calibration=frozen()[0],
            seed=11,
            new_physical_calls=0,
            max_error=peak,
            workers=1,
            threads=1,
            host_cpu_before_pct=idle,
            device="cpu",
            wall_s=elapsed,
            time_columns=["selection_s", "adaptation_s", "execution_s"],
        ),
    )
    lines = [
        "# 同负载单槽计时",
        "",
        f"i9-14900K，CPU 串行，单次仅一个隔离选择器，计算线程 1。开始前系统 CPU 占用 {idle:.1f}%。"
        f"种子 11，前缀 20。共 28 条轨迹，批次墙钟 {elapsed:.2f} 秒，新增原生执行 0。",
        "",
        "墙钟为选择器进程内实测，含建模、选例、适配与账本等待，不含进程启动及封存执行秒数。"
        "决策为逐步适配加选例。RGPE 历史拟合在离线阶段，预测初始化计入墙钟并另记。"
        "加速比为对照耗时除以本文耗时，大于 1 表示本文更快，汇总为四项均值之比。"
        "共同窗取七种方法跑满预算的最短决策加执行时间，按逐笔完成数计命中。"
        "实测使用付费具体场景封存执行墙钟，其他列使用固定秒数。四项读数仅描述本次负载。",
        "",
        "Huang-BO-RF、ATSLG 属于自动驾驶文献方法，HyperBO、RGPE-Mean 为通用方法移植，"
        "严格无历史与 GP50 为工程对照。GP50 使用历史标准化、双通道、原始特征和 50 步优化。",
    ]
    for row in [dict(scene="四项均值", ads="", methods=totals), *rows]:
        lines.extend(
            [
                "",
                "## " + row["scene"] + " " + row["ads"],
                "",
                "|方法|适配 s|选例 s|墙钟 s|执行 s|主存 MiB|显存 MiB|墙钟加速比|决策加速比|全预算命中|实测|0.5 s|5 s|15 s|30 s|",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for a, v in row["methods"].items():
            nums = [
                v[k]
                for k in (
                    "adaptation_s",
                    "selection_s",
                    "wall_s",
                    "execution_s",
                    "cpu_mb",
                    "gpu_mb",
                    "speedup_wall_s",
                    "speedup_decision_s",
                    "hits",
                    *("hits_" + k for k in WINDOWS),
                )
            ]
            lines.append("|" + NAMES.get(a, "本文方法") + "|" + "|".join(f"{x:.3f}" for x in nums) + "|")
    from .study_report import table

    lines.extend(["", "## 四项配对差", "", "左减右，ADS 整块重抽样 10,000 次，种子 202，容差 1e-12。"])
    table(lines, {"manifold vs " + a: data for a, data in stats.items()})
    report_path("controlled_timing").write_text("\n".join(lines), encoding="utf-8")


def main():
    import psutil

    from experiments.parallel import initialize_worker
    from experiments.storage import read_json

    from .folds import OUT
    from .ledger import windows
    from .study_inputs import tasks
    from .study_replay import COLD

    initialize_worker()
    for study in ("ablations", "cold_start", "mismatch"):
        report = read_json(OUT / (study + ".json.gz"))
        assert report["new_physical_calls"] == 0 and report["max_error"] < 1e-12
    del report
    idle = psutil.cpu_percent(interval=5)
    print("CPU before serial run", idle, flush=True)
    start = perf_counter()
    rows = []
    for task in tasks("timing", only=TARGETS):
        methods, times, curves = {}, {}, {}
        for arm in (*COLD, "gp50"):
            m, times[arm], curves[arm] = trajectory(task, arm)
            methods[arm] = m
            for key in ("wall_s", "decision_s"):
                m["speedup_" + key] = m[key] / methods["manifold"][key]
            print(task["ads"], arm, m["wall_s"], m["hits"], flush=True)
        windows(methods, times, curves)
        rows.append(
            dict(
                scene=task["scene"],
                ads=task["ads"],
                version="",
                library=task["library"],
                digest=task["digest"],
                budget=task["budget"],
                methods=methods,
            )
        )
    assert len(rows) == 4
    write_report(rows, perf_counter() - start, idle)


if __name__ == "__main__":
    main()
