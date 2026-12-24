"""Short prefix comparison using the intersection of all still-unpaid holdout sets."""


def main():
    import numpy as np

    from .folds import OUT
    from .study_replay import run
    from .study_report import groups, publish, summarize

    rows = run("cold_start", read_only=(OUT/"paid/cold_start/execution.json").exists())
    stats = summarize("cold_start", rows)
    weights = {}
    lines = [
        "前缀取同种子随机序列的前 5 次，总预算 100。AURC@100 和 Oracle 效率只计第 6 至 100 次。"
        "首撞达成率与删失查询均值覆盖全部轨迹，未命中按 100 计。共同首撞仅在两臂均命中时配对。",
        "",
        "第 6 次查询前留出快照固定。先取主协议留出集，再统一剔除六臂前 100 次查询并集。"
        "各臂在完全相同的剩余测试用例上计算 NLL、Brier、Top20。"
        "该剔除依赖后续选例，结果仅描述共同未测部分。",
        "",
        "|分层|留出量范围|查询|历史总权重|共享目标|原始目标|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label, subset in groups(rows).items():
        curve = np.mean([r["weights"]["manifold"] for r in subset], axis=0)
        weights[label] = curve.tolist()
        sizes = [(2000 if r["library"] == "A" else 1200) - len(r["excluded"]) for r in subset]
        assert min(sizes) >= 20
        for t in (1, 6, 10, 20, 50, 100):
            lines.append(
                f"|{label}|{min(sizes)}–{max(sizes)}|{t}|" + "|".join(f"{v:.5f}" for v in curve[t - 1]) + "|"
            )
    publish("cold_start", "极短冷启动下的碰撞发现", rows, stats, lines, dict(weight_curves=weights))


if __name__ == "__main__":
    main()
