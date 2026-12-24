"""Two suite arms followed by the discovery interventions and post-hoc diagnostics."""


def main():
    import subprocess
    import sys

    from experiments.parallel import initialize_worker
    from experiments.storage import write_json

    from .folds import OUT
    from .mechanisms import diagnostics_data, suite
    from .regression_arms import CACHE
    from .study_replay import run
    from .study_report import publish, summarize

    initialize_worker()
    if not (CACHE / "batch.json").exists():
        subprocess.run(
            [sys.executable, "-B", "-m", "experiments.manifold_transfer.regression_arms"], check=True
        )
    rows = run("ablations")
    reg, traces = suite()
    rows.extend(reg)
    stats = summarize("ablations", rows)
    diag = diagnostics_data(rows, traces)
    write_json(OUT / "mechanism_diagnostics.json", diag)
    lines = [
        "冻结方法直接复用主评估，所有差值为冻结方法减干预。AURC 取第 21 次至预算末，"
        "留出预测取第 21 次前的快照。回归使用封存共同前缀，按 max(500,Q90) 停止。"
        "回归没有登记的留出预测和失效簇分层，仅报告套件端点。",
        "",
        "## 零或负净增益",
        "",
        "按指标方向统一判断，以下为点估计。区间跨零时无法确认方向。"
        "各表保留全部差值与区间，未据此调整模型。",
    ]
    nonpositive = {}
    for name, contrasts in stats.items():
        out = {}
        for pair, data in contrasts.items():
            keys = [k for k, v in data.items() if v["gain"] <= 1e-12]
            if keys:
                out[pair] = keys
        nonpositive[name] = out
        primary = ["q90", "new100"] if "换权" in name else ["aurc", "r100", "cluster100"]
        for k in primary:
            losses = [
                f"{p.split(' vs ')[1]} ({v[k]['estimate']:+.6f})"
                for p, v in contrasts.items()
                if k in v and v[k]["gain"] <= 1e-12
            ]
            lines.append(f"- {name} · {k} · " + ("、".join(losses) or "各可配对干预均为正净增益"))
    lines.extend(
        [
            "",
            "## 机理读数",
            "",
            "绝对裕度门控只加 0.1 倍 RSS 条件高斯对数似然。两纯目标分支分别在冻结特征及原始特征上"
            "用已付费裕度做单通道条件预测。秩门控对目标与逐次预测分别取当前前缀中秩和正态分位。"
            "首步无附加似然，方差用一份单位方差与此前有效秩残差平方的均值。"
            "两者的碰撞后验和参数优化均未读取裕度。",
            "",
            "机理数据见 mechanism_diagnostics.json。以同种子冻结轨迹上二值对数似然最高和最低的历史源"
            "作为事后参照，记录最差减最佳的似然差和 RSS 引起的单步权重变化。"
            "前 20 次信息增益比较同一批具体场景，后续包含选例路径差异。"
            "完整方差在历史错配下的配对差另见 mismatch.md。",
            "",
            "|低碰撞率层|配对数|共同前缀累计对数损失下降|联合离线留出 NLL|纯碰撞离线留出 NLL|",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, info in diag["low_rate"].items():
        c = info["curves"]
        lines.append(
            f"|{key}|{info['pairs']}|{info['cumulative_gain_nats'][19]:+.6f}|"
            f"{c['manifold']['holdout_nll']:.6f}|{c['no_offline_rss']['holdout_nll']:.6f}|"
        )
    publish("ablations", "风险流形、门控和选例消融", rows, stats, lines, dict(nonpositive=nonpositive))


if __name__ == "__main__":
    main()
