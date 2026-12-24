"""Leave-one-paradigm-out retraining and paid paired evaluation."""


def diagnostic(rows):
    import numpy as np

    from .study_report import groups

    lines = [
        "## 完全错配下的纯目标分支",
        "",
        "轨迹等权。权重和参数取查询前，末次为各自预算末次。参数依次为 mean、log_scale、log_lengthscale。"
        "漂移为相对各自离线初值的平均有符号差，共享减原始为同一步两分支参数差。"
        "LL 是截至该次的单分支查询前伯努利对数似然均值，越大越好。"
        "共享分支与历史残差共同优化，原始分支单独拟合。观察到的漂移无法单独识别历史梯度的因果效应。",
        "",
        "|分层|查询|历史/共享/原始|共享漂移|原始漂移|共享减原始|共享 LL|原始 LL|",
        "|---|---|---|---|---|---|---:|---:|",
    ]
    diagnostic = {}
    for name, subset in groups(rows).items():
        stats = {}
        for step in (1, 21, 60, 100, "end"):
            i = -1 if step == "end" else step - 1
            d = {
                "weights": np.array([r["weights"]["manifold_mismatch"][i] for r in subset]),
                "ll": np.array(
                    [np.mean(r["drift"]["ll"][: None if i == -1 else i + 1], axis=0) for r in subset]
                ),
            }
            for key in ("shared_shift", "raw_shift", "shared_minus_raw"):
                d[key] = np.array([r["drift"][key][i] for r in subset])
            stats[str(step)] = {
                k: dict(mean=v.mean(0).tolist(), sd=v.std(0).tolist(), mean_abs=np.abs(v).mean(0).tolist())
                for k, v in d.items()
            }
            fields = [
                "/".join(f"{x:.5f}" for x in d[k].mean(0))
                for k in ("weights", "shared_shift", "raw_shift", "shared_minus_raw")
            ]
            lines.append(
                f"|{name}|{step}|"
                + "|".join(fields)
                + "|"
                + "|".join(f"{x:.5f}" for x in d["ll"].mean(0))
                + "|"
            )
        diagnostic[name] = stats
    return lines, diagnostic


def main():
    import subprocess
    import sys

    from experiments.parallel import initialize_worker
    from experiments.storage import read_json

    from .study_replay import run
    from .study_report import publish, summarize
    from .subset_training import MODELS

    initialize_worker()
    if not (MODELS / "batch.json").exists():
        subprocess.run(
            [sys.executable, "-B", "-m", "experiments.manifold_transfer.subset_training"], check=True
        )
    receipts = [read_json(p) for p in sorted(MODELS.glob("*/*/receipt.json"))]
    assert len(receipts) == 24
    rows = run("mismatch")
    stats = summarize("mismatch", rows)
    trace, diag = diagnostic(rows)
    lines = [
        "整类移除同范式来源后，三种方法在完全相同的 24 个子集上各重训一次。"
        "平台 A 每次余 6 源，B 规划型余 3 个学习源，B 学习型仅余 target_linear_mpc。"
        "单源不满足通用元数据构造器的双源要求，单独登记单源指纹，按原 1,500 步采样和优化公式训练。"
        "先验及训练规格摘要随结果保存。AURC 从第 21 次开始，预测快照在该次查询前。",
        "",
        "按封存名单，规划型两块共 6 项，学习型四块共 14 项。frenet_lattice 只在 MD-S2 和 MD-S4 出现。"
        "MD-S1 和 MD-S3 学习型分别仅余 1 和 3 个历史碰撞用例，单列为近零碰撞历史档案下的极端退化压力读数。"
        "full_var_lq_mismatch 仅恢复不可约方差探索项。严格无历史和 GP50 均复用封存回执，"
        "GP50 沿用原协议历史 RSS 标准化。",
        "",
        "## AURC 负迁移与退化",
        "",
        "各单元为错配方法减对应参照的 ADS 等权差值。负值表示落后，括号内为受损任务数。",
        "",
        "|分层|错配方法|相对严格无历史|相对 GP50|相对自身完整历史|",
        "|---|---|---:|---:|---:|",
    ]
    for name, data in stats.items():
        for method in ("manifold", "hyperbo", "atslg"):
            effects = [
                data[method + "_mismatch vs " + a]["aurc"] for a in ("strict", "gp50", method + "_full")
            ]
            lines.append(
                f"|{name}|{method}|"
                + "|".join(f"{v['estimate']:+.6f} ({v['wtl'][2]})" for v in effects)
                + "|"
            )
    publish(
        "mismatch",
        "同范式历史缺失下的迁移压力测试",
        rows,
        stats,
        [*lines, "", *trace],
        dict(diagnostics=diag, models=receipts),
    )


if __name__ == "__main__":
    main()
