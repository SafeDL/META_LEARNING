"""Export audited figures from the completed two-platform iteration."""

import numpy as np
from matplotlib.lines import Line2D

from experiments.joint_likelihood.decision import selected_method
from experiments.joint_likelihood.evaluation import ROOTS
from experiments.lifelong.iteration_calibration import OUTPUT
from experiments.plotting.style import STYLE, audit_figure, plt
from experiments.protocol import ROOT
from experiments.storage import read_json

FIGURES = ROOT / "figures/lifelong_transfer/joint_likelihood"
LABELS = {"target_only_fair_joint": "Target-only GP (Fair Joint)", "pooled_history": "Pooled GP",
          "random": "Random", "static_prior": "Static prior", "scenario_fuzz": "ScenarioFuzz",
          "paired_system_active_evaluation": "Paired system"}
COLORS = ("#AC2527", "#28638D")


def figure(rows=1):
    fig, axes = plt.subplots(rows, 2, figsize=(7.16, 2.5 + 2 * (rows - 1)), squeeze=False)
    fig.subplots_adjust(left=0.21, right=0.98, bottom=0.25 if rows == 1 else 0.16,
                        top=0.89, wspace=0.8, hspace=0.7)
    for index, ax in enumerate(axes.ravel()):
        ax.text(0, 1.06, chr(97 + index), transform=ax.transAxes, va="bottom", ha="left",
                fontsize=9, fontweight="bold")
    return fig, axes.ravel()


def forest(ax, labels, results, xlabel):
    ticks = np.arange(len(labels))[::-1]
    ax.axvline(0, linewidth=0.7, linestyle="--", color="#868686", zorder=0)
    for j, (point, low, high) in enumerate(results):
        y = ticks + (0.14 if j == 0 else -0.14) if len(results) > 1 else ticks
        valid = np.isfinite(point) & np.isfinite(low) & np.isfinite(high)
        ax.hlines(y[valid], low[valid], high[valid], color=COLORS[j], linewidth=1.15)
        ax.scatter(point[valid], y[valid], s=16, color=COLORS[j], marker=("o", "s")[j], zorder=2)
    ax.set(yticks=ticks, yticklabels=labels, ylim=(-0.43, len(labels) - 0.57), xlabel=xlabel)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.margins(x=0.12)


def save(fig, axes, name, legend):
    handles = [Line2D([], [], color=COLORS[i], marker=("o", "s")[i], markersize=4, label=label)
               for i, label in enumerate(legend)]
    if handles:
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.02),
                   ncol=len(handles), frameon=False, fontsize=8)
    audit_figure(fig, list(axes), name, report_root=OUTPUT / "figure_audits")
    path = FIGURES / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    fig.savefig(temporary, format="png", dpi=600)
    temporary.replace(path)
    plt.close(fig)
    return path


def effect(summary, mode, index):
    number = summary["design"]["methods"].index(mode)
    paired = summary["paired"]
    return [np.asarray(paired[k][number], dtype=float)[index] for k in ("gain", "gain_ci_low", "gain_ci_high")]


def rss_gate():
    fig, axes = figure(rows=2)
    reports = [read_json(ROOTS[platform] / "rss_replication.json") for platform in ("highway", "metadrive")]
    mode = selected_method(read_json(OUTPUT / "rss_gate_replication.json"))
    joint_label = "Ours method (Collision + RSS)" if mode == "joint" else "Collision + RSS"
    metrics = (
        ("c_budget", "Gain in C(B) (↑)"),
        ("discovery_auc", "Gain in discovery AUC (↑)"),
        ("sparse_nll", "Sparse-task NLL reduction (↑)"),
        ("sparse_recall", "Sparse-task recall gain (↑)"),
    )
    for ax, (metric, xlabel) in zip(axes, metrics, strict=True):
        labels = ("HighwayEnv", "MetaDrive")
        if metric == "c_budget":
            labels = ("HighwayEnv (B=200)", "MetaDrive (B=100)")
        elif metric == "sparse_recall":
            labels = ("HighwayEnv @100", "MetaDrive @50")
        rows = [np.asarray([
            effect(report["comparisons"]["collision_only"], mode, report["metrics"].index(metric))
            for report in reports
        ]).T for mode in ("joint", "joint_pretrained_collision_online")]
        forest(ax, labels, rows, xlabel)
    return save(fig, axes, "joint_feedback_ablation", (joint_label, "RSS pretraining only"))


def benchmark():
    report = read_json(OUTPUT / "discovery_simultaneous.json")
    fig, axes = figure()
    names = [LABELS[key] for key in report["comparisons"]]
    values = [np.asarray(report[key]) for key in ("mean_gain", "ci_low", "ci_high")]
    for i, (ax, label) in enumerate(zip(axes, ("Gain in C(200) (↑)", "Gain in discovery AUC (↑)"), strict=True)):
        forest(ax, names, [[a[:, i] for a in values]], label)
    return save(fig, axes, "budget_discovery", ("Ours method",))


def continued():
    regression = read_json(OUTPUT / "policy_regression/summary.json")
    fig, axes = figure()
    controls = ("detour", "birchler", "sdc_scissor", "spectre", "full")
    contrasts = [np.asarray([effect(group["comparisons"][c], "ours", 0) for c in controls], dtype=float).T
                 if group["comparisons"] else np.full((3, len(controls)), np.nan)
                 for group in (regression["groups"]["updated"], regression["groups"]["fixed"])]
    forest(axes[0], ("DETOUR", "Birchler", "SDC-Scissor", "SPECTRE", "Global weighting"),
           contrasts, "Ours method Q90 saving (↑)")
    study_labels = {
        "cold_start": "Cold start",
        "cross_architecture": "Cross-architecture",
        "in_family": "In-family",
    }
    effects = []
    for study in study_labels:
        report = read_json(OUTPUT / "knowledge_accumulation" / study / "summary.json")
        effects.append(effect(report["statistics"]["after_first"]["fixed"], "full_lifelong", 4))
    forest(axes[1], tuple(study_labels.values()), [np.asarray(effects).T],
           "Ours method C(50) gain vs fixed (↑)")
    return save(fig, axes, "regression_and_evolution", ("a · Updated checkpoint", "a · Fixed checkpoint"))


def run():
    with plt.rc_context({**STYLE, "font.size": 8, "xtick.labelsize": 8, "ytick.labelsize": 8}):
        return [rss_gate(), benchmark(), continued()]


if __name__ == "__main__":
    run()
