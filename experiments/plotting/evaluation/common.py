"""Shared palette, labels, data loaders, and paired-bar helpers for evaluation plots."""

import numpy as np
from matplotlib.ticker import MaxNLocator

from experiments.protocol import ROOT
from experiments.storage import read_json

RESULTS = ROOT / "results/unified_ablation"
DISCOVERY_SOURCE = RESULTS / "manuscript_evidence/discovery_curves.json.gz"
REGIONAL_SOURCE = RESULTS / "manuscript_evidence/highway_regions.json"

COLORS = {
    "joint": "#B23A48",
    "rgpe_mean": "#4F818C",
    "rgpe_ei": "#82A7B0",
    "target_only_unfrozen_50": "#2E5B88",
    "target_only_fair_joint": "#6B93B8",
    "standardized_pooled_gp": "#7B6E99",
    "pooled_history": "#A298B8",
    "scenario_fuzz": "#C28E5C",
    "static_prior": "#6E7F8D",
    "paired_system_active_evaluation": "#9AA5AE",
    "random": "#9AA5AE",
    "joint_greedy": "#4F818C",
    "joint_frozen": "#6E7F8D",
    "collision_only": "#B23A48",
    "joint_pretrained_collision_online": "#D18A8E",
    "gbdt": "#2E5B88",
    "random_forest": "#6B93B8",
    "source_mean_ensemble": "#7B6E99",
    "global_weighting": "#6E7F8D",
    "sdc_scissor": "#2E5B88",
    "detour": "#7B6E99",
    "spectre": "#C28E5C",
    "birchler": "#4F818C",
}
INK = "#24323D"
PREFIX = "#EEF2F6"
SEED_BAND = "#ECCDD1"
ZERO = "#52606B"
GRID = "#EAEFF3"

NAMES = {
    "joint": "Ours",
    "rgpe_mean": "RGPE-Mean",
    "rgpe_ei": "RGPE-EI",
    "joint_greedy": "Joint greedy",
    "target_only_unfrozen_50": "Target-only GP (50-step)",
    "target_only_fair_joint": "Target-only GP (Fair Joint)",
    "standardized_pooled_gp": "Standardized Pooled GP",
    "pooled_history": "Pooled GP",
    "static_prior": "Static prior",
    "random": "Random",
    "scenario_fuzz": "ScenarioFuzz",
    "paired_system_active_evaluation": "Paired-system eval.",
    "gbdt": "GBDT",
    "random_forest": "Random Forest",
    "source_mean_ensemble": "Source-mean ens.",
    "detour": "DETOUR",
    "birchler": "Birchler",
    "sdc_scissor": "SDC-Scissor",
    "spectre": "SPECTRE",
    "global_weighting": "Global weighting",
    "collision_only": "Collision only",
    "joint_pretrained_collision_online": "RSS offline only",
    "joint_frozen": "Frozen weights",
}

CONTROL_LABELS = {
    "standardized_pooled_gp": "Standardized\nPooled GP",
    "pooled_history": "Pooled GP",
    "target_only_unfrozen_50": "Target GP\n(50-step)",
    "target_only_fair_joint": "Target GP\n(Fair Joint)",
    "scenario_fuzz": "ScenarioFuzz",
    "static_prior": "Static prior",
    "paired_system_active_evaluation": "Paired system",
    "random": "Random",
    "source_mean_ensemble": "Source-mean\nensemble",
    "gbdt": "GBDT",
    "random_forest": "Random\nForest",
    "rgpe_mean": "RGPE-\nMean",
    "rgpe_ei": "RGPE-\nEI",
}

TARGETS = dict(zip((
    "target_idm_mobil", "target_fvdm_lane", "target_linear_mpc", "target_nonlinear_trajectory",
    "target_uct", "target_beam", "target_ppo", "target_dqn", "online_mc_ppo",
    "social_attention_ddqn", "decision_transformer", "continuous_sac", "ccppo_round",
    "di_drive_macro_dqn", "shielded_policy", "md_idm_policy", "aim_ppo_teacher", "ppo",
    "dqn_continual",
), (
    "IDM/MOBIL", "FVDM", "Linear MPC", "Nonlinear traj.", "UCT", "Beam search", "PPO",
    "Continual DQN", "OnlineMC PPO*", "Attention DDQN*", "Decision Trans.*",
    "Continuous SAC*", "CCPPO", "Macro-action DQN", "Shielded policy", "IDM", "AIM teacher",
    "PPO", "Continual DQN",
), strict=True))

DISCOVERY_CURVE_MODES = (
    "joint", "rgpe_mean", "target_only_unfrozen_50", "standardized_pooled_gp",
    "scenario_fuzz", "static_prior", "random",
)
CURVE_STYLE = {
    "joint": ("-", "o"),
    "rgpe_mean": ((0, (5, 2)), "P"),
    "target_only_unfrozen_50": ("-.", "v"),
    "standardized_pooled_gp": (":", "D"),
    "scenario_fuzz": ((0, (3, 1.5, 1, 1.5)), "^"),
    "static_prior": (":", "x"),
    "random": ("--", "+"),
}


def report(platform):
    return read_json(RESULTS / "comparative_evaluation" / platform / "paired_results.json")


def paired_bars(ax, labels, intervals, colors, *, fmt="+.1f"):
    mean, low, high = np.asarray(intervals).T
    x = np.arange(len(labels))
    ax.grid(False)
    ax.set_axisbelow(True)
    ax.bar(
        x, mean, width=0.54, color=colors, edgecolor="none", zorder=2,
        yerr=(mean - low, high - mean),
        error_kw={"ecolor": INK, "elinewidth": 0.75, "capsize": 2.0, "capthick": 0.7, "zorder": 3},
    )
    ax.axhline(0, color=ZERO, linewidth=0.75, zorder=1)
    y_min = min(0.0, float(np.min(low)))
    y_max = max(0.0, float(np.max(high)))
    span = max(y_max - y_min, 1e-6)
    ax.set_ylim(y_min - 0.14 * span if y_min < 0 else 0.0, y_max + 0.24 * span)
    for xi, m, lo, hi in zip(x, mean, low, high, strict=True):
        if m >= 0:
            ax.text(xi, hi + 0.03 * span, format(m, fmt), ha="center", va="bottom",
                    fontsize=6.1, fontweight="bold", color=INK, zorder=5)
        else:
            ax.text(xi, lo - 0.03 * span, format(m, fmt), ha="center", va="top",
                    fontsize=6.1, fontweight="bold", color=INK, zorder=5)
    ax.set_xticks(x, labels, fontsize=6.4)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.yaxis.set_major_locator(MaxNLocator(5))


def comparison_interval(report_data, method, metric):
    i = report_data["metrics"].index(metric)
    contrast = report_data["comparisons"][method]
    return [contrast[k][0][i] for k in ("gain", "gain_ci_low", "gain_ci_high")]


def rgpe_interval(rgpe_report, baseline):
    block = rgpe_report["paired_discovery"][baseline]
    idx = block["design"]["methods"].index("unified_base")
    return [block["paired"][k][idx][0] for k in ("gain", "gain_ci_low", "gain_ci_high")]
