"""Figure 10. Matched policy changes and regression outcomes."""

import numpy as np
from matplotlib.patches import Patch

from experiments.plotting.manuscript import RESULTS_DIR
from experiments.plotting.manuscript.acquisition import projected
from experiments.plotting.manuscript.data import extract_paired, load_result
from experiments.plotting.manuscript.theme import (
    HERO_CRIMSON,
    HERO_NAVY,
    INK,
    TEAL_ADS,
    apply_ieee_style,
    format_count,
    panel_header,
    save_manuscript_figure,
)
from experiments.plotting.style import WIDTH, plt
from experiments.storage import read_json, sha256_file

BASELINES = ("hyperbo", "huang_bo_rf", "sdc_scissor", "spectre")
NAMES = ["Ours", "HyperBO", "Huang-\nBO-RF", "SDC-\nScissor", "SPECTRE"]


def regression_data():
    root = RESULTS_DIR.parent / "policy_regression/fixed_suite/cut_in_onset"
    reg = read_json(root/"registration.json")
    cases = reg["candidates"]
    versions = []
    for v, folder in (("R0", "prepared_policy"), ("R1", "first_repair_policy")):
        truth = read_json(root/"truth"/folder/"sealed.json")
        assert truth["version"] == v and truth["checkpoint_sha256"] == reg["checkpoints"][v]["sha256"]
        assert [r["scenario_id"] for r in truth["feedback"]] == [c["scenario_id"] for c in cases]
        versions.append(np.array([r["collision"] for r in truth["feedback"]], bool))
    old, new = versions
    assert reg["checkpoints"]["R0"]["sha256"] != reg["checkpoints"]["R1"]["sha256"]
    ref = load_result("regression_recent.json.gz")
    row, = (r for r in ref["rows"] if (r["ads"], r["scene"], r["version"]) == ("ppo", "cut_in_onset", "R1"))
    assert new.sum() == row["methods"]["manifold"]["total"]
    assert (new & ~old).sum() == row["methods"]["manifold"]["new"]
    case = dict(policy="PPO", versions=["R0", "R1"], registration=sha256_file(root/"registration.json"),
                gap=[c["parameters"]["gap_m"] for c in cases],
                closing=[c["parameters"]["closing_speed_mps"] for c in cases],
                status=(old.astype(int)+2*new).tolist())
    platforms = {}
    for name, g in (("HighwayEnv", ref["groups"]["真实换权"]),
                    ("MetaDrive", load_result("metadrive_regression.json.gz")["groups"]["全部准入任务"])):
        q = [extract_paired(g, f"manifold vs {m}", "q90") for m in BASELINES]
        assert all(p["tasks"] == 18 and p["ours"] == q[0]["ours"] for p in q)
        hits, added = [extract_paired(g, "manifold vs huang_bo_rf", metric) for metric in ("hits100", "new100")]
        assert hits["tasks"] == added["tasks"] == 18
        counts = [[hits[k]-added[k], added[k]] for k in ("ours", "reference")]
        platforms[name] = dict(tasks=18, lineages=q[0]["n_ads"], retained_new=counts,
                               q90=[q[0]["ours"]]+[p["reference"] for p in q])
    return dict(figure="cross_platform_regression", case=case, platforms=platforms, methods=NAMES)


def draw_cross_platform_regression():
    data = regression_data()
    apply_ieee_style(printed_width_mm=163)
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.03))
    fig.subplots_adjust(left=.095, right=.978, bottom=.14, top=.927, hspace=.76, wspace=.28)
    a, b = axes[0]
    panel_header(a, 0, "Cut-in    ·    PPO update R0 to R1")
    case = data["case"]
    x, y = projected(case["gap"], case["closing"])
    status = np.array(case["status"])
    a.scatter(x, y, s=1, lw=0, color="#DAE0E7", rasterized=True)
    for k, name, marker, c in [(3, "Retained", "o", HERO_NAVY), (1, "Resolved", "s", TEAL_ADS),
                                (2, "New", "^", HERO_CRIMSON)]:
        mask = status == k
        a.scatter(x[mask], y[mask], s=8.8 if k != 2 else 14, color=c, marker=marker,
                  lw=.18, edgecolors="white", label=f"{name} ({mask.sum()})")
    a.set(xlim=(4, 46), xticks=[5, 15, 25, 35, 45], ylim=(-.8, 12.8), yticks=[0, 3, 6, 9, 12],
          xlabel="Initial gap (m)", ylabel="Closing speed (m/s)")
    a.legend(loc="upper center", bbox_to_anchor=(.5, -.25), ncol=3, frameon=False, handlelength=.65,
             handletextpad=.4, columnspacing=.77, fontsize=7.9, markerscale=1.35)
    panel_header(b, 1, "Collisions in the first 100 tests")
    bars = np.concatenate([p["retained_new"] for p in data["platforms"].values()])
    pos = [0, 1, 2.65, 3.65]
    colors = [HERO_NAVY, HERO_CRIMSON]
    for j, c in enumerate(colors):
        b.bar(pos, bars[:, j], .69, bottom=bars[:, :j].sum(1), color=c)
    for u, (retained, added) in zip(pos, bars):
        b.text(u, retained/2, format_count(retained), color="white", ha="center", va="center",
               fontsize=8.5, weight="bold")
        b.text(u, retained+added+2.75, format_count(added), color=HERO_CRIMSON, ha="center",
               fontsize=8.5, weight="bold")
    for u, label in zip((.5, 3.15), data["platforms"]):
        b.text(u, 88, label, ha="center", fontsize=8.65, weight="bold")
    b.set(xlim=(-.66, 4.31), ylim=(0, 98), yticks=[0, 20, 40, 60, 80], ylabel="Mean collisions found")
    b.set_xticks(pos, ["Ours", "Huang-\nBO-RF"]*2)
    b.legend(handles=[Patch(color=c, label=name) for c, name in zip(colors, ["Retained", "New"])],
             frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.25))
    for j, (ax, (platform, p)) in enumerate(zip(axes[1], data["platforms"].items())):
        if j == 0:
            panel_header(ax, 2, f"Tests to 90% recall    ·    {platform}")
        else:
            ax.text(0, 1.06, f"Tests to 90% recall    ·    {platform}", transform=ax.transAxes, fontsize=9.3)
        ymax = [1700, 500][j]
        for i, v in enumerate(p["q90"]):
            color = HERO_CRIMSON if not i else HERO_NAVY
            ax.vlines(i, 0, v, lw=1.5, color=color, alpha=.5)
            ax.scatter(i, v, s=22, c=color, marker="o" if not i else "D")
            ax.text(i, v+.057*ymax, format_count(v), fontsize=8.05, color=color,
                    weight="bold" if not i else "normal", ha="center")
        ax.set(xlim=(-.5, 4.5), ylim=(0, ymax), ylabel="Mean tests required ↓")
        ax.set_xticks(range(5), NAMES, fontsize=7.9)
        ax.set_yticks([0, 400, 800, 1200, 1600] if not j else [0, 100, 200, 300, 400, 500])
        ax.text(.5, -.405, f"18 updates    ·    {p['lineages']} policy lineages",
                transform=ax.transAxes, ha="center", color=INK, fontsize=8.05)
    return save_manuscript_figure(fig, tuple(axes.flat), data["figure"], data)
