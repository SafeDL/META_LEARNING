"""Export MetaDrive's paired results and native top-down replays."""

import argparse
import json

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
from PIL import Image, ImageDraw, ImageFont

from experiments.metadrive_transfer.evaluate import BUDGET, INITIAL, PREDICTION
from experiments.metadrive_transfer.gate_zero import SEED, independent_run, initialize_runtime
from experiments.metadrive_transfer.idm_extension import PROFILE, digest
from experiments.metadrive_transfer.incremental_report import OUTPUT as ANALYSIS, REGION_METHODS
from experiments.metadrive_transfer.physical import BLOCK_SIZE, DESIGN, check_block
from experiments.metadrive_transfer.qualification import ROOT
from experiments.metadrive_transfer.report import prediction_average
from experiments.metadrive_transfer.rollout import Rollout
from experiments.metadrive_transfer.scenes import MAPS
from experiments.plotting.lifelong import COLORS, IEEE_STYLE, STYLES
from experiments.plotting.style import audit_figure, plt
from experiments.storage import read_json, write_json

OUTPUT = ROOT.parents[1] / "figures/metadrive_transfer"
MODULE = "experiments.metadrive_transfer.figures"
FIGURE_NAMES = ("budget_discovery", "calibration_and_reliability")
METHODS = {
    "ours": ("Ours method", "lifelong_full"),
    "global_weighting": ("Global weighting", "full"),
    "target_only": ("Target-only GP", "target_only"),
    "pooled_history": ("Pooled historical GP", "pooled_history"),
    "static_prior": ("Static prior", "static_prior"),
    "random": ("Random", "random"),
    "frozen_weights": ("Frozen weights", "frozen"),
}
ADS = {
    "ccppo_round": "CCPPO",
    "di_drive_macro_dqn": "BEV Macro DQN",
    "shielded_policy": "Shielded PPO",
    "target_linear_mpc": "Linear MPC",
    "md_idm_policy": "IDM",
}
SCENES = dict(zip(MAPS, ("Merge", "Roundabout", "Intersection"), strict=True))
CURVE_METHODS = ("random", "static_prior", "pooled_history", "target_only", "global_weighting", "ours")
MECHANISMS = ("global_weighting", "discount_only", "spatial_and_floor", "local_reliability", "risk_ucb_only", "ours")
POINTS = {
    "ours": ("Ours method", "o", COLORS["lifelong_full"]),
    "global_weighting": ("Global weighting", "v", COLORS["full"]),
    "target_only": ("Target-only GP", "s", COLORS["target_only"]),
    "pooled_history": ("Pooled historical GP", "D", COLORS["pooled_history"]),
    "discount_only": ("+Discount", "P", "#717675"),
    "spatial_and_floor": ("+Spatial + floor", "h", "#5A8958"),
    "local_reliability": ("+LocalRel", "p", COLORS["local_reliability"]),
    "risk_ucb_only": ("+Risk-UCB", "^", COLORS["risk_ucb"]),
}


def style(method):
    label, key = METHODS[method]
    return dict(label=label, color=COLORS[key], linestyle=STYLES[key],
                linewidth=1.65 if method == "ours" else 1.05)


def decorate(axes):
    for i, ax in enumerate(axes):
        ax.annotate(chr(97 + i), (0, 1), xycoords="axes fraction", xytext=(-9, 7),
                    textcoords="offset points", fontsize=9, fontweight="bold")
        ax.grid(axis="y", zorder=0, color="#e8e8e8", linewidth=0.45)
        ax.set_axisbelow(True)


def export(fig, axes, name, handles, columns, summary):
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.049),
               frameon=False, ncol=columns, columnspacing=1.35, fontsize=7)
    ads = len(summary["roster"]["target"])
    tasks = len(summary["tasks"])
    fig.text(0.5, 0.025, f"{ads} target ADSs · {tasks} paired tasks", ha="center", fontsize=7)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    audit_figure(fig, axes, name, report_root=ROOT / "reports/figure_audit")
    fig.savefig(OUTPUT / f"{name}.png", dpi=600)
    plt.close(fig)


def paired_points(ax, rows, value, *, offset=0, marker="o", color="#C82423"):
    for position, scene in enumerate(MAPS):
        gains = [value(row) for row in rows if row["scene"] == scene]
        center = position + offset
        ax.scatter(center + np.linspace(-0.085, 0.085, len(gains)), gains,
                   s=15, marker=marker, color=color, alpha=0.85, zorder=3)
        width = 0.125 if offset else 0.18
        ax.plot([center - width, center + width], [np.mean(gains)] * 2,
                color=COLORS["lifelong_full"], lw=1.25, zorder=4)


def scene_axis(ax, label):
    ax.axhline(0, color="#818181", linewidth=0.65, zorder=1)
    ax.set(xlim=(-0.43, 2.43), xticks=range(3), xticklabels=list(SCENES.values()), ylabel=label)


def discovery(summary):
    profiles = summary["roster"]["target"]
    columns = len(profiles)
    fig = plt.figure(figsize=(7.16, 4.65))
    grid = fig.add_gridspec(2, 2 * columns, left=0.10, right=0.982, bottom=0.205, top=0.925,
                           wspace=0.62, hspace=0.67)
    upper = [fig.add_subplot(grid[0, 2 * i:2 * (i + 1)]) for i in range(columns)]
    lower = [fig.add_subplot(grid[1, :columns - 1]), fig.add_subplot(grid[1, columns + 1:])]
    axes = [*upper, *lower]
    decorate(axes)
    rows = summary["tasks"]
    for ax, profile in zip(upper, profiles, strict=True):
        selected = [r for r in rows if r["profile"] == profile]
        for method in CURVE_METHODS:
            curve = np.mean([r["discovery"][method]["curve"] for r in selected], axis=0)
            ax.plot(np.arange(BUDGET + 1), np.r_[0, curve], **style(method))
        ax.axvline(INITIAL, color="#b7b7b7", linewidth=0.65, zorder=-1)
        ax.set(xlim=(0, BUDGET), xticks=(0, 50, 100), xlabel=f"{ADS[profile]}\nPaid queries", ylim=(0, None))
        ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    upper[0].set_ylabel("Mean collisions found ↑")
    comparators = ("target_only", "pooled_history")
    for ax, metric, label in zip(lower, ("c100", "discovery_auc"),
                                 ("Paired ΔC(100) ↑", "Paired Δ discovery AUC ↑"), strict=True):
        for comparator, offset in zip(comparators, (-0.19, 0.19), strict=True):
            _, marker, color = POINTS[comparator]
            paired_points(ax, rows, lambda r: r["discovery"]["ours"][metric] - r["discovery"][comparator][metric],
                          offset=offset, marker=marker, color=color)
        scene_axis(ax, label)
    handles = [Line2D([], [], marker=POINTS[m][1] if m in comparators else "", markersize=3.2, **style(m))
               for m in CURVE_METHODS]
    export(fig, axes, "budget_discovery", handles, 3, summary)


def mean_defined(values):
    defined = [value for value in values if value is not None]
    return float(np.mean(defined)) if defined else np.nan


def prediction(summary):
    fig, grid = plt.subplots(2, 3, figsize=(7.16, 5.25))
    fig.subplots_adjust(left=0.102, right=0.978, bottom=0.224, top=0.94, wspace=0.63, hspace=0.73)
    axes = list(grid.flat)
    decorate(axes)
    rows = summary["tasks"]
    for ax, metric, label in zip(axes[:2], ("nll", "recall_50"), ("NLL ↓", "Recall@50 ↑"), strict=True):
        for method in PREDICTION:
            k = [r["paid_queries"] for r in rows[0]["prediction"][method]]
            averages = [mean_defined([r["prediction"][method][i][metric] for r in rows]) for i in range(len(k))]
            ax.plot(k, averages, **style(method))
        ax.set(xlabel="Paid feedback", ylabel=label, xlim=(0, BUDGET), xticks=(0, 20, 50, 100))
    paired_points(axes[2], rows, lambda r: prediction_average(r["prediction"]["ours_collision"], "nll")
                  - prediction_average(r["prediction"]["ours"], "nll"))
    scene_axis(axes[2], "Joint feedback NLL gain ↑")
    gains = (("c100", "ΔC(100)", "o", "#2364aa"), ("discovery_auc", "ΔAUC", "^", "#667480"))
    for (metric, _, marker, color), offset in zip(gains, (-0.18, 0.18), strict=True):
        paired_points(axes[3], rows, lambda r: r["discovery"]["ours"][metric]
                      - r["discovery"]["ours_collision"][metric], offset=offset, marker=marker, color=color)
    scene_axis(axes[3], "Joint feedback discovery gain ↑")
    for ax in (axes[2], axes[3]):
        ax.tick_params(axis="x", labelsize=7)
    for method in MECHANISMS:
        _, marker, color = POINTS[method]
        nll = mean_defined([prediction_average(r["prediction"][method], "nll") for r in rows])
        count = np.mean([r["discovery"][method]["c100"] for r in rows])
        axes[4].scatter(nll, count, s=30, color=color, marker=marker, edgecolors="white", linewidths=0.4, zorder=3)
    axes[4].set(xlabel="Few-feedback NLL ↓", ylabel="Mean C(100) ↑")
    axes[4].xaxis.set_major_locator(MaxNLocator(4))
    regions = summary["expanded"]["regions"]["prior_error"]
    for method in REGION_METHODS:
        _, marker, color = POINTS[method]
        wasted = regions["overestimated_safe"][method]["mean_task_query_fraction"]
        found = regions["underestimated_collision"][method]["mean_task_collision_recall"]
        axes[5].scatter(wasted, found, s=30, color=color, marker=marker, edgecolors="white", linewidths=0.4, zorder=3)
    axes[5].set(xlabel="False high-risk queries ↓", ylabel="Blind-zone recall ↑")
    for axis in (axes[5].xaxis, axes[5].yaxis):
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.set_major_locator(MaxNLocator(4))
    handles = []
    for method in PREDICTION:
        marker = POINTS[method][1] if method in POINTS else ""
        handles.append(Line2D([], [], marker=marker, markersize=3.2, **style(method)))
    for method in MECHANISMS:
        if method not in PREDICTION:
            label, marker, color = POINTS[method]
            handles.append(Line2D([], [], label=label, marker=marker, color=color, linestyle="none", markersize=4))
    handles.extend(Line2D([], [], label=label, marker=marker, color=color, linestyle="none", markersize=4)
                   for _, label, marker, color in gains)
    export(fig, axes, "calibration_and_reliability", handles, 4, summary)


def select_replay(scene):
    design = read_json(DESIGN)
    fingerprint = digest(DESIGN)
    paid = []
    for order, target in enumerate((*design["roster"]["target"], PROFILE)):
        ledgers = {}
        for method in ("ours", "target_only", "pooled_history"):
            path = ROOT / "reports/paid/discovery" / scene / target / f"{method}.json.gz"
            saved = read_json(path)
            if saved["design_sha256"] != fingerprint:
                raise ValueError("Replay ledger differs from the audited coordinate design")
            ledgers[method] = (path, saved)
        _, ours = ledgers["ours"]
        hits = {
            method: {q["index"]: q["query"] for q in saved["result"]["queries"] if q["feedback"]["collision"]}
            for method, (_, saved) in ledgers.items()
        }
        for query in ours["result"]["queries"]:
            if query["query"] <= INITIAL or not query["feedback"]["collision"]:
                continue
            index = query["index"]
            missed = sum(index not in hits[method] for method in ("target_only", "pooled_history"))
            priority = (missed == 0, query["query"], -missed, order)
            paid.append((priority, target, query, ledgers, hits))
    if not paid:
        raise ValueError(f"No active-stage native vehicle collision is available on {scene}")
    _, target, query, ledgers, hits = min(paid, key=lambda item: item[0])
    index = query["index"]
    coordinates = design["coordinates"][scene]["target"]
    start = index // BLOCK_SIZE * BLOCK_SIZE
    path = ROOT / "physical/target" / scene / target / f"block_{index // BLOCK_SIZE:02d}.json.gz"
    block = check_block(scene, target, coordinates[start:start + BLOCK_SIZE], path, fingerprint)
    block_hash = digest(path)
    coordinate = coordinates[index]
    record = block["records"][index - start]
    if (not record["crash_vehicle"] or record["coordinate"] != coordinate
            or record["rss_margin"] != query["feedback"]["safety"]["rss_margin"]):
        raise ValueError("Replay collision does not match paid feedback")
    comparisons = {}
    for method, (ledger, saved) in ledgers.items():
        if (saved["block_sha256"][index // BLOCK_SIZE] != block_hash
                or saved["result"]["selected_indices"][:INITIAL] != ledgers["ours"][1]["result"]["selected_indices"][:INITIAL]):
            raise ValueError("Replay methods used inconsistent physical evidence or common prefix")
        comparisons[method] = {
            "ledger": ledger.relative_to(ROOT).as_posix(), "ledger_sha256": digest(ledger),
            "hit_by_budget": index in hits[method], "paid_query": hits[method].get(index),
        }
    return target, coordinate, record, {
        "design_sha256": fingerprint, "ledger_sha256": comparisons["ours"]["ledger_sha256"],
        "physical_block": path.relative_to(ROOT).as_posix(), "physical_block_sha256": block_hash,
        "candidate_index": index, "paid_query": query["query"], "budget": BUDGET,
        "comparison": comparisons,
        "selection_rule": "prefer a comparator miss by query 100, then earliest active native collision, then more misses",
    }


def render_replay(scene):
    initialize_runtime()
    profile, coordinate, reference, receipt = select_replay(scene)
    frames = []
    size = 600
    font = ImageFont.load_default(size=16)
    trajectory = np.asarray(reference["trajectory"], dtype=np.float64)
    points = trajectory[:, :, :2].reshape(-1, 2)
    centre = (points.max(axis=0) + points.min(axis=0)) / 2
    span = max(55, float(np.ptp(points, axis=0).max()) + 24)
    scale = size / span

    def pixels(polyline):
        xy = (np.asarray(polyline) - centre) * (scale, -scale) + size / 2
        return [tuple(p) for p in xy]

    road = Image.new("RGB", (size, size), "#ecefe9")
    road_draw = ImageDraw.Draw(road)
    trial = Rollout(scene, profile)
    try:
        trial.env.reset(seed=SEED)
        graph = trial.env.current_map.road_network.graph
        lanes = [lane for links in graph.values() for group in links.values() for lane in group]
        for lane in lanes:
            samples = np.linspace(0, lane.length, max(2, int(lane.length) + 1))
            side1 = [lane.position(s, lane.width / 2) for s in samples]
            side2 = [lane.position(s, -lane.width / 2) for s in reversed(samples)]
            road_draw.polygon(pixels(side1 + side2), fill="#c5c9ca")
        for lane in lanes:
            samples = np.linspace(0, lane.length, max(2, int(lane.length / 2) + 1))
            for s in samples[::2]:
                edge = [lane.position(q, lane.width / 2) for q in (s, min(s + 1, lane.length))]
                road_draw.line(pixels(edge), fill="#f4f4f4", width=1)
    finally:
        trial.close()

    fills = ("#2364aa", "#e2772c")
    for tick, state in enumerate(trajectory):
        frame = Image.new("RGB", (size, size + 40), "white")
        frame.paste(road, (0, 0))
        draw = ImageDraw.Draw(frame)
        for car, (actor, fill) in enumerate(zip(state, fills, strict=True)):
            heading, length, width = actor[4:]
            forward = np.array([np.cos(heading), np.sin(heading)])
            lateral = np.array([-forward[1], forward[0]])
            corners = [actor[:2] + along * length / 2 * forward + side * width / 2 * lateral
                       for along, side in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            tail = trajectory[max(0, tick - 12):tick + 1, car, :2]
            if len(tail) > 1:
                draw.line(pixels(tail), fill=fill, width=2)
            draw.polygon(pixels(corners), fill=fill, outline="#202a33")
            draw.line(pixels(corners[:2]), fill="#ffffff", width=2)
        draw.text((12, size + 4), f"{SCENES[scene]} · {ADS[profile]} · Q{receipt['paid_query']} · {tick / 10:.1f} s",
                  font=font, fill="#202a33")
        draw.text((12, size + 22), "ADS", font=font, fill=fills[0])
        draw.text((58, size + 22), "Background vehicle", font=font, fill=fills[1])
        if tick == reference["steps"]:
            event = "Vehicle collision" if reference["crash_vehicle"] else (
                "Off-road termination" if reference["out_of_road"] else ""
            )
            if event:
                draw.text((size - 12, size + 7), event, font=font, fill="#b92324", anchor="rt")
        frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE))

    path = OUTPUT / f"{scene}.gif"
    temp = path.with_suffix(".tmp")
    frames[0].save(temp, format="GIF", save_all=True, append_images=frames[1:], duration=100, loop=0)
    with Image.open(temp) as gif:
        durations = []
        for index in range(gif.n_frames):
            gif.seek(index)
            durations.append(gif.info["duration"])
        if len(durations) != reference["steps"] + 1 or any(duration != 100 for duration in durations):
            raise ValueError("Encoded animation differs from the replay time axis")
    temp.replace(path)
    return {**receipt, "scene": scene, "profile": profile, "coordinate": coordinate,
            "steps": reference["steps"], "events": reference["events"],
            "frames": len(durations), "frame_duration_ms": 100,
            "sha256": digest(path)}


def record_figure_exports():
    summary_hash = digest(ANALYSIS)
    for name in FIGURE_NAMES:
        path = OUTPUT / f"{name}.png"
        with Image.open(path) as image:
            dpi, size = image.info["dpi"], image.size
            if image.format != "PNG" or any(abs(value - 600) > 0.01 for value in dpi):
                raise ValueError("Expected a 600 dpi PNG")
            image.verify()
        audit_path = ROOT / "reports/figure_audit" / f"{name}.json"
        audit = read_json(audit_path)
        audit["export"] = {"summary_sha256": summary_hash, "sha256": digest(path),
                           "size_pixels": size, "dpi": dpi}
        write_json(audit_path, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", choices=MAPS, help=argparse.SUPPRESS)
    parser.add_argument("--replays", action="store_true", help="Regenerate only the active-query GIFs")
    args = parser.parse_args()
    if args.episode:
        print(json.dumps(render_replay(args.episode)))
    else:
        if not args.replays:
            data = read_json(ANALYSIS)
            with plt.rc_context(IEEE_STYLE):
                discovery(data)
                prediction(data)
            record_figure_exports()
        replays = [independent_run(scene, MODULE) for scene in MAPS]
        write_json(ROOT / "reports/replays.json", replays)
