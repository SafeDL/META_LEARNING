"""Pure MetaDrive 3D naturalistic execution showcase (exiD, inD, rounD) at 300 dpi PNG."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as MplPath

from experiments.plotting.manuscript.theme import (
    ACCENT_GOLD,
    HERO_CRIMSON,
    HERO_NAVY,
    INK,
    WARN_CORAL,
    apply_ieee_style,
    panel_header,
    save_manuscript_figure,
    style_value_axis,
)
from experiments.plotting.replays.artwork import (
    EGO,
    IMPACT,
    OTHER,
    TRAFFIC,
    add_vehicles,
    corner_segments,
    paint_map,
    update_vehicles,
)
from experiments.plotting.style import REPLAY_FRAME_SIZE, WIDTH, plt
from experiments.protocol import ROOT
from experiments.storage import read_json

RESULTS_DIR = ROOT / "results" / "manifold_transfer"


def _weighted_recall_curve(paid_path, weights: np.ndarray, labels: np.ndarray, budget: int = 180) -> np.ndarray:
    """Compute cumulative naturalistic-weighted recall W-R(K) over queries K = 1..budget."""
    queries = read_json(paid_path)["result"]["queries"][:budget]
    total_w = float(np.sum(weights[labels]))
    if total_w <= 0.0:
        return np.zeros(len(queries), dtype=float)
    cum = 0.0
    out = np.zeros(len(queries), dtype=float)
    for k, q in enumerate(queries):
        if q["feedback"]["collision"]:
            cum += float(weights[int(q["index"])])
        out[k] = cum / total_w
    return out


def _pair_clearance(ego: np.ndarray, other: np.ndarray, tick: int) -> np.ndarray:
    """Compute oriented projected bumper-to-bumper clearance (m) between two vehicles."""
    dxy = other[:, :2] - ego[:, :2]
    dist = np.hypot(dxy[:, 0], dxy[:, 1])
    ux = dxy[:, 0] / np.maximum(dist, 1e-6)
    uy = dxy[:, 1] / np.maximum(dist, 1e-6)
    r_e = 0.5 * (
        ego[:, 3] * np.abs(np.cos(ego[:, 2]) * ux + np.sin(ego[:, 2]) * uy)
        + ego[:, 4] * np.abs(-np.sin(ego[:, 2]) * ux + np.cos(ego[:, 2]) * uy)
    )
    r_o = 0.5 * (
        other[:, 3] * np.abs(np.cos(other[:, 2]) * ux + np.sin(other[:, 2]) * uy)
        + other[:, 4] * np.abs(-np.sin(other[:, 2]) * ux + np.cos(other[:, 2]) * uy)
    )
    gap = np.maximum(0.0, dist - (r_e + r_o))
    gap[tick:] = 0.0
    return gap


def _plot_view(ax, center, width: float) -> None:
    rect = ax.get_position()
    fig = ax.figure
    height = width * rect.height * fig.get_figheight() / (rect.width * fig.get_figwidth())
    cx, cy = center
    ax.set_xlim(cx - width / 2.0, cx + width / 2.0)
    ax.set_ylim(cy - height / 2.0, cy + height / 2.0)


def _scale_bar(ax, width: float) -> None:
    left, mid, right = 0.05 + np.array([0.0, 5.0, 10.0]) / width
    y = 0.11
    ax.plot([left, right], [y, y], color="white", lw=2.6, transform=ax.transAxes, zorder=8)
    ax.plot([left, mid], [y, y], color=INK, lw=1.5, transform=ax.transAxes, zorder=9)
    ax.plot([mid, right], [y, y], color="#8FA0A8", lw=1.5, transform=ax.transAxes, zorder=9)
    ax.plot([left, mid, right], [y] * 3, "|", color=INK, markeredgewidth=0.6, ms=3.0, transform=ax.transAxes, zorder=10)
    ax.annotate(
        "10 m",
        (right, y),
        xycoords="axes fraction",
        xytext=(3.2, 0.0),
        textcoords="offset points",
        va="center",
        color=INK,
        fontsize=6.3,
        zorder=10,
        bbox={"facecolor": "#FBFCFA", "edgecolor": "none", "pad": 0.35, "alpha": 0.9},
    )


def _draw_rgb_panel(ax, img: np.ndarray, badge: str) -> None:
    w, h = REPLAY_FRAME_SIZE
    rect = ax.get_position()
    fig = ax.figure
    ratio = rect.width * fig.get_figwidth() / (rect.height * fig.get_figheight())
    span = min(w, h * ratio)
    ax.set(xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set(color="#94A3B8", linewidth=0.6)
    ax.imshow(img, origin="upper", extent=(0, w, 0, h), aspect="auto", interpolation="antialiased")
    ax.set_xlim((w - span) / 2.0, (w + span) / 2.0)
    ax.set_ylim(0, h)
    ax.text(
        0.97,
        0.92,
        badge,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.25,
        color=INK,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.5, "alpha": 0.92},
        zorder=10,
    )


def _draw_telemetry_panel(ax, times: np.ndarray, speed: np.ndarray, clearance: np.ndarray, tick: int, badge: str) -> None:
    t_end = float(times[tick])
    sl = slice(0, tick + 1)
    t_arr = times[sl]
    ax.plot(t_arr, clearance[sl], color=HERO_CRIMSON, lw=1.5, zorder=4)
    ax.plot(t_arr, speed[sl], color=HERO_NAVY, lw=1.35, ls="--", zorder=3)
    ax.axvline(t_end, color=IMPACT, lw=0.8, ls=":", zorder=2)
    ax.scatter([t_end], [clearance[tick]], s=20, color=HERO_CRIMSON, edgecolor="white", lw=0.55, zorder=5)
    style_value_axis(ax, zero_line=True)
    ax.set_xlim(0.0, t_end * 1.10)
    ymax = max(float(np.max(speed[sl])), float(np.max(clearance[sl]))) * 1.38
    ax.set_ylim(-0.6, max(ymax, 12.0))
    ax.set_xlabel("Simulation time (s)", fontsize=7.0, labelpad=1.5)
    ax.set_ylabel("m  or  m/s", fontsize=7.0, labelpad=1.5)
    ax.tick_params(labelsize=6.4)
    ax.text(
        0.97,
        0.93,
        badge,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.15,
        color=INK,
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.45, "alpha": 0.92},
        zorder=8,
    )


def _draw_wr_panel(
    ax,
    tilt_curve: np.ndarray,
    ours_curve: np.ndarray,
    naive_curve: np.ndarray,
    hit_k: int,
    badge: str,
) -> None:
    ks = np.arange(1, len(tilt_curve) + 1, dtype=float)
    ax.plot(ks, tilt_curve, color=HERO_CRIMSON, lw=1.55, zorder=5)
    ax.plot(ks, ours_curve, color=HERO_NAVY, lw=1.25, ls="--", zorder=4)
    ax.plot(ks, naive_curve, color=WARN_CORAL, lw=1.15, ls="-.", zorder=3)
    ax.axvline(20.0, color="#94A3B8", lw=0.65, ls=":", zorder=1)
    if 1 <= hit_k <= len(tilt_curve):
        y_hit = float(tilt_curve[hit_k - 1])
        ax.scatter([hit_k], [y_hit], s=32, marker="*", color=ACCENT_GOLD, edgecolor=INK, lw=0.45, zorder=6)
    style_value_axis(ax, zero_line=True)
    ax.set_xlim(1, len(tilt_curve))
    ax.set_ylim(0.0, 1.08)
    ax.set_xticks([20, 60, 100, 140, 180])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xlabel("Paid queries K", fontsize=7.0, labelpad=1.5)
    ax.set_ylabel("W-R(K) (↑)", fontsize=7.0, labelpad=1.5)
    ax.tick_params(labelsize=6.4)
    ax.text(
        0.97,
        0.08,
        badge,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.15,
        color=INK,
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.45, "alpha": 0.92},
        zorder=8,
    )


def render_naturalistic_simulator_figure(
    s1_replay: SimpleNamespace,
    s1_rgb: np.ndarray,
    s3_replay: SimpleNamespace,
    s3_rgb: np.ndarray,
    s2_replay: SimpleNamespace,
    s2_rgb: np.ndarray,
    round_replay: SimpleNamespace,
    round_rgb: np.ndarray,
) -> None:
    """Export unified 4x3 pure-MetaDrive 3D naturalistic execution showcase (300 dpi PNG)."""
    apply_ieee_style()

    # Row 1: exiD -> MD-S1 Ramp merge (COptiDICE)
    w_s1 = np.asarray(read_json(RESULTS_DIR / "naturalistic/ramp_arrival_strata.json.gz")["weights"], dtype=float)
    y_s1 = np.asarray(
        [
            bool(r["collision"])
            for r in read_json(RESULTS_DIR / "platform_b_expansion/native/ramp_arrival_strata/coptidice/trials.json.gz")
        ],
        dtype=bool,
    )
    s1_tilt = _weighted_recall_curve(
        RESULTS_DIR / "paid/exposure_tilt/ramp_arrival_strata/coptidice/11/log_nat_tilt.json.gz", w_s1, y_s1, 180
    )
    s1_ours = _weighted_recall_curve(
        RESULTS_DIR / "platform_b_expansion/paid/ramp_arrival_strata/coptidice/11/discovery/manifold.json.gz",
        w_s1,
        y_s1,
        180,
    )
    s1_naive = _weighted_recall_curve(
        RESULTS_DIR / "paid/naturalistic_exposure/ramp_arrival_strata/coptidice/11/exposure.json.gz", w_s1, y_s1, 180
    )

    # Row 2: exiD -> MD-S3 Highway weaving (CBF-QP)
    w_s3 = np.asarray(read_json(RESULTS_DIR / "naturalistic/two_vehicle_t_junction_merge.json.gz")["weights"], dtype=float)
    y_s3 = np.asarray(
        [
            bool(r["collision"])
            for r in read_json(
                ROOT / "results/low_rate/confirmation/banks/two_vehicle_t_junction_merge/target/trials.json.gz"
            )["cbf_qp"]
        ],
        dtype=bool,
    )
    s3_tilt = _weighted_recall_curve(
        RESULTS_DIR / "paid/exposure_tilt/two_vehicle_t_junction_merge/cbf_qp/11/log_nat_tilt.json.gz",
        w_s3,
        y_s3,
        180,
    )
    s3_ours = _weighted_recall_curve(
        RESULTS_DIR / "paid/B/two_vehicle_t_junction_merge/cbf_qp/11/result.json.gz", w_s3, y_s3, 180
    )
    s3_naive = _weighted_recall_curve(
        RESULTS_DIR / "paid/naturalistic_exposure/two_vehicle_t_junction_merge/cbf_qp/11/exposure.json.gz",
        w_s3,
        y_s3,
        180,
    )

    # Row 3: inD -> MD-S2 Unsignalized intersection (CBF-QP)
    w_s2 = np.asarray(
        read_json(RESULTS_DIR / "naturalistic/two_vehicle_unsignalized_intersection.json.gz")["weights"], dtype=float
    )
    y_s2 = np.asarray(
        [
            bool(r["collision"])
            for r in read_json(
                ROOT / "results/low_rate/confirmation/banks/two_vehicle_unsignalized_intersection/target/trials.json.gz"
            )["cbf_qp"]
        ],
        dtype=bool,
    )
    s2_tilt = _weighted_recall_curve(
        RESULTS_DIR / "paid/exposure_tilt/two_vehicle_unsignalized_intersection/cbf_qp/11/log_nat_tilt.json.gz",
        w_s2,
        y_s2,
        180,
    )
    s2_ours = _weighted_recall_curve(
        RESULTS_DIR / "paid/B/two_vehicle_unsignalized_intersection/cbf_qp/11/result.json.gz", w_s2, y_s2, 180
    )
    s2_naive = _weighted_recall_curve(
        RESULTS_DIR / "paid/naturalistic_exposure/two_vehicle_unsignalized_intersection/cbf_qp/11/exposure.json.gz",
        w_s2,
        y_s2,
        180,
    )

    # Row 4: rounD -> Roundabout kinematics
    rd_clear = _pair_clearance(round_replay.actors["ego"], round_replay.actors[round_replay.partner], round_replay.collision)
    rd_speed = np.asarray(round_replay.ego_speed, dtype=float)

    fig = plt.figure(figsize=(WIDTH, 6.60))
    gs = fig.add_gridspec(
        4,
        3,
        left=0.045,
        right=0.985,
        top=0.912,
        bottom=0.095,
        width_ratios=[1.16, 1.02, 1.00],
        wspace=0.26,
        hspace=0.56,
    )
    axes = [fig.add_subplot(gs[r, c]) for r in range(4) for c in range(3)]
    for col, title in enumerate(
        ("MetaDrive 3D chase camera", "Synchronized bird's-eye view", "Naturalistic closed-loop effect")
    ):
        pos = axes[col].get_position()
        fig.text(pos.x0, 0.976, title, fontsize=8.2, fontweight="bold", va="top", color=INK)

    # Row 1: exiD -> MD-S1 Ramp merge (COptiDICE)
    ax_a, ax_b, ax_c = axes[0], axes[1], axes[2]
    panel_header(ax_a, 0, "exiD → MD-S1 · Ramp merge", dy=4.8)
    _draw_rgb_panel(ax_a, s1_rgb, f"COptiDICE · {s1_replay.source['collision_time_s']:.1f} s")

    panel_header(ax_b, 1, "SrS bird's-eye (3 vehicles)", dy=4.8)
    paint_map(ax_b, s1_replay)
    c1 = (
        (s1_replay.actors["ego"][s1_replay.collision, :2] + s1_replay.actors[s1_replay.partner][s1_replay.collision, :2])
        / 2.0
        + np.array([-4.0, 1.5])
    )
    _plot_view(ax_b, c1, 66.0)
    update_vehicles(s1_replay, s1_replay.collision, add_vehicles(ax_b, s1_replay))
    _scale_bar(ax_b, 66.0)

    k1 = int(s1_replay.source["tilt_query"])
    panel_header(ax_c, 2, "exiD-weighted recall (COptiDICE)", dy=4.8)
    _draw_wr_panel(ax_c, s1_tilt, s1_ours, s1_naive, k1, f"Case K = {k1}")

    # Row 2: exiD -> MD-S3 Highway weaving (CBF-QP)
    ax_d, ax_e, ax_f = axes[3], axes[4], axes[5]
    panel_header(ax_d, 3, "exiD → MD-S3 · Highway weaving", dy=4.8)
    _draw_rgb_panel(ax_d, s3_rgb, f"{s3_replay.source['ads']} · {s3_replay.source['collision_time_s']:.1f} s")

    panel_header(ax_e, 4, "SSrS bird's-eye (3 vehicles)", dy=4.8)
    paint_map(ax_e, s3_replay)
    c3 = (
        (s3_replay.actors["ego"][s3_replay.collision, :2] + s3_replay.actors[s3_replay.partner][s3_replay.collision, :2])
        / 2.0
        + np.array([-4.0, 0.0])
    )
    _plot_view(ax_e, c3, 72.0)
    update_vehicles(s3_replay, s3_replay.collision, add_vehicles(ax_e, s3_replay))
    _scale_bar(ax_e, 72.0)

    k3 = int(s3_replay.source["tilt_query"])
    panel_header(ax_f, 5, f"exiD-weighted recall ({s3_replay.source['ads']})", dy=4.8)
    _draw_wr_panel(ax_f, s3_tilt, s3_ours, s3_naive, k3, f"Case K = {k3}")

    # Row 3: inD -> MD-S2 Unsignalized intersection (CBF-QP)
    ax_g, ax_h, ax_i = axes[6], axes[7], axes[8]
    panel_header(ax_g, 6, "inD → MD-S2 · Intersection", dy=4.8)
    _draw_rgb_panel(ax_g, s2_rgb, f"CBF-QP · {s2_replay.source['collision_time_s']:.1f} s")

    panel_header(ax_h, 7, "SX bird's-eye (3 vehicles)", dy=4.8)
    paint_map(ax_h, s2_replay)
    c2 = (
        (s2_replay.actors["ego"][s2_replay.collision, :2] + s2_replay.actors[s2_replay.partner][s2_replay.collision, :2])
        / 2.0
        + np.array([-3.0, 0.0])
    )
    _plot_view(ax_h, c2, 68.0)
    update_vehicles(s2_replay, s2_replay.collision, add_vehicles(ax_h, s2_replay))
    _scale_bar(ax_h, 68.0)

    k2 = int(s2_replay.source["tilt_query"])
    panel_header(ax_i, 8, "inD-weighted recall (CBF-QP)", dy=4.8)
    _draw_wr_panel(ax_i, s2_tilt, s2_ours, s2_naive, k2, f"Case K = {k2}")

    # Row 4: rounD -> Multi-lane roundabout (COptiDICE, 'O' map)
    ax_j, ax_k, ax_l = axes[9], axes[10], axes[11]
    panel_header(ax_j, 9, "rounD → Multi-lane roundabout", dy=4.8)
    _draw_rgb_panel(ax_j, round_rgb, f"{round_replay.source['ads']} · {round_replay.source['collision_time_s']:.1f} s")

    panel_header(ax_k, 10, "O-map bird's-eye (3 vehicles)", dy=4.8)
    paint_map(ax_k, round_replay)
    c_rd = (
        round_replay.actors["ego"][round_replay.collision, :2]
        + round_replay.actors[round_replay.partner][round_replay.collision, :2]
    ) / 2.0
    _plot_view(ax_k, c_rd, 74.0)
    update_vehicles(round_replay, round_replay.collision, add_vehicles(ax_k, round_replay))
    _scale_bar(ax_k, 74.0)

    panel_header(ax_l, 11, "Roundabout pre-impact kinematics", dy=4.8)
    _draw_telemetry_panel(
        ax_l,
        round_replay.times,
        rd_speed,
        rd_clear,
        round_replay.collision,
        "rounD 100% ov. · ESS 94%",
    )

    corners = corner_segments((-1, -1), (1, 1), 0.68)
    event = MplPath(np.reshape(corners, (-1, 2)), [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO] * 4)
    handles = [
        Patch(facecolor=EGO, label="Ego ADS"),
        Patch(facecolor=TRAFFIC, label="Colliding vehicle"),
        Patch(facecolor=OTHER, label="Background traffic"),
        Line2D([], [], lw=0, marker=event, mfc="none", mew=0.8, ms=6.2, color=IMPACT, label="Native collision"),
        Line2D([], [], color=HERO_CRIMSON, lw=1.55, label="Ours (log-nat-tilt) / Clearance"),
        Line2D([], [], color=HERO_NAVY, lw=1.3, ls="--", label="Ours / Ego speed"),
        Line2D([], [], color=WARN_CORAL, lw=1.2, ls="-.", label=r"Naive $w\cdot\hat{p}$"),
        Line2D([], [], marker="*", ls="none", ms=6.0, color=ACCENT_GOLD, mec=INK, mew=0.45, label="Rendered case query"),
    ]

    source_data = {
        "figure": "naturalistic_simulator_executions",
        "platform": "MetaDrive 3D",
        "rows": [
            {
                "dataset": "exiD",
                "scene": "MD-S1 Ramp merge",
                "ads": "COptiDICE",
                "case_index": int(s1_replay.source["case_index"]),
                "tilt_query": k1,
                "collision_time_s": float(s1_replay.source["collision_time_s"]),
                "wr180_tilt": round(float(s1_tilt[-1]), 4),
                "wr180_ours": round(float(s1_ours[-1]), 4),
                "wr180_naive": round(float(s1_naive[-1]), 4),
            },
            {
                "dataset": "exiD",
                "scene": "MD-S3 Highway weaving",
                "ads": str(s3_replay.source["ads"]),
                "case_index": int(s3_replay.source["case_index"]),
                "tilt_query": k3,
                "collision_time_s": float(s3_replay.source["collision_time_s"]),
                "wr180_tilt": round(float(s3_tilt[-1]), 4),
                "wr180_ours": round(float(s3_ours[-1]), 4),
                "wr180_naive": round(float(s3_naive[-1]), 4),
            },
            {
                "dataset": "inD",
                "scene": "MD-S2 Unsignalized intersection",
                "ads": str(s2_replay.source["ads"]),
                "case_index": int(s2_replay.source["case_index"]),
                "tilt_query": k2,
                "collision_time_s": float(s2_replay.source["collision_time_s"]),
                "wr180_tilt": round(float(s2_tilt[-1]), 4),
                "wr180_ours": round(float(s2_ours[-1]), 4),
                "wr180_naive": round(float(s2_naive[-1]), 4),
            },
            {
                "dataset": "rounD",
                "scene": "Multi-lane roundabout",
                "ads": str(round_replay.source["ads"]),
                "case_index": int(round_replay.source["case_index"]),
                "collision_time_s": float(round_replay.source["collision_time_s"]),
                "overlap_pct": 100.0,
                "ess_pct": 93.52,
            },
        ],
    }
    png_path, _ = save_manuscript_figure(
        fig,
        axes,
        "naturalistic_simulator_executions",
        source_data,
        handles,
        ncol=4,
        legend_y=0.010,
        legend_fontsize=6.9,
        columnspacing=0.95,
    )
    print(f"[OK] naturalistic_simulator_executions: {png_path}", flush=True)
