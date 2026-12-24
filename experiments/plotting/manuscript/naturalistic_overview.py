"""Scientific schematic & empirical results for highD / exiD / inD / rounD calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

from experiments.plotting.manuscript.data import load_result
from experiments.plotting.manuscript.theme import (
    HERO_CRIMSON,
    HERO_NAVY,
    INK,
    LIGHT_CTRL,
    METHOD_STYLE,
    OCHRE_ADS,
    PLUM_BO,
    SLATE_CTRL,
    TEAL_ADS,
    apply_ieee_style,
    panel_header,
    save_manuscript_figure,
    style_value_axis,
)
from experiments.plotting.style import WIDTH, plt
from experiments.protocol import ROOT

NAT_DIR = ROOT / "natural_dataset"


def _box_aspect(fig, ax) -> float:
    pos = ax.get_position()
    return float((pos.width * fig.get_figwidth()) / (pos.height * fig.get_figheight()))


def _isotropic_crop(
    cx: float,
    cy: float,
    half_h: float,
    box_aspect: float,
    w_img: float,
    h_img: float,
) -> tuple[float, float, float, float]:
    """Return an image crop box whose width/height exactly matches the subplot box aspect."""
    hh = min(float(half_h), 0.5 * h_img, 0.5 * w_img / box_aspect)
    hw = hh * box_aspect
    x0 = max(0.0, min(w_img - 2.0 * hw, cx - hw))
    y0 = max(0.0, min(h_img - 2.0 * hh, cy - hh))
    return (x0, x0 + 2.0 * hw, y0, y0 + 2.0 * hh)


def _crop_and_draw_aerial(
    ax,
    bg_path: Path,
    tracks_px: list[tuple[np.ndarray, np.ndarray, str, float, str]],
    crop_box: tuple[float, float, float, float],
    scale_m: float,
    px_per_m: float,
    badge: str,
) -> None:
    """Render cropped real drone orthophoto with overlaid vehicle trajectories and scale bar."""
    raw = np.asarray(Image.open(bg_path).convert("RGB"), dtype=float) / 255.0
    # Replace pure-black ortho mask surround with crisp paper slate (#F1F5F9); softly brighten asphalt
    mask = raw.max(axis=2) < (8.0 / 255.0)
    img = np.clip(raw * 0.84 + 0.16, 0.0, 1.0)
    img[mask] = np.array([241.0, 245.0, 249.0]) / 255.0
    h_img, w_img = img.shape[:2]
    x0, x1, y0, y1 = crop_box
    x0, x1 = max(0.0, x0), min(float(w_img), x1)
    y0, y1 = max(0.0, y0), min(float(h_img), y1)

    ax.imshow(img, origin="upper", aspect="auto", interpolation="antialiased")
    pad_x = 0.015 * (x1 - x0)
    pad_y = 0.03 * (y1 - y0)
    for px, py, color, lw, role in tracks_px:
        ax.plot(px, py, color="white", lw=lw + 1.0, alpha=0.88, solid_capstyle="round", zorder=3)
        ax.plot(px, py, color=color, lw=lw, alpha=0.96, solid_capstyle="round", zorder=4)
        # Compact arrowhead at trajectory end strictly inside the crop box
        inside = (px >= x0 + pad_x) & (px <= x1 - pad_x) & (py >= y0 + pad_y) & (py <= y1 - pad_y)
        idx_in = np.flatnonzero(inside)
        if len(idx_in) >= 4:
            k_end = int(idx_in[-1])
            k_prev = int(idx_in[max(0, len(idx_in) - 5)])
            if np.hypot(px[k_end] - px[k_prev], py[k_end] - py[k_prev]) > 2.5:
                ax.annotate(
                    "",
                    xy=(px[k_end], py[k_end]),
                    xytext=(px[k_prev], py[k_prev]),
                    arrowprops={
                        "arrowstyle": "-|>,head_length=0.42,head_width=0.25",
                        "mutation_scale": 7.5 if role != "bg" else 5.5,
                        "color": color,
                        "lw": lw,
                        "shrinkA": 0,
                        "shrinkB": 0,
                    },
                    annotation_clip=True,
                    zorder=5,
                )
        if role in ("ego", "partner") and len(idx_in) >= 2:
            k_mid = int(idx_in[len(idx_in) // 2])
            ax.scatter([px[k_mid]], [py[k_mid]], s=16, color=color, edgecolor="white", lw=0.6, zorder=6)

    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set(xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#94A3B8")
        sp.set_linewidth(0.6)

    # Metric scale bar in lower-left corner
    bar_px = scale_m * px_per_m
    bx0 = x0 + 0.04 * (x1 - x0)
    by = y1 - 0.11 * (y1 - y0)
    ax.plot([bx0, bx0 + bar_px], [by, by], color="white", lw=2.8, zorder=7)
    ax.plot([bx0, bx0 + bar_px], [by, by], color=INK, lw=1.4, zorder=8)
    ax.text(
        bx0 + bar_px + 0.015 * (x1 - x0),
        by,
        f"{int(scale_m)} m",
        va="center",
        ha="left",
        fontsize=6.4,
        fontweight="bold",
        color=INK,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.45, "alpha": 0.88},
        zorder=9,
    )
    ax.text(
        0.98,
        0.93,
        badge,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.2,
        color=INK,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.45, "alpha": 0.90},
        zorder=9,
    )


def _extract_highd_sample(box_aspect: float):
    d = NAT_DIR / "highD" / "data"
    bg = d / "01_highway.png"
    tr = pd.read_csv(d / "01_tracks.csv", usecols=["frame", "id", "x", "y", "width", "height", "laneId"])
    # Official highD visualization scale: 1 px = 0.10106 * 4 m
    px_per_m = 1.0 / (0.10106 * 4.0)
    # Find a real lane-change (cut-in) track in recording 01
    lane_spans = tr.groupby("id")["laneId"].nunique()
    lc_ids = lane_spans[lane_spans >= 2].index.tolist()
    chosen = int(lc_ids[0])
    sub = tr[tr["id"] == chosen]
    f0, f1 = int(sub["frame"].min()), int(sub["frame"].max())
    f_mid = (f0 + f1) // 2
    window = tr[(tr["frame"] >= f_mid - 45) & (tr["frame"] <= f_mid + 45)]

    # Pick a nearby vehicle in the destination lane as subject (red)
    dst_lane = int(sub.iloc[-1]["laneId"])
    mid_x = float(sub.loc[(sub["frame"] - f_mid).abs().idxmin(), "x"])
    others = window[(window["id"] != chosen) & (window["laneId"] == dst_lane)]
    ego_id = None
    if not others.empty:
        dist = others.groupby("id")["x"].mean().sub(mid_x).abs()
        ego_id = int(dist.idxmin())

    tracks_px = []
    # Background traffic (up to 6 nearby tracks)
    bg_ids = [int(i) for i in window["id"].unique() if i not in (chosen, ego_id)][:6]
    for tid in bg_ids:
        g = window[window["id"] == tid]
        if len(g) < 10:
            continue
        tracks_px.append(((g["x"] + 0.5 * g["width"]).to_numpy() * px_per_m, (g["y"] + 0.5 * g["height"]).to_numpy() * px_per_m, SLATE_CTRL, 0.85, "bg"))
    if ego_id is not None:
        g = window[window["id"] == ego_id]
        tracks_px.append(((g["x"] + 0.5 * g["width"]).to_numpy() * px_per_m, (g["y"] + 0.5 * g["height"]).to_numpy() * px_per_m, HERO_CRIMSON, 1.45, "ego"))
    g = window[window["id"] == chosen]
    tracks_px.append(((g["x"] + 0.5 * g["width"]).to_numpy() * px_per_m, (g["y"] + 0.5 * g["height"]).to_numpy() * px_per_m, HERO_NAVY, 1.45, "partner"))

    w_img, h_img = Image.open(bg).size
    cx = mid_x * px_per_m
    crop = _isotropic_crop(cx, 0.5 * h_img, 0.5 * h_img, box_aspect, float(w_img), float(h_img))
    return bg, tracks_px, crop, px_per_m


def _extract_levelx_sample(
    dataset: str,
    rec: str,
    scale_down: float,
    crop_half_h: float,
    box_aspect: float,
    *,
    center_hint: tuple[float, float] | None = None,
):
    d = NAT_DIR / dataset / "data"
    bg = d / f"{rec}_background.png"
    meta = pd.read_csv(d / f"{rec}_recordingMeta.csv").iloc[0]
    opm = float(meta["orthoPxToMeter"])
    px_per_m = 1.0 / (opm * scale_down)
    tmeta = pd.read_csv(d / f"{rec}_tracksMeta.csv")
    cars = set(tmeta.loc[tmeta["class"].isin(["car", "van", "truck_bus", "truck", "bus"]), "trackId"].tolist())
    tr = pd.read_csv(d / f"{rec}_tracks.csv", usecols=["frame", "trackId", "xCenter", "yCenter", "xVelocity", "yVelocity"])
    tr = tr[tr["trackId"].isin(cars)].copy()
    tr["px"] = tr["xCenter"] * px_per_m
    tr["py"] = -tr["yCenter"] * px_per_m
    tr["speed"] = np.hypot(tr["xVelocity"], tr["yVelocity"])

    # Pick a dense active timestamp with moving vehicles near the core conflict zone
    moving = tr[tr["speed"] > 3.0]
    cx_med = float(center_hint[0]) if center_hint is not None else float(moving["px"].median())
    cy_med = float(center_hint[1]) if center_hint is not None else float(moving["py"].median())
    crop_half_w = crop_half_h * box_aspect
    near_core = moving[(moving["px"].sub(cx_med).abs() < crop_half_w * 0.60) & (moving["py"].sub(cy_med).abs() < crop_half_h * 0.60)]
    if near_core.empty:
        near_core = moving
    # Choose frame with most simultaneous moving tracks near core
    counts = near_core.groupby("frame")["trackId"].nunique()
    best_frame = int(counts.idxmax())
    f_win = tr[(tr["frame"] >= best_frame - 65) & (tr["frame"] <= best_frame + 65)]
    active_ids = near_core[near_core["frame"] == best_frame]["trackId"].unique().tolist()

    # Select pair with largest heading angle difference (real merge / crossing / roundabout conflict)
    snap = near_core[near_core["frame"] == best_frame].set_index("trackId")
    ego_id, partner_id = int(active_ids[0]), int(active_ids[1]) if len(active_ids) > 1 else int(active_ids[0])
    best_score = -1.0
    for i in range(len(active_ids)):
        for j in range(i + 1, len(active_ids)):
            a, b = snap.loc[active_ids[i]], snap.loc[active_ids[j]]
            u = np.array([a["xVelocity"], a["yVelocity"]], float)
            v = np.array([b["xVelocity"], b["yVelocity"]], float)
            un, vn = np.linalg.norm(u), np.linalg.norm(v)
            if un < 2.0 or vn < 2.0:
                continue
            ang = abs(float(u[0] * v[1] - u[1] * v[0])) / (un * vn)
            dist = np.hypot(a["xCenter"] - b["xCenter"], a["yCenter"] - b["yCenter"])
            if 6.0 <= dist <= 55.0:
                score = (ang + 0.08) / (dist + 5.0)
                if score > best_score:
                    best_score = score
                    ego_id, partner_id = int(active_ids[i]), int(active_ids[j])

    tracks_px = []
    bg_ids = [int(i) for i in f_win["trackId"].unique() if i not in (ego_id, partner_id)][:7]
    for tid in bg_ids:
        g = f_win[f_win["trackId"] == tid]
        if len(g) < 12:
            continue
        tracks_px.append((g["px"].to_numpy(), g["py"].to_numpy(), SLATE_CTRL, 0.85, "bg"))
    for tid, col, role in ((ego_id, HERO_CRIMSON, "ego"), (partner_id, HERO_NAVY, "partner")):
        g = f_win[f_win["trackId"] == tid]
        tracks_px.append((g["px"].to_numpy(), g["py"].to_numpy(), col, 1.5, role))

    # Center isotropic crop around the road core (or selected pair if no hint)
    if center_hint is not None:
        cx, cy = center_hint
    else:
        pair_df = f_win[f_win["trackId"].isin([ego_id, partner_id])]
        cx = float(pair_df["px"].median())
        cy = float(pair_df["py"].median())
    w_img, h_img = Image.open(bg).size
    crop = _isotropic_crop(cx, cy, crop_half_h, box_aspect, float(w_img), float(h_img))
    return bg, tracks_px, crop, px_per_m


def draw_naturalistic_datasets_and_results():
    """6-panel IEEE figure: 4 aerial drone datasets (a–d) + density audit (e) + active test gains (f)."""
    apply_ieee_style()
    report = load_result("naturalistic_gmm_benchmark.json.gz")

    fig = plt.figure(figsize=(WIDTH, 6.35))
    gs = fig.add_gridspec(
        3,
        2,
        left=0.082,
        right=0.985,
        top=0.904,
        bottom=0.138,
        height_ratios=[0.85, 1.05, 1.39],
        hspace=0.38,
        wspace=0.22,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, 0])
    ax_f = fig.add_subplot(gs[2, 1])

    # a: highD aerial cut-in / braking
    ar_top = _box_aspect(fig, ax_a)
    ar_mid = _box_aspect(fig, ax_c)
    bg_hd, tr_hd, crop_hd, ppm_hd = _extract_highd_sample(ar_top)
    panel_header(ax_a, 0, "highD · SSSS: LVD & Cut-In (60 rec.)")
    _crop_and_draw_aerial(ax_a, bg_hd, tr_hd, crop_hd, 20.0, ppm_hd, "RWTH 01 → MetaDrive 3D")

    # b: exiD aerial ramp merge & weaving (horizontal highway with merge gore, loc 6 / rec 78)
    bg_ex, tr_ex, crop_ex, ppm_ex = _extract_levelx_sample("exiD", "78", 1.0, 410.0, ar_top, center_hint=(2950.0, 1890.0))
    panel_header(ax_b, 1, "exiD · SrS: Merging (93 rec.)")
    _crop_and_draw_aerial(ax_b, bg_ex, tr_ex, crop_ex, 30.0, ppm_ex, "RWTH 78 → MetaDrive 3D")

    # c: inD aerial unsignalized intersection (horizontal 4-way intersection, loc 2 / rec 18)
    bg_in, tr_in, crop_in, ppm_in = _extract_levelx_sample("inD", "18", 12.0, 210.0, ar_mid, center_hint=(520.0, 325.0))
    panel_header(ax_c, 2, "inD · SX: SCP & LTAP-OD (33 rec.)")
    _crop_and_draw_aerial(ax_c, bg_in, tr_in, crop_in, 15.0, ppm_in, "RWTH 18 → MetaDrive 3D")

    # d: rounD aerial roundabout (full multi-lane roundabout, loc 0 / rec 02)
    bg_rd, tr_rd, crop_rd, ppm_rd = _extract_levelx_sample("rounD", "02", 10.0, 360.0, ar_mid, center_hint=(790.0, 465.0))
    panel_header(ax_d, 3, "rounD · O: Roundabout (24 rec.)")
    _crop_and_draw_aerial(ax_d, bg_rd, tr_rd, crop_rd, 20.0, ppm_rd, "RWTH 02 → MetaDrive 3D")

    scenes = list(report["scenes"])
    labels = [report["scenes"][s].replace(" ", "\n").replace("Roundabout", "Round.") for s in scenes]
    reality = report["reality"]
    discovery = report["groups"]["discovery"]
    coverage = {
        label: [100 * reality["scenes"][s][key]["box95"] for s in scenes]
        for key, label in (("candidates", "GMM pool"), ("manifold", "Ours hits"), ("uniform", "Uniform box"))
    }
    methods = ("manifold", "hyperbo", "huang_bo_rf", "pooled", "random")
    aurc = {METHOD_STYLE[m]["label"]: [discovery[s]["means"][m]["aurc"] for s in scenes] for m in methods}
    panel_header(ax_e, 4, "Held-out Test realism: GMM vs. Uniform box")
    panel_header(ax_f, 5, "Per-scenario closed-loop AURC across all 4 datasets")
    for ax, series, colors in (
        (ax_e, coverage, [HERO_NAVY, HERO_CRIMSON, OCHRE_ADS]),
        (ax_f, aurc, [HERO_CRIMSON, METHOD_STYLE["hyperbo"]["color"], TEAL_ADS, PLUM_BO, LIGHT_CTRL]),
    ):
        x = np.arange(len(scenes))
        width = 0.82 / len(series)
        for i, ((name, values), color) in enumerate(zip(series.items(), colors, strict=True)):
            ax.bar(x + (i - (len(series) - 1) / 2) * width, values, width * 0.91, label=name, color=color, zorder=3)
        style_value_axis(ax, zero_line=False)
        ax.set_xlim(-0.55, len(scenes) - 0.45)
        ax.set_xticks(x, labels, fontsize=6.65)
        ax.legend(loc="upper center", ncol=len(series), frameon=False, fontsize=6.45,
                  columnspacing=0.80, handlelength=1.05, handletextpad=0.35, borderaxespad=0.2)
    ax_e.set(ylim=(0, 122), yticks=np.arange(0, 101, 20), ylabel="95% box coverage (%)")
    ax_f.set(ylim=(0, 0.73), yticks=np.arange(0, 0.61, 0.1), ylabel="AURC (↑)")

    pooled = {label: [100 * reality["pooled"][key][metric] for metric in ("box95", "box99")]
              for key, label in (("manifold", "Ours hits"), ("uniform", "Uniform box"))}
    wide = reality["paired"]["box95"]
    n_best = sum(ours > max(others) for ours, *others in zip(*aurc.values(), strict=True))
    ours95, ours99 = pooled["Ours hits"]
    unif95, unif99 = pooled["Uniform box"]
    for ax, headline, detail in (
        (ax_e, f"Pooled 95% / 99%     Ours {ours95:.1f}% / {ours99:.1f}%    ·    Uniform {unif95:.1f}% / {unif99:.1f}%",
         f"95% coverage vs. wide sampling    {wide['estimate'] * 100:+.1f} pp  ({wide['tasks']} matched tasks)"),
        (ax_f, f"Ours ranks first in {n_best} of {len(scenes)} scenarios",
         f"Mean over {len(report['seeds'])} seeds per task, then equal weight per ADS with collisions"),
    ):
        cx = (ax.get_position().x0 + ax.get_position().x1) / 2
        fig.text(cx, 0.058, headline, ha="center", va="center", fontsize=6.85, fontweight="bold", color=INK)
        fig.text(cx, 0.031, detail, ha="center", va="center", fontsize=6.65, color=SLATE_CTRL)

    handles = [
        Line2D([], [], color=HERO_CRIMSON, lw=1.6, label="Subject vehicle"),
        Line2D([], [], color=HERO_NAVY, lw=1.6, label="Interacting vehicle"),
        Line2D([], [], color=SLATE_CTRL, lw=1.0, label="Surrounding traffic"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               frameon=False, fontsize=7.25, columnspacing=2.0)
    source = {
        "figure": "naturalistic_datasets_and_results", "platform": "MetaDrive 3D",
        "aerial_recordings": {"highD": "01", "exiD": "78", "inD": "18", "rounD": "02"},
        "topology": {"highD": "SSSS", "exiD": "SrS", "inD": "SX", "rounD": "O"},
        "scenes": [report["scenes"][s] for s in scenes],
        "panel_e": {"test_box95_pct": coverage, "pooled_box95_box99_pct": pooled,
                    "wide_matched_tasks": wide["tasks"], "wide_difference_pp": 100 * wide["estimate"]},
        "panel_f": {"aurc": aurc, "seeds": report["seeds"],
                    "tasks_with_collisions": [discovery[s]["positive"] for s in scenes]},
    }
    return save_manuscript_figure(fig, (ax_a, ax_b, ax_c, ax_d, ax_e, ax_f),
                                  "naturalistic_datasets_and_results", source)
