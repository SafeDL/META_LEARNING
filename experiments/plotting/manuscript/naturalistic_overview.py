"""Scientific schematic & empirical results for highD / exiD / inD / rounD calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

from experiments.plotting.manuscript import AUDITS_DIR
from experiments.plotting.manuscript.data import load_result
from experiments.plotting.manuscript.theme import (
    HERO_CRIMSON,
    HERO_NAVY,
    INK,
    SLATE_CTRL,
    TEAL_ADS,
    apply_ieee_style,
    panel_header,
    save_manuscript_figure,
)
from experiments.plotting.style import WIDTH, plt
from experiments.protocol import ROOT
from experiments.storage import read_json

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
                        "mutation_scale": 9.2 if role != "bg" else 5.5,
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
            ax.scatter([px[k_mid]], [py[k_mid]], s=21, color=color, edgecolor="white", lw=0.6, zorder=6)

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
        fontsize=7.65,
        fontweight="bold",
        color=INK,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.3, "alpha": 0.88},
        zorder=9,
    )
    ax.text(
        0.98,
        0.93,
        badge,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.65,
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


def _draw_distribution(ax, values, col, unit=""):
    """All occupied cells plus 50/90% highest density regions on a shared bin grid."""
    from scipy.ndimage import gaussian_filter

    counts = np.array(values["counts"][col])
    assert counts.sum() == values["sizes"][col]
    x, y = [(np.array(values[k][:-1])+values[k][1:])/2 for k in ("x", "y")]
    density = gaussian_filter(counts.astype(float), sigma=1.65, mode="constant")
    den = np.sort(density.ravel())[::-1]
    levels = den[np.searchsorted(np.cumsum(den), den.sum()*np.array([.9, .5]))]
    i, j = np.nonzero(counts)
    ax.scatter(x[j], y[i], s=1.8, color="#ACBCCB", lw=0, rasterized=True)
    ax.contourf(x, y, density, levels=[*levels, density.max()+1],
                colors=["#AEDED3", "#348B85"], alpha=.85)
    ax.contour(x, y, density, levels=levels, colors=[TEAL_ADS, HERO_NAVY], linewidths=.62)
    ax.tick_params(labelsize=7.6, pad=1.5)
    ax.text(.98, 1.035, f"n = {int(counts.sum()):,}{unit}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.65, color=INK)


def draw_naturalistic_datasets_and_results():
    """Fig. 11. Recording sources, distribution shift and independent Test coverage."""
    apply_ieee_style(printed_width_mm=169)
    report = load_result("naturalistic_gmm_benchmark.json.gz")
    grids = read_json(AUDITS_DIR / "naturalistic_counts.json")
    fig = plt.figure(figsize=(WIDTH, 7.45))
    margins = dict(left=.09, right=.972)
    photos = fig.add_gridspec(2, 2, **margins, top=.941, bottom=.689, wspace=.065, hspace=.37)
    aerial = [fig.add_subplot(g) for g in photos]
    panel_header(aerial[0], 0, "Traffic interactions in drone recordings", dy=15.5)
    handles = [Line2D([], [], color=c, lw=1.5, label=s) for c, s in
               ((HERO_CRIMSON, "Subject"), (HERO_NAVY, "Interacting"), (SLATE_CTRL, "Other"))]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.975, .978),
               frameon=False, ncol=3, columnspacing=1, fontsize=8.05)
    recordings = [
        ("highD", "01", "Braking and cut-in", 20, None),
        ("exiD", "78", "Ramp merging", 30, (1., 410., (2950., 1890.))),
        ("inD", "18", "Crossing and left turn", 15, (12., 210., (520., 325.))),
        ("rounD", "02", "Roundabout", 20, (10., 360., (790., 465.))),
    ]
    for ax, (domain, rec, title, scale, args) in zip(aerial, recordings):
        ar = _box_aspect(fig, ax)
        if args is None:
            sample = _extract_highd_sample(ar)
        else:
            sample = _extract_levelx_sample(domain, rec, *args[:2], ar, center_hint=args[2])
        bg, tracks, crop, ppm = sample
        ax.text(0, 1.075, f"{domain}    ·    {title}", transform=ax.transAxes, fontsize=8.4)
        _crop_and_draw_aerial(ax, bg, tracks, crop, scale, ppm, f"Rec. {rec}")
    middle = fig.add_gridspec(2, 3, **margins, top=.609, bottom=.297, wspace=.24, hspace=.66)
    axes = [fig.add_subplot(g) for g in middle]
    panel_header(axes[0], 1, "Scenario distributions", dy=20)
    fig.legend(handles=[Line2D([], [], ls="", marker=m, ms=5.5, color=c, label=label)
                        for m, c, label in (("o", "#ACBCCB", "Occupied bins"),
                                            ("s", "#348B85", "50% mass"), ("s", "#AEDED3", "90% mass"))],
               loc="center right", bbox_to_anchor=(.98, .655), ncol=3, frameon=False,
               handlelength=.85, handletextpad=.4, columnspacing=1.3, fontsize=8.1)
    for i, key in enumerate(("highD_CutIn", "exiD_Merging")):
        for col, title in enumerate(("Recorded", "Wide sampling", "Screened GMM")):
            ax = axes[3*i+col]
            _draw_distribution(ax, grids[key], col, "" if col else (" events", " frame-pairs")[i])
            ax.text(0, 1.045, title, transform=ax.transAxes, va="bottom", fontsize=8.05, weight="bold")
            if i == 0:
                ax.set(xlim=(0, 121), ylim=(-14, 16), xticks=[0, 30, 60, 90, 120], yticks=[-10, 0, 10])
                ax.set_xlabel("Initial gap (m)", fontsize=8.15, labelpad=1)
            else:
                ax.set(xlim=(0, 90), ylim=(-6.5, 6.5), xticks=[0, 30, 60, 90], yticks=[-6, -3, 0, 3, 6])
                ax.set_xlabel("Distance to merge (m)", fontsize=8.15, labelpad=1)
        axes[3*i].set_ylabel(["Cut-in\nClosing speed (m/s)", "Merging\nArrival offset (s)"][i], fontsize=8.1)
    lower = fig.add_gridspec(1, 2, **margins, top=.193, bottom=.055, wspace=.21)
    charts = [fig.add_subplot(g) for g in lower]
    panel_header(charts[0], 2, "Coverage on held-out recordings    ·    21 paired tasks", dy=9)
    paired = {}
    for ax, box in zip(charts, ("box95", "box99")):
        pair = report["reality"]["paired"][box]
        assert pair["tasks"] == 21 and pair["pairs"] == 105
        paired[box] = {k: pair[k] for k in ("tasks", "reference", "ours", "interval", "estimate")}
        y = [pair[k]*100 for k in ("reference", "ours")]
        ax.set(xlim=(-.37, 1.37), ylim=(49, 110), yticks=[50, 75, 100])
        ax.set_xticks([0, 1], ["Wide sampling", "Screened GMM"])
        ax.set_ylabel("Hits in box (%)", fontsize=8.25)
        ax.plot([0, 1], y, lw=1.25, color="#8195A6")
        for j, c in enumerate((HERO_NAVY, TEAL_ADS)):
            ax.scatter(j, y[j], s=23, color=c, zorder=3)
            ax.text(j+(-.07 if j else .07), y[j]+(4 if j else -1), f"{y[j]:.2f}%",
                    ha="right" if j else "left", va="bottom" if j else "top", weight="bold", color=c)
        ax.text(.035, .82, f"{box[-2:]}% marginal box", transform=ax.transAxes, fontsize=8.05)
        ax.text(.96, .12, f"{pair['estimate']*100:+.2f} pp", transform=ax.transAxes,
                color=TEAL_ADS, ha="right", fontsize=8.35, weight="bold")
    data = dict(figure="naturalistic_datasets_and_results", source="naturalistic_counts.json",
                recordings={r[0]: r[1] for r in recordings}, paired=paired,
                contour_mass=[.50, .90], gaussian_sigma_bins=1.65,
                sizes={name: g["sizes"] for name, g in grids.items()})
    return save_manuscript_figure(fig, (*aerial, *axes, *charts), data["figure"], data)
