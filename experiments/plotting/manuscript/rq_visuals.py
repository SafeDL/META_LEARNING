"""3D response-manifold transfer surfaces, discrete unobserved grids, and 6D parallel profile."""

from __future__ import annotations

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from experiments.evaluation.cohort_results import directory_for
from experiments.joint_likelihood.highway import bank_for
from experiments.manifold_transfer.banks import highway_rows
from experiments.manifold_transfer.folds import histories
from experiments.plotting.manuscript.data import RESULTS_DIR
from experiments.plotting.manuscript.theme import (
    ACCENT_GOLD,
    HERO_CRIMSON,
    HERO_NAVY,
    HERO_STEEL,
    INK,
    OCHRE_ADS,
    SLATE_CTRL,
    WARN_CORAL,
    apply_ieee_style,
    save_manuscript_figure,
)
from experiments.plotting.style import WIDTH, plt
from experiments.protocol import ROOT
from experiments.storage import read_json

HIST_CMAP = LinearSegmentedColormap.from_list(
    "ieee_hist_3d", ["#EFF3F7", "#A6BFD4", HERO_STEEL, HERO_NAVY]
)
SURF_CMAP = LinearSegmentedColormap.from_list(
    "ieee_surf_3d", ["#E4ECF3", "#87A8C4", "#BF7681", HERO_CRIMSON]
)
EXP_CMAP = LinearSegmentedColormap.from_list(
    "ieee_exp_3d", ["#F5F7FA", "#CBD9E6", "#7397B8", HERO_NAVY]
)


def _bin_2d_mean(x, y, val, x_edges, y_edges):
    nx, ny = len(x_edges) - 1, len(y_edges) - 1
    grid = np.full((ny, nx), np.nan, dtype=float)
    counts = np.zeros((ny, nx), dtype=int)
    ix = np.clip(np.digitize(x, x_edges) - 1, 0, nx - 1)
    iy = np.clip(np.digitize(y, y_edges) - 1, 0, ny - 1)
    for k in range(len(val)):
        if np.isnan(grid[iy[k], ix[k]]):
            grid[iy[k], ix[k]] = 0.0
        grid[iy[k], ix[k]] += val[k]
        counts[iy[k], ix[k]] += 1
    mask = counts > 0
    grid[mask] /= counts[mask]
    return grid


def _rbf_surface(x, y, z, gx, gy, sx: float = 2.4, sy: float = 5.5):
    """Smooth Nadaraya-Watson RBF risk surface for 3D manifold visualization."""
    dx = (gx[..., None] - x[None, None, :]) / sx
    dy = (gy[..., None] - y[None, None, :]) / sy
    w = np.exp(-0.5 * (dx * dx + dy * dy))
    return (w @ z) / np.maximum(w.sum(axis=-1), 1e-12)


def _rbf_eval_points(x, y, z, qx, qy, sx: float = 2.4, sy: float = 5.5):
    dx = (qx[:, None] - x[None, :]) / sx
    dy = (qy[:, None] - y[None, :]) / sy
    w = np.exp(-0.5 * (dx * dx + dy * dy))
    return (w @ z) / np.maximum(w.sum(axis=-1), 1e-12)


def _add_discrete_floor_grid(ax, grid, x_edges, y_edges, z_floor: float, cmap, norm) -> None:
    """Draw exact discrete cells at z = z_floor with pure white for unobserved cells."""
    polys = []
    facecolors = []
    edgecolors = []
    ny, nx = grid.shape
    for iy in range(ny):
        y0, y1 = float(y_edges[iy]), float(y_edges[iy + 1])
        for ix in range(nx):
            x0, x1 = float(x_edges[ix]), float(x_edges[ix + 1])
            polys.append([(x0, y0, z_floor), (x1, y0, z_floor), (x1, y1, z_floor), (x0, y1, z_floor)])
            val = grid[iy, ix]
            if np.isnan(val):
                facecolors.append((1.0, 1.0, 1.0, 0.96))
                edgecolors.append("#CBD5E1")
            else:
                rgba = list(cmap(norm(val)))
                rgba[3] = 0.90
                facecolors.append(tuple(rgba))
                edgecolors.append("#E2E8F0")
    coll = Poly3DCollection(polys, facecolors=facecolors, edgecolors=edgecolors, linewidths=0.25, zsort="min")
    ax.add_collection3d(coll)


def _style_3d_axis(ax, xlabel: str, ylabel: str, zlabel: str, *, elev: float = 25.0, azim: float = -54.0) -> None:
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1.22, 1.12, 0.78))
    ax.set_facecolor("white")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.972, 0.980, 0.990, 0.85))
        axis.pane.set_edgecolor("#CBD5E1")
        axis._axinfo["grid"]["color"] = "#DCE4EE"
        axis._axinfo["grid"]["linewidth"] = 0.35
        axis._axinfo["grid"]["linestyle"] = "--"
    ax.set_xlabel(xlabel, fontsize=6.8, labelpad=1.5, color=INK)
    ax.set_ylabel(ylabel, fontsize=6.8, labelpad=1.5, color=INK)
    ax.set_zlabel(zlabel, fontsize=6.7, labelpad=-1.5, color=INK)
    ax.tick_params(axis="x", labelsize=6.0, pad=-1.0)
    ax.tick_params(axis="y", labelsize=6.0, pad=-1.0)
    ax.tick_params(axis="z", labelsize=6.0, pad=0.5)


def draw_parameter_space_transfer_grid():
    """4-panel 3D response manifold + discrete unobserved floor grids + 6D parallel profile."""
    apply_ieee_style()

    # 1. Historical Cut-In (8 sources x 500 disjoint concrete cases)
    hist_ci, _ = histories("cut_in_onset")
    hx = np.array([s.parameters["ego_speed_mps"] for s in hist_ci[0].scenarios], dtype=float)
    hy = np.array([s.parameters["gap_m"] for s in hist_ci[0].scenarios], dtype=float)
    hy_rate = np.mean([np.array(a.collision, dtype=float) for a in hist_ci], axis=0)

    # 2. Target Cut-In pool & paid trajectories for Linear-MPC (seed 11)
    ads_ci = "target_linear_mpc"
    bank_ci = bank_for("cut_in_onset", ads_ci)
    t_cases = bank_ci.candidates
    _, t_rows = highway_rows(bank_ci.root)
    t_col = np.array([int(r["collision"]) for r in t_rows], dtype=float)
    tx = np.array([c.parameters["ego_speed_mps"] for c in t_cases], dtype=float)
    ty = np.array([c.parameters["gap_m"] for c in t_cases], dtype=float)
    tz = np.array([c.parameters["closing_speed_mps"] for c in t_cases], dtype=float)

    ours_ci = read_json(RESULTS_DIR / f"paid/A/cut_in_onset/{ads_ci}/11/result.json.gz")["result"]
    gp_dir, _ = directory_for("highway", "cut_in_onset", ads_ci, 11, "discovery", "target_only_unfrozen_50")
    gp_ci = read_json(gp_dir / "target_only_unfrozen_50.json.gz")["result"]
    tilt_ci = read_json(RESULTS_DIR / f"paid/exposure_tilt/cut_in_onset/{ads_ci}/11/log_nat_tilt.json.gz")["result"]
    naive_ci = read_json(RESULTS_DIR / f"paid/naturalistic_exposure/cut_in_onset/{ads_ci}/11/exposure.json.gz")["result"]
    nat_ci = np.asarray(read_json(RESULTS_DIR / "naturalistic/cut_in_onset.json.gz")["weights"], dtype=float)

    x_lo = np.floor(min(hx.min(), tx.min())) - 0.5
    x_hi = np.ceil(max(hx.max(), tx.max())) + 0.5
    y_lo = np.floor(min(hy.min(), ty.min())) - 0.5
    y_hi = np.ceil(max(hy.max(), ty.max())) + 0.5
    x_edges_ci = np.arange(x_lo, x_hi + 0.01, 1.0)
    y_edges_ci = np.linspace(y_lo, y_hi, 17)
    grid_hist = _bin_2d_mean(hx, hy, hy_rate, x_edges_ci, y_edges_ci)
    grid_tgt = _bin_2d_mean(tx, ty, t_col, x_edges_ci, y_edges_ci)
    grid_nat_ci = _bin_2d_mean(tx, ty, nat_ci * 1000.0, x_edges_ci, y_edges_ci)

    # Smooth 3D surface grid
    gx_1d = np.linspace(x_lo + 0.5, x_hi - 0.5, 28)
    gy_1d = np.linspace(y_lo + 1.0, y_hi - 1.0, 28)
    gx, gy = np.meshgrid(gx_1d, gy_1d)
    surf_hist = _rbf_surface(hx, hy, hy_rate, gx, gy, sx=2.2, sy=5.2)
    surf_tgt = _rbf_surface(tx, ty, t_col, gx, gy, sx=2.2, sy=4.8)

    # 3. MD-S2 6D parameter space + CBF-QP tilt hits + 3D replay star (idx=115, K=76)
    md2_root = ROOT / "results/low_rate/confirmation/banks/two_vehicle_unsignalized_intersection"
    md2_trials = read_json(md2_root / "target/trials.json.gz")["cbf_qp"]
    md2_p6 = np.array([r["coordinate"][1:7] for r in md2_trials], dtype=float)
    md2_aud = read_json(RESULTS_DIR / "naturalistic/two_vehicle_unsignalized_intersection.json.gz")["audit"]
    md2_bounds = np.asarray(md2_aud["bounds"], dtype=float)
    md2_norm = np.clip((md2_p6 - md2_bounds[:, 0]) / np.ptp(md2_bounds, axis=1), 0.0, 1.0)

    tilt_md2 = read_json(
        RESULTS_DIR / "paid/exposure_tilt/two_vehicle_unsignalized_intersection/cbf_qp/11/log_nat_tilt.json.gz"
    )["result"]
    ours_md2 = read_json(
        RESULTS_DIR / "paid/B/two_vehicle_unsignalized_intersection/cbf_qp/11/result.json.gz"
    )["result"]
    replay_idx = 115
    replay_q = next(
        q["query"] for q in ours_md2["queries"][20:] if q["index"] == replay_idx and q["feedback"]["collision"]
    )
    m_hits = [q["index"] for q in tilt_md2["queries"][20:100] if q["feedback"]["collision"]]

    fig = plt.figure(figsize=(WIDTH, 5.75))

    # Aligned 2x2 geometry with generous clearance between 3D z-labels, colorbars, and Panel d
    ax_a = fig.add_axes([0.002, 0.535, 0.392, 0.382], projection="3d")
    cb_ax_a = fig.add_axes([0.432, 0.585, 0.010, 0.270])
    ax_b = fig.add_axes([0.502, 0.535, 0.392, 0.382], projection="3d")
    cb_ax_b = fig.add_axes([0.932, 0.585, 0.010, 0.270])

    ax_c = fig.add_axes([0.002, 0.098, 0.392, 0.382], projection="3d")
    cb_ax_c = fig.add_axes([0.432, 0.150, 0.010, 0.265])
    ax_d = fig.add_axes([0.568, 0.172, 0.412, 0.278])

    # Aligned figure-level panel headers
    for letter, title, x_h, y_h in (
        ("a", "3D historical prior surface & discrete floor (Cut-In)", 0.028, 0.942),
        ("b", "3D target risk surface & active queries (Linear-MPC)", 0.515, 0.942),
        ("c", "3D conflict volume & highD exposure floor (vₑ, g₀, Δv)", 0.028, 0.492),
        ("d", "6D intersection failure manifold (MD-S2 · CBF-QP)", 0.515, 0.492),
    ):
        fig.text(x_h, y_h, letter, ha="left", va="bottom", fontweight="bold", fontsize=9.6, color=INK)
        fig.text(x_h + 0.020, y_h, title, ha="left", va="bottom", fontsize=8.0, color=INK)

    # ---- Panel a: 3D historical discrete floor grid (white = unobserved) + smooth prior surface ----
    norm_rate = Normalize(vmin=0.0, vmax=1.0)
    _add_discrete_floor_grid(ax_a, grid_hist, x_edges_ci, y_edges_ci, 0.0, HIST_CMAP, norm_rate)
    ax_a.plot_surface(
        gx,
        gy,
        surf_hist,
        cmap=SURF_CMAP,
        norm=norm_rate,
        alpha=0.72,
        linewidth=0.14,
        edgecolor="#475569",
        antialiased=True,
        rcount=24,
        ccount=24,
    )
    _style_3d_axis(ax_a, "Ego v (m/s)", "Gap g₀ (m)", "Prior rate")
    ax_a.set_xlim(x_lo, x_hi)
    ax_a.set_ylim(y_lo, y_hi)
    ax_a.set_zlim(0.0, 1.05)
    ax_a.set_xticks([20, 24, 28, 32])
    ax_a.set_yticks([10, 20, 30, 40])
    ax_a.set_zticks([0.0, 0.5, 1.0])
    unobs_a = int(np.isnan(grid_hist).sum())
    fig.text(
        0.035,
        0.892,
        f"White floor = unobserved ({unobs_a}/{grid_hist.size} cells)",
        fontsize=6.15,
        color=INK,
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.45, "alpha": 0.92},
    )
    sm_a = ScalarMappable(norm=norm_rate, cmap=SURF_CMAP)
    cb_a = fig.colorbar(sm_a, cax=cb_ax_a)
    cb_a.ax.tick_params(labelsize=6.1, length=1.8)
    cb_a.set_label("Rate", fontsize=6.6, labelpad=1.5)

    # ---- Panel b: 3D target surface + Ours vs GP50 3D query pins (K = 21-100) ----
    norm_tgt = Normalize(vmin=0.0, vmax=0.60)
    _add_discrete_floor_grid(ax_b, grid_tgt, x_edges_ci, y_edges_ci, 0.0, HIST_CMAP, norm_tgt)
    ax_b.plot_surface(
        gx,
        gy,
        surf_tgt,
        cmap=SURF_CMAP,
        norm=norm_tgt,
        alpha=0.58,
        linewidth=0.14,
        edgecolor="#64748B",
        antialiased=True,
        rcount=24,
        ccount=24,
    )
    o_sel = ours_ci["selected_indices"][20:100]
    g_sel = gp_ci["selected_indices"][20:100]
    rng = np.random.default_rng(7)
    ox, oy = tx[o_sel] + rng.uniform(-0.15, 0.15, len(o_sel)), ty[o_sel] + rng.uniform(-0.20, 0.20, len(o_sel))
    gx_q, gy_q = tx[g_sel] + rng.uniform(-0.15, 0.15, len(g_sel)), ty[g_sel] + rng.uniform(-0.20, 0.20, len(g_sel))
    oz = _rbf_eval_points(tx, ty, t_col, tx[o_sel], ty[o_sel], sx=2.2, sy=4.8) + 0.055
    gz = _rbf_eval_points(tx, ty, t_col, tx[g_sel], ty[g_sel], sx=2.2, sy=4.8) + 0.012

    ax_b.scatter(gx_q, gy_q, gz, s=9.5, marker="x", color=OCHRE_ADS, linewidths=0.72, alpha=0.82, depthshade=False)
    for px, py, pz in zip(ox[::2], oy[::2], oz[::2]):
        ax_b.plot([px, px], [py, py], [0.0, pz], color=HERO_CRIMSON, lw=0.40, alpha=0.38)
    ax_b.scatter(ox, oy, oz, s=15, marker="o", color=HERO_CRIMSON, edgecolor="white", linewidths=0.38, depthshade=False)

    _style_3d_axis(ax_b, "Ego v (m/s)", "Gap g₀ (m)", "Target risk")
    ax_b.set_xlim(x_lo, x_hi)
    ax_b.set_ylim(y_lo, y_hi)
    ax_b.set_zlim(0.0, 0.65)
    ax_b.set_xticks([20, 24, 28, 32])
    ax_b.set_yticks([10, 20, 30, 40])
    ax_b.set_zticks([0.0, 0.3, 0.6])
    o_h100 = sum(q["feedback"]["collision"] for q in ours_ci["queries"][:100])
    g_h100 = sum(q["feedback"]["collision"] for q in gp_ci["queries"][:100])
    fig.text(
        0.520,
        0.892,
        f"Hits@100: Ours {o_h100} vs. GP50 {g_h100}",
        fontsize=6.15,
        fontweight="bold",
        color=INK,
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.45, "alpha": 0.92},
    )
    sm_b = ScalarMappable(norm=norm_tgt, cmap=SURF_CMAP)
    cb_b = fig.colorbar(sm_b, cax=cb_ax_b)
    cb_b.ax.tick_params(labelsize=6.1, length=1.8)
    cb_b.set_label("Risk", fontsize=6.6, labelpad=1.5)

    # ---- Panel c: 3D conflict volume (v_e, g_0, closing speed Δv) + highD exposure floor ----
    pos_c = grid_nat_ci[np.isfinite(grid_nat_ci) & (grid_nat_ci > 0)]
    norm_c = LogNorm(vmin=float(pos_c.min()), vmax=float(pos_c.max()))
    z_floor_c = float(tz.min()) - 0.8
    _add_discrete_floor_grid(ax_c, grid_nat_ci, x_edges_ci, y_edges_ci, z_floor_c, EXP_CMAP, norm_c)

    # Subtle 3D target collision cloud for geometric depth
    col_mask = t_col > 0.5
    col_idx = np.flatnonzero(col_mask)
    sub_col = col_idx[::3]
    ax_c.scatter(tx[sub_col], ty[sub_col], tz[sub_col], s=4.5, color="#94A3B8", alpha=0.22, edgecolors="none", depthshade=False)

    t_hits = [q["index"] for q in tilt_ci["queries"][20:100] if q["feedback"]["collision"]]
    n_hits = [q["index"] for q in naive_ci["queries"][20:100] if q["feedback"]["collision"]]
    for idx_h in t_hits[::2]:
        ax_c.plot([tx[idx_h], tx[idx_h]], [ty[idx_h], ty[idx_h]], [z_floor_c, tz[idx_h]], color=HERO_CRIMSON, lw=0.35, alpha=0.30)
    ax_c.scatter(tx[n_hits], ty[n_hits], tz[n_hits], s=15, marker="^", color=WARN_CORAL, edgecolor="white", lw=0.30, depthshade=False)
    ax_c.scatter(tx[t_hits], ty[t_hits], tz[t_hits], s=17, marker="o", color=HERO_CRIMSON, edgecolor="white", lw=0.35, depthshade=False)

    _style_3d_axis(ax_c, "Ego v (m/s)", "Gap g₀ (m)", "Δv (m/s)")
    ax_c.set_xlim(x_lo, x_hi)
    ax_c.set_ylim(y_lo, y_hi)
    ax_c.set_zlim(z_floor_c, float(tz.max()) + 0.8)
    ax_c.set_xticks([20, 24, 28, 32])
    ax_c.set_yticks([10, 20, 30, 40])
    z_ticks = np.linspace(float(tz.min()), float(tz.max()), 4)
    ax_c.set_zticks(np.round(z_ticks, 0))
    sm_c = ScalarMappable(norm=norm_c, cmap=EXP_CMAP)
    cb_c = fig.colorbar(sm_c, cax=cb_ax_c)
    cb_c.ax.tick_params(labelsize=6.05, length=1.8)
    cb_c.set_label("Weight ×10³", fontsize=6.5, labelpad=1.5)

    # ---- Panel d: 6D high-dimensional parallel-coordinate manifold (MD-S2 · Frenet-Lattice) ----
    xs_d = np.arange(6, dtype=float)
    dim_labels = [
        r"$d_{\mathrm{ego}}$" + "\n(m)",
        r"$v_{\mathrm{ego}}$" + "\n(m/s)",
        r"$v_1$" + "\n(m/s)",
        r"$\Delta t_1$" + "\n(s)",
        r"$v_2$" + "\n(m/s)",
        r"$\Delta t_2$" + "\n(s)",
    ]
    lo_strs = [f"{v:.0f}" if abs(v) >= 5 else f"{v:.2f}" for v in md2_bounds[:, 0]]
    hi_strs = [f"{v:.0f}" if abs(v) >= 5 else f"{v:.2f}" for v in md2_bounds[:, 1]]

    # Background pool sample (160 cases)
    bg_idx = rng.choice(len(md2_norm), size=min(160, len(md2_norm)), replace=False)
    for idx_b in bg_idx:
        ax_d.plot(xs_d, md2_norm[idx_b], color="#94A3B8", alpha=0.14, lw=0.45, zorder=1)

    # Active Ours (log-nat-tilt) collision trajectories across all 6 dimensions
    for idx_m in m_hits:
        ax_d.plot(xs_d, md2_norm[idx_m], color=HERO_CRIMSON, alpha=0.42, lw=0.88, zorder=3)

    # Highlight rendered 3D replay case (idx=115, K=76)
    ax_d.plot(xs_d, md2_norm[replay_idx], color=INK, lw=2.35, alpha=0.85, zorder=5)
    ax_d.plot(
        xs_d,
        md2_norm[replay_idx],
        color=ACCENT_GOLD,
        lw=1.45,
        marker="*",
        ms=6.2,
        mfc=ACCENT_GOLD,
        mec=INK,
        mew=0.45,
        zorder=6,
    )

    for j in range(6):
        ax_d.plot([j, j], [0.0, 1.0], color="#64748B", lw=0.75, zorder=2)
        ax_d.text(j, 1.04, hi_strs[j], ha="center", va="bottom", fontsize=6.05, color="#475569")
        ax_d.text(j, -0.04, lo_strs[j], ha="center", va="top", fontsize=6.05, color="#475569")

    ax_d.set_xlim(-0.38, 5.38)
    ax_d.set_ylim(-0.19, 1.40)
    ax_d.set_xticks(xs_d)
    ax_d.set_xticklabels(dim_labels, fontsize=6.5, color=INK)
    ax_d.tick_params(axis="x", length=0, pad=5.5)
    ax_d.set_yticks([0.0, 0.5, 1.0])
    ax_d.set_yticklabels(["0", "0.5", "1"], fontsize=6.3, color="#64748B")
    ax_d.set_ylabel("Normalized range", fontsize=7.3, color=INK, labelpad=2.0)
    for name_sp, sp in ax_d.spines.items():
        sp.set_visible(name_sp == "left")
        if name_sp == "left":
            sp.set_color("#94A3B8")
            sp.set_linewidth(0.55)
    ax_d.text(
        0.99,
        0.98,
        f"Gold star: 3D replay (K = {replay_q}) · {len(m_hits)} tilt hits",
        transform=ax_d.transAxes,
        ha="right",
        va="top",
        fontsize=6.15,
        fontweight="bold",
        color=INK,
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.45, "alpha": 0.92},
        zorder=8,
    )

    handles = [
        Line2D([], [], marker="o", ls="none", ms=4.5, color=HERO_CRIMSON, mec="white", mew=0.4, label="Ours / Ours (log-nat-tilt) hits (b–d)"),
        Line2D([], [], marker="x", ls="none", ms=4.5, color=OCHRE_ADS, mew=0.9, label="GP50 queries (b)"),
        Line2D([], [], marker="^", ls="none", ms=4.5, color=WARN_CORAL, mec="white", mew=0.4, label=r"Naive $w\cdot\hat{p}$ hits (c)"),
        Line2D([], [], color=ACCENT_GOLD, lw=1.6, marker="*", ms=6.2, mec=INK, mew=0.45, label="Rendered 3D replay case (d)"),
        Line2D([], [], color="#94A3B8", lw=0.9, alpha=0.65, label="Candidate pool (c, d)"),
        Patch(facecolor="white", edgecolor="#CBD5E1", lw=0.6, label="Unobserved discrete cell (a–c)"),
    ]
    source_data = {
        "figure": "parameter_space_transfer_grid",
        "cut_in_case": {"ads": "Linear-MPC", "seed": 11, "ours_hits100": int(o_h100), "gp50_hits100": int(g_h100)},
        "cut_in_tilt_hits_21_100": len(t_hits),
        "cut_in_naive_hits_21_100": len(n_hits),
        "cut_in_unobserved_prior_cells": unobs_a,
        "mds2_6d_case": {
            "ads": "CBF-QP",
            "seed": 11,
            "tilt_hits_21_100": len(m_hits),
            "replay_case_index": int(replay_idx),
            "replay_paid_query": int(replay_q),
            "dimensions": 6,
        },
    }
    return save_manuscript_figure(
        fig,
        (ax_d,),
        "parameter_space_transfer_grid",
        source_data,
        handles,
        ncol=3,
        legend_y=0.012,
        legend_fontsize=6.7,
        columnspacing=0.90,
    )
