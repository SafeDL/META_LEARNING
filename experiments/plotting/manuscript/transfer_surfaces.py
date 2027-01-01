"""Fig. 6. A single Cut-in case from historical records to evaluated active queries."""
from collections import defaultdict

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.plotting.manuscript import AUDITS_DIR
from experiments.plotting.manuscript.theme import (
    INK,
    ZERO_COLOR,
    apply_ieee_style,
    panel_header,
    save_manuscript_figure,
)
from experiments.plotting.style import WIDTH, plt
from experiments.storage import read_json, sha256_file

SOURCE = AUDITS_DIR / "linear_mpc_transfer_snapshots.json"
NAME = "parameter_space_transfer_grid"
TITLE = "Visualization of Historical Risk Transfer and Sequential Failure Discovery"
# Integer-valued observations sit strictly inside the bins, including the extreme values.
GAP = np.arange(4.5, 47, 3)
SPEED = np.arange(19.5, 36, 2)
RED, GRAY, BLUE, GOLD = "#B2142C", "#637084", "#114780", "#FFD346"
RISK = LinearSegmentedColormap.from_list("probability", [
    (0, "#EFF3F6"), (.08, "#FCE5D2"), (.22, "#F9BB91"), (.4, "#E9694F"),
    (.58, "#BE2D37"), (.8, "#841731"), (1, "#500F27"),
])
ORDER = LinearSegmentedColormap.from_list("test", ["#172862", "#045EAC", "#009997", "#79C75A", "#FFE24D"])
SEQUENCE = Normalize(21, 100)
# Project the three normalized axes into a panel in points. The same parallel
# projection applies to both stages, including the vertical scale of a single case.
ORIGIN = np.array([16, 23])
BASIS = np.array([[95, -14], [20, 43], [0, 56]])


def _project(u, v, p):
    return ORIGIN + np.stack(np.broadcast_arrays(u, v, p), axis=-1) @ BASIS


def _locate(pool, indices):
    x, y = (np.asarray(pool[key])[indices] for key in ("gap_m", "ego_speed_mps"))
    row = np.searchsorted(SPEED, y, side="right") - 1
    col = np.searchsorted(GAP, x, side="right") - 1
    return row, col


def _marker_speeds(pool, indices, heights):
    """Align each symbol with its exact gap and the exposed part of its speed bin."""
    row, col = _locate(pool, indices)
    # At constant page x, the higher front step masks part of the next step.
    depth = BASIS[1, 1] - BASIS[1, 0] * BASIS[0, 1] / BASIS[0, 0]
    front = np.where(row > 0, heights[row - 1, col], 0)
    covered = np.maximum(0, front - heights[row, col]) * BASIS[2, 1] / depth
    if np.any(covered >= 1 / len(heights)):
        raise ValueError("An annotated bin is hidden by the step in front")
    v = (row + .5) / len(heights) + covered / 2
    return SPEED[0] + v * np.ptp(SPEED)


def _grid(cases, values):
    """Ordinary empirical marginal mean, with no imputation or spatial smoothing."""
    xy = cases["ego_speed_mps"], cases["gap_m"]
    counts = np.histogram2d(*xy, bins=(SPEED, GAP))[0]
    sums = np.histogram2d(*xy, bins=(SPEED, GAP), weights=np.asarray(values, float))[0]
    if counts.sum() != len(values):
        raise ValueError("Projection excluded observations")
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return dict(counts=counts.astype(int).tolist(),
                mean=[[float(z) if n else None for z, n in zip(row, ns, strict=True)]
                      for row, ns in zip(means, counts, strict=True)])


def figure_data():
    data = read_json(SOURCE)
    if data["provenance"]["gp50"] != sha256_file(AUDITS_DIR / "linear_mpc_gp50_queries.json"):
        raise ValueError("GP50 source changed. Verify the replay again before plotting.")
    pool = data["pool"]
    ours, gp = (data["queries"][name] for name in ("ours", "gp50"))
    if len(pool["collision"]) != 2000 or len(ours) != 100 or ours[:20] != gp[:20]:
        raise ValueError("Unpaired pool or prefix")
    history = {k.removesuffix(" (Hist)"): _grid(v, v["collision"]) for k, v in data["history"].items()}
    predicted = {k: _grid(pool, v["probability"]) for k, v in data["snapshots"].items()}
    observed = _grid(pool, pool["collision"])
    both = sorted(set(ours[20:]) & set(gp[20:]))
    paired = {"Ours only": sorted(set(ours[20:]) - set(both)),
              "GP50 only": sorted(set(gp[20:]) - set(both)), "Both": both}
    y = np.asarray(pool["collision"])
    bins = dict(gap_edges_m=GAP.tolist(), speed_edges_mps=SPEED.tolist(),
                method="Equal weight per case, marginal over closing speed, lateral duration and side.",
                missing="White cells are empty. No interpolation.",
                positions=("a, d–f: Within-bin offsets only for exact projection ties. Target gaps remain exact. "
                           "In b and c, symbols keep the exact gap and shift only within their speed bin."))
    comparison = dict(ads=data["ads"], seed=data["seed"], pool_size=len(y), pool_hits=int(y.sum()),
                      ours_hits100=int(y[ours].sum()), gp50_hits100=int(y[gp].sum()),
                      prefix_hits=int(y[ours[:20]].sum()), test21=ours[20])
    stages = {}
    for start, end in ((20, 50), (50, 100)):
        indices = ours[start:end]
        gaps = np.array(pool["gap_m"])[indices]
        stages[str(end)] = dict(indices=indices, hits=int(y[indices].sum()),
                                gap_range_m=[int(gaps.min()), int(gaps.max())])
    highlights = {k: dict(pool_mean=float(np.mean(v["probability"])),
                          test21_probability=v["probability"][ours[20]],
                          branch_weights=dict(zip(data["branches"], v["weights"], strict=True)))
                  for k, v in data["snapshots"].items()}
    # A descriptive check at the registered budget, performed only after replay.
    top = np.argsort(-np.asarray(data["snapshots"]["0"]["probability"]), kind="stable")[:data["budget"]]
    comparison.update(prior_top_n=len(top), prior_top_collisions=int(y[top].sum()))
    info = dict(figure=NAME, title=TITLE, cut_in_case=comparison, projection=bins, history=history,
                predictions=predicted, truth=observed, stages=stages, highlights=highlights,
                active_selection=paired, active_hits={k: int(y[v].sum()) for k, v in paired.items()},
                gp50_panel="f", source=SOURCE.name, sha256=sha256_file(SOURCE),
                provenance=data["provenance"])
    info["relief"] = _relief_data(data, info)
    return data, info


def _relief_data(data, info):
    j = info["cut_in_case"]["test21"]
    row, col = _locate(data["pool"], j)
    stages = {}
    for key in ("0", "20"):
        grid = info["predictions"][key]
        z = np.asarray(grid["mean"], float)
        if not (np.isfinite(z).all() and z.min() >= 0 and z.max() <= 1):
            raise ValueError("The paired views require populated bins with valid probabilities")
        stages[key] = dict(bin_mean=grid["mean"][row][col],
                           star_probability=info["highlights"][key]["test21_probability"])
    # Register all 21 symbols once for the comparison. Only the retrospective
    # annotation uses this registration in b. All its heights come from stage 0.
    ids = data["queries"]["ours"][:21]
    speeds = _marker_speeds(data["pool"], ids, np.asarray(info["predictions"]["20"]["mean"]))
    return dict(
        panels=["b", "c"], projection="Orthographic", basis=BASIS.tolist(), probability_axis=[0, 1],
        height="Each horizontal face is the empirical mean prediction in one bin. No smoothing.",
        dots="First 20 observed outcomes at their bin heights in c.",
        star="The same individual case, identified retrospectively by query 21. Line ends at its bin mean.",
        case=j, gap_m=data["pool"]["gap_m"][j], ego_speed_mps=data["pool"]["ego_speed_mps"][j],
        bin_count=info["predictions"]["0"]["counts"][row][col], stages=stages,
        marker_cases=ids, marker_speed_mps=speeds.tolist(),
    )


def _positions(cases, indices, *, history=False):
    """Decongest exact ties without changing any bin or implying different initial gaps."""
    x = np.array(cases["gap_m"], float)[indices]
    y = np.array(cases["ego_speed_mps"], float)[indices]
    groups = defaultdict(list)
    for i, point in enumerate(zip(x, y, strict=True)):
        groups[point].append(i)
    for items in groups.values():
        n = len(items)
        if n == 1:
            continue
        if history and n >= 3:
            # Matched 500-case archives use the same two-by-two packing for ties.
            offsets = [(-.22, -.24), (.22, -.24), (-.22, .24), (.22, .24)]
            dx, dy = np.asarray(offsets[:n]).T
            x[items] += dx
            y[items] += dy
        else:
            radius = .24 if n == 2 else .325
            y[items] += np.linspace(-radius, radius, n)
    return x, y


def _field(ax, grid, bottom=True, compact=False):
    z = np.asarray(grid["mean"], dtype=float)
    ax.pcolormesh(GAP, SPEED, np.ma.masked_invalid(z), cmap=RISK, vmin=0, vmax=1,
                  edgecolors="white", linewidth=.24, antialiased=True, rasterized=True)
    ax.set_xlim(GAP[0], GAP[-1])
    ax.set_ylim(SPEED[0], SPEED[-1])
    ax.set_xticks([5, 15, 25, 35, 45] if bottom else [])
    ax.set_yticks([20, 27, 34] if compact else [20, 24, 28, 32, 34])
    ax.tick_params(labelsize=7.6, pad=2, length=2)
    for side, spine in ax.spines.items():
        spine.set_visible(True)
        spine.set_color("#657380" if side in ("left", "bottom") else "#B6C1CB")
        spine.set_linewidth(.5 if side in ("left", "bottom") else .35)


def _subtitle(ax, text):
    ax.annotate(text, (0, 1), xycoords="axes fraction", xytext=(0, 3.2),
                textcoords="offset points", va="bottom", fontsize=7.7, color=ZERO_COLOR)


def _history(ax, data, info):
    ax.set_axis_off()
    for i, (name, cases) in enumerate(data["history"].items()):
        title = name.removesuffix(" (Hist)")
        small = ax.inset_axes([0, .565 if i == 0 else 0, 1, .435], label=title)
        _field(small, info["history"][title], bottom=i == 1, compact=True)
        _subtitle(small, f'{title}     {sum(cases["collision"])} / {len(cases["collision"])} collisions')
        x, y = _positions(cases, np.arange(len(cases["collision"])), history=True)
        small.scatter(x, y, s=np.where(cases["collision"], 2.55, 1.85), c=np.where(cases["collision"], RED, GRAY),
                      linewidths=.19, edgecolors="white", zorder=3)


def _frame(ax):
    ax.set_axis_off()
    ax.set(xlim=(0, 144.6), ylim=(0, 106.2))

    def line(*xyz, color="#CFD7DF", lw=.37):
        ax.plot(*_project(*np.array(xyz).T).T, color=color, lw=lw, zorder=0, clip_on=False)

    def label(point, offset, text, **style):
        ax.text(*(point + offset), text, color=INK, va="center", fontsize=style.pop("fontsize", 7.6),
                ha=style.pop("ha", "center"), **style)

    for p in (0, .25, .5, .75, 1):
        point = _project(0, 0, p)
        label(point, (-3, 0), f"{p:.0%}", ha="right")
        line((-.018, 0, p), (0, 0, p), color=GRAY)
        if p <= .25:
            line((0, 0, p), (0, 1, p), (1, 1, p))
    line((0, 0, 1), (0, 0, 0), (1, 0, 0), (1, 1, 0), color=GRAY, lw=.55)
    line((0, 1, 0), (0, 1, .25))
    line((1, 1, 0), (1, 1, .25))
    for g in (5, 15, 25, 35, 45):
        u = (g - GAP[0]) / np.ptp(GAP)
        line((u, 0, 0), (u, -.04, 0), color=GRAY)
        label(_project(u, 0, 0), (-3.4, -6.7), str(g))
    for s in (20, 27, 34):
        v = (s - SPEED[0]) / np.ptp(SPEED)
        line((1, v, 0), (1.018, v, 0), color=GRAY)
        label(_project(1, v, 0), (4.5, -.8), str(s), ha="left")
    label(_project(.5, 0, 0), (-3, -17.4), r"$g_0$ (m)", fontsize=8, rotation=-9)
    label(_project(1, .5, 0), (25, -2), r"$v_{\mathrm{ego}}$ (m/s)", fontsize=8, rotation=90)


def _surface(ax, z):
    """Draw far to near, with a top face at the exact bin height and two visible walls."""
    rows, cols = z.shape
    faces, colors = [], []
    for r in reversed(range(rows)):
        for c in range(cols):
            lo, hi = c / cols, (c + 1) / cols
            front, back = r / rows, (r + 1) / rows
            h = z[r, c]
            a, b, d, e = _project([lo, hi, hi, lo], [front, front, back, back], h)
            rgb = np.array(RISK(h)[:3])
            near = z[r - 1, c] if r else 0
            right = z[r, c + 1] if c + 1 < cols else 0
            if near < h:
                faces.append([a, b, _project(hi, front, near), _project(lo, front, near)])
                colors.append(rgb * .88 if r else .48 * rgb + .5)
            if right < h:
                faces.append([b, d, _project(hi, back, right), _project(hi, front, right)])
                colors.append(rgb * .74 if c + 1 < cols else .54 * rgb + .38)
            faces.append([a, b, d, e])
            colors.append(rgb)
    ax.add_collection(PolyCollection(faces, facecolors=colors, edgecolors="white", linewidths=.25))


def _probability(ax, n, data, info):
    grid = info["predictions"][str(n)]
    z = np.asarray(grid["mean"])
    stage = info["relief"]["stages"][str(n)]
    mean = info["highlights"][str(n)]["pool_mean"]
    _subtitle(ax, f'Pool mean  {mean:.1%}     Bin mean  {stage["bin_mean"]:.1%} (n = {info["relief"]["bin_count"]})')
    _frame(ax)
    _surface(ax, z)
    pool = data["pool"]
    ids = info["relief"]["marker_cases"]
    gaps = np.asarray(pool["gap_m"])[ids]
    speeds = np.asarray(info["relief"]["marker_speed_mps"])
    us, vs = (gaps - GAP[0]) / np.ptp(GAP), (speeds - SPEED[0]) / np.ptp(SPEED)
    if n:
        row, col = _locate(pool, ids[:n])
        hits = np.asarray(pool["collision"])[ids[:n]]
        xy = _project(us[:n], vs[:n], z[row, col])
        ax.scatter(*xy.T, s=np.where(hits, 26, 10.5), c=np.where(hits, RED, GRAY),
                   edgecolors="white", linewidths=.55, zorder=3)

    u, v = us[-1], vs[-1]
    base, star = _project(u, v, [stage["bin_mean"], stage["star_probability"]])
    ax.plot(*np.array([base, star]).T, color=INK, ls=(0, (2, 1.3)), lw=.75, zorder=4)
    ax.scatter(*base, s=13, color="white", edgecolors=INK, linewidths=.55, zorder=5)
    # Carry the probability back to the vertical scale along both physical axes.
    guide = _project([0, 0, u], [0, v, v], stage["star_probability"])
    ax.plot(*guide.T, lw=.55, color=GRAY, ls=(0, (2.6, 1.7)), zorder=2)
    ax.scatter(*guide[0], s=4, color=INK, zorder=3)
    ax.scatter(*star, s=91, marker="*", c=GOLD, edgecolors=INK, linewidths=.65, zorder=5)
    ax.text(*(star + [7.5, 1.2]), f'Test 21    {stage["star_probability"]:.1%}',
            fontsize=8.55, va="center", color=INK, fontweight="bold")


def _search(ax, start, end, data, info):
    _field(ax, info["predictions"][str(end)])
    step = info["stages"][str(end)]
    _subtitle(ax, f'Posterior at {end}      {step["hits"]} / {end - start} collisions')
    ix = step["indices"]
    x, y = _positions(data["pool"], ix)
    hits = np.asarray(data["pool"]["collision"])[ix]
    colors = ORDER(SEQUENCE(np.arange(start + 1, end + 1)))
    for active, mark, size in ((hits, "o", 8.3), (~hits, "X", 14)):
        ax.scatter(x[active], y[active], marker=mark, s=size, c=colors[active],
                   edgecolors="white" if mark == "o" else INK, linewidths=.4, zorder=3)
    labels = {21: (15, 34.5), 50: (15, 22.5)} if end == 50 else {90: (21, 30.5), 100: (21, 25.0)}
    for t, loc in labels.items():
        j = t - start - 1
        ax.annotate(str(t), xy=(x[j], y[j]), xytext=loc, color=INK, fontsize=8.15, fontweight="bold", ha="center",
                    va="center", arrowprops=dict(arrowstyle="-", shrinkA=1.3, shrinkB=2.2,
                                                 lw=.58, color=INK), zorder=4)


PAIR_STYLE = {"Ours only": ("o", BLUE), "GP50 only": ("^", "#006D61"), "Both": ("D", "#53264F")}


def _truth(ax, data, info):
    _field(ax, info["truth"])
    case = info["cut_in_case"]
    _subtitle(ax, f'Hits at 100      Ours  {case["ours_hits100"]}      GP50  {case["gp50_hits100"]}')
    pairs = info["active_selection"]
    indices = sorted(i for group in pairs.values() for i in group)
    x, y = _positions(data["pool"], indices)
    close = np.min(np.abs(y[:, None] - y) + 10 * (x[:, None] != x) + 10 * np.eye(len(x)), axis=1)
    for name, (mark, color) in PAIR_STYLE.items():
        mask = np.isin(indices, pairs[name])
        # Diamond markers span sqrt(2) times the nominal diameter. Keep ties legible.
        diameter = np.minimum(2.62, close[mask] * 6.6 - .34)
        area = diameter ** 2 / (2 if mark == "D" else 1)
        ax.scatter(x[mask], y[mask], s=area, marker=mark, c=color,
                   edgecolors="white", linewidths=.32)

    # This part of the map contains only zero-frequency bins, with no queried points.
    panel = np.asarray(info["truth"]["mean"])
    assert np.all(panel[3:, 6:] == 0) and x.max() < GAP[6]
    ax.text(34.5, 33.6, "Hits in tests 21–100", ha="center", va="center", fontsize=7.7, weight="bold")
    for i, (name, (_, color)) in enumerate(PAIR_STYLE.items()):
        n = len(pairs[name])
        y_text = 31.7 - 1.96*i
        ax.text(24.9, y_text, name, ha="left", va="center", fontsize=7.75, color=color)
        ax.text(44.1, y_text, f'{info["active_hits"][name]} / {n}', fontsize=8.6,
                ha="right", va="center", weight="bold", color=color)


def _keys(fig):
    def symbol(label, marker, color, edge="white", size=4.8):
        return Line2D([], [], ls="none", marker=marker, ms=size, mfc=color, mew=.48, mec=edge, label=label)

    groups = [
        (.191, [symbol("Collision", "o", RED), symbol("No collision", "o", GRAY),
               symbol("Test 21", "*", GOLD, INK, 7), symbol("Bin mean", "o", "white", INK, 4.1)]),
        (.535, [symbol("Collision", "o", BLUE), symbol("No collision", "X", BLUE, INK)]),
        (.833, [symbol(name, m, color)
                for name, (m, color) in PAIR_STYLE.items()]),
    ]
    subtitles = ["a–c    Observations and predictions", "d, e    Active test outcomes",
                 "f    Selected cases in tests 21–100"]
    for (center, handles), subtitle in zip(groups, subtitles, strict=True):
        fig.text(center, .166, subtitle, ha="center", va="center",
                 fontsize=7.8, fontweight="bold", color=INK)
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(center, .135),
                   ncol=len(handles), frameon=False, columnspacing=.52, handletextpad=.25,
                   fontsize=7.62, handlelength=.9)
    for left, width, label, cm, limits, ticks in [
        (.066, .45, "Collision frequency (a, f) or predicted probability (b–e)",
         RISK, (0, 1), np.linspace(0, 1, 6)),
        (.657, .316, "Active test number (d, e)", ORDER, (21, 100), [21, 40, 60, 80, 100])
    ]:
        ax = fig.add_axes([left, .053, width, .021], label=label)
        ax.imshow(np.linspace(0, 1, 256)[None, :], extent=(*limits, 0, 1), cmap=cm, aspect="auto")
        ax.set_yticks([])
        ax.set_xticks(ticks, [f"{v:.0%}" for v in ticks] if cm is RISK else ticks)
        ax.tick_params(length=2, pad=1.6, labelsize=7.6)
        ax.set_title(label, fontsize=7.75, pad=3)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.legend(handles=[Patch(facecolor="white", edgecolor="#9DA7B2", lw=.55, label="Empty bin")],
               loc="center", bbox_to_anchor=(.582, .065), handlelength=1, frameon=False,
               handletextpad=.4, fontsize=7.6)


def draw_parameter_space_transfer_grid():
    """Show the two model surfaces alongside the historical and active query maps."""
    apply_ieee_style(printed_width_mm=170)
    data, info = figure_data()
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 5.35), dpi=300)
    fig.subplots_adjust(left=.066, right=.982, top=.92, bottom=.257, wspace=.142, hspace=.405)
    a, b, c, d, e, f = axes.flat
    titles = ["Historical collisions", "Before target testing", "After 20 random tests",
              "Active tests 21–50", "Active tests 51–100",
              f'Truth  ·  base rate {info["cut_in_case"]["pool_hits"]/info["cut_in_case"]["pool_size"]:.2%} ({info["cut_in_case"]["pool_hits"]}/{info["cut_in_case"]["pool_size"]:,})']
    for i, ax in enumerate(axes.flat):
        ax.set_label(chr(97 + i))
        panel_header(ax, i, titles[i], dy=15.4)
    _history(a, data, info)
    _probability(b, 0, data, info)
    _probability(c, 20, data, info)
    _search(d, 20, 50, data, info)
    _search(e, 50, 100, data, info)
    _truth(f, data, info)
    for ax in (a, d):
        ax.text(-.153, .5, r"Ego speed, $v_{\mathrm{ego}}$ (m/s)", ha="center", va="center",
                fontsize=8.2, rotation=90, transform=ax.transAxes)
    for ax in (d, e, f):
        ax.set_xlabel(r"Initial gap, $g_0$ (m)", labelpad=2.5)
    _keys(fig)
    return save_manuscript_figure(fig, list(axes.flat), info["figure"], info)


if __name__ == "__main__":
    print(draw_parameter_space_transfer_grid()[0])
