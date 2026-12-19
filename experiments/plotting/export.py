"""Draw, check, and publish manuscript figures as 300 dpi PNGs."""

from itertools import combinations
from string import ascii_lowercase

from matplotlib.text import Text
from matplotlib.transforms import Bbox
from PIL import Image

from experiments.plotting import PNG_DPI
from experiments.plotting.style import plt
from experiments.protocol import ROOT
from experiments.storage import write_json

FIGURES = ROOT / "figures/manuscript"
AUDITS = ROOT / "results/unified_ablation/manuscript_evidence/figure_audits"


def panel_label(ax, index, label=None, *, y=1.045):
    ax.text(0, y, ascii_lowercase[index], transform=ax.transAxes,
            ha="left", va="bottom", fontweight="bold", fontsize=8.5)
    if label:
        ax.annotate(label, (0, y), xycoords="axes fraction", xytext=(10, 0),
                    textcoords="offset points", va="bottom", fontsize=7.5)


def check_alignment(axes, pixels_per_point):
    panels = [(ax.get_subplotspec(), ax.bbox) for ax in axes]
    comparisons = 0
    for (grid_a, box_a), (grid_b, box_b) in combinations(panels, 2):
        if grid_a is None or grid_b is None or grid_a.get_gridspec() is not grid_b.get_gridspec():
            continue
        for span, first, last in (("rowspan", "y1", "y0"), ("colspan", "x0", "x1")):
            a, b = getattr(grid_a, span), getattr(grid_b, span)
            for boundary, edge in (("start", first), ("stop", last)):
                if getattr(a, boundary) == getattr(b, boundary):
                    comparisons += 1
                    if abs(getattr(box_a, edge) - getattr(box_b, edge)) > 1.5 * pixels_per_point:
                        raise ValueError(f"Misaligned panel edges in {span}: {a} and {b}")
    return {"applicable": comparisons > 0, "verdict": "PASS", "compared_edges": comparisons}


def visible_text(fig):
    yield from fig.texts
    legends = list(fig.legends)
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        yield from ax.texts
        yield ax.title
        if ax.get_legend() is not None:
            legends.append(ax.get_legend())
        if not ax.axison:
            continue
        for axis in (ax.xaxis, ax.yaxis):
            if not axis.get_visible():
                continue
            yield axis.label
            yield axis.get_offset_text()
            lo, hi = sorted(axis.get_view_interval())
            for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()):
                if lo - 1e-9 <= tick.get_loc() <= hi + 1e-9:
                    yield tick.label1
                    yield tick.label2
    for legend in legends:
        if legend.get_visible():
            yield legend.get_title()
            yield from legend.get_texts()


def check_text(fig, renderer, pixels_per_point):
    bounds = []
    sizes = []
    padding = 1.5 * pixels_per_point
    for artist in visible_text(fig):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        label = artist.get_text()
        sizes.append(artist.get_fontsize())
        if sizes[-1] < 5:
            raise ValueError(f"Figure text below 5 pt: {label}")
        # Annotation extents include arrows, while this check measures the label itself.
        box = Text.get_window_extent(artist, renderer)
        if (box.x0 < -padding or box.y0 < -padding
                or box.x1 > fig.bbox.width + padding or box.y1 > fig.bbox.height + padding):
            raise ValueError(f"Figure text outside the canvas: {label}")
        bounds.append((label, box))
    for (left, a), (right, b) in combinations(bounds, 2):
        overlap = Bbox.intersection(a, b)
        if overlap is None:
            continue
        if (overlap.width > padding and overlap.height > padding
                and overlap.width * overlap.height > .2 * min(a.width * a.height, b.width * b.height)):
            raise ValueError(f"Overlapping figure labels: {left!r} and {right!r}")
    return {"verdict": "PASS", "check": "Agg text size, clipping and overlap",
            "text_labels": len(bounds), "minimum_font_pt": min(sizes, default=None)}


def finish(fig, axes, name, handles=(), *, ncol=None, figures=None, audits=None):
    if handles:
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
                   ncol=ncol or len(handles), frameon=False, handlelength=2.25,
                   columnspacing=1.35, borderaxespad=0)
    figures = FIGURES if figures is None else figures
    audits = AUDITS if audits is None else audits
    figures.mkdir(parents=True, exist_ok=True)
    path = figures / f"{name}.png"
    temporary = path.with_suffix(".tmp")
    try:
        fig.set_dpi(PNG_DPI)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        pixels_per_point = renderer.points_to_pixels(1)
        try:
            alignment = check_alignment(axes, pixels_per_point)
            collision = check_text(fig, renderer, pixels_per_point)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        fig.savefig(temporary, format="png", dpi=PNG_DPI)
        with Image.open(temporary) as image:
            if image.format != "PNG" or any(abs(dpi - PNG_DPI) > .1 for dpi in image.info["dpi"]):
                raise ValueError(f"Wrong PNG resolution for {name}")
            raster = {"dpi": PNG_DPI, "size_px": list(image.size)}
        temporary.replace(path)
        write_json(audits / f"{name}.json", {"alignment": alignment, "collision_audit": collision,
                                           "raster": raster, "export_contract": f"{PNG_DPI} dpi PNG"})
        return path
    finally:
        temporary.unlink(missing_ok=True)
        plt.close(fig)
