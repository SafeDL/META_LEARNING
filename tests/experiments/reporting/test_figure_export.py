import json

from PIL import Image

from experiments.plotting import export
from experiments.plotting.style import plt


def test_manuscript_export_uses_only_300_dpi_png(tmp_path, monkeypatch):
    figures = tmp_path / "figures"
    audits = tmp_path / "audits"
    monkeypatch.setattr(export, "FIGURES", figures)
    monkeypatch.setattr(export, "AUDITS", audits)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    calls = []
    savefig = fig.savefig

    def record(path, **options):
        calls.append((options["format"], options["dpi"]))
        return savefig(path, **options)

    monkeypatch.setattr(fig, "savefig", record)
    for i, ax in enumerate(axes):
        ax.plot([0, 1], [0, 1])
        export.panel_label(ax, i)
    path = export.finish(fig, axes, "comparison")

    assert calls == [("png", 300)]
    assert list(figures.iterdir()) == [path]
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.size == (2160, 900)
        assert all(round(dpi) == 300 for dpi in image.info["dpi"])
    audit = json.loads((audits / "comparison.json").read_text(encoding="utf-8"))
    assert audit["raster"] == {"dpi": 300, "size_px": [2160, 900]}
    assert audit["alignment"]["applicable"]
    assert audit["collision_audit"]["verdict"] == "PASS"
