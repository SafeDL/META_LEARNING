import json

import pytest
from PIL import Image

from experiments.plotting.manuscript import theme
from experiments.plotting.style import plt


def test_count_labels_round_half_up_after_aggregation():
    assert theme.format_count(80.625) == "80.63"
    assert theme.format_count(1234.5) == "1,234.50"
    assert theme.format_count(0.125, signed=True) == "+0.13"
    assert theme.format_count(-0.125, signed=True) == "−0.13"
    assert theme.format_count(0, signed=True) == "0.00"


@pytest.mark.parametrize("supplement", [False, True])
@plt.rc_context()
def test_manuscript_export_uses_only_300_dpi_png(tmp_path, monkeypatch, supplement):
    main = tmp_path / "manuscript"
    extra = tmp_path / "supplementary"
    audits = tmp_path / "audits"
    monkeypatch.setattr(theme, "FIGURES_DIR", main)
    monkeypatch.setattr(theme, "SUPPLEMENT_DIR", extra)
    monkeypatch.setattr(theme, "AUDITS_DIR", audits)
    theme.apply_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    calls = []
    savefig = fig.savefig

    def record(path, **options):
        calls.append((options["format"], options["dpi"]))
        return savefig(path, **options)

    monkeypatch.setattr(fig, "savefig", record)
    for i, ax in enumerate(axes):
        ax.plot([0, 1], [0, 1])
        theme.panel_header(ax, i, f"Panel {i + 1}")
    data = {"values": [0, 1]}
    path, audit = theme.save_manuscript_figure(fig, axes, "comparison", data, supplement=supplement)

    assert calls == [("png", 300)]
    figures, unused = (extra, main) if supplement else (main, extra)
    assert path == figures / "comparison.png"
    assert not unused.exists()
    assert list(figures.iterdir()) == [path]
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.size == (2160, 900)
        assert all(round(dpi) == 300 for dpi in image.info["dpi"])
    assert json.loads((audits / "comparison_data.json").read_text(encoding="utf-8")) == data
    assert json.loads((audits / "comparison.json").read_text(encoding="utf-8")) == audit
    assert audit["raster"] == {"dpi": 300, "size_px": [2160, 900]}
    assert audit["alignment"]["applicable"]
    assert audit["collision_audit"]["verdict"] == "PASS"
