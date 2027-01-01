"""Contract checks for the active IEEE top-journal manuscript figures, GIF suite, and code READMEs."""

from __future__ import annotations

import json

from PIL import Image

from experiments.plotting.manuscript import AUDITS_DIR, FIGURES_DIR, SUPPLEMENT_DIR
from experiments.plotting.manuscript.theme import _find_forbidden_hits
from experiments.protocol import ROOT

MANUSCRIPT_FIGURES = (
    "framework_overview",
    "closed_loop_evaluation_tasks",
    "discovery_and_efficiency",
    "parameter_space_transfer_grid",
    "cross_platform_regression",
    "ablations_and_contest",
    "acquisition_tradeoff",
    "dilution_and_mismatch",
    "naturalistic_datasets_and_results",
    "naturalistic_exposure",
    "robustness_and_highdim",
)
AUDITED_FIGURES = MANUSCRIPT_FIGURES + ("distribution_and_radar_profiles",)
SUPPLEMENTS = ("case_discovery", "feedback_transfer", "naturalistic_simulator_executions")
EXPECTED_MANUSCRIPT_PNGS = {f"{n}.png" for n in AUDITED_FIGURES}
EXPECTED_SHOWCASE_GIFS = {
    "ramp_merge/COptiDICE.gif",
    "unsignalized_intersection/CBF-QP.gif",
    "highway_weaving/CBF-QP.gif",
    "unprotected_left_turn/Frenet-Lattice.gif",
    "multi_lane_roundabout/COptiDICE.gif",
}
EXPECTED_TASK_GIF_COUNTS = {
    "ramp_merge": 5,
    "unsignalized_intersection": 8,
    "highway_weaving": 5,
    "unprotected_left_turn": 8,
}


def test_manuscript_batch_order():
    from experiments.plotting.manuscript.__main__ import BUILDERS

    # The two author diagrams and the native 3D plate have separate sources.
    assert tuple(name for name, _ in BUILDERS) == MANUSCRIPT_FIGURES + SUPPLEMENTS[:2]


def test_method_artwork_is_lossless_and_distinct():
    """Preserve the two author-supplied diagrams without a Word dependency in CI."""
    from experiments.storage import sha256_file

    originals = {
        "shared_risk_representation": ((4228, 2708), "e71406de3513798a66e20e07a911dbeaec809b950ae573dc1c0c950034299603"),
        "binary_feedback_loop": ((2100, 3886), "83c809d03b98738ab23f641615646b6fa12deab881721996928dc24dfe96c922"),
    }
    sources = FIGURES_DIR.parent / "methods"
    for name, (size, digest) in originals.items():
        path = sources / f"{name}.png"
        assert sha256_file(path) == digest
        with Image.open(path) as image:
            assert image.format == "PNG" and image.size == size
            assert all(abs(dpi - 600) < .1 for dpi in image.info["dpi"])
    for ext in ("*.png", "*.gif"):
        items = list(FIGURES_DIR.parent.rglob(ext))
        assert len(items) == len({sha256_file(p) for p in items})


def test_manuscript_ieee_figures_contract() -> None:
    """Verify the active PNGs, 300 dpi, >=6 pt readable fonts, PASS audits, zero PDFs, and indexed showcase GIFs."""
    assert not (ROOT / "figures/low_rate").exists(), "Legacy figures/low_rate/ should be removed"
    assert not (FIGURES_DIR / "benchmark_gain_matrix.png").exists(), "Forbidden matrix figure must not exist"
    assert list(FIGURES_DIR.glob("*.pdf")) == []
    assert list(FIGURES_DIR.glob("*.svg")) == []
    assert not [p for p in AUDITS_DIR.rglob("*") if p.suffix.lower() in {".png", ".gif", ".pdf", ".svg"}]

    actual_pngs = {p.name for p in FIGURES_DIR.glob("*.png")}
    assert actual_pngs == EXPECTED_MANUSCRIPT_PNGS, f"Unexpected PNG roster: {sorted(actual_pngs)}"

    assert {p.name for p in SUPPLEMENT_DIR.iterdir()} == {f"{n}.png" for n in SUPPLEMENTS}
    sources = {p.stem.removesuffix("_data") for p in AUDITS_DIR.glob("*_data.json")}
    assert sources == set(AUDITED_FIGURES + SUPPLEMENTS)

    gif_dir = ROOT / "figures/scene_replays/metadrive"
    assert not list(gif_dir.glob("*.gif"))
    assert all(p.is_dir() for p in gif_dir.iterdir())

    total_task_gifs = 0
    for folder, expected_count in EXPECTED_TASK_GIF_COUNTS.items():
        sub_gifs = sorted((gif_dir / folder).glob("*.gif"))
        assert len(sub_gifs) == expected_count, f"{folder}: expected {expected_count} GIFs, got {len(sub_gifs)}"
        for gp in sub_gifs:
            assert gp.stat().st_size > 10_000, f"Suspiciously small GIF: {gp}"
            assert _find_forbidden_hits(f"{folder}/{gp.name}") == []
        total_task_gifs += len(sub_gifs)
    assert total_task_gifs == 26

    catalog_path = AUDITS_DIR / "metadrive_replay_catalog.json"
    assert catalog_path.exists(), f"Missing catalog: {catalog_path}"
    raw_catalog = catalog_path.read_text(encoding="utf-8")
    assert _find_forbidden_hits(raw_catalog) == []
    catalog = json.loads(raw_catalog)
    assert catalog["total_task_gifs"] == 26
    assert len(catalog["tasks"]) == 26
    assert set(catalog["showcase_gifs"]) == EXPECTED_SHOWCASE_GIFS
    assert all((gif_dir / path).is_file() for path in EXPECTED_SHOWCASE_GIFS)
    assert catalog["roundabout_screening_showcase"]["gif"] == "multi_lane_roundabout/COptiDICE.gif"
    assert len(list(gif_dir.rglob("*.gif"))) == 26 + 1 + 6
    for entry in catalog["tasks"]:
        assert (gif_dir / entry["gif"]).exists(), f"Missing task GIF listed in catalog: {entry['gif']}"

    for name in AUDITED_FIGURES + SUPPLEMENTS:
        png_path = (SUPPLEMENT_DIR if name in SUPPLEMENTS else FIGURES_DIR) / f"{name}.png"
        audit_path = AUDITS_DIR / f"{name}.json"
        data_path = AUDITS_DIR / f"{name}_data.json"
        assert png_path.exists(), f"Missing PNG: {png_path}"
        assert audit_path.exists(), f"Missing audit JSON: {audit_path}"
        assert data_path.exists(), f"Missing source data JSON: {data_path}"

        with Image.open(png_path) as image:
            assert image.format == "PNG"
            assert image.size[0] == 2160, f"Unexpected width for {name}: {image.size}"
            assert all(abs(dpi - 300) <= 0.1 for dpi in image.info["dpi"])

        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        assert audit["export_contract"] == "300 dpi PNG"
        assert audit["alignment"]["verdict"] == "PASS"
        assert audit["collision_audit"]["verdict"] == "PASS"
        assert audit["collision_audit"]["minimum_font_pt"] >= 6.0, f"{name} min font < 6.0 pt"

        raw_data = data_path.read_text(encoding="utf-8")
        assert json.loads(raw_data)["figure"] == name
        hits = _find_forbidden_hits(raw_data)
        assert hits == [], f"Forbidden tokens in {data_path.name}: {hits}"


def test_closed_loop_task_sparsity() -> None:
    """One point per admitted task, with independent native and five-seed checks."""
    from experiments.plotting.manuscript.evaluation_tasks import evaluation_tasks

    data = json.loads((AUDITS_DIR / "closed_loop_evaluation_tasks_data.json").read_text("utf-8"))
    tasks = data["tasks"]
    assert tasks == evaluation_tasks()
    assert len({(t["platform"], t["scene"], t["ads"]) for t in tasks}) == len(tasks) == 74
    assert data["seeds_checked"] == [11, 23, 37, 53, 71]
    assert data["budget_sparse_count"] == sum(t["budget_sparse"] for t in tasks) == 43
    for platform, n, sparse, pool, budget in [("HighwayEnv", 48, 17, 2000, 200), ("MetaDrive", 26, 26, 1200, 180)]:
        group = [t for t in tasks if t["platform"] == platform]
        assert len(group) == n and sum(t["budget_sparse"] for t in group) == sparse
        for t in group:
            assert (t["pool_size"], t["T"]) == (pool, budget)
            assert t["ratio"] == t["C_tot"] / budget
            assert t["budget_sparse"] == (1 <= t["C_tot"] < budget)
    cut_in = {t["ads"]: t["C_tot"] for t in tasks if t["scene"] == "Cut-in"}
    assert (cut_in["Linear-MPC"], cut_in["DQN"]) == (149, 1939)
    case = data["highway"]["cases"][1]
    assert (case["ads"], case["case_index"], case["collision_time_s"]) == ("Linear-MPC", 1434, .95)
    assert case["initial_conditions"] == dict(gap_m=8, closing_speed_mps=12, lateral_duration_s=1)


def test_closed_loop_preserves_native_views() -> None:
    """Both original views of each MetaDrive collision must be placed without resampling."""
    import numpy as np

    data = json.loads((AUDITS_DIR / "closed_loop_evaluation_tasks_data.json").read_text("utf-8"))
    cases = data["metadrive"]["cases"]
    from experiments.storage import sha256_file

    source = AUDITS_DIR / data["metadrive"]["views"]
    assert sha256_file(source) == data["metadrive"]["sha256"]
    catalog = json.loads((AUDITS_DIR / "metadrive_replay_catalog.json").read_text("utf-8"))
    with np.load(source) as frames, Image.open(FIGURES_DIR / "closed_loop_evaluation_tasks.png") as fig:
        assert set(frames.files) == {case["view_key"] for case in cases}
        for col, case in enumerate(cases):
            assert {k: v for k, v in case.items() if k != "view_key"} in catalog["tasks"]
            key = f"{case['gif'].removesuffix('.gif')}_{case['case_index']}"
            assert frames[key].shape == (2, 295, 488, 4)
            for row, native in enumerate(frames[key]):
                left, top = 44 + 528 * col, 810 + 305 * row
                placed = fig.crop((left, top, left + 488, top + 295))
                np.testing.assert_array_equal(native, np.asarray(placed))


def test_case_discovery_uses_actual_hits_and_native_cases():
    from experiments.plotting.manuscript.case_discovery import case_data

    saved = json.loads((AUDITS_DIR / "case_discovery_data.json").read_text("utf-8"))
    assert saved == case_data()
    cases = saved["cases"]
    assert [c["paid_query"] for c in cases] == [21, 21, 21, 21, 98, 76, 61, 99]
    assert [c["hits100"]["manifold"] - c["hits100"]["hyperbo"] for c in cases] == [0, 4, 0, 1, -11, 10, -15, 17]
    for case in cases:
        k = case["paid_query"]
        assert case["hits"]["manifold"][k] - case["hits"]["manifold"][k - 1] == 1
        for arm, counts in case["hits"].items():
            assert counts[0] == 0 and counts[100] == case["hits100"][arm]
            assert counts[:21] == case["hits"]["manifold"][:21]
            assert all(b - a in (0, 1) for a, b in zip(counts, counts[1:]))
            assert counts[-1] <= case["C_tot"]


def test_feedback_comparison_uses_fixed_matched_holdouts_and_ads_means():
    import numpy as np

    from experiments.plotting.manuscript.feedback_transfer import feedback_data
    from experiments.storage import read_json

    data = read_json(AUDITS_DIR / "feedback_transfer_data.json")
    assert feedback_data() == data
    source = read_json(AUDITS_DIR / data["source"])
    assert len(source["models"]) == 8 and source["new_physical_calls"] == 0
    assert len(source["rows"]) == 370
    assert max(r["max_error"] for r in source["rows"]) < 1e-12
    for row in source["rows"]:
        assert row["holdout"] == {"HighwayEnv": 1800, "MetaDrive": 1100}[row["platform"]]
        assert 0 <= row["expected_random_top20"] <= 20
    group = data["all_tasks"]
    assert group["initial"]["gain_tie_loss"] == [70, 0, 4]
    assert group["prediction"]["gain_tie_loss"] == [74, 0, 0]
    assert group["ranking"]["gain_tie_loss"] == [32, 32, 10]
    assert data["ceiling"] == 32
    np.testing.assert_allclose(group["initial"]["means"], [4.2475, 14.295], rtol=0, atol=1e-12)
    np.testing.assert_allclose(group["ranking"]["means"], [14.295, 16.2525], rtol=0, atol=1e-12)
    ref = read_json(AUDITS_DIR / "ablations_and_contest_data.json")
    for cohort, n, ads in (("all_tasks", "74", 20), ("sparse_tasks", "43", 17)):
        ranked = data[cohort]["ranking"]
        assert ranked["change"]["n_ads"] == ads
        np.testing.assert_allclose(ranked["means"][1], ref["top20"][n]["manifold"], rtol=0, atol=1e-12)
    assert data["sparse_tasks"]["initial"]["gain_tie_loss"] == [43, 0, 0]


def test_unclipped_task_means_match_the_retained_nll_figure():
    import numpy as np

    from experiments.storage import read_json

    raw = read_json(AUDITS_DIR / "feedback_evidence.json")["nll_at_20_by_task"]
    figure = read_json(AUDITS_DIR / "distribution_and_radar_profiles_data.json")
    assert len({(t["ads"], t["scene"]) for t in raw}) == len(raw) == 74
    over = {}
    for arm, median in figure["panel_a_nll_medians"].items():
        sample = np.array([t["nll"][arm] for t in raw])
        assert round(float(np.median(sample)), 5) == median
        over[arm] = int((sample > .86).sum())
    assert sum(over.values()) == 59
    assert {k: n for k, n in over.items() if n} == dict(hyperbo=2, rgpe_mean=32, strict=1, huang_bo_rf=24)


def test_transfer_grid_gp50_points_match_the_published_case() -> None:
    points = json.loads((AUDITS_DIR / "linear_mpc_gp50_queries.json").read_text(encoding="utf-8"))
    data = json.loads((AUDITS_DIR / "parameter_space_transfer_grid_data.json").read_text(encoding="utf-8"))
    case = data["cut_in_case"]
    # Keep the archived replay's original panel metadata, although the comparison has moved.
    assert points["figure"] == data["figure"] and points["panel"] == "b" and data["gp50_panel"] == "f"
    assert points["ads"] == case["ads"] and points["seed"] == case["seed"]
    indices = points["indices"]
    assert len(indices) == len(set(indices)) == points["paid_queries"] == 100
    assert min(indices) >= 0 and max(indices) < 2000
    assert points["physical_calls"] == 0
    evidence = json.loads((AUDITS_DIR / data["source"]).read_text(encoding="utf-8"))
    assert evidence["queries"]["gp50"] == indices
    ours = evidence["queries"]["ours"]
    assert ours[:20] == indices[:20] and ours[20] == case["test21"] == 1434
    a, b = set(ours[20:]), set(indices[20:])
    truth = evidence["pool"]["collision"]
    assert case["prefix_hits"] == sum(truth[i] for i in ours[:20]) == 1
    assert case["ours_hits100"] == sum(truth[i] for i in ours) == 78
    assert case["gp50_hits100"] == sum(truth[i] for i in indices) == 50
    assert data["active_selection"] == {
        "Ours only": sorted(a - b), "GP50 only": sorted(b - a), "Both": sorted(a & b),
    }
    assert data["active_hits"] == {k: sum(truth[i] for i in v) for k, v in data["active_selection"].items()}
    assert data["active_hits"] == {"Ours only": 42, "GP50 only": 14, "Both": 35}
    for start, end, hits in [(20, 50, 30), (50, 100, 47)]:
        assert data["stages"][str(end)]["indices"] == ours[start:end]
        assert data["stages"][str(end)]["hits"] == sum(truth[i] for i in ours[start:end]) == hits


def test_transfer_snapshots_match_prequery_probabilities() -> None:
    import numpy as np

    from experiments.storage import read_json, sha256_file

    data = read_json(AUDITS_DIR / "parameter_space_transfer_grid_data.json")
    path = AUDITS_DIR / data["source"]
    assert data["sha256"] == sha256_file(path)
    evidence = read_json(path)
    meta = evidence["provenance"]
    assert meta["replayed_queries"] == 100 and meta["physical_calls"] == 0
    assert max(meta["max_abs_errors"].values()) < 1e-12
    receipt = AUDITS_DIR.parent / "paid/A/cut_in_onset/target_linear_mpc/11/result.json.gz"
    assert meta["receipt"] == sha256_file(receipt)
    result = read_json(receipt)["result"]
    assert evidence["queries"]["ours"] == result["selected_indices"][:100]
    assert list(evidence["snapshots"]) == ["0", "20", "50", "100"]
    for key, snap in evidence["snapshots"].items():
        q = result["queries"][int(key)]
        prob = np.asarray(snap["probability"])
        assert prob.shape == (2000,) and np.all((0 <= prob) & (prob <= 1))
        np.testing.assert_allclose(snap["weights"], q["weights"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(prob[q["index"]], q["probability"], rtol=0, atol=1e-12)
    archived = result["snapshot"]
    assert meta["checked_snapshot_size"] == len(archived["indices"]) == 1980
    np.testing.assert_allclose(np.asarray(evidence["snapshots"]["20"]["probability"])[archived["indices"]],
                               archived["probabilities"], rtol=0, atol=1e-12)
    top = np.argsort(-np.asarray(evidence["snapshots"]["0"]["probability"]))[:200]
    assert sum(evidence["pool"]["collision"][i] for i in top) == data["cut_in_case"]["prior_top_collisions"] == 138


def test_transfer_projection_uses_matched_bins_without_smoothing() -> None:
    import numpy as np

    from experiments.plotting.manuscript.transfer_surfaces import _positions
    from experiments.storage import read_json

    data = read_json(AUDITS_DIR / "parameter_space_transfer_grid_data.json")
    evidence = read_json(AUDITS_DIR / data["source"])
    pool = evidence["pool"]
    gx, vy = (np.asarray(data["projection"][k]) for k in ("gap_edges_m", "speed_edges_mps"))
    assert np.all(np.diff(gx) == 3) and np.all(np.diff(vy) == 2)

    def verify(cases, values, grid, history=False):
        x, y = np.asarray(cases["gap_m"]), np.asarray(cases["ego_speed_mps"])
        xs, ys = _positions(cases, np.arange(len(x)), history=history) if history else (x, y)
        i, j = np.digitize(x, gx) - 1, np.digitize(y, vy) - 1
        np.testing.assert_array_equal(np.digitize(xs, gx) - 1, i)
        np.testing.assert_array_equal(np.digitize(ys, vy) - 1, j)
        for row, counts in enumerate(grid["counts"]):
            for col, n in enumerate(counts):
                subset = np.asarray(values)[(i == col) & (j == row)]
                assert n == len(subset)
                if n:
                    np.testing.assert_allclose(grid["mean"][row][col], subset.mean(), atol=1e-12, rtol=0)
                else:
                    assert grid["mean"][row][col] is None

    for name, cases in evidence["history"].items():
        verify(cases, cases["collision"], data["history"][name.removesuffix(" (Hist)")], True)
    for k, snap in evidence["snapshots"].items():
        verify(pool, snap["probability"], data["predictions"][k])
    verify(pool, pool["collision"], data["truth"])


def test_transfer_relief_shares_bins_and_tracks_one_case() -> None:
    """The two stars track one candidate, while every surface height is a bin mean."""
    import numpy as np

    from experiments.plotting.manuscript.transfer_surfaces import BASIS, _project, figure_data
    from experiments.storage import read_json

    saved = read_json(AUDITS_DIR / "parameter_space_transfer_grid_data.json")
    evidence, live = figure_data()
    assert live == saved

    view, pool = saved["relief"], evidence["pool"]
    assert view["panels"] == ["b", "c"] and view["probability_axis"] == [0, 1]
    np.testing.assert_array_equal(_project(0, 0, 1) - _project(0, 0, 0), BASIS[2])
    ids = view["marker_cases"]
    assert ids == evidence["queries"]["ours"][:21]
    assert ids[-1] == view["case"] and sum(np.asarray(pool["collision"])[ids[:20]]) == 1
    gap, speed = (np.asarray(pool[k]) for k in ("gap_m", "ego_speed_mps"))
    gx, vy = (np.asarray(saved["projection"][k]) for k in ("gap_edges_m", "speed_edges_mps"))
    col, row = np.digitize(gap, gx), np.digitize(speed, vy)
    np.testing.assert_array_equal(np.digitize(view["marker_speed_mps"], vy), row[ids])
    j = ids[-1]
    same = (col == col[j]) & (row == row[j])
    assert same.sum() == view["bin_count"] == 19
    for key, stage in view["stages"].items():
        probs = np.asarray(evidence["snapshots"][key]["probability"])
        assert stage["bin_mean"] == saved["predictions"][key]["mean"][row[j] - 1][col[j] - 1]
        np.testing.assert_allclose(stage["bin_mean"], probs[same].mean(), rtol=0, atol=1e-12)
        assert stage["star_probability"] == probs[j]
    before, after = (view["stages"][k] for k in ("0", "20"))
    assert before["bin_mean"] > after["bin_mean"]
    assert before["star_probability"] < after["star_probability"]


def test_code_readmes_terminology_clean() -> None:
    """Verify code-directory READMEs contain zero forbidden legacy terms or non-standard case names."""
    for sub in ("controllers", "experiments", "figures", "driving_envs", "testing_methods", "tests"):
        for rm in sorted((ROOT / sub).rglob("README.md")):
            hits = _find_forbidden_hits(rm.read_text(encoding="utf-8"))
            assert hits == [], f"Forbidden tokens in {rm.relative_to(ROOT)}: {hits}"


def test_naturalistic_gmm_replays_contract() -> None:
    """Match the six native clips to the public catalog and verify the original 10 Hz clock."""
    expected = {
        "highD_LVD.gif": ("highD LVD", "SSSS"),
        "highD_CutIn.gif": ("highD Cut-In", "SSSS"),
        "exiD_Merging.gif": ("exiD Merging", "SrS"),
        "inD_SCP.gif": ("inD SCP", "SX"),
        "inD_LTAP_OD.gif": ("inD LTAP-OD", "SX"),
        "rounD_Roundabout.gif": ("rounD Roundabout", "O"),
    }
    root = ROOT / "figures/scene_replays/metadrive"
    clips = root / "naturalistic_gmm"
    assert {p.name for p in clips.glob("*.gif")} == set(expected)
    raw = (AUDITS_DIR / "naturalistic_gmm_replay_catalog.json").read_text(encoding="utf-8")
    assert _find_forbidden_hits(raw) == []
    catalog = json.loads(raw)
    tasks = catalog["tasks"]
    assert catalog["total_task_gifs"] == len(tasks) == 6
    assert catalog["method"] == "Ours" and catalog["seed"] == 11 and catalog["prefix"] == 20
    assert {task["gif"] for task in tasks} == {f"naturalistic_gmm/{name}" for name in expected}
    for task in tasks:
        path = root / task["gif"]
        assert path.is_file() and path.stat().st_size > 10 * 1024
        assert _find_forbidden_hits(task["gif"]) == []
        assert (task["scene"], task["map"]) == expected[path.name]
        assert task["ads"] in {"CBF-QP", "Frenet-Lattice", "IDM-MD", "COptiDICE",
                               "Macro-DQN", "CCPPO", "CL-PPO", "PPO-MD"}
        assert task["seed"] == 11 and 20 < task["paid_query"] <= 180
        assert 0 <= task["case_index"] < 1200 and task["steering_flip_rate"] == 0
        with Image.open(path) as gif:
            assert gif.format == "GIF" and gif.is_animated
            assert gif.n_frames == task["frames"] == round(task["collision_time_s"] * 10) + 1
            for i in range(gif.n_frames):
                gif.seek(i)
                assert gif.info["duration"] == (500 if i == gif.n_frames - 1 else 100)


def test_naturalistic_execution_curves_match_catalog() -> None:
    """Each star must coincide with one new hit in the corresponding seed-11 ledger."""
    plate = json.loads((AUDITS_DIR / "naturalistic_simulator_executions_data.json").read_text(encoding="utf-8"))
    catalog = json.loads((AUDITS_DIR / "naturalistic_gmm_replay_catalog.json").read_text(encoding="utf-8"))
    assert plate["K"] == list(range(1, 181))
    assert [c["map"] for c in plate["cases"]] == ["SSSS", "SrS", "SX", "O"]
    for case in plate["cases"]:
        record, = [task for task in catalog["tasks"] if task["gif"] == case["gif"]]
        assert record.items() <= case.items()
        curves = case["R(K)"]
        assert set(curves) == {"Ours", "HyperBO", "Huang-BO-RF", "Random"}
        for values in curves.values():
            assert len(values) == 180 and values[:20] == curves["Ours"][:20]
            assert values == sorted(values) and 0 <= values[0] <= values[-1] <= 1
        k = record["paid_query"]
        gain = curves["Ours"][k - 1] - curves["Ours"][k - 2]
        assert abs(gain * case["pool_collisions"] - 1) < 1e-12


def test_highway_paid_replays():
    """All four published views use the Fig. 4 cases and every 20 Hz sample."""
    from experiments.plotting.manuscript.highway_replays import GIF_DIR

    data = json.loads((AUDITS_DIR / "closed_loop_evaluation_tasks_data.json").read_text("utf-8"))["highway"]
    assert data["span_m"] == 68 and data["trail_s"] == 1
    assert [r["lane_centers_m"] for r in data["cases"]] == [[4], [0, 4, 8], [0, 4], [4, 8]]
    assert {p.relative_to(GIF_DIR).as_posix() for p in GIF_DIR.glob("*/*.gif")} == {
        case["gif"] for case in data["cases"]
    }
    for case in data["cases"]:
        assert case["seed"] == 11 and 20 < case["paid_query"] <= 200
        with Image.open(GIF_DIR / case["gif"]) as clip:
            assert clip.is_animated and clip.n_frames == case["frames"]
            assert 0 < round(case["collision_time_s"] * 20) < clip.n_frames
            for i in range(clip.n_frames):
                clip.seek(i)
                assert clip.info["duration"] == (500 if i == clip.n_frames - 1 else 50)


def test_manuscript_report_paths():
    from experiments.manifold_transfer.reports import TOPICS, report_path

    names = [name for group in TOPICS.values() for name in group]
    assert len(names) == len(set(names)) == 26
    paths = {ROOT / report_path(name) for name in names}
    assert paths == set((ROOT / "results/reports").rglob("*.md"))
