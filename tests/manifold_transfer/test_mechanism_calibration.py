"""Contracts for isolated reviewer replays, sealed evidence and paired inference."""
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.manifold_transfer import mechanism_calibration as run
from experiments.manifold_transfer import mechanism_calibration_report as report
from experiments.manifold_transfer.reports import report_path
from experiments.parallel import initialize_worker
from experiments.plotting.manuscript.theme import _find_forbidden_hits
from experiments.storage import read_json, sha256_file

initialize_worker()


@pytest.mark.parametrize("event", ["open", "os.listdir", "os.scandir"])
def test_selector_rejects_private_files(event):
    for root in ("results", "natural_dataset"):
        path = os.path.join(os.getcwd(), root.upper(), "private")
        for value in (path, os.fsencode(path), "./"+root+"/x"):
            with pytest.raises(PermissionError):
                run.selector_io(event, (value, "r", 0))


def test_independent_fit_and_source_balance():
    assert len(set(run.SUBSETS.values())) == 9
    for n, members in enumerate(report.RATIOS.values(), 1):
        counts = Counter(a for k in members for a in run.SUBSETS[k])
        assert all(len(set(run.SUBSETS[k])) == 4 for k in members)
        assert [counts[a] for a in run.bank.HISTORY] == [n]*3 + [4-n]*3
    scene, name = run.gmm.CUT, "r22_a"
    root = run.model_root(scene, name)
    info = run.check(read_json(root / "run.json"))
    allowed = run.allowed_inputs(scene, name)
    assert {run.bank.ROOT / p for p in info["reads"]} == allowed and len(allowed) == 10
    assert info["training_s"] > 0 and info["prior_s"] > 0 and info["min_eigenvalue"] >= -1e-10
    assert info["prior"] == sha256_file(root / "joint/prior.json.gz")
    assert info["model"] == sha256_file(root / "joint/target_kernel.pt")
    for path in (run.bank.BANKS / scene / "target/cbf_qp/trials.json.gz",
                 run.bank.BANKS / scene / "history" / run.N2 / "resources.json",
                 run.bank.SUMMARY, run.gmm.DATA / "recording"):
        with pytest.raises(PermissionError):
            run.models.historical_io("open", (str(path), "r", 0), allowed=allowed, output=root)
    with pytest.raises(PermissionError):
        run.models.historical_io("open", (str(run.bank.REG), "w", os.O_WRONLY), allowed=allowed, output=root)


@pytest.fixture(scope="module")
def smoke_task():
    return next(t for t in run.ng.tasks() if t["scene"] == run.gmm.CUT and t["ads"] == "cbf_qp")


def test_interventions_preserve_intended_priors(smoke_task):
    task = smoke_task
    base, x, src = (task[k] for k in ("base", "x", "sources"))
    empty = run.intervention_model(run.ARMS[0], base, x, src)
    assert empty.m == 0 and empty.group == [0, 1] and empty.extra.shape == (0, len(x))
    model = run.intervention_model(run.ARMS[1], base, x, src)
    assert torch.equal(model.distance[0], model.distance[1])
    assert torch.equal(model.shared_params[1:], model.raw_params[1:])
    assert model.optimizer.param_groups[0]["params"][0] is model.shared_params
    mean, var = model.predict(torch.arange(len(x)), [], None)
    np.testing.assert_allclose(mean[:-2], src["means"][:, :, 0], atol=1e-13, rtol=0)
    np.testing.assert_allclose(var[:-2]-var[-2], src["blocks"][:, :, 0, 0], atol=1e-13, rtol=0)


@pytest.mark.parametrize("cohort", run.COHORTS)
def test_four_closed_ledgers(cohort):
    path = next((run.ROOT / "mechanism_isolation" / cohort).glob("*/*/11.json.gz"))
    data = run.check(read_json(path))
    assert set(data["arms"]) == set(run.ARMS) and data["max_error"] < 1e-12
    for arm, e in data["arms"].items():
        rows, result = e["query_ledger"], e["result"]
        assert len(rows) == len(set(result["selected_indices"])) == e["metrics"]["paid"]
        assert run.paid_feedback_hash(rows) == e["paid_feedback_hash"]
        w = np.array([v["weights"] for v in result["queries"]])
        assert (w.shape[1] == 2) == (arm == run.ARMS[0])
        assert all("rss_margin" not in q["feedback"]["safety"] for q in rows)
        if arm == run.ARMS[2]:
            assert np.all(w == w[0])


def test_numpy_audit_rejects_corruption(smoke_task):
    task = smoke_task
    data = read_json(run.seed_path(task, 11, "mechanism_isolation", "gmm"))
    account, = run.study_replay.Transport(task, 180, [(None, None, False)]).ledgers
    for arm, entry in data["arms"].items():
        public = dict(arm=arm, budget=180, initial=run.orders(task, 11)[0], sources=task["sources"])
        assert run.audit_arm(entry, account, public) == entry["errors"]
        entry["result"]["queries"][25]["score"] += 1e-6
        with pytest.raises(AssertionError):
            run.audit_arm(entry, account, public)


def test_registered_subset_and_isolated_replay(smoke_task):
    task = smoke_task
    values = run.archived_m4(task, 11)
    assert values["total"] == task["labels"].sum()
    e = run.check(read_json(run.seed_path(task, 11, "source_ratio_control", "r22_a")))
    assert e["max_error"] < 1e-12
    assert e["result"]["selected_indices"][:20] == run.orders(task, 11)[0]
    assert all(len(q["weights"]) == 6 for q in e["result"]["queries"])


def test_common_holdout_and_calibration(smoke_task):
    data = run.check(read_json(run.seed_path(smoke_task, 11, "multistep_calibration")))
    assert data["prefix"] + data["holdout"] == np.random.default_rng(11).permutation(1200).tolist()
    assert len(data["holdout"]) == 1100 and set(data["arms"]) == set(run.FIXED)
    assert data["reused"] == run.saved_snapshots(smoke_task, 11, data["prefix"]+data["holdout"])
    ref = run.ref_for(smoke_task, 11)["methods"]
    for a, scores in data["metrics"].items():
        assert set(scores) == {"20", "50", "100"}
        for k in ("nll", "brier"):
            assert abs(scores["20"][k]-ref[a][k+"20"]) < 1e-12
        for item in scores.values():
            assert all(b["n"] == 110 for b in item["bins_frequency"])
            assert sum(b["n"] for b in item["bins_width"]) == 1100
            for name in ("frequency", "width"):
                assert 0 <= item["ece_"+name] <= 1


def test_block_pairing_and_equal_subset_weights():
    rows = [dict(scene=s, ads=a, seed=seed, d=d) for seed in run.SEEDS
            for a, s, d in (("SAC", "one", 0.), ("SAC", "two", 1.), ("PPO", "one", -1.))]
    pair = report.pair(rows, lambda r: r["d"])
    assert pair["estimate"] == -.25 and pair["task_delta"] == 0
    assert pair["leave_one_out"] == {"SAC": -1., "PPO": .5}
    with pytest.raises(AssertionError):
        report.pair(rows[:-1], lambda r: r["d"])
    methods = {a: dict(aurc=i, r100=None, nll20=2*i) for i, a in enumerate(run.SUBSETS)}
    report.average_ratios(methods)
    assert [methods[a]["aurc"] for a in report.RATIOS] == [1., 4., 7.]
    assert methods["2+2"]["r100"] is None and methods["2+2"]["nll20"] == 8.


def test_robustness_and_terminal_reconstruction():
    data = run.check(read_json(run.SUMMARY))
    report.safe(json.dumps(data, ensure_ascii=False, allow_nan=False))
    assert data["bootstrap"] == dict(draws=10000, seed=202, unit="ADS")
    for name, n, blocks in (("wide", 74, 20), ("low", 43, 17), ("positive", 42, 8), ("sparse", 20, 7)):
        for pair in data["robustness"][name].values():
            assert (pair["tasks"], pair["n_ads"]) == (n, blocks)
            assert len(pair["leave_one_out"]) == blocks and sum(pair["wtl"]) == n
            assert pair["minimum"] == pair["leave_one_out"][pair["omit_min"]]
            assert pair["maximum"] == pair["leave_one_out"][pair["omit_max"]]
    terminal = data["terminal"]
    assert terminal["verified"] == 210 and terminal["max_error"] < 1e-10
    assert report.final_step(terminal["rows"]) == terminal
    assert all(abs(r["aurc"] - (r["hit_probability"]-r["hit_latent"])/(160*r["total"])) < 1e-12
               for r in terminal["rows"])
    assert terminal["positive"]["different"] == 156
    assert [terminal["positive"][k] for k in ("wins", "ties", "losses")] == [8, 196, 6]
    assert data["boxes"]["tasks"] == 39
    counts = data["boxes"]["counts"]["manifold"]
    assert [counts[k] for k in ("hits", "box95", "box99")] == [22809, 19847, 21327]


def test_full_ratio_aggregation_with_identical_controls():
    # Only exercise aggregation. All four-source slots use the same archived control.
    rows = []
    for r in run.natural_rows().values():
        ctrl = r["methods"]["manifold_m4"]
        methods = {k: ctrl for k in run.SUBSETS}
        methods["3+3"] = r["methods"]["manifold"]
        report.average_ratios(methods)
        rows.append(dict(r, methods=methods))
    groups = report.summarize_ratios(rows)
    for name, n in (("positive", 42), ("sparse", 20), ("low", 26), ("planning", 13), ("learning", 29)):
        group = groups[name]
        assert group["tasks"] == n
        for k in report.F2_KEYS:
            assert group["ranges"]["all"][k][0] == group["ranges"]["all"][k][1]
            assert group["contrasts"]["2+2 vs 1+3"][k]["wtl"] == [0, n, 0]
    expected = run.check(read_json(run.SUMMARY))["robustness"]["positive"]["manifold_m4"]
    actual = groups["positive"]["contrasts"]["3+3 vs 2+2"]["aurc"]
    np.testing.assert_allclose(actual["interval"], expected["interval"], atol=1e-12, rtol=0)


def test_aggregate_reliability_has_no_missing_mass():
    saved = read_json(run.ROOT / "multistep_calibration" / run.gmm.CUT / "cbf_qp/11.json.gz")
    rows = [dict(ads="CBF-QP", scene=run.gmm.CUT, methods=saved["metrics"])]
    summary = report.summarize_calibration(rows)
    for a, steps in summary.items():
        for k, item in steps.items():
            assert item["nll"] == saved["metrics"][a][k]["nll"]
            assert sum(b["n"] for b in item["bins_width"]) == 1100
            assert sum(b["hits"] for b in item["bins_frequency"]) == sum(b["hits"] for b in item["bins_width"])


def test_mismatch_layers_and_report_tables():
    rows = run.sealed("mismatch_gating")["rows"]
    layers = run.mismatch_layers(rows)
    expected = {"mismatch": (74, 20), "mismatch_a": (48, 12),
                "mismatch_b_planning": (8, 3), "mismatch_b_learning": (18, 5)}
    assert layers.keys() == expected.keys()
    assert Counter(run.key(r) for k in layers if k != "mismatch" for r in layers[k]) == Counter(map(run.key, rows))
    # Stand in for the four intervention arms with the same strict control.
    for r in rows:
        m = r["methods"]
        strict = dict(m["strict"], nll20=0.)
        r["methods"] = dict.fromkeys((*run.ARMS, "strict"), strict)
        r["methods"]["manifold"] = dict(m["manifold_mismatch"], nll20=0.)
    f1 = {}
    for name, part in layers.items():
        if name.startswith("mismatch_b_"):
            assert all(r["library"] == "B" and r["removed"] == name.removeprefix("mismatch_b_") for r in part)
        group = f1[name] = report.summarize_ablation(part, run.ARMS, mismatch=True)
        s = group["vs_strict"]["manifold"]
        assert (s["tasks"], s["n_ads"]) == expected[name]
        assert s["loss_rate"] == s["wtl"][2] / s["tasks"]
        assert all(group["vs_strict"][a]["loss_rate"] == 0 for a in run.ARMS)
    f1.update(dict.fromkeys(("low", "all", "positive", "sparse"), f1["mismatch"]))
    ranges = {k: dict(aurc=[i/10, (i+1)/10]) for i, k in enumerate((*report.RATIOS, "all"))}
    f2 = dict.fromkeys(("positive", "sparse", "low", "planning", "learning"),
                       dict(tasks=1, means={}, contrasts={}, ranges=ranges))
    data = dict(arms=run.ARMS, f1=f1, f2=f2, f3a={}, f3b=run.check(read_json(run.SUMMARY)))
    report.safe(json.dumps(data, ensure_ascii=False, allow_nan=False))
    text = report.markdown(data)
    assert "AURC 胜/平/负|最差任务及差值" in text
    assert text.count("|平台 B 非学习|") == text.count("|平台 B 学习|") == 9
    for name in layers:
        s = f1[name]["vs_strict"]["manifold"]
        assert f"|Ours|{report.interval(s)}|{s['loss_rate']:.2%}（{s['wtl'][2]}/{s['tasks']}）|" in text
        assert f"|{'/'.join(map(str, s['wtl']))}|{s['worst']}（{s['worst_delta']:+.5g}）|" in text
    for key, values in ranges.items():
        lo, hi = values["aurc"]
        assert text.count(f"|[{lo:.5f}, {hi:.5f}]|") == 5
    boxes = data["f3b"]["boxes"]
    for a, hits in boxes["counts"].items():
        assert f"|{report.published.METHOD[a]}|{hits['hits']}|{hits['box95']}（{hits['fraction95']:.2%}）|" in text
    for a, stats in boxes["contrasts"].items():
        cells = "|".join(report.interval(stats[k]) for k in ("aurc", "box95", "box99"))
        assert f"|{report.published.METHOD[a]}|{cells}|" in text


@pytest.fixture(scope="module")
def release():
    path = run.OUT / "mechanism_calibration.json.gz"
    assert path.is_file()
    data = run.check(read_json(path))
    assert run.ng.check_lock() == run.CONFIG
    assert data["calibration"] == "05755dd67dbec6cf14c5da093aed877fb79da63dc682ed6b4da9f2f27057001a"
    assert data["new_physical_calls"] == data["nonfinite"] == 0
    assert 0 <= data["max_error"] < 1e-9
    assert _find_forbidden_hits(json.dumps(data, ensure_ascii=False, allow_nan=False)) == []
    return data


def test_sealed_report(release):
    path = report_path("mechanism_calibration")
    assert path.is_file()
    md = path.read_text(encoding="utf-8")
    assert md == report.markdown(release)
    assert _find_forbidden_hits(md) == [] and "坐标" not in md
    assert release["arms"] == list(run.ARMS)
    assert set(release["f1"]) == {"all", "positive", "sparse", "low", "mismatch", "mismatch_a",
                                  "mismatch_b_learning", "mismatch_b_planning"}
    assert md.count("|平台 B 非学习|") == md.count("|平台 B 学习|") == 12
    assert md.count("|all（9 组）|") == 5
    assert set(release["f3a"]) == set(run.FIXED + run.REUSED)
    for method, steps in release["f3a"].items():
        assert set(steps) == {"20", "50", "100"}
        for step, scores in steps.items():
            assert md.count(f"|{report.published.METHOD[method]}|{step}|") == 1
            for bins in ("bins_frequency", "bins_width"):
                assert len(scores[bins]) == 10
                assert sum(b["n"] for b in scores[bins]) == 240 * 1100
    assert release["f3b"] == read_json(run.SUMMARY)
    assert "剔除后最小值" in md and "剔除后最大值" in md
    assert "95%盒内命中" in md and "99%盒内 AURC 差" in md and "210 条轨迹" in md


def test_sealed_inventory_and_history_only_fits():
    for folder, count in (("mechanism_isolation", 825), ("source_ratio_control", 1920), ("multistep_calibration", 240)):
        assert len(list((run.ROOT / folder).rglob("*.json.gz"))) == count
    paths = set((run.ROOT / "four_source_models").rglob("run.json"))
    assert len(paths) == 48
    assert paths == {run.model_root(s, k) / "run.json" for s in run.gmm.SCENES for k in run.NEW}
    for path in sorted(paths):
        info = run.check(read_json(path))
        scene, name = path.parent.parent.name, path.parent.name
        assert (info["scene"], info["subset"], info["sources"]) == (scene, name, list(run.SUBSETS[name]))
        assert info["audit"] == "sys.addaudithook" and len(info["reads"]) == 10
        # A historical ADS name may start with target_. Only the target directory is private.
        assert all("target" not in Path(p.casefold()).parts for p in info["reads"])
        assert {run.bank.ROOT / p for p in info["reads"]} == run.allowed_inputs(scene, name)
        assert info["inputs"] == {p: sha256_file(Path(p)) for p in info["reads"]}
        joint = path.parent / "joint"
        assert info["model"] == sha256_file(joint / "target_kernel.pt")
        assert info["prior"] == sha256_file(joint / "prior.json.gz")
        blocks = np.asarray(read_json(joint / "prior.json.gz")["blocks"])
        minimum = np.linalg.eigvalsh(blocks).min()
        assert minimum >= -1e-10 and info["min_eigenvalue"] >= -1e-10
        assert abs(minimum - info["min_eigenvalue"]) < 1e-12


def _block_means(values):
    """Rebuild blocks from (registry ADS, scene, seed) cells in the original registry order."""
    tasks = defaultdict(dict)
    for (ads, scene, seed), value in values.items():
        if value is not None:
            tasks[ads, scene][seed] = value
    blocks = defaultdict(list)
    for (ads, _), seeds in sorted(tasks.items()):
        assert sorted(seeds) == [11, 23, 37, 53, 71]
        blocks[ads].append(np.mean(list(seeds.values())))
    return {report.ADS[a]: np.mean(v) for a, v in blocks.items()}, len(tasks)


def _check_pair(saved, differences):
    means, tasks = _block_means(differences)
    if not means:
        assert saved is None
        return
    n = len(means)
    assert (saved["n_ads"], saved["tasks"], saved["pairs"]) == (n, tasks, 5 * tasks)
    assert saved["block_deltas"] == pytest.approx(means, abs=1e-12, rel=0)
    x = np.array(list(means.values()))
    assert abs(saved["estimate"] - x.mean()) < 1e-12
    if n == 1:
        assert saved["interval"] is None
        return
    draws = np.random.default_rng(202).choice(x, size=(10000, n), replace=True)
    ci = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    np.testing.assert_allclose(saved["interval"], ci, atol=1e-12, rtol=0)
    loo = {a: (x.sum() - v) / (n - 1) for a, v in means.items()}
    assert saved["leave_one_out"] == pytest.approx(loo, abs=1e-12, rel=0)
    np.testing.assert_allclose([saved["minimum"], saved["maximum"]], [min(loo.values()), max(loo.values())],
                               atol=1e-12, rtol=0)


def _check_contrast(saved, cells, left, right, metric="aurc"):
    differences = {}
    for key, methods in cells.items():
        a, b = methods[left][metric], methods[right][metric]
        assert (a is None) == (b is None)
        if a is not None:
            differences[key] = a - b
    _check_pair(saved, differences)


def _binary_metrics(entry, total):
    records, result = entry["query_ledger"], entry["result"]
    assert len(records) == len(result["queries"]) == entry["metrics"]["paid"]
    assert [q["index"] for q in records] == result["selected_indices"]
    assert all("rss_margin" not in q["feedback"]["safety"] for q in records + result["queries"])
    curve = np.cumsum([q["feedback"]["collision"] for q in records])
    metrics = entry["metrics"]
    assert metrics["total"] == total
    if total:
        assert abs(metrics["aurc"] - curve[20:].sum() / ((len(curve) - 20) * total)) < 1e-12
        assert abs(metrics["r100"] - curve[99] / total) < 1e-12
    else:
        assert metrics["aurc"] is metrics["r100"] is None
    return metrics


@pytest.mark.parametrize("cohort", ["low", "mismatch", "gmm"])
def test_sealed_f1_paired_interventions(release, cohort):
    cells = {}
    layers = defaultdict(dict)
    for (scene, ads), refs in run.references(cohort).items():
        for seed, ref in refs.items():
            key = ads, scene, seed
            path = run.ROOT / "mechanism_isolation" / cohort / scene / ads / f"{seed}.json.gz"
            data = run.check(read_json(path))
            assert 0 <= data["max_error"] <= release["max_error"]
            assert run.key(data["identity"]) == (scene, report.ADS[ads], seed)
            baseline = "manifold_mismatch" if cohort == "mismatch" else "manifold"
            control = ref["methods"][baseline]
            assert data["reference"]["aurc"] == pytest.approx(control["aurc"], abs=1e-12, rel=0)
            methods = {a: _binary_metrics(data["arms"][a], control["total"]) for a in run.ARMS}
            methods["manifold"] = data["reference"]
            cells[key] = methods
            if cohort == "mismatch":
                methods["strict"] = ref["methods"]["strict"]
                layer = "mismatch_a" if ref["library"] == "A" else "mismatch_b_" + ref["removed"]
                layers[layer][key] = methods
            if cohort == "gmm" and control["total"]:
                layers["positive"][key] = methods
                if control["total"] < 180:
                    layers["sparse"][key] = methods
    layers["all" if cohort == "gmm" else cohort] = cells
    for name, part in layers.items():
        saved = release["f1"][name]
        for arm in run.ARMS:
            for metric in ("aurc", "r100", "uu100", "cluster100", "nll20"):
                _check_contrast(saved[arm][metric], part, "manifold", arm, metric)
        if cohort == "mismatch":
            for arm in ("manifold", *run.ARMS):
                _check_contrast(saved["vs_strict"][arm], part, arm, "strict")


def test_sealed_f2_all_subsets_and_paired_ratios(release):
    layers = defaultdict(dict)
    ratios = {f"{n}+{4-n}": [f"r{n}{4-n}_{i}" for i in "abc"] for n in (1, 2, 3)}
    metrics = ("aurc", "r100", "nll20")
    for (scene, label, seed), ref in run.natural_rows().items():
        ads = report.REGISTRY[label]
        key = ads, scene, seed
        total = ref["total_collisions"]
        methods = {"r13_a": ref["methods"]["manifold_m4"], "3+3": ref["methods"]["manifold"]}
        for subset in run.NEW:
            path = run.ROOT / "source_ratio_control" / subset / scene / ads / f"{seed}.json.gz"
            entry = run.check(read_json(path))
            spec = entry["specification"]
            assert run.key(spec) == (scene, label, seed) and spec["subset"] == subset
            assert 0 <= entry["max_error"] <= release["max_error"]
            assert entry["metrics"]["paid"] == 180 and entry["result"]["selected_indices"][:20] == ref["initial"]
            methods[subset] = _binary_metrics(entry, total)
        if not total:
            continue
        for ratio, members in ratios.items():
            methods[ratio] = {k: np.mean([methods[a][k] for a in members]) for k in metrics}
        layers["positive"][key] = methods
        if total < 180:
            layers["sparse"][key] = methods
        if scene not in (run.gmm.SCP, run.gmm.LEFT):
            layers["low"][key] = methods
        layers["planning" if ads in run.bank.TARGETS[:3] else "learning"][key] = methods

    sizes = {"positive": (42, 8), "sparse": (20, 7), "low": (26, 8), "planning": (13, 3), "learning": (29, 5)}
    assert release["f2"].keys() == layers.keys() == sizes.keys()
    for name, cells in layers.items():
        group = release["f2"][name]
        assert (group["tasks"], len({a for a, _, _ in cells})) == sizes[name]
        assert len(cells) == 5 * group["tasks"]
        assert set(group["means"]) == {*run.SUBSETS, *ratios, "3+3"}
        for metric in metrics:
            means = {}
            for arm in group["means"]:
                blocks, _ = _block_means({key: m[arm][metric] for key, m in cells.items()})
                means[arm] = np.mean(list(blocks.values()))
                assert abs(group["means"][arm][metric] - means[arm]) < 1e-12
            for ratio, members in {**ratios, "all": run.SUBSETS}.items():
                values = [means[a] for a in members]
                np.testing.assert_allclose(group["ranges"][ratio][metric], [min(values), max(values)],
                                           atol=1e-12, rtol=0)
            for left, right in (("2+2", "1+3"), ("2+2", "3+1"), ("3+3", "2+2")):
                saved = group["contrasts"][f"{left} vs {right}"][metric]
                _check_contrast(saved, cells, left, right, metric)


def test_sealed_f3b_block_sensitivity(release):
    robust = release["f3b"]["robustness"]
    assert set(robust) == {"wide", "low", "positive", "sparse"}
    original = read_json(run.OUT / "evaluation.json.gz")["rows"]
    extra = run.sealed("platform_b_expansion")["rows"]["discovery"]
    wide = {(r["ads"], r["scene"], r["seed"]): r["methods"]
            for r in original + extra if r["library"] in ("A", "B")}
    low = {}
    for row in run.sealed("platform_b_ablations")["rows"]:
        key = row["ads"], row["scene"], row["seed"]
        if not row["saturated"]:
            low[key] = {**wide[key], **row["methods"]}
            low[key].setdefault("static", wide[key].get("static_prior"))
    positive = {(report.REGISTRY[label], scene, seed): r["methods"]
                for (scene, label, seed), r in run.natural_rows().items() if r["total_collisions"]}
    sparse = {k: m for k, m in positive.items() if m["manifold"]["total"] < 180}
    for name, cells in (("wide", wide), ("low", low), ("positive", positive), ("sparse", sparse)):
        assert {"hyperbo", "strict", "gp50"} <= robust[name].keys()
        for arm, saved in robust[name].items():
            _check_contrast(saved, cells, "manifold", arm)


def test_sealed_f3b_quantile_boxes(release):
    boxes = release["f3b"]["boxes"]
    plans = read_json(run.bank.REG)["plans"]
    test = read_json(run.ng.TEST)["models"]
    cells = {}
    counts = {arm: np.zeros(3, dtype=int) for arm in boxes["counts"]}
    for scene in run.gmm.SCENES:
        physical = np.array([c["row"][1:] for c in plans[scene]["target"]["cases"]])
        features = run.ng.recorded_features(scene, physical, test[scene])
        masks = [np.ones(len(features), dtype=bool)]
        for box in ("box95", "box99"):
            lo, hi = test[scene][box]
            masks.append(np.all((lo <= features) & (features <= hi), axis=1))
        for ads in run.bank.TARGETS:
            trials = read_json(run.bank.BANKS / scene / "target" / ads / "trials.json.gz")
            events = np.array(masks) & np.array([t["collision"] for t in trials], dtype=bool)
            totals = events.sum(axis=1)
            for seed in run.SEEDS:
                ref = run.natural_rows()[scene, report.ADS[ads], seed]
                for arm in counts:
                    selected = events[:, ref["methods"][arm]["selected_indices"]]
                    counts[arm] += selected.sum(axis=1)
                    if totals.min():
                        scores = np.cumsum(selected, axis=1)[:, 20:].mean(axis=1) / totals
                        methods = cells.setdefault((ads, scene, seed), {})
                        methods[arm] = dict(zip(("aurc", "box95", "box99"), scores, strict=True))
    assert len(cells) == boxes["tasks"] * 5 == 195
    for arm, hits in counts.items():
        assert hits.tolist() == [boxes["counts"][arm][k] for k in ("hits", "box95", "box99")]
    for arm, saved in boxes["contrasts"].items():
        for metric in ("aurc", "box95", "box99"):
            _check_contrast(saved[metric], cells, "manifold", arm, metric)


def test_sealed_f3b_terminal_pairs(release):
    terminal = release["f3b"]["terminal"]
    rows = [r for path in (run.ROOT / "terminal_criterion").rglob("*.json.gz") for r in run.check(read_json(path))["rows"]]
    assert len(rows) == terminal["verified"] == 210
    assert sorted(rows, key=run.key) == sorted(terminal["rows"], key=run.key)
    for name, n in (("positive", 210), ("sparse", 100)):
        hits, aurc = {}, {}
        for r in rows:
            if name == "sparse" and r["total"] >= 180:
                continue
            key = report.REGISTRY[r["ads"]], r["scene"], r["seed"]
            hits[key] = r["hit_probability"] - r["hit_latent"]
            aurc[key] = hits[key] / (160 * r["total"])
        assert len(hits) == n
        _check_pair(terminal[name]["hits"], hits)
        _check_pair(terminal[name]["aurc"], aurc)
