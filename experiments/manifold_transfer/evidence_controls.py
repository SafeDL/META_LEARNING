"""Recover paired control trajectories without publishing or changing a study."""
from pathlib import Path

import numpy as np

from experiments.resume import paid_feedback_hash
from experiments.storage import read_json

from . import expansion_ablations as extra
from . import (
    high_dim_stress,
    noise_robustness,
    regression_arms,
    robustness_replay,
    study_inputs,
    study_replay,
)
from .banks import orders, regression
from .expansion_report import source
from .folds import OUT, SEEDS, histories
from .paired_reports import SLOTS, crossings
from .report import RESOURCES
from .robustness_reports import record
from .statistics import endpoints

TABLES = {
    "cold_start": "cold_start",
    "mismatch": "mismatch_gating",
    "ablations": "platform_b_ablations",
    "revision_ablations": "ablations",
    "noise_robustness": "noise_robustness",
    "high_dim_stress": "high_dim_stress",
}


def check_batch(actual, reference, paths):
    from .evidence_replay import check_values

    assert actual["new_physical_calls"] == 0 and actual["error"] < 1e-12
    field = "paid_feedback_hash" if "paid_feedback_hash" in actual else "receipts"
    assert paths.keys() == actual[field].keys()
    for arm, path in paths.items():
        # The ledger hash covers each reveal's wall_s, which varies on every run.
        data = read_json(path)
        assert arm in reference[field]
        assert actual[field][arm] == data["paid_feedback_hash"] == paid_feedback_hash(data["query_ledger"])
        values = {k: v for k, v in actual["methods"][arm].items()
                  if k not in (*RESOURCES, "slot_s", "initialization_s")}
        if arm in reference.get("weights", {}):
            trace = actual["weights"][arm]
            np.testing.assert_allclose(trace, reference["weights"][arm], atol=1e-12, rtol=0)
            if "escape" in reference["methods"][arm]:
                values.update(crossings(trace, path, arm))
        check_values(values, reference["methods"][arm], path)
    return list(paths.values())


def study(task, seed, group, phase):
    ref = task["expected"][seed]
    assert ref["digest"] == task["digest"]
    if phase == "mismatch":
        assert (ref["removed"], ref["subset_sha256"]) == (task["removed"], task["subset_sha256"])
    if group == "original":
        row = study_replay.replay(phase, task, seed)
        for field in ("budget", "initial", "excluded"):
            assert row.get(field) == ref.get(field)
        paths = {a: study_replay.path_for(phase, task, seed, a) for a in row["paid_feedback_hash"]}
    else:
        prefix, _ = orders(task, seed)
        assert ref["initial"] == prefix and ref["budget"] == task["budget"]
        suffix = "_mismatch" if phase == "mismatch" else ""
        arms = extra.GATES if suffix else (("lse_straddle",) if task["library"] == "A"
                                          else study_replay.roster("ablations", "B"))
        calls = {a + suffix: study_replay.inputs(task, a, prefix, task["budget"], seed) for a in arms}
        specs = {a: study_replay.identity(task, seed, a, prefix, task["budget"]) for a in calls}
        paths = {a: study_replay.path_for(group, task, seed, a) for a in calls}
        row = extra.paid_batch(task, seed, next(iter(paths.values())).parent, calls, specs)
    return check_batch(row, ref, paths)


def revision(task, seed, arm, phase):
    spec = task["spec"]
    filename, _, error = regression_arms.run(task, arm, spec)
    path = Path(filename)
    data = read_json(path)
    ref = task["expected"]
    order = data["result"]["selected_indices"]
    values, _ = endpoints(order, task["labels"], None, task["previous"])
    assert order == task["diagnostics"][arm]["index"]
    assert data["paid_feedback_hash"] == paid_feedback_hash(data["query_ledger"]) and error < 1e-12
    assert all(v == ref["methods"][arm][k] for k, v in values.items())
    return path


def interventions(task, seed, group, phase):
    from .evidence_replay import ROOT

    ref = task["expected"][seed]
    assert ref["digest"] == task["digest"]
    if phase == noise_robustness.NAME:
        calls = noise_robustness.noise_jobs(task, seed, group, task["tau"])
    else:
        calls = high_dim_stress.jobs_for(task, seed, task["models"])
    row, results = robustness_replay.replay(phase, task, seed, calls, root=ROOT)
    assert row["initial"] == ref["initial"] and row["budget"] == ref["budget"]
    if phase == noise_robustness.NAME:
        for name, result in results.items():
            idx = result["selected_indices"]
            flipped = np.array([q["feedback"]["collision"] for q in result["queries"]]) ^ task["labels"][idx]
            assert ref["rates"][name]["all"] == [int(flipped.sum()), len(idx)]
    folder = ROOT / phase / task["scene"] / task["ads"] / str(seed)
    return check_batch(row, ref, {a: folder / (a + ".json.gz") for a in calls})


def intervention_jobs(phase, table):
    noise = phase == noise_robustness.NAME
    refs = {(r["scene"], r["ads"], r["seed"]): r for r in table["rows"]}
    models, scales = {}, {}
    for task in robustness_replay.tasks():
        if not (task["low"] if noise else task["library"] == "B"):
            continue
        scene = task["scene"]
        tag = SLOTS.get(scene, scene)
        if noise:
            if scene not in scales:
                scales[scene] = noise_robustness.calibration(histories(scene)[0])
                assert scales[scene] == table["scales"][tag]
            task["tau"] = scales[scene]["tau"]
        else:
            if (scene, 21) not in models:
                history, _ = histories(scene)
                for dim in (21, 6):
                    assert (high_dim_stress.CACHE / tag / str(dim) / "prior.npz").is_file()
                    model = high_dim_stress.prior(task, history, dim)
                    assert model[1] == table["offline"][f"{tag}.{dim}D"]
                    models[scene, dim] = model
            task["models"] = models
        ads = record(task, SEEDS[0])["ads"]
        task["expected"] = {s: refs.pop((tag, ads, s)) for s in SEEDS}
        for seed in SEEDS:
            for group in (noise_robustness.CONDITIONS if noise else ("dimensions",)):
                yield interventions, task, seed, group, phase
    assert not refs


def jobs(phase):
    table = read_json(OUT / (TABLES[phase] + ".json.gz"))
    if phase in (noise_robustness.NAME, high_dim_stress.NAME):
        yield from intervention_jobs(phase, table)
        return
    if phase == "revision_ablations":
        traces = source("mechanism_diagnostics.json")["regression"]
        refs = {r["digest"]: r for r in table["rows"] if r["library"] == "regression"}
        main = {r["digest"]: r for r in source("evaluation.json.gz")["rows"] if r["library"] == "regression"}
        for task in regression():
            row = main[task["digest"]]
            task["expected"] = refs.pop(task["digest"])
            task["spec"] = {k: v for k, v in row.items() if k not in ("methods", "diagnostic", "support", "error")}
            task["diagnostics"] = traces["/".join(task[k] for k in ("scene", "ads", "version"))]
            for arm in regression_arms.ARMS:
                yield revision, task, row["seed"], arm, phase
        assert not refs
        return
    refs = {(r["scene"], r["ads"], r["seed"]): r for r in table["rows"]}
    for task in study_inputs.tasks(phase):
        task["expected"] = {s: refs.pop((task["scene"], task["ads"], s)) for s in SEEDS}
        for seed in SEEDS:
            yield study, task, seed, "original", phase
            if phase == "mismatch":
                yield study, task, seed, extra.MISSING, phase
            if phase == "ablations" and task["library"] == "A" and not task["refs"][seed]["saturated"]:
                yield study, task, seed, extra.EXTRA, phase
    if phase != "cold_start":
        for task in extra.expansion():
            if ("removed" in task) != (phase == "mismatch"):
                continue
            task["expected"] = {s: refs.pop((task["scene"], task["ads"], s)) for s in SEEDS}
            for seed in SEEDS:
                yield study, task, seed, extra.MISSING if phase == "mismatch" else extra.EXTRA, phase
    assert not refs
