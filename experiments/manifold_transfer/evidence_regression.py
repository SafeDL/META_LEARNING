"""Replay only admitted revisions. Never call the physical collection or report publishers."""

import numpy as np
import torch

from experiments.initialization import initial_indices
from experiments.storage import read_json, sha256_file

from . import evaluate
from . import lazy_nystrom_scaling as fixed
from . import metadrive_replay as md
from . import regression_recent as recent
from . import regression_scaling as scaling
from .expansion_report import source
from .folds import OUT, SEEDS
from .robustness_reports import record
from .statistics import endpoints, prediction


def key(row):
    return row["scene"], row["ads"], row["version"]


def metadrive_tasks(study):
    audit_path = md.ROOT / "admission_audit.json"
    assert sha256_file(audit_path) == study["audit_sha256"]
    audit = read_json(audit_path)
    assert not audit["stop"] and audit["rows"] == study["admission"]
    assert sha256_file(md.ROOT / "protocol.json") == audit["protocol"]
    protocol = read_json(md.ROOT / "protocol.json")
    offline = {key(r): r["offline"] for r in study["offline"]}
    for item in audit["rows"]:
        if not item["admitted"]:
            continue
        scene, ads, version = key(item)
        task = dict(scene=scene, ads=ads, version=version, error=audit["error"],
                    hashes={k: v["sha256"] for k, v in audit["banks"].items()},
                    weights=protocol["weights"][ads])
        # prepare() also has a training branch. Require all frozen models before calling it.
        folder = md.ROOT / "models" / scene / ads
        models = offline[key(item)]
        assert set(models) == {"kernel", "hyperbo", "atslg"}
        for name, info in models.items():
            path = (folder if name == "kernel" else folder / version) / (name + ".pt")
            assert sha256_file(path) == info["sha256"] and read_json(path.with_suffix(".json")) == info
        md.prepare(task)
        assert task["offline"] == models
        md.reveal_current(task)
        previous = md.read_bank(task, int(version[1:]), "target")
        task.update(previous=[r["collision"] for r in previous], seeds=SEEDS)
        yield task


def highway_tasks():
    inputs = read_json(OUT / "inputs.json.gz")["files"]
    offline = {key(r): r["offline"] for r in read_json(OUT / "regression_recent.json.gz")["rows"]}
    diagnostics = source("mechanism_diagnostics.json")["regression"]
    for task in scaling.prepare():
        for name, digest in task["inputs"].items():
            assert inputs[name] == digest, name
        ref = offline[key(task)]
        actual = task["offline"]
        assert ref["history"] == actual["history"]
        np.testing.assert_allclose(actual["losses"], ref["losses"], atol=1e-12, rtol=0)
        print("Historical HyperBO model", key(task), actual["sha256"],
              "original SHA match", actual["sha256"] == ref["sha256"], flush=True)
        task["hyperbo"] = torch.load(recent.directory(task) / "hyperbo.pt", map_location="cpu",
                                     weights_only=True)
        task["sequence"] = diagnostics["/".join(key(task))]["manifold"]["index"]
        yield task


def metrics(result, task):
    idx = result["selected_indices"]
    values, _ = endpoints(idx, task["labels"], None, task["previous"])
    assert len(idx) == min(len(task["cases"]), max(500, values["q90"] or len(task["cases"])))
    values["censored"] = 1 - values["reach90"]
    if "snapshot" in result:
        snap = result["snapshot"]
        assert sorted(snap["indices"] + idx[:20]) == list(range(len(task["cases"])))
        p = np.zeros(len(task["cases"]))
        p[snap["indices"]] = snap["probabilities"]
        values.update(prediction(p, snap["indices"], task["labels"]))
    return values


def repeat(task, seed, arm, phase):
    from .evidence_replay import ROOT, check_values

    ref = task["references"][seed]
    assert ref["digest"] == task["digest"]
    prefix = task["prefix"] if "prefix" in task else initial_indices(len(task["cases"]), 20, seed)
    assert prefix == ref["initial"]
    folder = ROOT / phase / task["scene"] / task["ads"] / task["version"] / str(seed)
    path = folder / (arm + ".json.gz")
    pilot = OUT / "paid/regression" / task["scene"] / task["ads"] / task["version"] / str(seed) / "result.json.gz"
    if phase == "regression_a" and arm == "manifold" and pilot.exists():
        # This pilot used the original, uncompressed binary ledger schema.
        row = evaluate.evaluate(task, seed, *evaluate.frozen())
        assert row["error"] < 1e-12
        path = pilot
        result = read_json(path)["result"]
    else:
        result = fixed.execute(task, arm, seed, prefix, path)
    if arm == "manifold" and "sequence" in task:
        assert result["selected_indices"] == task["sequence"]
    if arm in (*fixed.FITS, "nystrom_rank_rss"):
        assert scaling.audit_scores(result, task, evaluate.frozen()[1]) < 1e-12
    values = metrics(result, task)
    if arm == fixed.ARM:
        values.update(refresh=result["refresh"], surprise=result["surprise"])
    if arm != "nystrom_rank_rss":
        assert ("nll" in values) == ("nll" in ref["methods"][arm])
        check_values(values, ref["methods"][arm], path)
    if "scaling" in task and arm in scaling.ARMS:
        old = task["scaling"]
        # The original feedback hash includes QueryLedger.wall_s. fixed.execute()
        # verified the new ledger internally and against the sealed feedback.
        assert old["digest"] == task["digest"] and old["initial"] == prefix
        check_values({k: v for k, v in values.items() if k in old["methods"][arm]},
                     old["methods"][arm], path)
    return path


def jobs(phase):
    highway = phase.endswith("_a")
    study = read_json(OUT / ("lazy_nystrom_scaling.json.gz" if highway else "metadrive_regression.json.gz"))
    group = "controlled" if phase.startswith("serial") else "rows"
    refs = {(key(r), r["seed"]): r for r in study[group]}
    assert len(refs) == len(study[group])
    if highway:
        compare = {key(r): r for r in read_json(OUT / "regression_scaling.json.gz")[group]}
    seen = set()
    for task in highway_tasks() if highway else metadrive_tasks(study):
        name = key(record(task, 81001)) if highway else key(task)
        task["references"] = {}
        if highway and name in compare:
            task["scaling"] = compare[name]
        for seed in task["seeds"]:
            if (name, seed) not in refs:
                continue
            assert (name, seed) not in seen
            seen.add((name, seed))
            row = refs[name, seed]
            task["references"][seed] = row
            arms = list(row["methods"])
            if highway:
                # The four archival comparators already have their original receipts.
                if group == "rows":
                    for arm, path in task["receipts"].items():
                        assert sha256_file(path) == row["receipts"][arm]
                        arms.remove(arm)
                arms.append("nystrom_rank_rss")
            for arm in arms:
                yield repeat, task, seed, arm, phase
    assert seen == refs.keys()
