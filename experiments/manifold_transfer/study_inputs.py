"""Read-only discovery banks and verified model inputs for the paired studies."""

from pathlib import Path

import numpy as np
import torch

from experiments.executions import ExecutionBank
from experiments.low_rate import confirmation_bank, ramp_models
from experiments.low_rate.matrix import branch
from experiments.storage import read_json, sha256_file
from testing_methods.baselines import rgpe
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer.joint_learning import load
from testing_methods.history_transfer.joint_likelihood import (
    CollisionKernel,
    MarginScale,
    build_sources,
)

from . import subset_training as subsets
from .banks import discovery
from .calibrate import clusters
from .evaluate import frozen
from .folds import BANKS, FORMAL_SCENARIOS, OUT, SEEDS, histories
from .priors import load_priors


def references():
    digest, _ = frozen()
    from .expansion_report import source

    ev = source("evaluation.json.gz")
    refs = {}
    for row in ev["rows"]:
        assert row["calibration"] == digest
        if row["library"] in ("A", "B"):
            refs.setdefault((row["scene"], row["ads"]), {})[row["seed"]] = row
    assert len(refs) == 68 and all(sorted(v) == SEEDS for v in refs.values())
    return refs


def original(scene, history, cases, collision=False):
    if scene in FORMAL_SCENARIOS:
        kind = "collision_only" if collision else "joint"
        path = Path("results/lifelong_transfer/joint_likelihood/models") / scene / kind / "target_kernel.pt"
        base, meta = load(path)
        assert meta["history_fingerprints"] == archive_fingerprints(history)
        assert meta["scenario"] == scene and meta["lambda_r"] == (0.0 if collision else 0.1)
        scale = None if collision else MarginScale(**meta["margin_scale"])
        assert collision == (meta["margin_scale"] is None)
        sources = build_sources(base, history, cases, scale)
    else:
        root = next(p for p in BANKS if p.name == scene)
        kind = "collision" if collision else "joint"
        path = root / "models" / kind / "target_kernel.pt"
        spec = read_json(root / "models/registration.json")
        assert spec["bank"] == sha256_file(root / "registration.json")
        assert spec["history"] == archive_fingerprints(history)
        data = branch(root, kind)
        base, sources, scale = data["pretrained"], data["sources"], data["margin_scale"]
        # The saved prior is the sources dictionary itself. Recheck its full public order.
        check = build_sources(base, history, cases, scale)
        assert sources["names"] == check["names"]
        for key in ("means", "blocks", "weights"):
            np.testing.assert_allclose(sources[key], check[key], rtol=0.0, atol=1e-12)
    assert isinstance(base, CollisionKernel) == collision == (scale is None)
    return dict(base=base, sources=sources, scale=scale, model_hash=sha256_file(path))


def reduced(scene, removed, history, cases):
    folder = subsets.MODELS / scene / removed
    train = subsets.subset(scene, removed, history)
    spec = subsets.specification(scene, removed, train, subsets.config(scene))
    receipt = subsets.checked(folder, spec)
    base, meta = load(folder / "target_kernel.pt")
    assert meta["history_fingerprints"] == spec["history"] and meta["config"] == spec["config"]
    scale = MarginScale(**meta["margin_scale"])
    assert scale == MarginScale.historical(train)
    sources = build_sources(base, train, cases, scale)
    assert sources["names"] == spec["sources"]
    priors = {
        arm: (
            receipt["models"][arm],
            torch.load(folder / (arm + ".pt"), weights_only=True, map_location="cpu"),
        )
        for arm in ("hyperbo", "atslg")
    }
    return dict(
        base=base,
        sources=sources,
        scale=scale,
        model_hash=receipt["models"]["target_kernel"],
        subset_sha256=receipt["sha256"],
        removed=removed,
        priors=priors,
    )


def tasks(study, *, only=None):
    refs = references()
    inputs = read_json(OUT / "inputs.json.gz")
    banks = {v: Path(p) for p, v in inputs["banks"].items()}
    for scene in [*FORMAL_SCENARIOS, *(p.name for p in BANKS)]:
        targets = [a for s, a in refs if s == scene and (only is None or (s, a) in only)]
        if not targets:
            continue
        history, _ = histories(scene)
        a = scene in FORMAL_SCENARIOS
        if not a:
            root = next(p for p in BANKS if p.name == scene)
            reg = read_json(root / "registration.json")
            domain, cases = (ramp_models if root == BANKS[0] else confirmation_bank).public(reg, "target")
            native = ramp_models.checked_split(root, "target", reg)
            fingerprint = sha256_file(root / "target/trials.json.gz")
        models = {}
        for ads in targets:
            records = refs[scene, ads]
            ref = records[SEEDS[0]]
            if a:
                fingerprint = ref["digest"]
                bank = ExecutionBank(banks[fingerprint])
                assert bank.root.name == ads and bank.snapshot_fingerprint == fingerprint
                path = OUT / "measurements" / (fingerprint + ".json.gz")
                assert sha256_file(path) == inputs["files"][str(path)]
                rows, cases, domain = read_json(path), bank.candidates, bank.domain
            else:
                rows = native[ads]
            if not models:
                pool = cases
            assert cases == pool and all(r["digest"] == fingerprint for r in records.values())
            key = subsets.group(ref["library"], ads) if study == "mismatch" else "full"
            if key not in models:
                if study == "mismatch":
                    models[key] = reduced(scene, key, history, cases)
                else:
                    models[key] = original(scene, history, cases)
                    if study == "ablations":
                        models[key]["collision"] = original(scene, history, cases, True)
                    else:
                        models[key].update(
                            priors=load_priors(scene), fitted_history=rgpe.fit_history(history)
                        )
                        if a and study == "benchmark":
                            models[key]["pooled"] = (
                                np.concatenate([archive.x for archive in history]),
                                np.concatenate([archive.collision for archive in history]),
                                models[key]["scale"].transform(
                                    np.concatenate([archive.continuous_margin for archive in history])
                                ),
                            )
            model = models[key]
            # Support and clusters are evaluator-only and fixed across full/reduced models.
            task = discovery(
                ref["library"],
                scene,
                ads,
                cases,
                domain,
                rows,
                model["base"],
                model["sources"],
                history,
                digest=fingerprint,
            )
            groups = clusters(task["x"], task["labels"], task["support"]["radius"])
            assert task["support"] == ref["support"] and len(groups) == ref["clusters"]
            assert task["labels"].sum() == ref["methods"]["manifold"]["total"]
            if study == "benchmark":
                if a:
                    task["bank_path"] = str(bank.root)
                else:
                    task.update(root=root, slot=ref["slot"], cohort=ref["cohort"])
            yield dict(task, **{k: v for k, v in model.items() if k not in task}, groups=groups, refs=records)
