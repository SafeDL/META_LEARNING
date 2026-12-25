"""Repeat registered HighwayEnv controls against sealed feedback, without modifying the original runs."""

from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np

from experiments.low_rate.selection import arm_inputs
from experiments.query import run_isolated
from experiments.storage import read_json, sha256_file, write_json
from testing_methods.baselines import rgpe
from testing_methods.baselines.response_baselines import grouped_gp, standardized_gp

from . import study_replay
from .banks import orders
from .calibrate import cluster_recall
from .ledger import fixed_metrics
from .receipts import replay_receipt
from .statistics import endpoints

METHODS = ("gp50", "pooled", "rgpe_mean")
GPU = Lock()


def path_for(task, seed, arm, mode):
    return study_replay.path_for("highway_baselines", task, seed, f"{arm}_{mode}")


def selector(task, seed, arm, mode):
    if task["library"] != "A" or arm not in METHODS or mode not in ("discovery", "prediction"):
        raise ValueError((task["library"], arm, mode))
    prefix, order = orders(task, seed)
    assert prefix == task["refs"][seed]["initial"] == order[:20]
    fixed = mode == "prediction"
    budget = len(prefix) if fixed and arm == "rgpe_mean" else task["budget"]
    if arm == "pooled":
        models = {
            "joint": dict(pretrained=task["base"], margin_scale=task["scale"]),
            "pooled": task["pooled"],
        }
        fn = standardized_gp.select
        args = dict(
            candidates=task["cases"], domain=task["domain"], budget=budget, initial_indices=prefix,
            device="cuda", lambda_r=0.1, **arm_inputs(arm, task["x"].shape[1], models),
        )
    else:
        fn, args, rss = study_replay.inputs(task, arm, prefix, budget, seed)
        assert rss
    if arm == "rgpe_mean":
        counts = (0, 5, 10, 20) if fixed else ()
    else:
        counts = (0, 5, 10, 20, 50, 100, 200) if fixed else (0,)
    args.update(snapshot_counts=counts, query_order=order[:budget] if fixed else None)
    return fn, args


def replay(task, seed, arm, mode):
    """New receipts measure a separate replay. Never substitute its timing for an archived cost."""
    fn, args = selector(task, seed, arm, mode)
    prefix, budget = args["initial_indices"], args["budget"]
    ref = task["refs"][seed]
    modules = (rgpe,) if arm == "rgpe_mean" else (standardized_gp, grouped_gp)
    spec = dict(
        library="A", scene=task["scene"], ads=task["ads"], seed=seed, method=arm, mode=mode,
        digest=task["digest"], calibration=ref["calibration"], model=task["model_hash"],
        initial=prefix, budget=budget, query_order=args["query_order"], snapshots=list(args["snapshot_counts"]),
        feedback="strict", code={m.__name__: sha256_file(Path(m.__file__)) for m in modules},
    )
    path = path_for(task, seed, arm, mode)
    ledger, = study_replay.Transport(task, budget, [(fn, args, True)]).ledgers
    if path.exists():
        data = read_json(path)
    else:
        with GPU if arm == "pooled" else nullcontext():
            start = perf_counter()
            result = run_isolated(fn, args, ledger)
            elapsed = perf_counter() - start
        data = replay_receipt(spec, result, ledger)
        data["wall_s"] = elapsed
    result = study_replay.verify(data, ledger, prefix, spec)
    indices = result["selected_indices"]
    if mode == "prediction":
        assert indices == args["query_order"]
        values = fixed_metrics(result, orders(task, seed)[1], task["labels"], initial=prefix)
    else:
        values, _ = endpoints(indices, task["labels"], task["outside"])
        values["cluster100"] = cluster_recall(task["groups"], indices)
    for key, value in values.items():
        expected = ref["methods"][arm][key]
        if value != expected:
            assert value is not None and expected is not None, (path, key)
            np.testing.assert_allclose(value, expected, atol=1e-12, rtol=0, err_msg=f"{path}: {key}")
    if not path.exists():
        write_json(path, data)
    return result
