"""Train the two shared priors in a history-only process, one pair per functional scene."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import torch

from experiments.costs import PeakMemory
from experiments.parallel import initialize_worker
from experiments.storage import freeze, read_json, sha256_file
from testing_methods.baselines import recent
from testing_methods.common.response import archive_fingerprints

from .antihijack import HISTORY_ROOTS, INPUTS
from .folds import BANKS, FORMAL_SCENARIOS, OUT, histories

CACHE = OUT/"baselines"
ARMS = ("hyperbo", "atslg")


def historical_io(event, args):
    if event != "open" or not isinstance(args[0], str) or "results" not in args[0].lower():
        return
    path = Path(args[0]).resolve()
    if not path.is_relative_to(Path.cwd()/"results"):
        return
    path = path.relative_to(Path.cwd())
    if path.is_relative_to(CACHE):
        return
    if args[1] in ("r", "rb") and (path in INPUTS or any(path.is_relative_to(p) for p in HISTORY_ROOTS)):
        return
    raise PermissionError(path)


def pretrain(scene):
    history, _ = histories(scene)
    sources = archive_fingerprints(history)
    assert len(sources) == (8 if scene in FORMAL_SCENARIOS else 4)
    for arm in ARMS:
        path = CACHE/arm/(scene+".pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.with_suffix(".json").exists():
            with PeakMemory() as memory:
                prior = recent.train(history, arm)
            tmp = path.with_suffix(".tmp")
            torch.save(prior, tmp)
            tmp.replace(path)
            freeze(path.with_suffix(".json"), dict(history=sources, model=sha256_file(path),
                   code=sha256_file(Path(recent.__file__)), resources=memory.result))
        assert read_json(path.with_suffix(".json"))["history"] == sources
    load_priors(scene)
    return scene


def load_priors(scene):
    result = {}
    for arm in ARMS:
        path = CACHE/arm/(scene+".pt")
        receipt = read_json(path.with_suffix(".json"))
        assert sha256_file(path) == receipt["model"] and receipt["code"] == sha256_file(Path(recent.__file__))
        result[arm] = (receipt["model"], torch.load(path, weights_only=True, map_location="cpu"))
    return result


if __name__ in ("__main__", "__mp_main__"):
    sys.addaudithook(historical_io)

if __name__ == "__main__":
    initialize_worker()
    start = perf_counter()
    with ProcessPoolExecutor(8, initializer=initialize_worker) as pool:
        for name in pool.map(pretrain, [*FORMAL_SCENARIOS, *(p.name for p in BANKS)]):
            print(name, flush=True)
    print("Offline wall seconds", perf_counter()-start)
