"""Run the two suite interventions, longest sealed reference time first."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from time import perf_counter

from experiments.parallel import initialize_worker
from experiments.storage import read_json, write_json

from .banks import regression
from .evaluate import frozen
from .folds import OUT
from .ledger import replay
from .lock import CONFIG

ARMS = {
    "flat_uniform": replace(CONFIG, w0=None, share_target=None),
    "latent_greedy": replace(CONFIG, acquisition="greedy", kappa=0.),
}
CACHE = OUT / "paid/ablations/regression"


def run(task, name, spec):
    seed, = task["seeds"]
    assert spec["seed"] == seed and task["prefix"] == spec["initial"]
    assert task["digest"] == spec["digest"] and task["changed"]
    path = CACHE / task["scene"] / task["ads"] / task["version"] / str(seed) / (name+".json.gz")
    cfg = ARMS[name]
    public = dict(x=task["x"], base=task["base"], sources=task["sources"],
                  initial=task["prefix"], budget=task["budget"], cfg=cfg)
    settings = {k:list(v) if isinstance(v, tuple) else v for k,v in asdict(cfg).items()}
    identity = dict(spec, method=name, settings=settings, inputs=task["inputs"])
    result, err = replay(path, task["cases"], task["rows"], public, identity, True)
    assert read_json(path)["new_physical_calls"] == 0
    return str(path), len(result["queries"]), err


def main():
    initialize_worker()
    digest, _ = frozen()
    start = perf_counter()
    refs = {(r["scene"], r["ads"], r["version"]):r
            for r in read_json(OUT/"evaluation.json.gz")["rows"] if r["library"] == "regression"}
    tasks = {(t["scene"], t["ads"], t["version"]):t for t in regression()}
    assert len(tasks) == 18 and tasks.keys() == refs.keys()
    jobs = []
    with ProcessPoolExecutor(10, initializer=initialize_worker) as pool:
        for key in sorted(tasks, key=lambda k: -refs[k]["methods"]["manifold"]["wall_s"]):
            ref = refs[key]
            assert ref["calibration"] == digest
            spec = {k:v for k,v in ref.items() if k not in ("methods", "diagnostic", "error", "support")}
            jobs.extend(pool.submit(run, tasks[key], arm, spec) for arm in ARMS)
        for i, job in enumerate(as_completed(jobs), 1):
            print(i, job.result(), perf_counter()-start, flush=True)
    assert frozen()[0] == digest
    path = CACHE/"batch.json"
    if not path.exists():
        write_json(path, dict(wall_s=perf_counter()-start, workers=10, trajectories=len(jobs)))


if __name__ == "__main__":
    main()
