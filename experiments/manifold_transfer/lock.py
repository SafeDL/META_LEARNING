"""One-fold deterministic audit and immutable release of the chosen configuration."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.initialization import initial_indices
from experiments.low_rate.scoring import support
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.storage import freeze, read_json, sha256_file
from testing_methods.common.response import archive_fingerprints
from testing_methods.history_transfer.joint_learning import load
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources
from testing_methods.manifold_transfer.selection import Settings, select

from .calibrate import FROZEN, HISTORY, SYM, Ledgers, cluster_recall, clusters, seconds
from .folds import OUT, SEEDS, jobs
from .ledger import audit, costs, fixed_metrics
from .statistics import endpoints

CONFIG = Settings(SYM, SYM, 4, "reducible_lq", .5)


def hashes():
    model = Path("testing_methods/manifold_transfer")
    paths = [model/"posterior.py", model/"selection.py", Path(__file__).with_name("ledger.py")]
    return dict(evidence={n: sha256_file(OUT/n) for n in ("contest.json.gz", "antihijack.json.gz")},
                code={p.name: sha256_file(p) for p in paths})


def main():
    initialize_worker()
    record = hashes()
    data = read_json(OUT/"antihijack.json.gz")
    ref = data["folds"][0]
    scene, _, direction, train, held = next(jobs())
    folder = HISTORY/ref["id"]
    assert ref["id"] == f"{scene}/{held.source_id}/{direction}"
    assert sha256_file(folder/"target_kernel.pt") == ref["kernel"]
    base, spec = load(folder/"target_kernel.pt")
    assert spec["history_fingerprints"] == archive_fingerprints(train)
    sources = build_sources(base, train, held.scenarios, MarginScale(**spec["margin_scale"]))
    y = held.collision
    info, masks = support(np.concatenate([a.x[a.collision] for a in train]), held.x, y)
    groups = clusters(held.x, y, info["radius"])
    duration = seconds(scene, held)
    arm = CONFIG.acquisition
    assert data["protocol"]["seeds"] == SEEDS
    assert data["protocol"]["arms"][arm] == dict(asdict(CONFIG), w0=list(SYM), share_target=list(SYM))

    def check(j):
        seed = SEEDS[j]
        prefix = initial_indices(len(y), 20, seed)
        public = dict(base=base, sources=sources, x=held.x, initial=prefix, budget=200, cfg=CONFIG)
        transport = Ledgers(held, [arm], 200)
        result = run_isolated(select, public, transport.ledgers[0])
        records = transport.ledgers[0].records
        checks = {}
        error = audit(result, records, held.scenarios, transport.reveal, public, residuals=checks)
        idx = result["selected_indices"]
        receipt = read_json(folder/str(seed)/"antihijack.json.gz")[arm]
        resources, _ = costs(result, duration)
        actual = dict(indices=idx, labels=y[idx].tolist(), snapshot=result["snapshot"],
                      error=error, residuals=checks)
        assert receipt.pop("resources") == {k: ref["seeds"][j][arm][k] for k in resources}
        assert actual == receipt
        values, err = endpoints(idx, y, masks["1.0"])
        early, e = endpoints(idx[:100], y, masks["1.0"])
        values.update(fixed_metrics(result, prefix, y), aurc100=early["aurc"],
                      cluster100=cluster_recall(groups, idx), error=max(error, err, e), residuals=checks)
        volatile = {"adaptation_s", "selection_s", "wall_s", "cpu_mb"}
        values.update({k:v for k,v in resources.items() if k not in volatile})
        assert values == {k:v for k,v in ref["seeds"][j][arm].items() if k not in volatile}
        return dict(seed=seed, matching_fields=sorted(values), order_labels_snapshot_equal=True,
                    max_drift=0, measured=resources)

    with ThreadPoolExecutor(len(SEEDS)) as pool:
        checks = list(pool.map(check, range(len(SEEDS))))
    assert hashes() == record
    freeze(FROZEN, dict(record, settings=asdict(CONFIG), fold=ref["id"], checks=checks))
    with FROZEN.with_suffix(".sha256").open("x") as out:
        out.write(sha256_file(FROZEN))
    print(record, sha256_file(FROZEN))


if __name__ == "__main__":
    main()
