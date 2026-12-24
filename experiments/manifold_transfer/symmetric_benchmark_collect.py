"""Native physical bank assembly. Resume only against identical registered coordinates."""

from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from experiments.parallel import prepare_processes
from experiments.storage import read_json, sha256_file, write_json

from .standard_benchmark_collect import drive, highway, start_worker
from .symmetric_benchmark import (
    AUDIT,
    CANDIDATES,
    EMPTY,
    HISTORY,
    LEVELS,
    REG,
    ROOT,
    SCENES,
    A,
    B,
    effective_registration,
)


def execute(job):
    token, scene, level, profile, stage, i, row, bounds, single = job
    mode = "single" if single else "native"
    path = ROOT / mode / stage / scene / level / profile / f"{i:06d}.json.gz"
    if not path.exists():
        start = perf_counter()
        empty = stage == "empty"
        if scene in A:
            record = highway(scene, profile, row, empty, bounds)
        else:
            record = drive(scene, profile, row, empty, single)
        record.update(wall_s=perf_counter()-start, row=row, registration=token)
        write_json(path, record)
    record = read_json(path)
    assert record["registration"] == token and record["row"] == row and record["ads"] == profile
    assert 0 <= record["error"] < 1e-12 and record["wall_s"] > 0
    if stage != "empty":
        assert np.isfinite(record["rss"])
    summary = {k: record[k] for k in ("collision", "background_contact", "offroad",
                                      "wall_s", "seconds", "error", "rss")}
    if stage == "evaluation":
        from experiments.low_rate.confirmation_evaluation import quality
        record["steps"] = len(record["trace"])-1
        summary["quality"] = quality(record, "highway" if scene in A else "metadrive")
    return dict(summary, sha256=sha256_file(path))


def panel(pool, reg, audit, scene, stage, single=False, roster=None):
    lib = "A" if scene in A else "B"
    names = list(dict.fromkeys(a for group in (HISTORY, CANDIDATES)
                               for ids in group[lib].values() for a in ids))
    levels = LEVELS
    if roster:
        names = sum(roster["sources" if stage == "history" else "targets"].values(), [])
        levels = [roster["levels"][scene]]
    mode = "single" if single else "native"
    path = ROOT / mode / stage / scene / "panel.json.gz"
    tasks = []
    table = {k: {} for k in levels}
    for level in levels:
        plan = reg["designs"][scene]["levels"][level]
        rows = plan["screen"][:EMPTY] if stage == "empty" else plan[stage]
        for name in names:
            if stage != "empty" and not audit["empty"][scene][level][name]["empty_ok"]:
                assert stage == "screen"
                table[level][name] = audit["empty"][scene][level][name]
                continue
            for i, row in enumerate(rows):
                tasks.append((audit["registration"], scene, level, name, stage, i,
                              row[:5] if single else row, plan["bounds"], single))
    records = {k: {} for k in levels}
    for n, (spec, value) in enumerate(zip(tasks, pool.map(execute, tasks), strict=True), 1):
        level, name = spec[2:4]
        records[level].setdefault(name, []).append(value)
        if n % 300 == 0:
            print(stage, scene, n, len(tasks), flush=True)
    for level, groups in records.items():
        for name, group in groups.items():
            early = sum(int(r["offroad"]) for r in group) if stage == "empty" else 0
            mask = [i for i, r in enumerate(group) if r["collision"]]
            table[level][name] = dict(
                early=early, empty_ok=early == 0, n=len(group), stage=stage, hits=len(mask), mask=mask,
                background=sum(int(r["background_contact"]) for r in group),
                error=max(r["error"] for r in group), seconds=sum(r["wall_s"] for r in group))
    write_json(path, records)
    print(scene, stage, "complete", flush=True)
    return table


def load_audit():
    token = sha256_file(REG)
    audit = read_json(AUDIT) if AUDIT.exists() else dict(
        registration=token, empty={}, screen={}, history={}, evaluation={}, decisions={},
        method_scores_read=0, max_error=0., calls={}, background_contacts=0)
    assert audit["registration"] == token
    return audit


def collect(lib, stage, scenes=None, single=False):
    reg, audit = effective_registration(), load_audit()
    assert audit.setdefault("geometry", reg["geometry"]) == reg["geometry"]
    roster = None
    if stage in ("history", "evaluation"):
        roster = audit["decisions"][lib]["selected"]
        assert roster
    if lib == "A":
        b = audit["decisions"]["B"]["selected"]
        assert not b or all(s in audit["evaluation"] for s in B)
    prepare_processes()
    with ProcessPoolExecutor(reg["workers"][lib], initializer=start_worker, initargs=(lib,)) as pool:
        for scene in scenes or SCENES[lib]:
            key = "single" if single else stage
            if scene in audit.setdefault(key, {}):
                continue
            use_one = single or (roster is not None and scene == B[-1] and roster["single"])
            table = panel(pool, reg, audit, scene, stage, use_one, roster)
            audit[key][scene] = table
            rows = [r for layer in table.values() for r in layer.values() if r["stage"] == stage]
            audit["calls"].setdefault(key, {})[scene] = sum(r["n"] for r in rows)
            audit["max_error"] = max([audit["max_error"], *(r["error"] for r in rows)])
            audit["background_contacts"] += sum(r["background"] for r in rows)
            write_json(AUDIT, audit)


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:
        collect(*sys.argv[1:])
    else:
        from .symmetric_benchmark_admission import run
        run()
