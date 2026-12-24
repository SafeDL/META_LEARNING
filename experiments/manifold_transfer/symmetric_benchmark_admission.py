"""Exhaust the cross-scene roster and level combinations before any fallback."""

from itertools import combinations, product

from experiments.storage import write_json

from .symmetric_benchmark import (
    AUDIT,
    CANDIDATES,
    HISTORY,
    LEVELS,
    SCENES,
    SIZES,
    B,
    N,
    disjoint,
)
from .symmetric_benchmark_collect import collect, load_audit


def names(groups):
    return sum(groups.values(), [])


def rectangle(lib, sources, targets, cells):
    h, t = names(sources), names(targets)
    disjoint(h, t)
    sizes = (len(h), len(t)) if lib == "A" else (len(h)/2, len(t)/2)
    if sizes not in SIZES[lib]:
        raise ValueError("Unregistered size")
    families = set(HISTORY[lib])
    if lib == "A" and len(h) == 6:
        families.remove("search")
    for roster, catalog in ((sources, HISTORY), (targets, CANDIDATES)):
        if (set(roster) != families or any(len(group) < 2 or not set(group) <= set(catalog[lib][f])
                                          for f, group in roster.items())
                or len({len(group) for group in roster.values()}) != 1):
            raise ValueError("Invalid or asymmetric roster")
    expected = set(product(t, SCENES[lib]))
    if len(cells) != len(expected) or set(cells) != expected:
        raise ValueError("Missing or repeated task")
    return len(cells)


def diverse(rows, group):
    return len({tuple(rows[a]["mask"]) for a in group}) >= 2


def eligible(row, source):
    lo, hi = (1, 149) if source else (3, 33)
    return (row["empty_ok"] and row["stage"] == "screen" and row["n"] == N
            and row["background"] == 0 and lo <= row["hits"] <= hi)


def rosters(lib, size, source):
    groups = (HISTORY if source else CANDIDATES)[lib]
    keys = [k for k in groups if not (lib == "A" and size == 6 and k == "search")]
    for parts in product(*(combinations(groups[k], 2 if lib == "A" else size) for k in keys)):
        if lib == "B" and source and size == 3 and not set(groups["planning"][:2]) <= set(parts[0]):
            continue
        yield dict(zip(keys, map(list, parts), strict=True))


def options(lib, tables, size, single=False, relax_round=False):
    for i, h in enumerate(rosters(lib, size[0], True)):
        for j, t in enumerate(rosters(lib, size[1], False)):
            if set(names(h)) & set(names(t)):
                continue
            choices = {}
            for s, levels in tables.items():
                choices[s] = []
                for level in LEVELS:
                    rows = levels[level]
                    if relax_round and s == B[-1]:
                        if all(rows[a]["empty_ok"] for a in names(h)+names(t)) and (
                                any(rows[a]["background"] for a in names(h)+names(t)) or
                                any(not eligible(rows[a], False) for a in names(t))):
                            choices[s].append(level)
                        continue
                    if not all(eligible(rows[a], True) for a in names(h)):
                        continue
                    if not all(eligible(rows[a], False) for a in names(t)):
                        continue
                    if s == "LVD" and not (diverse(rows, names(HISTORY["A"])) and diverse(rows, names(h))):
                        continue
                    if lib == "B" and not all(diverse(rows, group) for group in h.values()):
                        continue
                    choices[s].append(level)
                if not choices[s]:
                    break
            if len(choices) != len(tables) or not all(choices.values()):
                continue
            for levels in product(*choices.values()):
                mapping = dict(zip(choices, levels, strict=True))
                counts = sorted(tables[s][k][a]["hits"] for s, k in mapping.items() for a in names(t))
                middle = len(counts)//2
                median = (counts[middle]+counts[(len(counts)-1)//2])/2
                yield ((i, j, max(counts), abs(median-13.5)), dict(
                    levels=mapping, sources=h, targets=t, single=single, peak=max(counts),
                    median=median, cells=rectangle(lib, h, t, list(product(names(t), SCENES[lib])))))


def decision(lib, audit):
    tables = {s: audit["screen"][s] for s in SCENES[lib]}
    outcomes = []
    for size in SIZES[lib]:
        for single in ([False, True] if lib == "B" else [False]):
            if single:
                if not next(options(lib, tables, size, relax_round=True), None):
                    continue
                if not audit.get("single"):
                    return dict(retry=True, counts=outcomes)
            actual = dict(tables, **audit["single"]) if single else tables
            entries = list(options(lib, actual, size, single))
            outcomes.append(dict(size=list(size), single=single, feasible=len(entries)))
            if entries:
                return dict(retry=False, counts=outcomes, selected=min(entries, key=lambda p: p[0])[1])
    return dict(retry=False, counts=outcomes, selected=None)


def run():
    for lib in ("B", "A"):
        collect(lib, "empty")
        collect(lib, "screen")
        audit = load_audit()
        result = decision(lib, audit)
        if result["retry"]:
            collect(lib, "screen", [B[-1]], True)
            audit = load_audit()
            result = decision(lib, audit)
        print(lib, result, flush=True)
        audit["decisions"][lib] = result
        write_json(AUDIT, audit)
        if result["selected"]:
            collect(lib, "history")
            collect(lib, "evaluation")


if __name__ == "__main__":
    run()
