"""Score a paid fixed-suite query order for the published endpoints."""

from math import ceil, fsum

from experiments.comparisons.regression.fixed_inputs import AUC_WINDOW, NEW_WINDOW


def score(previous, current, order, *, auc_window=AUC_WINDOW, new_window=NEW_WINDOW):
    if len(previous) != len(current) or len(set(order)) != len(order) or any(
            type(i) is not int or not 0 <= i < len(current) for i in order):
        raise ValueError("Invalid paired labels or repeated/out-of-suite paid query")
    total = sum(current)
    goal = ceil(9 * total / 10) if total else None
    new = {i for i, (old, now) in enumerate(zip(previous, current)) if now and not old}
    paid_collisions, q90, new_positions = 0, None, []
    counts = []
    for call, index in enumerate(order, 1):
        paid_collisions += current[index]
        if q90 is None and goal is not None and paid_collisions == goal:
            q90 = call
        if index in new:
            new_positions.append(call)
        counts.append(paid_collisions)
    if (total and q90 is None) or len(order) != max(auc_window, q90 or 0):
        raise ValueError("Paid order does not stop at the later of Q90 and the observation window")
    return {"total_collisions": total, "q90_target": goal, "q90": q90,
            "q90_fraction": q90 / len(current) if q90 is not None else None,
            "auc_500": fsum(counts[:auc_window]) / (auc_window * total) if total else None,
            "new_collisions": len(new), "new_in_first_100": sum(q <= new_window for q in new_positions),
            "first_new": next(iter(new_positions), None), "logical_queries": len(order),
            "cumulative_collisions": counts}
