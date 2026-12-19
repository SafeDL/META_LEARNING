"""Shared selection primitives for fixed paid candidate pools."""

from time import perf_counter

from experiments.costs import measure_resources


def validate_initial_indices(size, initial_indices, budget, *, minimum=1):
    if (
        not minimum <= len(initial_indices) <= budget <= size
        or len(set(initial_indices)) != len(initial_indices)
        or any(type(index) is not int or not 0 <= index < size for index in initial_indices)
    ):
        raise ValueError("Common initialization must be unique and inside the paid budget")


def greedy_index(candidates, probability, remaining):
    maximum = max(probability[i] for i in remaining)
    return min((i for i in remaining if probability[i] >= maximum - 1e-12),
               key=lambda i: candidates[i].scenario_id)


def static_order(candidates, probability, initial, budget):
    order = list(initial)
    remaining = set(range(len(candidates))) - set(order)
    while len(order) < budget:
        index = greedy_index(candidates, probability, remaining)
        order.append(index)
        remaining.remove(index)
    return order


@measure_resources
def select_static(candidates, oracle, *, initial_indices, budget, probabilities):
    started = perf_counter()
    order = static_order(candidates, probabilities, initial_indices, budget)
    sorting_s = perf_counter() - started
    queries = []
    for step, index in enumerate(order):
        feedback = oracle.query(index, purpose="initial" if step < len(initial_indices) else "target")
        queries.append({
            "query": step + 1, "index": index, "feedback": feedback.to_dict(),
            "prequery_probability": float(probabilities[index]), "conditioning_queries": 0,
            "selection_s": sorting_s if step == 0 else 0.0, "adaptation_s": 0.0,
        })
    return {"method": "static_prior", "queries": queries, "selected_indices": order}
