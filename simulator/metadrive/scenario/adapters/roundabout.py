"""Follow lane sequences in the native MetaDrive roundabout block."""

from typing import Any


def _nodes_for_route(entry: int, exit_: int) -> tuple[str, ...]:
    if entry == 0:
        nodes = [">>>", "1O0_0_", "1O0_1_"]
    else:
        previous = entry - 1
        nodes = [
            f"-1O{previous}_3_",
            f"-1O{previous}_2_",
            f"1O{entry}_0_",
            f"1O{entry}_1_",
        ]
    current = entry
    while current != exit_:
        current = (current + 1) % 4
        nodes.extend((f"1O{current}_0_", f"1O{current}_1_"))
    nodes.extend((f"1O{exit_}_2_", f"1O{exit_}_3_"))
    return tuple(nodes)


def roundabout_route(
    road_network: Any,
    entry: int,
    exit_: int,
    lane_number: int,
) -> tuple[tuple[str, str, int], ...]:
    nodes = _nodes_for_route(entry, exit_)
    route: list[tuple[str, str, int]] = []
    for start, end in zip(nodes, nodes[1:]):
        lanes = road_network.graph.get(start, {}).get(end)
        if lanes is None or lane_number >= len(lanes):
            raise RuntimeError(
                f"roundabout route {entry}->{exit_} is absent from the generated map"
            )
        route.append((start, end, lane_number))
    return tuple(route)
