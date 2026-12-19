"""Phase S physical coordinates, stratified sampling and native executor dispatch."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.stats import qmc

from experiments.schema import Scenario

from .highway_scenes import (
    HIGHWAY_SPECS,
    build_initial_states,
    execute_interactive,
    load_highway_ads,
    passes_kinematic_prefilter,
)
from .metadrive_scenes import (
    conflict_to_rollout,
    execute_metadrive_batch,
    passes_metadrive_prefilter,
)

OUTPUT = Path(__file__).resolve().parents[3] / "results" / "atbd" / "sparse_island"
W1 = "wide_double_squeeze_cut_in"
W2B = "wide_open_lane_change_gap"
ACTIVE_SCENES = (W1,)


@dataclass(frozen=True)
class SparseScene:
    platform: str
    base: str
    bounds: tuple[tuple[float, float], ...]
    strata: tuple = (None,)


SCENES = {
    W1: SparseScene(
        "highway", "double_squeeze_cut_in",
        ((22, 32), (10, 36), (-7, 1.5), (0.4, 2.2), (2.5, 8), (12, 46)),
        ("left", "right"),
    ),
    "wide_occluded_cutout_corridor": SparseScene(
        "highway", "occluded_cutout_corridor",
        ((20, 32), (18, 46), (78, 165), (14, 58), (20, 34)),
    ),
    "wide_ramp_merge": SparseScene(
        "metadrive", "ramp_merge_conflict",
        ((16, 38), (5, 10.5), (6, 13), (-2.2, 1.4)), (0, 1, 2),
    ),
    W2B: SparseScene("highway", W2B, tuple(HIGHWAY_SPECS[W2B].bounds.values()), ("left", "right")),
}


def highway_scenario(scene: str, coord: tuple, identifier: str) -> Scenario:
    spec = SCENES[scene]
    has_side = spec.strata != (None,)
    params = dict(zip(HIGHWAY_SPECS[spec.base].continuous_fields, coord[has_side:], strict=True))
    return Scenario(identifier, spec.base, params, {"side": coord[0]} if has_side else {})


def rollout_coordinate(coord: tuple) -> tuple:
    route, d_ego, v_ego, v_traffic, dt = coord
    return route, d_ego, v_traffic * (d_ego / v_ego + dt), v_ego, v_traffic


def physical_key(scene: str, coord: tuple, *, legacy: bool = False) -> tuple:
    """Compare native inputs at the legacy archive's 0.01-unit precision."""
    spec = SCENES[scene]
    if spec.platform == "highway":
        return coord
    physical = conflict_to_rollout(spec.base, coord) if legacy else rollout_coordinate(coord)
    return (physical[0], *(round(v, 2) for v in physical[1:]))


def passes_prefilter(scene: str, coord: tuple, routes=None) -> bool:
    spec = SCENES[scene]
    if spec.platform == "highway":
        candidate = highway_scenario(scene, coord, "prefilter")
        if not passes_kinematic_prefilter(candidate):
            return False
        ego, *others = build_initial_states(candidate)
        return all(math.hypot(other.x - ego.x, other.y - ego.y) >= 12 for other in others)

    route, d_ego, d_traffic, v_ego, v_traffic = rollout_coordinate(coord)
    dt = coord[-1]
    geometry = routes[route]
    # The inherited prefilter operates in arrival-time coordinates rounded to 0.01 m.
    if not passes_metadrive_prefilter(spec.base, (route, v_ego, v_traffic, d_ego / v_ego, dt), routes):
        return False
    if not 14.0 <= d_traffic <= geometry.traffic_conflict_m - 4.0:
        return False
    ego = geometry.ego.position_at_s(geometry.ego_conflict_m - d_ego)
    traffic = geometry.traffic.position_at_s(geometry.traffic_conflict_m - d_traffic)
    return bool(np.linalg.norm(ego - traffic) >= 12.0)


def sample_coordinates(scene: str, count: int, seed: int, excluded=(), routes=None) -> list[tuple]:
    spec = SCENES[scene]
    used = set(excluded)
    groups = []
    for k, stratum in enumerate(spec.strata):
        quota = count // len(spec.strata) + (k < count % len(spec.strata))
        engine = qmc.Sobol(d=len(spec.bounds), scramble=True, seed=seed + k)
        points = []
        if quota:
            for row in engine.random_base2(math.ceil(math.log2(quota * 32))):
                continuous = tuple(round(lo + float(u) * (hi - lo), 2)
                                   for u, (lo, hi) in zip(row, spec.bounds, strict=True))
                coord = continuous if stratum is None else (stratum, *continuous)
                key = physical_key(scene, coord)
                if key in used or not passes_prefilter(scene, coord, routes):
                    continue
                points.append(coord)
                used.add(key)
                if len(points) == quota:
                    break
        if len(points) != quota:
            raise RuntimeError(f"Insufficient feasible Sobol samples for {scene} stratum {stratum}")
        groups.append(points)
    return [group[i] for i in range(max(map(len, groups))) for group in groups if i < len(group)]


def normalized(scene: str, coords: list[tuple]) -> np.ndarray:
    spec = SCENES[scene]
    offset = int(spec.strata != (None,))
    lo, hi = np.asarray(spec.bounds).T
    continuous = (np.asarray([c[offset:] for c in coords], dtype=np.float64) - lo) / (hi - lo)
    if not offset:
        return continuous
    category = [spec.strata.index(c[0]) for c in coords]
    if spec.platform == "highway":
        return np.column_stack((continuous, category))
    return np.column_stack((np.asarray(category) / (len(spec.strata) - 1), continuous))


def support_geometry(candidate_x: np.ndarray, history_collisions: np.ndarray) -> tuple:
    """Median candidate nearest-neighbor radius and capped history-only support."""
    radius = float(np.median(cKDTree(candidate_x).query(candidate_x, k=2)[0][:, 1]))
    unique_history = np.unique(history_collisions, axis=0)
    if not len(unique_history):
        return radius, radius, np.ones(len(candidate_x), dtype=bool)
    tree = cKDTree(unique_history)
    support = radius
    if len(unique_history) >= 2:
        support = min(float(np.quantile(tree.query(unique_history, k=2)[0][:, 1], 0.75)), 1.25 * radius)
    return radius, support, tree.query(candidate_x)[0] > support


def collision_components(x: np.ndarray, radius: float) -> tuple[int, np.ndarray]:
    tree = cKDTree(x)
    graph = tree.sparse_distance_matrix(tree, radius, output_type="coo_matrix")
    return connected_components(graph, directed=False)


def execute_chunk(scene: str, ads: str, coords: list[tuple]) -> list[dict]:
    import torch

    torch.set_num_threads(1)
    spec = SCENES[scene]
    if spec.platform == "highway":
        return [execute_interactive(load_highway_ads(ads), highway_scenario(scene, coord, f"{scene}_{i}"),
                                    include_collision_time=True) for i, coord in enumerate(coords)]

    from experiments.metadrive_transfer.gate_zero import initialize_runtime

    initialize_runtime()
    candidates = [{"coordinate": list(c), "features": list(c),
                   "rollout_coordinate": list(rollout_coordinate(c))} for c in coords]
    return execute_metadrive_batch(spec.base, ads, candidates, include_collision_time=True)
