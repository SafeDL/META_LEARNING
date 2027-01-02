"""Independent array-based recomputation of the Frenet RSS scalar."""

import numpy as np

from experiments.collection.metadrive.feedback import MAX_MARGIN
from experiments.rss import DEFAULT


def recompute(trajectory, route):
    if trajectory[0][1] is None:
        return MAX_MARGIN
    actors = np.asarray(trajectory, dtype=np.float64)
    a = route.points[:-1]
    delta = np.diff(route.points, axis=0)
    lengths2 = np.einsum("si,si->s", delta, delta)
    length = np.sqrt(lengths2)
    local = actors[:, :, None, :2] - a
    t = np.clip(np.einsum("tnsi,si->tns", local, delta) / np.maximum(lengths2, 1e-12), 0, 1)
    proj = a + t[:, :, :, None] * delta
    residual = actors[:, :, None, :2] - proj
    closest = np.argmin(np.einsum("tnsi,tnsi->tns", residual, residual), axis=-1)
    along = np.take_along_axis(t, closest[:, :, None], axis=2)[:, :, 0]
    tangent = delta[closest] / length[closest, None]
    normal = np.stack((-tangent[:, :, 1], tangent[:, :, 0]), axis=2)
    offset = np.take_along_axis(residual, closest[:, :, None, None], axis=2)[:, :, 0]
    station = route.arc_lengths_m[closest] + along * length[closest]
    lateral = np.sum(offset * normal, axis=2)
    dir_vector = np.stack((np.cos(actors[:, :, 4]), np.sin(actors[:, :, 4])), axis=2)
    c = np.abs(np.sum(dir_vector * tangent, axis=2))
    s = np.abs(np.sum(dir_vector * normal, axis=2))
    half_x = np.sum((actors[:, :, 5] * c + actors[:, :, 6] * s) / 2, axis=1)
    half_y = np.sum((actors[:, :, 5] * s + actors[:, :, 6] * c) / 2, axis=1)
    vx = np.sum(actors[:, :, 2:4] * tangent, axis=2)
    vy = np.sum(actors[:, :, 2:4] * normal, axis=2)
    p = DEFAULT
    longitudinal = []
    lateral_distance = []
    reaction = (p.ego_response_s, p.other_response_s)
    for rear in (0, 1):
        front = 1 - rear
        rr, rf = reaction[rear], reaction[front]
        u, v, closing = np.maximum(vx[:, rear], 0), np.maximum(vx[:, front], 0), np.minimum(vx[:, front], 0)
        longitudinal.append(half_x + np.maximum(0,
            u * rr + p.acceleration_mps2 * rr ** 2 / 2
            + (u + rr * p.acceleration_mps2) ** 2 / (2 * p.braking_min_mps2)
            - v ** 2 / (2 * p.braking_max_mps2),
        ) - closing * rf + closing ** 2 / (2 * p.braking_min_mps2))
        w, z = vy[:, rear], vy[:, front]
        wp, zp = w + rr * p.lateral_acceleration_mps2, z - rf * p.lateral_acceleration_mps2
        lateral_distance.append(half_y + p.lateral_buffer_m + np.maximum(0,
            (w + wp) * rr / 2 - (z + zp) * rf / 2
            + (np.maximum(wp, 0) ** 2 + np.minimum(zp, 0) ** 2) / (2 * p.lateral_braking_mps2),
        ))
    dx = station[:, 1] - station[:, 0]
    dy = lateral[:, 1] - lateral[:, 0]
    margin = np.maximum.reduce((dx / longitudinal[0], -dx / longitudinal[1],
                                dy / lateral_distance[0], -dy / lateral_distance[1])) - 1
    return float(np.clip(margin.min(), -1.0, MAX_MARGIN))
