"""Derive normalized 2-D RSS margins in the ego route's Frenet frame."""

import math

import numpy as np

from experiments.rss import DEFAULT, lateral_distance, longitudinal_distance

MAX_MARGIN = 10.0


def longitudinal(rear, front, rear_is_ego):
    margin = longitudinal_distance(max(0.0, rear), max(0.0, front), rear_is_ego=rear_is_ego)
    # A negative forward component closes distance during the front car's response.
    if front < 0:
        rho = DEFAULT.other_response_s if rear_is_ego else DEFAULT.ego_response_s
        margin += -front * rho + front ** 2 / (2 * DEFAULT.braking_min_mps2)
    return margin


def support(state, tangent):
    angle, length, width = state[4:]
    c = abs(math.cos(angle) * tangent[0] + math.sin(angle) * tangent[1])
    s = abs(math.sin(angle) * tangent[0] - math.cos(angle) * tangent[1])
    return (length * c + width * s) / 2, (length * s + width * c) / 2


def rss_margin(trajectory, route):
    margins = []
    for ego, traffic in trajectory:
        if traffic is None:
            continue
        state = [route.projection(car[:2], car[4]) for car in (ego, traffic)]
        e, t = state
        dx, dy = t.s_m - e.s_m, t.lateral_m - e.lateral_m
        ex, ey = support(ego, e.tangent)
        tx, ty = support(traffic, t.tangent)
        evx = float(np.dot(ego[2:4], e.tangent))
        evi = float(np.dot(ego[2:4], [-e.tangent[1], e.tangent[0]]))
        tvx = float(np.dot(traffic[2:4], t.tangent))
        tvi = float(np.dot(traffic[2:4], [-t.tangent[1], t.tangent[0]]))
        longitudinal_body = ex + tx
        lateral_body = ey + ty
        margins.append(max(
            dx / (longitudinal_body + longitudinal(evx, tvx, True)),
            -dx / (longitudinal_body + longitudinal(tvx, evx, False)),
            dy / (lateral_body + lateral_distance(evi, tvi)),
            -dy / (lateral_body + lateral_distance(tvi, evi, lower_is_ego=False, upper_is_ego=True)),
        ) - 1.0)
    return float(min(MAX_MARGIN, min(margins, default=MAX_MARGIN)))


def minimum_envelope_clearance(trajectory):
    if trajectory[0][1] is None:
        return None
    values = np.asarray(trajectory, dtype=np.float64)
    headings = values[:, :, 4]
    forward = np.stack((np.cos(headings), np.sin(headings)), axis=2)
    lateral = np.stack((-forward[:, :, 1], forward[:, :, 0]), axis=2)
    axes = np.concatenate((forward, lateral), axis=1)
    sep = np.abs(np.einsum("tad,td->ta", axes, values[:, 1, :2] - values[:, 0, :2]))
    longitudinal_extent = np.einsum("tav,tv->ta", np.abs(np.einsum("tad,tvd->tav", axes, forward)), values[:, :, 5])
    lateral_extent = np.einsum("tav,tv->ta", np.abs(np.einsum("tad,tvd->tav", axes, lateral)), values[:, :, 6])
    return float(np.min(np.max(sep - (longitudinal_extent + lateral_extent) / 2, axis=1)))
