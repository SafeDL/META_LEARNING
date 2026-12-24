"""Read-only collision and RSS quality checks on a native HighwayEnv bank."""

import math

import numpy as np

from .record_audit import BankTruth
from .rss import measurement_contract


def background_profile(bank, truth):
    from driving_envs.highway.collision_env import default_lane_centers

    profile = {
        "background_road_departures": 0,
        "background_road_departures_without_ego_collision": 0,
        "background_crash_before_ego_collision": 0,
        "minimum_background_road_margin_m": math.inf,
        "time_limit_without_collision_or_ego_departure": 0,
    }
    for index, scene in enumerate(bank.candidates):
        centers = default_lane_centers(scene.kind)
        if scene.kind == "side_encroachment":
            centers = (0.0, 4.0) if scene.categories["side"] == "left" else (4.0, 8.0)
        lower, upper = min(centers) - 2, max(centers) + 2
        execution = bank(scene)
        trace = execution.trajectory
        departed, first_background_crash, first_ego_crash = False, math.inf, math.inf
        for frame in trace:
            if frame["collision"]:
                first_ego_crash = min(first_ego_crash, frame["time_s"])
            if any(not c["scripted"] for c in frame["background_controls"].values()):
                first_background_crash = min(first_background_crash, frame["time_s"])
            for actor in frame["actors"]:
                if actor["actor_id"] == "ego":
                    continue
                half = (
                    abs(math.sin(actor["heading"])) * actor["length"]
                    + abs(math.cos(actor["heading"])) * actor["width"]
                ) / 2
                margin = min(actor["y"] - half - lower, upper - actor["y"] - half)
                profile["minimum_background_road_margin_m"] = min(
                    profile["minimum_background_road_margin_m"], margin
                )
                departed |= margin < -1e-9
        collision = bool(truth.labels[index])
        profile["background_road_departures"] += int(departed)
        profile["background_road_departures_without_ego_collision"] += int(
            departed and not collision
        )
        profile["background_crash_before_ego_collision"] += int(
            first_background_crash < first_ego_crash - 1e-9
        )
        profile["time_limit_without_collision_or_ego_departure"] += int(
            not collision
            and "road_departure" not in execution.feedback.safety.violations
            and trace[-1]["time_s"] >= bank.manifest["contract"]["episode_duration_s"] - 1e-9
        )
    if not math.isfinite(profile["minimum_background_road_margin_m"]):
        raise ValueError("Historical traffic scene has no measured background geometry")
    return profile


def audit_bank(bank):
    truth = BankTruth(bank)
    if not np.isfinite(truth.margins).all():
        raise ValueError("Target RSS measurements contain nonfinite values")
    maximum_stored_error, stored_rss = 0.0, 0
    for index, scene in enumerate(bank.candidates):
        feedback = bank(scene).feedback
        if feedback.safety.rss_margin is not None:
            if feedback.rss_contract != measurement_contract():
                raise ValueError("Stored target RSS uses a different measurement definition")
            error = abs(float(feedback.safety.rss_margin) - float(truth.margins[index]))
            if not np.isfinite(error) or error > 1e-12:
                raise ValueError("Stored target RSS disagrees with its measured native trajectory")
            maximum_stored_error = max(maximum_stored_error, error)
            stored_rss += 1
    return {
        "profile": {**truth.profile, **background_profile(bank, truth)},
        "rss": {
            "contract": measurement_contract(),
            "measured_records": len(truth.margins),
            "stored_rss_records": stored_rss,
            "maximum_stored_rss_error": maximum_stored_error,
            "minimum": float(truth.margins.min()),
            "maximum": float(truth.margins.max()),
            "mean": float(truth.margins.mean()),
        },
    }
