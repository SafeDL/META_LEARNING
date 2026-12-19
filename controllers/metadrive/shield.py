"""Runtime braking guard using the visible nearest-vehicle LiDAR slot."""

import numpy as np

from experiments.rss import longitudinal_distance


class BrakingShield:
    def __init__(self, policy, ego):
        self.policy = policy
        self.ego = ego
        self.interventions = 0

    def act(self, observation):
        # The independent frozen actor takes 259 values without a vehicle slot.
        action = self.policy(np.concatenate((observation[:19], observation[23:])))
        slot = observation[19:23]
        if not slot.any():
            return action
        position = (slot[:2] * 2 - 1) * self.ego.config["lidar"]["distance"]
        relative_velocity = (slot[2:] * 2 - 1) * self.ego.max_speed_km_h / 3.6
        x, y = position
        vx, vy = relative_velocity
        speed = self.ego.speed
        required_gap = self.ego.LENGTH + longitudinal_distance(speed, max(0.0, speed + vx))
        same_lane = 0 < x < required_gap and abs(y) <= self.ego.WIDTH and vx < 0
        # Predict entry into the lateral body envelope during the response interval.
        crossing_time = (abs(y) - self.ego.WIDTH) / abs(vy) if y * vy < 0 else np.inf
        crossing = (
            0 < crossing_time <= 1.0
            and 0 < x < required_gap
            and abs(x + crossing_time * vx) <= self.ego.LENGTH
        )
        if same_lane or crossing:
            self.interventions += 1
            return np.array([action[0], -1.0])
        return action
