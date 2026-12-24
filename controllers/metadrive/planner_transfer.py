"""Frenet lane-following port of the frozen HighwayEnv linear MPC."""

import math

import numpy as np

from controllers.highway.factory import create
from driving_envs.highway.observation import VehicleState, VisibleWorld
from driving_envs.metadrive.scenario.route_geometry import RoutePolyline

PLANNER_ID = "target_linear_mpc"


class RouteMPC:
    """Single designated lane and at most one visible car. The planner runs at 5 Hz."""

    def __init__(self, env):
        if env.config["traffic_density"] != 0:
            raise ValueError("This development port handles a single scripted car")
        self.driver = create(PLANNER_ID)
        ego = env.agent
        nodes = ego.navigation.checkpoints
        lane_id = ego.lane_index[-1]
        graph = env.current_map.road_network.graph
        indices = [(a, b, min(lane_id, len(graph[a][b]) - 1)) for a, b in zip(nodes, nodes[1:])]
        self.route = RoutePolyline.from_env(env, {"lane_sequence": indices})
        self.solves = self.emergencies = 0
        self.visible_solves = 0
        self.first_brake_s = None

    def visible_neighbor(self, ego, observation):
        if observation.shape == (259,):
            return ()
        if observation.shape != (263,):
            raise ValueError("Expected one optional 4-value LiDAR neighbor slot")
        slot = observation[19:23]
        if not slot.any():
            return ()
        local_position = (slot[:2] * 2 - 1) * ego.config["lidar"]["distance"]
        position = ego.convert_to_world_coordinates(local_position, ego.position)
        local_velocity = (slot[2:] * 2 - 1) * ego.max_speed_km_h / 3.6
        velocity = ego.convert_to_world_coordinates(local_velocity, ego.velocity)
        speed = float(np.linalg.norm(velocity))
        # This single-lane test uses same-class cars. At rest use the lane heading.
        heading = math.atan2(velocity[1], velocity[0]) if speed > 0.01 else ego.heading_theta
        point = self.route.projection(position, heading)
        return (
            VehicleState(
                "neighbor",
                point.s_m,
                point.lateral_m,
                speed,
                point.heading_error,
                ego.LENGTH,
                ego.WIDTH,
            ),
        )

    def act(self, ego, tick, observation):
        if tick % 2 == 0:
            point = self.route.projection(ego.position, ego.heading_theta)
            state = VehicleState(
                "ego",
                point.s_m,
                point.lateral_m,
                ego.speed,
                point.heading_error,
                ego.LENGTH,
                ego.WIDTH,
            )
            neighbors = self.visible_neighbor(ego, observation)
            control = self.driver.act(VisibleWorld(tick * 0.1, state, neighbors, (0.0,))).limited(
                state.speed, state.length
            )
            self.visible_solves += bool(neighbors)
            if self.first_brake_s is None and control.acceleration < -0.05:
                self.first_brake_s = tick / 10
            self.solves += 1
            self.emergencies += int(
                self.driver.policy.last_diagnostics.get("emergency_brake", False)
            )
            wheelbase = ego.FRONT_WHEELBASE + ego.REAR_WHEELBASE
            curvature = self.route.curvature_at_s(point.s_m + 0.1 * ego.speed)
            steer = control.steering + math.atan(wheelbase * curvature)
            # Normalized actuator request, not an assertion of equal achieved accelerations.
            throttle = control.acceleration / (3 if control.acceleration >= 0 else 8)
            self.action = np.clip([steer / math.radians(ego.max_steering), throttle], -1, 1)
        return self.action
