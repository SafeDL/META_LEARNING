"""Draw archived poses with HighwayEnv's native 2D road and vehicle graphics."""

from contextlib import contextmanager

import numpy as np

from experiments.plotting.replays.artwork import (
    EGO,
    HIGHWAY_GROUND,
    HIGHWAY_ROAD,
    HIGHWAY_STRIPE,
    OTHER,
    TRAFFIC,
)
from experiments.plotting.style import REPLAY_FRAME_SIZE


@contextmanager
def highway_camera(replay):
    import pygame
    from highway_env.road.graphics import LaneGraphics, RoadObjectGraphics, WorldSurface
    from highway_env.road.lane import LineType, StraightLane
    from highway_env.vehicle.graphics import VehicleGraphics
    from highway_env.vehicle.kinematics import Vehicle
    from highway_env.vehicle.objects import Obstacle

    class ReplaySurface(WorldSurface):
        WHITE = pygame.Color(HIGHWAY_STRIPE)

    class ObstacleGraphics(RoadObjectGraphics):
        YELLOW = pygame.Color(OTHER)

    colors = {"ego": EGO, replay.scenario_actor: TRAFFIC}
    actors = {}
    for role, poses in replay.actors.items():
        actor = Obstacle(None, poses[0, :2]) if role == "obstacle" else Vehicle(None, poses[0, :2])
        actor.LENGTH, actor.WIDTH = poses[0, 3:5]
        np.testing.assert_allclose(poses[:, 3:5], np.broadcast_to(poses[0, 3:5], poses[:, 3:5].shape))
        actor.color = pygame.Color(colors.get(role, OTHER))
        actors[role] = actor

    road = replay.surfaces[0]
    xmin, ymin = road.min(axis=0)
    xmax, ymax = road.max(axis=0)
    edges = np.unique([line[0, 1] for line, _, _ in replay.markings])
    lanes = []
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        y = (lower + upper) / 2
        left = LineType.CONTINUOUS_LINE if index == 0 else LineType.STRIPED
        right = LineType.CONTINUOUS_LINE if index == len(edges) - 2 else LineType.NONE
        lanes.append(StraightLane([xmin, y], [xmax, y], width=upper - lower, line_types=(left, right)))

    surface = ReplaySurface(REPLAY_FRAME_SIZE, 0, pygame.Surface(REPLAY_FRAME_SIZE))
    surface.scaling = REPLAY_FRAME_SIZE[0] / max(27, 2.45 * (ymax - ymin))

    def capture(index):
        ego_x = replay.actors["ego"][index, 0]
        partner_x = replay.actors[replay.partner][index, 0]
        pan = float(np.clip((partner_x - ego_x) / 3, -5, 5))
        surface.move_display_window_to((ego_x + pan, (ymin + ymax) / 2))
        surface.fill(pygame.Color(HIGHWAY_GROUND))
        pygame.draw.polygon(surface, pygame.Color(HIGHWAY_ROAD), [surface.vec2pix(point) for point in road])
        for lane in lanes:
            LaneGraphics.display(lane, surface)
        for role, actor in actors.items():
            actor.position = replay.actors[role][index, :2]
            actor.heading = replay.actors[role][index, 2]
            if role == "obstacle":
                ObstacleGraphics.display(actor, surface, offscreen=True)
            else:
                VehicleGraphics.display(actor, surface, offscreen=True, draw_roof=True)
        return np.ascontiguousarray(pygame.surfarray.array3d(surface).transpose(1, 0, 2))

    yield capture
