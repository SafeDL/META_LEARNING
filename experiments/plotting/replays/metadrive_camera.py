"""Capture native MetaDrive RGB frames without advancing the simulation."""

from contextlib import contextmanager
from math import atan2, cos, sin, tan

import numpy as np

from experiments.plotting.replays.data import metadrive_map_config
from experiments.plotting.style import REPLAY_FRAME_SIZE

CHASE_DISTANCE_M = 11.2
CHASE_HEIGHT_M = 4.3
LOOK_AHEAD_M = 8.0
LOOK_HEIGHT_M = 0.8
HORIZONTAL_FOV_DEG = 70.0


def place_wheel_meshes(vehicle):
    """Place stock wheel meshes at nominal ride height for planar trajectory replay."""
    from panda3d.core import NodePath

    height = vehicle.TIRE_RADIUS + vehicle.CHASSIS_TO_WHEEL_AXIS
    for wheel in vehicle.system.getWheels():
        x, y, _ = wheel.getChassisConnectionPointCs()
        NodePath(wheel.getNode()).setPos(x, y, vehicle.TIRE_RADIUS - height)
    return height


def distinguish_traffic(vehicle):
    """Recolor just the paint of a private copy of the native traffic model."""
    from panda3d.core import Material

    stock = next(child for child in vehicle.origin.getChildren() if child.find("**/body_carpaint_0"))
    model = stock.copyTo(vehicle.origin)
    stock.detachNode()
    paint = model.find("**/body_carpaint_0")
    material = Material(paint.findMaterial("carpaint"))
    material.setBaseColor((.055, .22, .38, 1))
    paint.setMaterial(material, 1)


@contextmanager
def chase_camera(replay):
    from direct.task import Task
    from metadrive import MetaDriveEnv
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle

    from experiments.metadrive_transfer.gate_zero import SEED, initialize_runtime

    initialize_runtime()
    config = metadrive_map_config(replay.scene)
    config.update(image_observation=True, sensors={"rgb_camera": (RGBCamera, *REPLAY_FRAME_SIZE)},
                  show_interface=False, window_size=(64, 64), multi_thread_render=False)
    config["vehicle_config"].update(image_source="rgb_camera", show_navi_mark=False, show_dest_mark=False,
                                    show_line_to_dest=False, show_line_to_navi_mark=False)
    env = MetaDriveEnv(config)
    try:
        env.reset(seed=SEED)
        poses = replay.actors
        engine = env.engine
        sensor = engine.get_sensor("rgb_camera")
        camera = sensor.get_cam()
        camera.reparentTo(engine.render)
        sensor.get_lens().setFov(HORIZONTAL_FOV_DEG)
        engine.cam.node().setLens(sensor.get_lens())
        spawn = poses["traffic"][0]
        traffic = engine.spawn_object(TrafficDefaultVehicle, position=spawn[:2], heading=float(spawn[2]),
                                      vehicle_config={"navigation_module": None})
        distinguish_traffic(traffic)
        vehicles = {"ego": env.agent, "traffic": traffic}
        heights = {role: place_wheel_meshes(vehicle) for role, vehicle in vehicles.items()}
        for role, vehicle in vehicles.items():
            np.testing.assert_allclose(poses[role][:, 3:5],
                                       np.broadcast_to((vehicle.LENGTH, vehicle.WIDTH), poses[role][:, 3:5].shape))
        focus = poses[replay.partner]

        def capture(index):
            for role, vehicle in vehicles.items():
                x, y, heading = poses[role][index, :3]
                vehicle.set_position((float(x), float(y)), height=heights[role])
                vehicle.set_heading_theta(float(heading))
            x, y, heading = map(float, poses["ego"][index, :3])
            dx, dy = cos(heading), sin(heading)
            tx, ty = focus[index, :2] - (x, y)
            camera.setPos(x - CHASE_DISTANCE_M * dx, y - CHASE_DISTANCE_M * dy, CHASE_HEIGHT_M)
            forward = tx * dx + ty * dy + CHASE_DISTANCE_M
            side = -tx * dy + ty * dx
            yaw = float(np.clip(.25 * atan2(side, max(8.0, forward)), -.18, .18))
            offset = (LOOK_AHEAD_M + CHASE_DISTANCE_M) * tan(yaw)
            camera.lookAt(x + LOOK_AHEAD_M * dx - offset * dy, y + LOOK_AHEAD_M * dy + offset * dx, LOOK_HEIGHT_M)
            # MetaDrive's shadow rig and terrain LOD use the main camera transform.
            engine.camera.setPos(camera.getPos())
            engine.camera.setHpr(camera.getHpr())
            engine.pssm.update(Task)
            engine.graphicsEngine.renderFrame()
            image = sensor.perceive(to_float=False)[..., ::-1]
            if image.shape != (*REPLAY_FRAME_SIZE[::-1], 3) or np.ptp(image) < 16:
                raise RuntimeError(f"Invalid MetaDrive RGB buffer for {replay.scene} at frame {index}")
            return np.ascontiguousarray(image)

        yield capture
    finally:
        env.close()
