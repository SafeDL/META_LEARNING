"""Native MetaDrive vehicle appearance and camera constants for zero-step replays."""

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
    material.setBaseColor((0.15, 0.30, 0.44, 1.0))
    paint.setMaterial(material, 1)
