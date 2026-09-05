"""
mapping.py
────────────────────────────────────────────────────────────────────────
Small glue module: takes raw sensor readings in body/sensor frame and
turns them into world-frame updates for env_checker.MapEnvironment.

Kept separate from sensor_interface.py (which only acquires data) and
env_checker.py (which only stores/queries the map) so each piece can be
tested independently.
"""

import numpy as np


def yaw_rotation_matrix(yaw_rad):
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    return np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1],
    ])


def body_cloud_to_world(cloud_body, drone_pos_world, yaw_rad):
    """
    cloud_body     : Nx3 points already rotated into the drone BODY frame
                      (sensor_interface's backend applies the fixed
                      sensor-to-body extrinsic; this applies the
                      time-varying body-to-world yaw + translation).
    drone_pos_world : [x, y, z] current drone position, ENU/world frame.
    yaw_rad         : current yaw estimate (psi), from telemetry.
    """
    R = yaw_rotation_matrix(yaw_rad)
    return (R @ cloud_body.T).T + drone_pos_world


class MapUpdateBridge:
    """
    Wires a SensorBus's `on_new_cloud` callback into
    `MapEnvironment.ingest_point_cloud`, doing the body->world
    transform using the latest known pose at the time each cloud
    arrives. Also periodically feeds ground-lidar range readings.

    Usage:
        bridge = MapUpdateBridge(env, get_pose_fn=lambda: (pos, yaw))
        sensor_bus.on_new_cloud = bridge.handle_cloud
    """
    def __init__(self, env, get_pose_fn):
        """
        env         : env_checker.MapEnvironment instance
        get_pose_fn : callable -> (position_enu: np.ndarray, yaw_rad: float)
                      Pulled from telemetry each time a cloud/range
                      arrives, rather than passed in statically, since
                      clouds and pose updates arrive asynchronously.
        """
        self.env = env
        self.get_pose_fn = get_pose_fn

    def handle_cloud(self, cloud_body, stamp):
        pos, yaw = self.get_pose_fn()
        if pos is None:
            return  # no pose estimate yet — drop this frame rather than mis-place it
        cloud_world = body_cloud_to_world(cloud_body, pos, yaw)
        self.env.ingest_point_cloud(cloud_world, sensor_origin_world=pos, stamp=stamp)

    def handle_ground_range(self, altitude_agl, stamp):
        pos, _ = self.get_pose_fn()
        if pos is None:
            return
        self.env.ingest_ground_range(altitude_agl, pos)