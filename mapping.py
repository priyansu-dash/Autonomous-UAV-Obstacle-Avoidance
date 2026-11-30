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
        self.last_cloud_world = None
        # Optional fn() -> (pos, yaw) at the CAPTURE time of the cloud being
        # handled. Clouds arrive ~2 Hz and late: transforming with the pose at
        # ARRIVAL while the drone descends put the blue bars 0.3-0.4 m too low,
        # right inside the pass lane (log 18:24 → lane "BLOCKED").
        self.pose_at_capture_fn = None
        self.cloud_seq = 0                     # increments per transformed cloud
        self.last_cloud_time = 0.0             # wall time of the last transformed cloud

    def handle_cloud(self, cloud_body, stamp):
        pos, yaw = self.pose_at_capture_fn() if self.pose_at_capture_fn else self.get_pose_fn()
        if pos is None:
            return  # no pose estimate yet — drop this frame rather than mis-place it
        self.env.mark_free_sphere(pos, radius=0.3)
        cloud_world = body_cloud_to_world(cloud_body, pos, yaw)
        self.last_cloud_body, self.last_pose_used = cloud_body, (np.array(pos), float(yaw))
        self.last_cloud_world = cloud_world      # live view for gate verification
        import time as _t
        self.cloud_seq += 1
        self.last_cloud_time = _t.time()
        self.env.ingest_point_cloud(cloud_world, sensor_origin_world=pos, stamp=stamp)

    def handle_ground_range(self, altitude_agl, stamp):
        pos, _ = self.get_pose_fn()
        if pos is None:
            return
        self.env.ingest_ground_range(altitude_agl, pos)