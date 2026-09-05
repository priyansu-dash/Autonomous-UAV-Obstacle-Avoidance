"""
sensor_interface.py
────────────────────────────────────────────────────────────────────────
Hardware-agnostic sensor bus for the UAV.

Design goal: everything above this file (mapping, reactive escape,
mission runner) talks to a `SensorBus` object and never touches Gazebo
or ROS2 directly. Swapping simulation for real hardware means writing
a new `*Backend` class, not touching the rest of the codebase.

Sensors modeled (per your drone build):
  - stereo_depth   : forward-facing RGB-D / stereo camera -> point cloud
  - ground_lidar    : single/multi-beam downward lidar -> altitude (AGL) + ground obstacle rejection
  - optical_flow    : down-facing optical flow cam -> ground-tracking velocity for
                        PX4 EKF horizontal position (GPS-denied); also provides
                        body-frame velocity (vx, vy) used indirectly by reactive layer
  - ground_cam      : downward Logitech webcam -> currently used only as an
                        auxiliary altitude/velocity sanity check via visual
                        odometry hook (stubbed; not required for the pipeline
                        to function, since lidar already gives AGL and flow
                        already gives velocity)

Each backend publishes into a common, typed `SensorState` snapshot that
the rest of the system polls at a fixed rate. This decouples sensor
rates (depth cameras are slow, IMU/flow are fast) from the control loop.
"""

import time
import threading
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Callable


# ────────────────────────────────────────────────────────────────────
# Common data containers
# ────────────────────────────────────────────────────────────────────

@dataclass
class SensorState:
    """Latest fused snapshot of everything the rest of the pipeline needs."""
    timestamp: float = 0.0

    # Pose / kinematics (from MAVSDK telemetry, unchanged from before)
    position_enu: Optional[np.ndarray] = None      # [x, y, z] custom ENU, from EKF/telemetry
    velocity_enu: Optional[np.ndarray] = None      # [vx, vy, vz]

    # Ground lidar
    altitude_agl: Optional[float] = None           # meters, ground-facing lidar
    ground_clear: bool = True                      # False if lidar sees an obstacle below

    # Optical flow (forward-facing)
    flow_velocity_body: Optional[np.ndarray] = None  # [vx, vy] body frame, m/s

    # Stereo / RGB-D
    point_cloud: Optional[np.ndarray] = None       # Nx3 array, sensor frame (meters)
    point_cloud_stamp: float = 0.0

    def is_fresh(self, max_age_s=0.5):
        return (time.time() - self.timestamp) < max_age_s


# ────────────────────────────────────────────────────────────────────
# Backend base class — this is the swap point for real hardware
# ────────────────────────────────────────────────────────────────────

class SensorBackend:
    """
    Subclass this once per sensor to define how it's actually acquired.
    Simulation subclasses read Gazebo/MAVSDK topics; a hardware
    subclass would instead subscribe to ROS2 topics
    (e.g. /camera/depth/points, /tfmini/range, /px4flow/flow).
    """
    def start(self):
        raise NotImplementedError

    def stop(self):
        pass


class GazeboStereoDepthBackend(SensorBackend):
    """
    Simulation stereo depth backend.

    Expects the drone's URDF to publish a depth camera plugin (e.g.
    libgazebo_ros_camera or a Gazebo Sim `depth_camera` sensor) on a
    ROS2 topic like /uav/stereo/depth/points (sensor_msgs/PointCloud2)
    or /uav/stereo/depth/image_raw (+ camera_info) for reprojection.

    To keep this file dependency-light and simulator-agnostic at the
    code level, we accept an injected `fetch_fn` that returns an Nx3
    numpy array in the camera frame. In a ROS2-enabled environment,
    `fetch_fn` would simply be a subscriber callback stashing the
    latest PointCloud2 converted to numpy (e.g. via ros2_numpy).
    """
    def __init__(self, fetch_fn: Callable[[], Optional[np.ndarray]],
                 cam_to_body_R: np.ndarray, cam_to_body_t: np.ndarray,
                 rate_hz: float = 10.0):
        self.fetch_fn = fetch_fn
        self.R = cam_to_body_R
        self.t = cam_to_body_t
        self.rate_hz = rate_hz
        self._running = False
        self._thread = None
        self.on_cloud: Optional[Callable[[np.ndarray, float], None]] = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _loop(self):
        period = 1.0 / self.rate_hz
        while self._running:
            cloud_cam = self.fetch_fn()
            if cloud_cam is not None and len(cloud_cam) > 0:
                cloud_body = (self.R @ cloud_cam.T).T + self.t
                if self.on_cloud:
                    self.on_cloud(cloud_body, time.time())
            time.sleep(period)


class GazeboGroundLidarBackend(SensorBackend):
    """
    Downward single/multi-beam lidar for AGL + ground obstacle rejection.
    `fetch_fn` returns a single range reading (meters) or an array of
    beam ranges if multi-beam; here we assume single-beam AGL for
    simplicity, which is what most cheap ground lidars (e.g. TFmini)
    give you on real hardware too — the same class works unmodified
    on a real drone, only `fetch_fn` changes.
    """
    def __init__(self, fetch_fn: Callable[[], Optional[float]], rate_hz: float = 20.0):
        self.fetch_fn = fetch_fn
        self.rate_hz = rate_hz
        self._running = False
        self._thread = None
        self.on_range: Optional[Callable[[float, float], None]] = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _loop(self):
        period = 1.0 / self.rate_hz
        while self._running:
            r = self.fetch_fn()
            if r is not None and self.on_range:
                self.on_range(r, time.time())
            time.sleep(period)


class GazeboOpticalFlowBackend(SensorBackend):
    """
    Down-facing optical flow -> ground-tracking velocity for PX4 EKF
    in GPS-denied environments. Also provides body-frame lateral velocity.
    On real hardware this is typically a PX4Flow or similar module
    fused by the flight controller already (MAVSDK telemetry may
    expose it directly) — kept here as an explicit backend in case
    you fuse it yourself rather than through PX4's internal EKF.
    """
    def __init__(self, fetch_fn: Callable[[], Optional[np.ndarray]], rate_hz: float = 30.0):
        self.fetch_fn = fetch_fn
        self.rate_hz = rate_hz
        self._running = False
        self._thread = None
        self.on_flow: Optional[Callable[[np.ndarray, float], None]] = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _loop(self):
        period = 1.0 / self.rate_hz
        while self._running:
            v = self.fetch_fn()
            if v is not None and self.on_flow:
                self.on_flow(v, time.time())
            time.sleep(period)


# ────────────────────────────────────────────────────────────────────
# SensorBus — aggregates all backends into one SensorState
# ────────────────────────────────────────────────────────────────────

class SensorBus:
    """
    Owns all sensor backends, keeps a thread-safe `SensorState`, and
    forwards new point clouds to a registered occupancy-map callback
    (see mapping.py / env_checker.py's `ingest_point_cloud`).
    """
    def __init__(self):
        self._lock = threading.Lock()
        self._state = SensorState()
        self._backends: List[SensorBackend] = []
        self.on_new_cloud: Optional[Callable[[np.ndarray, float], None]] = None

    def add_stereo_depth(self, backend: GazeboStereoDepthBackend):
        backend.on_cloud = self._handle_cloud
        self._backends.append(backend)

    def add_ground_lidar(self, backend: GazeboGroundLidarBackend):
        backend.on_range = self._handle_range
        self._backends.append(backend)

    def add_optical_flow(self, backend: GazeboOpticalFlowBackend):
        backend.on_flow = self._handle_flow
        self._backends.append(backend)

    def start_all(self):
        for b in self._backends:
            b.start()

    def stop_all(self):
        for b in self._backends:
            b.stop()

    def _handle_cloud(self, cloud_body, stamp):
        with self._lock:
            self._state.point_cloud = cloud_body
            self._state.point_cloud_stamp = stamp
            self._state.timestamp = stamp
        if self.on_new_cloud:
            self.on_new_cloud(cloud_body, stamp)

    def _handle_range(self, r, stamp):
        with self._lock:
            self._state.altitude_agl = r
            self._state.ground_clear = r > 0.15  # below this = something under us
            self._state.timestamp = stamp

    def _handle_flow(self, v, stamp):
        with self._lock:
            self._state.flow_velocity_body = v
            self._state.timestamp = stamp

    def update_pose(self, position_enu, velocity_enu):
        """Called from the MAVSDK telemetry loop (fly_mission.py) each tick."""
        with self._lock:
            self._state.position_enu = position_enu
            self._state.velocity_enu = velocity_enu
            self._state.timestamp = time.time()

    def snapshot(self) -> SensorState:
        with self._lock:
            # shallow copy is fine — arrays are replaced wholesale, never mutated in place
            return SensorState(**vars(self._state))