"""
fly_mission.py
────────────────────────────────────────────────────────────────────────
MISSION RUNNER: IMAV 2026 indoor course on PX4 SITL + Gazebo.

  • Sensors (sensor_interface.py): forward depth camera (OAK-D Lite, 15°
    nose-down), downward ToF lidar, downward optical flow. PX4's EKF fuses
    flow + lidar + IMU (no GPS); this script adds course-level corrections
    on top of that (height calibration, frame X/Y/yaw anchoring).
  • Stages (SEGMENTS): straight "direct" legs and perception-driven gates
    (gate_traversal.py: windows, bars over/under, a column). The active
    stage is resolved from the drone's POSITION along the course, so a
    retry or a knock-off resumes at the right place.
  • Backup planner: a rolling OctoMap (env_checker.py, mapping.py) is built
    live the whole flight. If a straight leg fails, it is re-flown with
    background RRT* replanning (rrt_planner.py) under the reactive escape
    layer (reactive_escape.py, Santos et al. 2015). The map also backs
    the gates' map-scouting fallback and is published to RViz.

See README.md and docs/ for the design and the reasoning behind it.
"""

import asyncio
import os
import threading
import math
import time
import numpy as np
from mavsdk import System
from mavsdk.offboard import PositionNedYaw, OffboardError

from env_checker import MapEnvironment
from rrt_planner import RRTStar, smooth_path, validate_smoothed_path
from sensor_interface import (
    SensorBus, GazeboStereoDepthBackend, GazeboGroundLidarBackend,
    GazeboOpticalFlowBackend,
)
from mapping import MapUpdateBridge
from viz_publisher import VizPublisher
from gate_traversal import Gate, GateTraverser
from reactive_escape import ReactiveEscapeSupervisor, SafetyZoneParams

# ── Coordinate Convention (unchanged) ────────────────────────────────
#   Custom (ENU)       Gazebo Source       Direction
#   X  (forward)    =  Gazebo  Y
#   Y  (lateral)    = −Gazebo  X
#   Z  (up)         =  Gazebo  Z
# ──────────────────────────────────────────────────────────────────────

START_POS = [-14.3, 4.4, 0.5]

# Each entry is either a free-space RRT* leg ("goal") or a perception-driven
# gate traversal ("gate", see gate_traversal.py). Gate geometry: only the
# plane X and a coarse search window are given; the opening itself is
# measured by scouting.
#   Exit-wall window : X=-12.1, blue window Y≈-0.03..1.35, Z≈2.83..3.99
#   Red bar          : X=-9.9,  Z=4.36  -> pass ABOVE
#   Blue bars        : X=-7.7 and -5.5, underside Z≈0.84 -> pass BELOW
#   Obstacle wall    : X=3.3,   blue window as above
SEGMENTS = [
    {
        # Not part of the obstacle lane: no planner. Climb on the pad, then
        # one straight horizontal line to Window 1's viewing point. "goal"
        # is overwritten at runtime with GateTraverser.viewpoint().
        "label":  "Takeoff Pad -> Window 1 viewpoint",
        "goal":   [-13.9, 0.675, 3.95],
        "direct": True,
    },
    {"gate": Gate("Window 1 (Exit Wall - Blue)", plane_x=-12.1,
                  y_range=(0.05, 1.30), z_range=(2.9, 3.9), standoff=1.3, exit_dist=1.0,
                  kind="window", size=(1.32, 1.10), course_y=0.66)},
    {"gate": Gate("Over Red Bar", plane_x=-9.9,
                  y_range=(-0.4, 1.2), z_range=(4.45, 5.4), standoff=1.2, exit_dist=0.8,
                  scout_z=[3.6, 4.2, 4.8, 5.3], task="over", beam_z=4.36,
                  post_half=1.65, course_y=0.0)},
    # Both blue bars are the same height and task: ONE stage. Align on bar 1,
    # go low, and fly under both on one lane. While low, the optical-flow
    # EKF under-reads speed ~2.5x (log 12_13_47: 7.6 m true vs 2.3 m est),
    # so progress is tracked in COURSE coordinates from the depth camera's
    # range to bar 2, and the frame's X is corrected afterwards.
    {"gate": Gate("Under Blue Bars 1+2", plane_x=-7.7,
                  y_range=(-0.4, 1.0), z_range=(0.2, 0.8), standoff=1.3, exit_dist=0.8,
                  scout_z=[2.0, 1.4, 0.9, 0.5], task="under", beam_z=0.88, beam_r=0.04,
                  extra_bars=[-5.5], landmarks=[(-2.2, 1.01, 0.05, 1.1)],
                  post_half=1.65, course_y=0.0)},
    # Tube frame at X=-2.2: posts Y=±1.1, LOW BAR Z=1.01 (r 0.05), diagonal
    # tube (Y -1.1, Z 2.03) → (Y +1.1, Z 4.23). Pass just above the low bar
    # on Y=0 (diagonal there at Z≈3.1), same detect → anchor → pass cycle.
    {"gate": Gate("Over Tube Bar", plane_x=-2.2,
                  y_range=(-0.4, 0.4), z_range=(1.1, 2.0), standoff=1.2, exit_dist=0.8,
                  scout_z=[1.4, 1.8, 1.1], task="over", beam_z=1.01, beam_r=0.05,
                  post_half=1.1, course_y=0.0)},
    # Column at X=0, Y=0 (r 0.05): detect it (single vertical cluster),
    # anchor X/Y on it, pass on its LEFT at Window 2's centre line Y=0.66
    # (0.36 m air), then climb and fly straight to Window 2's viewpoint.
    {"gate": Gate("Column", plane_x=0.0, y_range=(-0.3, 0.3), z_range=(0.5, 3.0),
                  standoff=1.4, exit_dist=0.8, kind="column", course_y=0.0, pass_y=0.66)},
    {
        "label":  "Window 2 viewpoint",
        "goal":   [1.6, 0.675, 3.9],
        "direct": True,
        "order":  "zx",
    },
    {"gate": Gate("Window 2 (Obs Wall - Blue)", plane_x=3.3,
                  y_range=(0.05, 1.30), z_range=(2.9, 3.9), standoff=1.3, exit_dist=1.2,
                  kind="window", size=(1.32, 1.10), course_y=0.66)},
]

# ── Position-based stage resolution ──────────────────────────────────
# The course is fixed, so the active stage is chosen from WHERE the drone
# is along X, not from how many stages have run. Each stage is "behind us"
# once the drone is past its end X. After a collision / deviation the
# mission re-resolves from the measured position instead of resuming the
# stage it was in (which is what previously made it treat the red-bar gap
# as Window 1).
STAGE_END_MARGIN_M = 0.3     # gate is behind us this far past its plane
REGRESS_TOL_M = 1.0          # only step BACK a stage if pushed back this far
COURSE_Y = (-0.8, 1.3)       # lateral corridor of the course (mission frame)
RECENTER_Y = 0.6
SKIP_FOREVER = set()         # stages abandoned by the loop guard
MAX_STAGE_RUNS = 4           # retries of one stage before forcing the next


def stage_end_x(seg):
    if "gate" in seg:
        g = seg["gate"]
        span = g.span
        # Same reference the gate uses for "already past": the plane measured
        # by perception (nominal before it was seen). Using nominal_x here
        # while the gate used plane_x left a gap (x=-9.64 vs -9.60) where the
        # stage was re-selected forever.
        return min(g.nominal_x, g.plane_x) + span + STAGE_END_MARGIN_M
    return seg["goal"][0] + STAGE_END_MARGIN_M


def stage_start_x(i):
    return -math.inf if i == 0 else stage_end_x(SEGMENTS[i - 1])


def resolve_stage(x, prev_idx):
    """Index of the first stage not yet behind the drone. Moving backwards
    by less than REGRESS_TOL_M (oscillation, a bounce) never regresses."""
    idx = len(SEGMENTS)
    for i, seg in enumerate(SEGMENTS):
        if x < stage_end_x(seg):
            idx = i
            break
    if prev_idx is not None and idx < prev_idx and x > stage_start_x(prev_idx) - REGRESS_TOL_M:
        idx = prev_idx
    return idx


def stage_name(seg):
    return seg["gate"].label if "gate" in seg else seg["label"]


# EKF origin height: PX4 zeroes local Z where the drone sits on the pad, so
# the mission frame's origin Z is base_link's height there:
#   pad top (0.11) + lidar range on pad + lidar mount offset (0.055).
PAD_TOP_Z = 0.11
LIDAR_BELOW_BASE_M = 0.055
DEFAULT_ORIGIN_Z = 0.34

ARRIVAL_RADIUS_M = 0.35
WP_TIMEOUT_S = 25.0
TAKEOFF_ALT_M = 2.0

# Depth camera pitched down (deg) so low bars stay in view while flying
# high. MUST match the camera_mount_joint pitch in description/oakd_lite.xacro.
CAM_PITCH_DOWN_DEG = 15.0

REACTIVE_MIN_Z_M = 0.15        # reactive layer ignores floor voxels below this
PESSIMISTIC_HORIZON_M = 1.5    # near-field: plan only through observed-free space
REPLAN_PERIOD_S = 1.5          # how often the remaining path is re-validated
STALL_S = 6.0                  # no progress for this long ⇒ drop the path and re-plan
STALL_PROGRESS_M = 0.3
MIN_COMMIT_S = 3.0             # keep a freshly adopted path at least this long
LOOKAHEAD_M = 2.5              # only this much of the path ahead is re-validated
BLOCK_CONFIRM = 2              # consecutive blocked checks before replacing the path
BLOCK_NEAR_M = 1.0             # blockage this close ⇒ replace immediately
PLAN_RETRY_S = 1.0             # wait after a failed search before retrying
REACTIVE_TICK_HZ = 15.0        # fast-loop rate for the escape supervisor
MAP_DECAY_PERIOD_S = 1.0


def rot_xy(v, th):
    """Rotate the XY part of a 3-vector by th (CCW)."""
    c, s_ = math.cos(th), math.sin(th)
    return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1], v[2]], dtype=float)


def enu_to_ned(enu_relative):
    return (
        float(enu_relative[0]),
        float(-enu_relative[1]),
        float(-enu_relative[2]),
    )


def clamp_to_bounds(pt, bounds):
    return [float(np.clip(pt[i], bounds[i][0], bounds[i][1])) for i in range(3)]


# ────────────────────────────────────────────────────────────────────
# Simulated sensor "drivers" (Gazebo side) — this is the ONLY block
# that changes when porting to real hardware. Everything above and
# below this class only talks to SensorBus / MapEnvironment.
# ────────────────────────────────────────────────────────────────────

class GazeboSensorSource:
    """
    Stubbed acquisition functions for the four sensors on the URDF:
      - stereo RGB-D            -> point cloud (camera frame)
      - ground-facing lidar     -> single range (AGL)
      - forward optical flow    -> body-frame [vx, vy]
      - ground-facing webcam    -> auxiliary only, not wired into the
                                    map/planner pipeline (see ARCHITECTURE.md)

    In simulation these would subscribe to the Gazebo-plugin ROS2
    topics generated by the URDF's sensor tags. Wire the actual topic
    subscriptions in `connect()` — left as clearly-marked TODOs since
    the exact plugin/topic names depend on how the URDF sensors are
    declared (gazebo_ros_camera, gazebo_ros_ray, etc.).
    """

    CLOUD_TOPIC = "/camera/depth/image_raw/points"
    RANGE_TOPIC = "/lidar/scan"

    def __init__(self):
        self._latest_cloud = None
        self._latest_range = None
        self._latest_flow = None   # flow is consumed by PX4 EKF2 directly
        import collections
        self.ranges = collections.deque(maxlen=200)   # (wall t, range) history
        self._lock = threading.Lock()
        self._node = None

    def connect(self):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2, LaserScan
        from sensor_msgs_py import point_cloud2

        if not rclpy.ok():
            rclpy.init()
        self._node = Node("fly_mission_sensors")

        def on_cloud(msg):
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            pts = point_cloud2.read_points_numpy(
                msg, field_names=("x", "y", "z"), skip_nans=True)
            pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
            pts = pts[np.all(np.isfinite(pts), axis=1)]
            with self._lock:
                self._latest_cloud = pts
                self._latest_cloud_stamp = stamp

        def on_scan(msg):
            r = [x for x in msg.ranges if msg.range_min < x < msg.range_max]
            with self._lock:
                self._latest_range = float(r[0]) if r else None
                if r:                               # non-consuming copy (height calibration)
                    self.ranges.append((time.time(), float(r[0])))

        self._node.create_subscription(PointCloud2, self.CLOUD_TOPIC, on_cloud, qos_profile_sensor_data)
        self._node.create_subscription(LaserScan, self.RANGE_TOPIC, on_scan, qos_profile_sensor_data)

        from rosgraph_msgs.msg import Clock

        def on_clock(msg):
            self._sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9
            self._sim_time_rx = time.time()
        self._sim_time, self._sim_time_rx = None, 0.0
        self._node.create_subscription(Clock, "/clock", on_clock, qos_profile_sensor_data)
        from rclpy.executors import SingleThreadedExecutor
        ex = SingleThreadedExecutor()   # own executor: two nodes spin in separate threads
        ex.add_node(self._node)
        threading.Thread(target=ex.spin, daemon=True).start()
        print(f"[SENSORS] Subscribed to {self.CLOUD_TOPIC} and {self.RANGE_TOPIC}.")

    def sim_time(self):
        """Latest Gazebo sim time, or None if /clock is not (or no longer) flowing."""
        if getattr(self, "_sim_time", None) is None or time.time() - self._sim_time_rx > 1.0:
            return None
        return self._sim_time

    def fetch_cloud(self):
        # Consume: each cloud is fused once, not re-inserted every poll.
        with self._lock:
            c, self._latest_cloud = self._latest_cloud, None
            if c is not None:
                self.fetched_stamp = getattr(self, "_latest_cloud_stamp", None)
        return c  # Nx3 numpy in the sensor frame, or None

    def fetch_range(self):
        with self._lock:
            r, self._latest_range = self._latest_range, None
        return r

    def fetch_flow(self):
        return self._latest_flow


def build_sensor_bus(env, get_pose_fn):
    """
    Assembles the SensorBus with all backends, using the extrinsics
    implied by the drone build:
      - stereo cam: forward-facing, mounted roughly at body origin
        with a small forward/down offset (adjust to match the URDF).
      - ground lidar / webcam: nadir-facing, used for AGL only here.
      - optical flow: forward-facing, body-frame velocity output
        already (no extrinsic rotation needed beyond mounting).
    """
    src = GazeboSensorSource()
    src.connect()

    bridge = MapUpdateBridge(env, get_pose_fn)

    # Stereo camera extrinsic: camera frame (Z-forward, typical optical
    # frame) -> body frame (X-forward, Y-left, Z-up). Adjust R/t to your
    # actual URDF mount pose.
    # Gazebo Sim depth-camera point clouds are already X-forward, Y-left,
    # Z-up in the sensor link frame (NOT the Z-forward optical frame), so
    # the only rotation is the mount pitch. On real hardware publishing an
    # optical-frame cloud, pre-multiply by the optical->body matrix
    # [[0,0,1],[-1,0,0],[0,-1,0]].
    th = math.radians(CAM_PITCH_DOWN_DEG)
    cam_R = np.array([            # rotation about body +Y (nose down)
        [math.cos(th), 0, math.sin(th)],
        [0, 1, 0],
        [-math.sin(th), 0, math.cos(th)],
    ], dtype=np.float64)
    cam_t = np.array([0.13, 0.0, 0.02])  # camera_mount_joint + sensor pose offset

    stereo_backend = GazeboStereoDepthBackend(
        fetch_fn=src.fetch_cloud, cam_to_body_R=cam_R, cam_to_body_t=cam_t, rate_hz=10.0)
    lidar_backend = GazeboGroundLidarBackend(fetch_fn=src.fetch_range, rate_hz=20.0)
    flow_backend = GazeboOpticalFlowBackend(fetch_fn=src.fetch_flow, rate_hz=30.0)

    bus = SensorBus()
    bus.add_stereo_depth(stereo_backend)
    bus.add_ground_lidar(lidar_backend)
    bus.add_optical_flow(flow_backend)
    bus.on_new_cloud = bridge.handle_cloud

    # Ground lidar range also needs to reach the map (for floor
    # occupancy) — hook it through the same bridge.
    lidar_backend.on_range = lambda r, t: (
        bus._handle_range(r, t), bridge.handle_ground_range(r, t))

    return bus, bridge, src


# ────────────────────────────────────────────────────────────────────
# Async telemetry -> shared pose state (drives sensor fusion + control)
# ────────────────────────────────────────────────────────────────────

class LivePose:
    """Thread/async-safe holder for the latest ENU pose + yaw, fed by
    the MAVSDK telemetry stream and read by the sensor fusion bridge
    and the reactive escape supervisor."""
    def __init__(self, origin):
        self.origin = np.array(origin, dtype=np.float64)  # world ENU origin (matches START_POS convention)
        self.position_enu = None
        self.yaw_rad = 0.0
        # Heading correction (rad, CCW): the flow-only EKF's North is rotated
        # from the course X by this much (measured on bars / walls that are
        # square to the course: 5–10° in the 07:4x runs, the "left drift").
        # mission_xy = R(rot) · ekf_xy + origin_xy ;  mission yaw = ekf yaw + rot
        self.rot = 0.0
        self.velocity_enu = np.zeros(3)
        self.sim_clock = None             # fn() -> sim time (s) or None; set by the mission
        import collections
        self.history = collections.deque(maxlen=300)   # (sim t, pos, yaw), ~3 s at telemetry rate
        self._hist_lock = threading.Lock()

    def update_from_ned(self, north, east, down, yaw_rad, vel_ned=None):
        # NED delta from home -> ENU world position (inverse of enu_to_ned)
        rel_enu = rot_xy(np.array([north, -east, -down]), self.rot)
        self.position_enu = self.origin + rel_enu
        yaw_rad = yaw_rad + self.rot
        self.yaw_rad = yaw_rad
        with self._hist_lock:
            self.history.append((self.now(), self.position_enu.copy(), yaw_rad))
        if vel_ned is not None:
            self.velocity_enu = rot_xy(np.array([vel_ned[0], -vel_ned[1], -vel_ned[2]]), self.rot)

    def to_ekf_rel(self, pos_mission):
        """Mission-frame point → EKF-relative ENU (for setpoints)."""
        return rot_xy(np.asarray(pos_mission, dtype=float) - self.origin, -self.rot)

    def rotate_frame(self, dtheta):
        """Rotate the mission frame by dtheta about the drone's CURRENT
        position (it does not jump; only later motion / clouds change)."""
        p = self.position_enu
        if p is None:
            return
        rel_ekf = self.to_ekf_rel(p)
        self.rot += dtheta
        self.origin = p - rot_xy(rel_ekf, self.rot)
        self.yaw_rad += dtheta
        with self._hist_lock:
            self.history.clear()

    def pose_at(self, t):
        """Pose at sim time t (interpolated); latest pose if t is unknown or
        outside the history."""
        with self._hist_lock:
            h = list(self.history)
        if t is None or len(h) < 2 or t >= h[-1][0] or t < h[0][0]:
            return self.get_pose()
        ts = np.array([e[0] for e in h])
        i = min(max(int(np.searchsorted(ts, t)), 1), len(h) - 1)
        (t0, p0, y0), (t1, p1, y1) = h[i - 1], h[i]
        a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        return p0 + a * (p1 - p0), y0 + a * (y1 - y0)

    def shift_history(self, d):
        with self._hist_lock:
            self.history = type(self.history)(
                ((t, p - d, y) for (t, p, y) in self.history), maxlen=self.history.maxlen)

    def speed(self):
        return float(np.linalg.norm(self.velocity_enu))

    def now(self):
        """Sim time when available. The sim often runs SLOWER than real time
        (cameras render on the CPU): a wall-clock 1 m/s ramp then becomes
        2–3 m/s of simulated flight, which broke the flow EKF."""
        t = self.sim_clock() if self.sim_clock is not None else None
        return time.time() if t is None else t

    def get_pose(self):
        return self.position_enu, self.yaw_rad


EKF_ORIGIN = (47.397742, 8.545594, 488.0)   # lat, lon, alt (m AMSL)


async def set_ekf_origin(drone):
    async for h in drone.telemetry.health():
        if h.is_global_position_ok:
            return                     # GPS present or origin already set
        if h.is_local_position_ok:
            break
        print("[MISSION] Waiting for local position (optical flow) …")
        await asyncio.sleep(1.0)
    lat, lon, alt = EKF_ORIGIN
    print(f"[MISSION] No GPS — setting EKF origin to {lat}, {lon}, {alt}")
    # MAVSDK only opens the MAVLink shell session once shell.receive() is
    # subscribed; a bare shell.send() is silently dropped (ref_lat stayed NaN
    # and the drone was never armable). Keep a reader running, then resend
    # until the EKF reports a valid global position (health lags a few s).
    async def _drain():
        async for _ in drone.shell.receive():
            pass
    reader = asyncio.create_task(_drain())
    await asyncio.sleep(1.0)
    try:
        for attempt in range(1, 6):
            await drone.shell.send(f"commander set_ekf_origin {lat} {lon} {alt}")
            async def _wait_global():
                # MAVSDK's is_global_position_ok tracks GPS, so it stays False
                # with a manual origin; is_armable flips once the origin lands.
                async for h in drone.telemetry.health():   # one stream, not re-subscribed
                    if h.is_global_position_ok or h.is_armable:
                        return
            try:
                await asyncio.wait_for(_wait_global(), timeout=10.0)
                print(f"[MISSION] EKF origin accepted (attempt {attempt}).")
                return
            except asyncio.TimeoutError:
                pass
            print(f"[MISSION] EKF origin not accepted yet — resending ({attempt}) …")
        print("[MISSION] ⚠ EKF origin still not accepted — arming may block")
    finally:
        reader.cancel()


async def await_altitude(drone, target_m, tolerance=0.85, poll_hz=5.0):
    print(f"[MISSION] Waiting for altitude > {target_m * tolerance:.1f} m AGL …")
    while True:
        async for pv in drone.telemetry.position_velocity_ned():
            alt_agl = -pv.position.down_m
            if alt_agl > target_m * tolerance:
                print(f"[MISSION] Altitude OK: {alt_agl:.2f} m AGL.")
                return
            break
        await asyncio.sleep(1.0 / poll_hz)


_TRACE = open(os.environ["POSE_TRACE"], "w", buffering=1) if os.environ.get("POSE_TRACE") else None


async def telemetry_loop(drone, live_pose: LivePose, stop_event: asyncio.Event):
    """Continuously updates LivePose from MAVSDK telemetry — this is
    what used to be inline in the old waypoint-execution loop; now
    it's a standalone background task since the reactive layer and
    the map bridge both need pose at their own rates."""
    # ONE persistent attitude stream. Re-subscribing per position update and
    # taking the first message (as before) can return a stale/cached value.
    yaw = {"rad": 0.0}

    async def attitude_stream():
        async for att in drone.telemetry.attitude_euler():
            # NED yaw is clockwise from North; the mission frame is
            # X=North, Y=West, Z=Up, so its (CCW) yaw is the negation.
            yaw["rad"] = -math.radians(att.yaw_deg)
            if stop_event.is_set():
                return
    att_task = asyncio.create_task(attitude_stream())
    async for pv in drone.telemetry.position_velocity_ned():
        if stop_event.is_set():
            att_task.cancel()
            return
        yaw_rad = yaw["rad"]
        live_pose.update_from_ned(pv.position.north_m, pv.position.east_m,
                                   pv.position.down_m, yaw_rad,
                                   (pv.velocity.north_m_s, pv.velocity.east_m_s, pv.velocity.down_m_s))
        if _TRACE is not None:
            p_, _ = live_pose.get_pose()
            if p_ is not None:
                _TRACE.write(f"{time.time():.2f} {p_[0]:.3f} {p_[1]:.3f} {p_[2]:.3f}\n")


# ────────────────────────────────────────────────────────────────────
# Planning: single re-plannable segment runner
# ────────────────────────────────────────────────────────────────────

def plan_path(env, start, goal, bounds, radius):
    """Two tiers: (1) a quick search that may only use OBSERVED-free space
    within PESSIMISTIC_HORIZON_M of the drone; (2) if that fails (goal or
    corridor not yet seen), a normal search over unknown-as-free space.
    Runs in the planner thread only, so the shared horizon is safe."""
    try:
        if not env.is_sphere_free(np.array(start)):
            # Start is inside an inflated obstacle (pushed against a wall):
            # every edge from it would fail. Plan with a shrunken radius so
            # the tree can grow out; the reactive layer keeps clearance.
            print("  [PLAN] start inside obstacle inflation — planning with reduced radius")
            radius = radius * 0.5
        env.known_space_horizon_m = PESSIMISTIC_HORIZON_M
        env.set_plan_center(start)
        path = _plan_once(env, start, goal, bounds, radius, max_iter=1500)
        if path is not None:
            return path
        env.known_space_horizon_m = 0.0
        path = _plan_once(env, start, goal, bounds, radius, max_iter=6000)
        if path is not None:
            print("  [PLAN] fallback: path crosses unobserved space")
        return path
    finally:
        env.set_plan_center(None)


def _plan_once(env, start, goal, bounds, radius, max_iter=6000):
    planner = RRTStar(
        env, start=start, goal=goal, bounds=bounds,
        step_size=0.4, search_radius=1.2, max_iter=max_iter, drone_radius=radius,
    )
    raw_path = planner.plan()
    if raw_path is None:
        return None
    smoothed = smooth_path(raw_path, num_points=12, bounds=bounds)
    smoothed = np.array([clamp_to_bounds(p, bounds) for p in smoothed])
    if not validate_smoothed_path(env, smoothed, radius):
        print("  [WARN] Smoothed path clips obstacle — falling back to raw path.")
        smoothed = np.array(raw_path)
    return smoothed


class ReplanningNavigator:
    """
    Owns the current path-to-goal. A path, once adopted, is COMMITTED: it is
    only replaced when
      • there is none yet,
      • the next LOOKAHEAD_M of it is blocked by newly mapped obstacles in
        BLOCK_CONFIRM consecutive checks (one noisy voxel doesn't count), or
        immediately if the blockage is within BLOCK_NEAR_M, or
      • the drone made no progress toward the goal for STALL_S.
    and never sooner than MIN_COMMIT_S after the last swap (except for a
    near blockage). Each new RRT* path has a different random shape, so
    swapping often made the setpoint jump before the drone reached the next
    waypoint and the drone ended up hovering in place.
    """
    def __init__(self, env, bounds, radius):
        self.env = env
        self.bounds = bounds
        self.radius = radius
        self.path = None
        self.cursor = 0
        self._lock = threading.Lock()
        self._thread = None
        self._goal = None
        self._reset_state()

    def _reset_state(self):
        self._adopted_t = 0.0
        self._last_check_t = 0.0
        self._last_fail_t = 0.0
        self._blocked_hits = 0
        self._best_dist, self._best_t = None, None
        self._replace = False
        self.swaps = 0

    def set_goal(self, goal, bounds, radius):
        with self._lock:
            self._goal, self.bounds, self.radius = list(goal), bounds, radius
            self.path, self.cursor = None, 0       # hold until the new plan lands
            self._reset_state()

    def _ahead(self, pos):
        """Remaining path points within LOOKAHEAD_M of travel from the drone."""
        with self._lock:
            if self.path is None:
                return None
            rest = self.path[self.cursor:]
        out, acc, prev = [], 0.0, np.asarray(pos, float)
        for q in rest:
            acc += float(np.linalg.norm(q - prev))
            if acc > LOOKAHEAD_M:
                break
            out.append(q)
            prev = q
        return out

    def _blocked(self, pos):
        """(blocked, near) for the look-ahead part of the path. The drone's
        own position is NOT tested: hugging a wall puts it inside the
        inflation radius and would flag every path as blocked."""
        pos = np.asarray(pos, float)
        for q in self._ahead(pos) or []:
            if not self.env.is_sphere_free(q, self.radius):
                return True, float(np.linalg.norm(q - pos)) < BLOCK_NEAR_M
        return False, False

    def ensure_path(self, current_pos, goal=None, force=False):
        """Non-blocking: starts a background replan only when needed. The
        control loop keeps streaming setpoints while RRT* runs."""
        if self._thread is not None and self._thread.is_alive():
            return
        now = time.time()
        pos = np.asarray(current_pos, dtype=float)
        committed = now - self._adopted_t < MIN_COMMIT_S

        if self._goal is not None:
            dg = float(np.linalg.norm(pos - np.asarray(self._goal)))
            if self._best_dist is None or dg < self._best_dist - STALL_PROGRESS_M:
                self._best_dist, self._best_t = dg, now
        stalled = self.path is not None and self._best_t is not None and \
            now - self._best_t > STALL_S and not committed

        reason = None
        if force:
            reason = "forced"
        elif self.path is None:
            if now - self._last_fail_t < PLAN_RETRY_S:
                return                              # back off after a failed search
            reason = "no path"
        elif stalled:
            reason = f"no progress for {STALL_S:.0f} s"
        elif now - self._last_check_t > REPLAN_PERIOD_S:
            self._last_check_t = now
            blocked, near = self._blocked(pos)
            self._blocked_hits = self._blocked_hits + 1 if blocked else 0
            if near or (self._blocked_hits >= BLOCK_CONFIRM and not committed):
                reason = "path ahead blocked" + (" (close)" if near else "")
        if reason is None:
            return
        print(f"  [REPLAN] {reason} — planning a new path")
        self._replace = self.path is not None        # the old path must go
        if stalled:
            self._best_t = now
        self._thread = threading.Thread(
            target=self._replan, args=(pos, self._goal, self._replace), daemon=True)
        self._thread.start()

    def _replan(self, start, goal, replace):
        with self._lock:
            bounds, radius = self.bounds, self.radius
        new_path = plan_path(self.env, list(start), goal, bounds, radius)
        with self._lock:
            if goal != self._goal:
                return                               # goal changed meanwhile; discard
            if new_path is None:
                self._last_fail_t = time.time()
                print("  [REPLAN] failed — keeping previous path if any.")
                return
            new_path = np.array(new_path)
            # Resume from the first point AHEAD of the drone (never behind it):
            # nearest point, then skip it if it lies behind along the path.
            cur = int(np.argmin(np.linalg.norm(new_path - start, axis=1)))
            if cur + 1 < len(new_path):
                seg = new_path[cur + 1] - new_path[cur]
                if np.dot(start - new_path[cur], seg) > 0:
                    cur += 1
            self.path, self.cursor = new_path, cur
            self._adopted_t = time.time()
            self._blocked_hits = 0
            self.swaps += 1
            print(f"  [REPLAN] adopted path #{self.swaps} ({len(new_path)} pts)")

    def next_setpoint(self, current_pos, arrival_radius):
        with self._lock:
            if self.path is None or self.cursor >= len(self.path):
                return None
            while self.cursor < len(self.path) - 1 and \
                    np.linalg.norm(self.path[self.cursor] - current_pos) < arrival_radius:
                self.cursor += 1
            return self.path[self.cursor]

    def current_path(self):
        with self._lock:
            return None if self.path is None else self.path.copy()


# ────────────────────────────────────────────────────────────────────
# Reactive fast loop
# ────────────────────────────────────────────────────────────────────

async def reactive_loop(env, live_pose, get_desired_fn, set_override_fn, stop_event):
    """
    Runs at REACTIVE_TICK_HZ. Queries the map for the nearest obstacle
    around the drone's current position and runs it through the
    ReactiveEscapeSupervisor. If triggered, calls `set_override_fn`
    with the escape point so the offboard-command loop uses it
    instead of the planner's current setpoint for this tick.
    """
    supervisor = ReactiveEscapeSupervisor(SafetyZoneParams())
    period = 1.0 / REACTIVE_TICK_HZ
    while not stop_event.is_set():
        pos, _ = live_pose.get_pose()
        if pos is not None:
            obstacle_pt, _ = env.nearest_obstacle(pos, search_radius=2.5, min_z=REACTIVE_MIN_Z_M)
            desired = get_desired_fn()
            if desired is not None:
                override, info = supervisor.update(pos, np.array(desired), obstacle_pt, time.time())
                set_override_fn(override, info)
        await asyncio.sleep(period)


async def viz_map_loop(env, viz, stop_event, period_s=1.0):
    while not stop_event.is_set():
        viz.publish_map(env.occupied_points())
        await asyncio.sleep(period_s)


async def map_decay_loop(env, stop_event):
    while not stop_event.is_set():
        env.decay_stale_voxels()
        await asyncio.sleep(MAP_DECAY_PERIOD_S)


# ────────────────────────────────────────────────────────────────────
# Main mission
# ────────────────────────────────────────────────────────────────────

async def fly_segment(seg, navigator, live_pose, send_setpoint, viz,
                      override_state, current_planner_setpoint,
                      handoff_radius=None, reactive_enabled=None, handoff_fn=None):
    """Free-space leg: background RRT* replanning + reactive override."""
    label, goal, radius, bounds = seg["label"], seg["goal"], seg["radius"], seg["bounds"]
    navigator.set_goal(goal, bounds, radius)
    print(f"\n[GOAL] {label} -> {goal} (Bounds: {bounds})")
    t_start = time.time()
    while True:
        pos, _ = live_pose.get_pose()
        if pos is None:
            await asyncio.sleep(0.05)
            continue
        navigator.ensure_path(pos, goal)
        setpoint = navigator.next_setpoint(pos, ARRIVAL_RADIUS_M)
        if setpoint is None:
            setpoint = list(pos)        # no safe path yet: hold position
        current_planner_setpoint["pos"] = list(setpoint)

        dist_goal = float(np.linalg.norm(np.array(pos) - np.array(goal)))
        # Gate standoffs sit ~1.3 m from the wall, inside the reactive safety
        # radius, so the escape layer kept pushing the drone back and it never
        # "arrived". Close to a gate standoff, mute the escape layer.
        if reactive_enabled is not None and handoff_radius is not None:
            reactive_enabled["on"] = dist_goal > 1.5

        command_pos = setpoint
        overridden = bool(override_state["info"].get("triggered")) and \
            (reactive_enabled is None or reactive_enabled["on"])
        if overridden:
            command_pos = override_state["pos"]
            if int(time.time() * 2) % 2 == 0:
                print(f"    [REACTIVE] {override_state['info'].get('mode')} escape "
                      f"(rho={override_state['info'].get('rho'):.2f} m, "
                      f"D={override_state['info'].get('D'):.2f} m)")
        await send_setpoint(command_pos)
        viz.publish_path(navigator.current_path())
        viz.publish_markers(goal, bounds, setpoint, command_pos, overridden, label)

        if handoff_fn is not None and dist_goal < 2.5 and handoff_fn():
            print(f"    ✓ {label} — window opening in view, handing over to gate stage.")
            if reactive_enabled is not None:
                reactive_enabled["on"] = True
            return True
        if dist_goal < ARRIVAL_RADIUS_M or \
                (handoff_radius is not None and dist_goal < handoff_radius):
            print(f"    ✓ {label} — arrived ({dist_goal:.2f} m).")
            if reactive_enabled is not None:
                reactive_enabled["on"] = True
            return True
        if time.time() - t_start > WP_TIMEOUT_S * 4:
            print(f"    ⚠ {label} — overall timeout, forcing next goal.")
            return False
        await asyncio.sleep(0.1)


RRT_BACKUP_MARGIN_M = 1.0     # planning box around start/goal for the backup leg
RRT_BACKUP_Z = (0.5, 5.2)
RRT_BACKUP_RADIUS_M = 0.35    # drone radius + margin used by the planner


async def fly_rrt_backup(seg, navigator, live_pose, send_setpoint, viz,
                         override_state, current_planner_setpoint):
    """Backup for a failed straight ("direct") leg: plan around whatever
    blocked it in the live map with RRT*, under the reactive escape layer."""
    p, _ = live_pose.get_pose()
    if p is None:
        return False
    goal = [float(v) for v in seg["goal"]]
    m = RRT_BACKUP_MARGIN_M
    bounds = [(min(p[0], goal[0]) - m, max(p[0], goal[0]) + m),
              (min(p[1], goal[1]) - m, max(p[1], goal[1]) + m),
              RRT_BACKUP_Z]
    print(f"\n[BACKUP] {seg['label']}: straight leg failed — RRT* replanning on the live map")
    backup = {"label": f"{seg['label']} (RRT* backup)", "goal": goal,
              "bounds": bounds, "radius": RRT_BACKUP_RADIUS_M}
    return await fly_segment(backup, navigator, live_pose, send_setpoint, viz,
                             override_state, current_planner_setpoint)


# Hard HORIZONTAL speed caps inside PX4 (applied after takeoff): the optical-flow EKF loses track above ~1 m/s
# at 3–4 m height (flow dropped out and the estimate drifted ~1.8 m in the
# 11_37_14 log), so cap it in the autopilot no matter what setpoints arrive.
PX4_SPEED_LIMITS = {
    "MPC_XY_VEL_MAX": 1.0,
    "MPC_XY_CRUISE": 0.8,
    # vertical: leave PX4 defaults (takeoff depends on them); the mission's
    # sim-time slew limiter already caps climb/descent at 0.5 m/s.
    "MPC_ACC_HOR": 1.0,
    "MPC_ACC_HOR_MAX": 1.5,
}


async def apply_speed_limits(drone):
    for k, v in PX4_SPEED_LIMITS.items():
        try:
            await drone.param.set_param_float(k, float(v))
        except Exception as e:
            print(f"[MISSION] ⚠ could not set {k}: {e}")
    print("[MISSION] PX4 speed limits: " + ", ".join(f"{k}={v}" for k, v in PX4_SPEED_LIMITS.items()))


# PX4 SITL persists parameter changes in rootfs/parameters.bson. A run that
# capped vertical speed (0.6 m/s) left it stored and PX4's takeoff stalled
# (zero thrust → auto-disarm). Re-assert the stock vertical limits pre-arm.
PX4_TAKEOFF_DEFAULTS = {
    "MPC_Z_VEL_MAX_UP": 3.0,
    "MPC_Z_VEL_MAX_DN": 1.5,
    "MPC_Z_V_AUTO_UP": 3.0,
    "MPC_Z_V_AUTO_DN": 1.5,
    "MPC_TKO_SPEED": 1.5,
}


async def restore_takeoff_params(drone):
    for k, v in PX4_TAKEOFF_DEFAULTS.items():
        try:
            await drone.param.set_param_float(k, float(v))
        except Exception as e:
            print(f"[MISSION] ⚠ could not set {k}: {e}")


# ── Height calibration from the downward lidar ───────────────────────
# PX4's height is baro-referenced and picked up a constant +0.57 m error
# during takeoff (log 11_53_55: est 3.51 m vs true 2.91 m). The drone then
# flew 0.57 m LOWER than commanded, so it never got high enough to see the
# window properly, and every depth point was placed 0.57 m too high.
# Fix: while hovering over plain floor, measure true height = floor + lidar
# range + mount offset and shift the mission frame by the difference.
FLOOR_TOP_Z = 0.022
HCAL_SAMPLES_S = 1.0
HCAL_MAX_SPREAD_M = 0.06     # readings must be steady (no obstacle under the drone)
HCAL_MIN_CORR_M = 0.05       # ignore tiny corrections
HCAL_MAX_CORR_M = 0.8        # larger ⇒ lidar sees an obstacle, not the floor ...
HCAL_CONFIRM_MAX_M = 2.0     # ... unless a 2nd steady sample confirms it (up to this)
HCAL_CONFIRM_TOL_M = 0.08


async def calibrate_height(live_pose, sensor_src, shift_frame, hold_fn, label="",
                           surface_z=FLOOR_TOP_Z):
    """Hover ~1 s, compare lidar-derived height with the estimate, and shift
    the mission frame so both agree. Returns the applied correction (m)."""
    t0 = time.time()
    await hold_fn(HCAL_SAMPLES_S)
    rs = [r for (t, r) in list(sensor_src.ranges) if t >= t0]
    p, _ = live_pose.get_pose()
    if p is None or len(rs) < 5:
        print(f"  [HCAL] {label}: no lidar data — height not calibrated")
        return 0.0
    spread = float(np.percentile(rs, 90) - np.percentile(rs, 10))
    if spread > HCAL_MAX_SPREAD_M:
        print(f"  [HCAL] {label}: lidar unsteady (spread {spread:.2f} m) — skipped")
        return 0.0
    true_z = surface_z + float(np.median(rs)) + LIDAR_BELOW_BASE_M
    err = float(p[2] - true_z)
    if abs(err) < HCAL_MIN_CORR_M:
        print(f"  [HCAL] {label}: height OK (est {p[2]:.2f} vs lidar {true_z:.2f})")
        return 0.0
    if abs(err) > HCAL_MAX_CORR_M:
        # A big error can be real (baro offset of ~1 m at takeoff, 08:12 run:
        # the drone flew Window 1 at 2.8 m believing 3.84 and never saw the
        # window). Accept it only if a second steady sample confirms it —
        # an obstacle under the drone would not give the same reading twice
        # while hovering, and a moving one fails the spread test.
        if abs(err) > HCAL_CONFIRM_MAX_M:
            print(f"  [HCAL] {label}: implausible correction {err:+.2f} m — skipped")
            return 0.0
        t1 = time.time()
        await hold_fn(HCAL_SAMPLES_S)
        rs2 = [r for (t, r) in list(sensor_src.ranges) if t >= t1]
        p2, _ = live_pose.get_pose()
        if p2 is None or len(rs2) < 5 or \
                float(np.percentile(rs2, 90) - np.percentile(rs2, 10)) > HCAL_MAX_SPREAD_M:
            print(f"  [HCAL] {label}: large correction {err:+.2f} m not confirmed — skipped")
            return 0.0
        err2 = float(p2[2] - (surface_z + float(np.median(rs2)) + LIDAR_BELOW_BASE_M))
        if abs(err2 - err) > HCAL_CONFIRM_TOL_M:
            print(f"  [HCAL] {label}: large correction {err:+.2f} / {err2:+.2f} m inconsistent — skipped")
            return 0.0
        err = 0.5 * (err + err2)
        print(f"  [HCAL] {label}: large correction {err:+.2f} m confirmed by a 2nd sample")
    shift_frame(err)
    print(f"  [HCAL] {label}: est {p[2]:.2f} m vs lidar {true_z:.2f} m → frame corrected "
          f"by {-err:+.2f} m")
    return err


# Continuous lidar height tracking while LOW. PX4's baro height wandered
# 0.2 → 0.7 m off within ~15 s near the floor (log 12_33_03) and the drone
# sank onto the floor under the blue bars; a one-off calibration cannot
# follow that. Every 0.25 s compare lidar height with the estimate; when
# the difference has been STEADY for ~2 s, correct half of it.
HTRACK_PERIOD_S = 0.25
HTRACK_WINDOW = 8            # samples (~2 s)
HTRACK_MAX_RANGE_M = 1.5     # only when low (and over the floor)
HTRACK_SPREAD_M = 0.06       # steady ⇒ not an obstacle passing underneath
HTRACK_DEADBAND_M = 0.03
HTRACK_GAIN = 0.5
HTRACK_MAX_EST_Z = 1.6       # the ESTIMATE must also say "low" ...
HTRACK_MAX_ERR_M = 0.4       # ... and drift is gradual: a bigger "error" means the
                             # lidar sees a structure (it saw the window's bottom
                             # frame 0.5 m below while crossing Window 1 → 2.84 m
                             # "drift", frame shifted 1.4 m, drone dropped into the wall)


async def height_track_loop(live_pose, sensor_src, shift_frame, stop_event):
    import collections
    errs = collections.deque(maxlen=HTRACK_WINDOW)
    while not stop_event.is_set():
        await asyncio.sleep(HTRACK_PERIOD_S)
        p, _ = live_pose.get_pose()
        now = time.time()
        rs = [r for (t, r) in list(sensor_src.ranges) if now - t < HTRACK_PERIOD_S]
        if p is None or not rs:
            continue
        r = float(np.median(rs))
        e_now = float(p[2] - (FLOOR_TOP_Z + r + LIDAR_BELOW_BASE_M))
        if r > HTRACK_MAX_RANGE_M or p[2] > HTRACK_MAX_EST_Z or abs(e_now) > HTRACK_MAX_ERR_M:
            errs.clear()
            continue
        errs.append(e_now)
        if len(errs) < HTRACK_WINDOW:
            continue
        spread = float(np.percentile(errs, 90) - np.percentile(errs, 10))
        e = float(np.median(errs))
        if spread < HTRACK_SPREAD_M and abs(e) > HTRACK_DEADBAND_M:
            shift_frame(HTRACK_GAIN * e)
            print(f"  [HTRACK] low-altitude height drift {e:+.2f} m (lidar {r:.2f}) "
                  f"→ frame Z corrected by {-HTRACK_GAIN * e:+.2f} m")
            errs.clear()


SETTLE_SPEED_MS = 0.12       # "arrived" = close AND nearly stopped


async def fly_direct(seg, live_pose, send_setpoint, viz, tol=0.15, timeout=60.0, tick=None):
    """Straight-line leg with no planning: climb/descend vertically to the
    goal height at the current XY, then one horizontal straight line to the
    goal. send_setpoint's slew limiter turns the fixed target into a
    constant-velocity straight ramp."""
    goal = np.array(seg["goal"], dtype=float)
    print(f"\n[DIRECT] {seg['label']} -> {np.round(goal, 2).tolist()}")
    t0 = time.time()
    p, _ = live_pose.get_pose()
    while p is None:
        await asyncio.sleep(0.05)
        p, _ = live_pose.get_pose()
    # Leg order, one axis group per straight leg: "zx" = vertical then
    # horizontal (default); "yzx" = sideways, vertical, then along the course.
    order = seg.get("order", "zx")
    legs, cur = [], np.array(p, dtype=float)
    for axis in order:
        idx = [0, 1] if (axis == "x" and order == "zx") else [{"x": 0, "y": 1, "z": 2}[axis]]
        nxt = cur.copy()
        nxt[idx] = goal[idx]
        if np.linalg.norm(nxt - cur) > 0.02:
            legs.append(nxt)
        cur = nxt
    if not legs or np.linalg.norm(legs[-1] - goal) > 0.02:
        legs.append(goal)
    for k, wp in enumerate(legs):
        print(f"  [DIRECT] leg {k + 1}/{len(legs)} → "
              f"{np.round(wp, 2).tolist()}")
        while True:
            await send_setpoint(wp)
            if tick is not None:
                tick()                      # e.g. heading tracking on the wall ahead
            viz.publish_markers(goal, None, wp, wp, False, seg["label"])
            p, _ = live_pose.get_pose()
            # Close AND slow: arriving while still moving overshot by 0.5 m
            # toward the window wall in the last run.
            if p is not None and np.linalg.norm(p - wp) < tol and live_pose.speed() < SETTLE_SPEED_MS:
                break
            if time.time() - t0 > timeout:
                print(f"    ⚠ {seg['label']} — timeout at {np.round(p, 2).tolist()}")
                return False
            await asyncio.sleep(0.1)
    # brief hover so the camera starts from a still viewpoint
    for _ in range(8):
        await send_setpoint(goal)
        await asyncio.sleep(0.1)
    print(f"    ✓ {seg['label']} — arrived.")
    return True


async def run_mission():
    print("=" * 65)
    print("  Autonomous Indoor Obstacle Course Navigation — LIVE SENSOR MODE")
    print("  Strategy: Rolling-map RRT* replanning + reactive tangential/")
    print("            vertical escape (Santos et al. 2015, Sec. III)")
    print("=" * 65)

    env = MapEnvironment(drone_radius=0.25, resolution=0.10, max_range_m=6.0)

    live_pose = LivePose(origin=[START_POS[0], START_POS[1], DEFAULT_ORIGIN_Z])
    sensor_bus, bridge, sensor_src = build_sensor_bus(env, get_pose_fn=live_pose.get_pose)
    sensor_bus.start_all()

    stop_event = asyncio.Event()

    drone = System()
    print("\n[MISSION] Connecting to PX4 SITL …")
    await drone.connect(system_address="udpin://127.0.0.1:14540")

    async for state in drone.core.connection_state():
        if state.is_connected:
            print("[MISSION] Connected!")
            break

    # GPS-denied: EKF2 has a local (flow) solution but no global origin, and
    # PX4's default Hold mode needs a global position to arm. Anchor the
    # EKF origin to a fixed reference (PX4 SITL default home).
    await set_ekf_origin(drone)

    print("[MISSION] Waiting to be armable …")
    async for health in drone.telemetry.health():
        if health.is_armable:
            print("[MISSION] Drone is armable.")
            break
        await asyncio.sleep(0.5)

    telem_task = asyncio.create_task(telemetry_loop(drone, live_pose, stop_event))
    decay_task = asyncio.create_task(map_decay_loop(env, stop_event))
    viz = VizPublisher()
    viz_task = asyncio.create_task(viz_map_loop(env, viz, stop_event))

    # Measure the origin height from the lidar while still on the pad.
    t0 = time.time()
    while time.time() - t0 < 3.0:
        r = sensor_src._latest_range
        if r is not None:
            live_pose.origin[2] = PAD_TOP_Z + r + LIDAR_BELOW_BASE_M
            break
        await asyncio.sleep(0.1)
    print(f"[MISSION] Frame origin Z = {live_pose.origin[2]:.2f} m (base_link height on pad)")

    live_pose.sim_clock = sensor_src.sim_time
    # depth clouds are placed with the pose at their CAPTURE time
    bridge.pose_at_capture_fn = lambda: live_pose.pose_at(getattr(sensor_src, "fetched_stamp", None))
    await asyncio.sleep(0.5)
    print(f"[MISSION] Setpoint timing on {'SIM' if sensor_src.sim_time() is not None else 'WALL'} clock")
    await restore_takeoff_params(drone)

    print("[MISSION] Arming …")
    await drone.action.arm()

    print("[MISSION] Taking off using standard GPS takeoff …")
    await drone.action.set_takeoff_altitude(TAKEOFF_ALT_M)
    await drone.action.takeoff()
    
    print(f"[MISSION] Climbing to {TAKEOFF_ALT_M} m AGL …")
    await await_altitude(drone, TAKEOFF_ALT_M, tolerance=0.9)
    await asyncio.sleep(2.0)
    
    # Speed caps only AFTER takeoff: set before arming, the low vertical cap
    # stalled PX4's takeoff (thrust setpoint stayed 0 → auto-disarm, log 11_43_43).
    await apply_speed_limits(drone)

    print("[MISSION] Starting offboard mode for position control...")
    start_n, start_e = 0.0, 0.0
    async for pos in drone.telemetry.position_velocity_ned():
        start_n, start_e = pos.position.north_m, pos.position.east_m
        break
    await drone.offboard.set_position_ned(PositionNedYaw(start_n, start_e, -TAKEOFF_ALT_M, 0.0))
    try:
        await drone.offboard.start()
    except OffboardError as e:
        print(f"[ERROR] Offboard start failed: {e}")
        await drone.action.disarm()
        return


    print("[MISSION] Offboard position control active. Starting RRT*...")

    # ── Reactive-layer wiring: shared mutable state between the fast
    # reactive loop and the main control tick below. ────────────────
    override_state = {"pos": None, "info": {"triggered": False}}
    current_planner_setpoint = {"pos": list(START_POS)}

    def get_desired():
        return current_planner_setpoint["pos"]

    reactive_enabled = {"on": True}

    def set_override(pos, info):
        if not reactive_enabled["on"]:
            info = {"triggered": False}
        override_state["pos"] = pos
        override_state["info"] = info

    reactive_task = asyncio.create_task(
        reactive_loop(env, live_pose, get_desired, set_override, stop_event))

    navigator = ReplanningNavigator(
        env, next((s["bounds"] for s in SEGMENTS if "bounds" in s),
                  [(-15.0, 5.0), (-2.0, 5.0), (0.3, 5.0)]), radius=0.25)

    # Setpoint slew limiter: PX4 sees a ramp instead of a step whenever the
    # source switches (planner ↔ reactive ↔ gate), which removes the
    # climb / sag / climb hunting.
    slew = {"last": None, "t": None}
    MAX_VXY, MAX_VZ = 0.8, 0.5          # m/s (sim time); PX4 caps enforce the same

    async def send_setpoint(pos_enu):
        target = np.asarray(pos_enu, dtype=float)
        now = live_pose.now()
        if slew["last"] is None:
            p0, _ = live_pose.get_pose()
            slew["last"] = np.array(p0 if p0 is not None else target, dtype=float)
            slew["t"] = now
        dt = min(max(now - slew["t"], 0.0), 0.3)
        step = target - slew["last"]
        lim_xy = MAX_VXY * dt
        nxy = np.hypot(step[0], step[1])
        if nxy > lim_xy > 0:
            step[:2] *= lim_xy / nxy
        step[2] = float(np.clip(step[2], -MAX_VZ * dt, MAX_VZ * dt))
        slew["last"] = slew["last"] + step
        slew["t"] = now
        n, e, d = enu_to_ned(live_pose.to_ekf_rel(slew["last"]))
        # nose along the COURSE X (EKF yaw −rot ⇒ NED yaw +rot)
        await drone.offboard.set_position_ned(PositionNedYaw(n, e, d, math.degrees(live_pose.rot)))
        p, yaw = live_pose.get_pose()
        viz.publish_pose_tf(p, yaw)

    def shift_frame(err, axis=2):
        """Mission-frame coordinate `axis` was too high by err: move the
        origin. The last commanded setpoint moves with it, so PX4's NED target
        (and the drone) does not jump; later setpoints use the corrected frame."""
        d = np.zeros(3)
        d[axis] = err
        live_pose.origin -= d
        live_pose.shift_history(d)
        if live_pose.position_enu is not None:
            live_pose.position_enu = live_pose.position_enu - d
        if slew["last"] is not None:
            slew["last"] -= d

    async def hold_here(seconds):
        p0, _ = live_pose.get_pose()
        t0 = time.time()
        while time.time() - t0 < seconds:
            if p0 is not None:
                await send_setpoint(p0)
            await asyncio.sleep(0.1)

    async def hcal(label, surface_z=FLOOR_TOP_Z):
        return await calibrate_height(live_pose, sensor_src, shift_frame, hold_here, label,
                                      surface_z=surface_z)

    await hcal("after takeoff (over pad)", surface_z=PAD_TOP_Z)
    htrack_task = asyncio.create_task(
        height_track_loop(live_pose, sensor_src, shift_frame, stop_event))

    def agl_z():
        """True base_link Z from the latest lidar sample (<0.3 s old), floor-referenced."""
        if not sensor_src.ranges:
            return None
        t, r = sensor_src.ranges[-1]
        if time.time() - t > 0.3:
            return None
        return FLOOR_TOP_Z + r + LIDAR_BELOW_BASE_M

    traverser = GateTraverser(env, live_pose, bridge, send_setpoint, radius=0.25, viz=viz,
                              hcal=hcal, shift_x=lambda e: shift_frame(e, axis=0),
                              agl_fn=agl_z, shift_y=lambda e: shift_frame(e, axis=1),
                              rotate_yaw=live_pose.rotate_frame)
    # Direct legs end exactly at the next window's computed viewpoint, so the
    # gate stage starts detecting immediately (no handover search).
    for i, seg in enumerate(SEGMENTS[:-1]):
        nxt = SEGMENTS[i + 1].get("gate")
        if seg.get("direct") and nxt is not None and nxt.kind == "window":
            vp, _ = traverser.viewpoint(nxt, *nxt.z_range, 0.5 * sum(nxt.y_range))
            seg["goal"] = [float(v) for v in vp]
            print(f"[MISSION] {seg['label']}: viewpoint {np.round(vp, 2).tolist()}")

    idx, runs = None, {}
    done = set()                                   # stages that reported success
    while True:
        pos, _ = live_pose.get_pose()
        if pos is None:
            await asyncio.sleep(0.1)
            continue

        # Back into the course corridor first if knocked out sideways.
        # Only once Window 1 is behind us (the takeoff pad sits at Y≈4.4,
        # outside the corridor), and only if the sideways move is clear in
        # the map — otherwise leave it to the planner.
        past_w1 = idx is not None and idx >= 2
        if past_w1 and not (COURSE_Y[0] <= pos[1] <= COURSE_Y[1]) and \
                env.is_line_free(np.array(pos), np.array([pos[0], RECENTER_Y, pos[2]])):
            print(f"\n[STAGE] out of corridor (y={pos[1]:.2f}) — re-centring laterally")
            target = np.array([pos[0], RECENTER_Y, pos[2]])
            for _ in range(60):
                await send_setpoint(target)
                p, _ = live_pose.get_pose()
                if p is not None and abs(p[1] - RECENTER_Y) < 0.2:
                    break
                await asyncio.sleep(0.1)
            continue

        new_idx = resolve_stage(pos[0], idx)
        # A free leg that reported arrival is done even if X is short of its end.
        while new_idx < len(SEGMENTS) and new_idx in SKIP_FOREVER:
            new_idx += 1
        # A gate that reported success is done once the drone is past its plane.
        while new_idx < len(SEGMENTS) and new_idx in done and \
                ("gate" not in SEGMENTS[new_idx] or pos[0] > SEGMENTS[new_idx]["gate"].plane_x):
            new_idx += 1
        if new_idx >= len(SEGMENTS):
            break
        if idx is not None and new_idx != idx + 1 and new_idx != idx:
            print(f"\n[STAGE] ⚠ position x={pos[0]:.2f} → jumping from "
                  f"'{stage_name(SEGMENTS[idx])}' to '{stage_name(SEGMENTS[new_idx])}'")
        idx = new_idx
        seg = SEGMENTS[idx]
        runs[idx] = runs.get(idx, 0) + 1
        if runs[idx] > MAX_STAGE_RUNS + 2:
            # safety net against any resolver/gate disagreement: never spin
            print(f"[STAGE] ⚠ '{stage_name(seg)}' selected {runs[idx]}x — skipping it")
            done.add(idx)
            SKIP_FOREVER.add(idx)
            await asyncio.sleep(0.1)
            continue
        print(f"\n[STAGE {idx}] {stage_name(seg)}  (x={pos[0]:.2f}, run {runs[idx]})")

        if seg.get("direct"):
            reactive_enabled["on"] = False
            # Leg toward a window AFTER Window 1 (the column → Window 2 climb
            # and flight): track heading on that window's wall face. The
            # takeoff leg is left exactly as it was.
            nxt_g = SEGMENTS[idx + 1].get("gate") if idx + 1 < len(SEGMENTS) else None
            tick = None
            if idx > 1 and nxt_g is not None and nxt_g.kind == "window":
                ys = traverser.yaw_state()
                tick = lambda g=nxt_g, ys=ys: traverser.wall_yaw_tick(g, ys)
            ok = await fly_direct(seg, live_pose, send_setpoint, viz, tick=tick)
            reactive_enabled["on"] = True
            if not ok:
                # BACKUP: the straight leg did not arrive (blocked / pushed
                # off). Re-fly it with the map-based planner: rolling OctoMap
                # + RRT* replanning + reactive escape. Only runs on failure,
                # so a normal mission never changes.
                ok = await fly_rrt_backup(seg, navigator, live_pose, send_setpoint, viz,
                                          override_state, current_planner_setpoint)
        elif "gate" in seg:
            reactive_enabled["on"] = False   # the lane is verified; escapes would push into the frame
            ok = await traverser.traverse(seg["gate"])
            reactive_enabled["on"] = True
        else:
            next_is_gate = idx + 1 < len(SEGMENTS) and "gate" in SEGMENTS[idx + 1]
            ok = await fly_segment(seg, navigator, live_pose, send_setpoint, viz,
                                   override_state, current_planner_setpoint,
                                   handoff_radius=0.6 if next_is_gate else None,
                                   reactive_enabled=reactive_enabled if next_is_gate else None,
                                   handoff_fn=(lambda g=SEGMENTS[idx + 1]["gate"]: traverser.see_gate(g) is not None)
                                   if next_is_gate else None)
            reactive_enabled["on"] = True
        if ok:
            done.add(idx)
        elif runs[idx] >= MAX_STAGE_RUNS:
            print(f"[STAGE] ⚠ '{stage_name(seg)}' failed {runs[idx]}x — forcing next stage")
            done.add(idx)
            idx += 1   # note: a gate still re-resolves by position next loop

    print("\n[MISSION] ✓ All coarse goals complete. Holding final position. Ctrl+C to land.")
    last_pos, _ = live_pose.get_pose()
    try:
        while True:
            if last_pos is not None:
                n, e, d = enu_to_ned(live_pose.to_ekf_rel(last_pos))
                await drone.offboard.set_position_ned(PositionNedYaw(n, e, d, math.degrees(live_pose.rot)))
            await asyncio.sleep(0.5)
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\n[MISSION] Landing …")
        stop_event.set()
        sensor_bus.stop_all()
        try:
            await asyncio.shield(drone.action.land())
        except Exception:
            pass


if __name__ == "__main__":
    try:
        asyncio.run(run_mission())
    except (KeyboardInterrupt, SystemExit):
        pass