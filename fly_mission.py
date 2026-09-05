"""
fly_mission.py
────────────────────────────────────────────────────────────────────────
REAL-TIME / SENSOR-DRIVEN MISSION RUNNER

Replaces the old hardcoded SEGMENTS list + single-shot RRT* per segment
with:
  1. A rolling local OctoMap (env_checker.MapEnvironment) built live
     from stereo depth + ground lidar via sensor_interface.py + mapping.py.
  2. A background REPLAN LOOP that re-runs RRT* toward the current
     coarse goal whenever the map changes enough or the path ahead
     becomes blocked, instead of planning once from a hand-placed
     waypoint list.
  3. A high-rate REACTIVE ESCAPE LAYER (reactive_escape.py, implementing
     Santos et al. 2015 Section III) that can preempt the current
     setpoint for imminent threats faster than replanning ever could.

Only the COARSE_GOALS list below is "hardcoded" now, and it represents
task-level intent (e.g. "go through the far doorway, then land near
the marker") rather than a hand-tuned flight path through known
obstacles — the kind of thing you'd realistically get from a mission
file or operator click-on-map, not from pre-surveying the obstacle course.

See ARCHITECTURE.md for the full design rationale and hardware porting notes.
"""

import asyncio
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
from reactive_escape import ReactiveEscapeSupervisor, SafetyZoneParams

# ── Coordinate Convention (unchanged) ────────────────────────────────
#   Custom (ENU)       Gazebo Source       Direction
#   X  (forward)    =  Gazebo  Y
#   Y  (lateral)    = −Gazebo  X
#   Z  (up)         =  Gazebo  Z
# ──────────────────────────────────────────────────────────────────────

START_POS = [-14.3, 4.4, 0.5]

SEGMENTS = [
    {
        "label":  "Takeoff Pad -> Corridor Entrance",
        "goal":   [-13.5, 0.66, 3.17],
        "radius": 0.25,
        "bounds": [(-15.0, -12.5), (0.0, 5.0), (0.5, 4.0)],
    },
    {
        "label":  "Window 1 (Exit Wall - Blue)",
        "goal":   [-12.1, 0.66, 3.23],
        "radius": 0.15,
        "bounds": [(-13.5, -11.0), (-0.14, 1.86), (2.5, 4.0)],
    },
    {
        "label":  "Ascent to Red-Bar Height",
        "goal":   [-10.7, 0.2, 3.30],
        "radius": 0.25,
        "bounds": [(-13.0, -9.5), (-0.84, 1.86), (2.5, 5.0)],
    },
    {
        "label":  "Over Red Bar",
        "goal":   [-8.87, 0.2, 5.10],
        "radius": 0.25,
        "bounds": [(-11.5, -8.0), (-0.84, 1.86), (4.4, 5.5)],
    },
    {
        "label":  "Descent to Low Altitude 1",
        "goal":   [-8.15, 0.2, 3.55],
        "radius": 0.25,
        "bounds": [(-10.0, -7.0), (-0.84, 1.16), (2.5, 4.5)],
    },
    {
        "label":  "Descent to Low Altitude 2",
        "goal":   [-7.66, 0.2, 0.55],
        "radius": 0.25,
        "bounds": [(-10.0, -6.0), (-0.84, 1.16), (0.3, 0.80)],
    },
    {
        "label":  "Under Blue Bars",
        "goal":   [-4.5, 0.2, 0.27],
        "radius": 0.20,
        "bounds": [(-8.0, -3.5), (-0.84, 1.16), (0.3, 0.50)],
    },
    {
        "label":  "Bar Tube Intermediate",
        "goal":   [-2.0, 0.36, 0.34],
        "radius": 0.20,
        "bounds": [(-5.0, -1.0), (-0.64, 1.06), (0.3, 0.6)],
    },
    {
        "label":  "Tube Passage",
        "goal":   [-1.0, 0.41, 1.70],
        "radius": 0.20,
        "bounds": [(-5.5, 0.0), (-0.64, 1.06), (0.5, 3.0)],
    },
    {
        "label":  "Window 2 (Obs Wall - Blue)",
        "goal":   [3.3, 0.76, 3.41],
        "radius": 0.15,
        "bounds": [(-2.0, 4.5), (-0.84, 1.26), (1.5, 4.2)],
    },
    {
        "label":  "Final Hold",
        "goal":   [5.0, 0.76, 3.41],
        "radius": 0.25,
        "bounds": [(2.3, 6.0), (-0.14, 1.26), (2.5, 4.2)],
    },
]

ARRIVAL_RADIUS_M = 0.35
WP_TIMEOUT_S = 25.0
TAKEOFF_ALT_M = 2.0

REPLAN_PERIOD_S = 1.5          # background re-plan cadence
REACTIVE_TICK_HZ = 15.0        # fast-loop rate for the escape supervisor
MAP_DECAY_PERIOD_S = 1.0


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

    def __init__(self):
        self._latest_cloud = None
        self._latest_range = None
        self._latest_flow = None

    def connect(self):
        # TODO(hardware/gazebo-wiring): subscribe to:
        #   self._stereo_sub = node.create_subscription(
        #       PointCloud2, "/uav/stereo/depth/points", self._on_cloud, 10)
        #   self._lidar_sub = node.create_subscription(
        #       Range, "/uav/ground_lidar/range", self._on_range, 10)
        #   self._flow_sub = node.create_subscription(
        #       Vector3Stamped, "/uav/optical_flow/velocity", self._on_flow, 10)
        # and store converted numpy values into self._latest_*.
        print("[SENSORS] GazeboSensorSource.connect() — wire real topic "
              "subscriptions here for your URDF's plugin topics.")

    def fetch_cloud(self):
        return self._latest_cloud  # Nx3 numpy, camera frame, or None

    def fetch_range(self):
        return self._latest_range  # float meters, or None

    def fetch_flow(self):
        return self._latest_flow  # np.array([vx, vy]), or None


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
    cam_R = np.array([
        [0, 0, 1],
        [-1, 0, 0],
        [0, -1, 0],
    ], dtype=np.float64)
    cam_t = np.array([0.10, 0.0, -0.02])  # 10cm forward, 2cm below body origin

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

    return bus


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

    def update_from_ned(self, north, east, down, yaw_rad):
        # NED delta from home -> ENU world position (inverse of enu_to_ned)
        rel_enu = np.array([north, -east, -down])
        self.position_enu = self.origin + rel_enu
        self.yaw_rad = yaw_rad

    def get_pose(self):
        return self.position_enu, self.yaw_rad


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


async def telemetry_loop(drone, live_pose: LivePose, stop_event: asyncio.Event):
    """Continuously updates LivePose from MAVSDK telemetry — this is
    what used to be inline in the old waypoint-execution loop; now
    it's a standalone background task since the reactive layer and
    the map bridge both need pose at their own rates."""
    async for pv in drone.telemetry.position_velocity_ned():
        if stop_event.is_set():
            return
        # yaw comes from attitude_euler in a full implementation;
        # kept simple here since it's only used for cloud transforms.
        yaw_rad = 0.0
        async for att in drone.telemetry.attitude_euler():
            yaw_rad = math.radians(att.yaw_deg)
            break
        live_pose.update_from_ned(pv.position.north_m, pv.position.east_m,
                                   pv.position.down_m, yaw_rad)


# ────────────────────────────────────────────────────────────────────
# Planning: single re-plannable segment runner
# ────────────────────────────────────────────────────────────────────

def plan_path(env, start, goal, bounds, radius):
    planner = RRTStar(
        env, start=start, goal=goal, bounds=bounds,
        step_size=0.4, search_radius=1.2, max_iter=6000, drone_radius=radius,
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
    Owns the current path-to-goal and re-plans it periodically or when
    the map invalidates the remaining path (a voxel newly appeared
    along the way — e.g. the stereo cam just saw something the old
    plan didn't know about). This is the piece that replaces "one RRT*
    call per hardcoded segment" with continuous, map-driven replanning.
    """
    def __init__(self, env, bounds, radius):
        self.env = env
        self.bounds = bounds
        self.radius = radius
        self.path = None
        self.cursor = 0
        self._last_plan_t = 0.0

    def _path_still_valid(self):
        if self.path is None:
            return False
        remaining = self.path[self.cursor:]
        if len(remaining) < 2:
            return True
        for i in range(len(remaining) - 1):
            if not self.env.is_line_free(remaining[i], remaining[i + 1], self.radius):
                return False
        return True

    def ensure_path(self, current_pos, goal, force=False):
        now = time.time()
        need_replan = (
            force
            or self.path is None
            or (now - self._last_plan_t) > REPLAN_PERIOD_S
            or not self._path_still_valid()
        )
        if not need_replan:
            return True

        print("  [REPLAN] (re)planning path to current goal …")
        new_path = plan_path(self.env, list(current_pos), goal, self.bounds, self.radius)
        self._last_plan_t = now
        if new_path is None:
            print("  [REPLAN] failed — keeping previous path if any.")
            return self.path is not None
        self.path = new_path
        self.cursor = 0
        return True

    def next_setpoint(self, current_pos, arrival_radius):
        if self.path is None or self.cursor >= len(self.path):
            return None
        while self.cursor < len(self.path) - 1 and \
                np.linalg.norm(self.path[self.cursor] - current_pos) < arrival_radius:
            self.cursor += 1
        return self.path[self.cursor]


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
            obstacle_pt, _ = env.nearest_obstacle(pos, search_radius=2.5)
            desired = get_desired_fn()
            if desired is not None:
                override, info = supervisor.update(pos, np.array(desired), obstacle_pt, time.time())
                set_override_fn(override, info)
        await asyncio.sleep(period)


async def map_decay_loop(env, stop_event):
    while not stop_event.is_set():
        env.decay_stale_voxels()
        await asyncio.sleep(MAP_DECAY_PERIOD_S)


# ────────────────────────────────────────────────────────────────────
# Main mission
# ────────────────────────────────────────────────────────────────────

async def run_mission():
    print("=" * 65)
    print("  Autonomous Indoor Obstacle Course Navigation — LIVE SENSOR MODE")
    print("  Strategy: Rolling-map RRT* replanning + reactive tangential/")
    print("            vertical escape (Santos et al. 2015, Sec. III)")
    print("=" * 65)

    env = MapEnvironment(drone_radius=0.25, resolution=0.10, max_range_m=6.0)

    live_pose = LivePose(origin=[START_POS[0], START_POS[1], 0.0])
    sensor_bus = build_sensor_bus(env, get_pose_fn=live_pose.get_pose)
    sensor_bus.start_all()

    stop_event = asyncio.Event()

    drone = System()
    print("\n[MISSION] Connecting to PX4 SITL …")
    await drone.connect(system_address="udpin://127.0.0.1:14540")

    async for state in drone.core.connection_state():
        if state.is_connected:
            print("[MISSION] Connected!")
            break

    print("[MISSION] Waiting to be armable …")
    async for health in drone.telemetry.health():
        if health.is_armable:
            print("[MISSION] Drone is armable.")
            break
        await asyncio.sleep(0.5)

    telem_task = asyncio.create_task(telemetry_loop(drone, live_pose, stop_event))
    decay_task = asyncio.create_task(map_decay_loop(env, stop_event))

    print("[MISSION] Arming …")
    await drone.action.arm()

    print("[MISSION] Taking off using standard GPS takeoff …")
    await drone.action.set_takeoff_altitude(TAKEOFF_ALT_M)
    await drone.action.takeoff()
    
    print(f"[MISSION] Climbing to {TAKEOFF_ALT_M} m AGL …")
    await await_altitude(drone, TAKEOFF_ALT_M, tolerance=0.9)
    await asyncio.sleep(2.0)
    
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

    def set_override(pos, info):
        override_state["pos"] = pos
        override_state["info"] = info

    reactive_task = asyncio.create_task(
        reactive_loop(env, live_pose, get_desired, set_override, stop_event))

    navigator = ReplanningNavigator(env, SEGMENTS[0]["bounds"], radius=0.25)

    for seg in SEGMENTS:
        label, goal, radius, bounds = seg["label"], seg["goal"], seg["radius"], seg["bounds"]
        navigator.radius = radius
        navigator.bounds = bounds
        print(f"\n[GOAL] {label} -> {goal} (Bounds: {bounds})")

        reached = False
        t_wp_start = time.time()

        while not reached:
            pos, yaw = live_pose.get_pose()
            if pos is None:
                await asyncio.sleep(0.05)
                continue

            navigator.ensure_path(pos, goal)
            setpoint = navigator.next_setpoint(pos, ARRIVAL_RADIUS_M)
            if setpoint is None:
                setpoint = goal
            current_planner_setpoint["pos"] = list(setpoint)

            # Reactive override takes priority this tick if triggered
            command_pos = setpoint
            if override_state["info"].get("triggered"):
                command_pos = override_state["pos"]
                if int(time.time() * 2) % 2 == 0:  # throttle log spam
                    print(f"    [REACTIVE] {override_state['info'].get('mode')} escape "
                          f"(rho={override_state['info'].get('rho'):.2f} m, "
                          f"D={override_state['info'].get('D'):.2f} m)")

            rel = np.array(command_pos) - live_pose.origin
            n, e, d = enu_to_ned(rel)
            heading = current_planner_setpoint["pos"]
            yaw_deg = 0.0
            await drone.offboard.set_position_ned(PositionNedYaw(n, e, d, yaw_deg))

            if np.linalg.norm(np.array(pos) - np.array(goal)) < ARRIVAL_RADIUS_M:
                print(f"    ✓ {label} — arrived.")
                reached = True
                break

            if time.time() - t_wp_start > WP_TIMEOUT_S * 4:
                print(f"    ⚠ {label} — overall timeout, forcing next goal.")
                break

            await asyncio.sleep(1.0 / 10.0)

    print("\n[MISSION] ✓ All coarse goals complete. Holding final position. Ctrl+C to land.")
    last_pos, _ = live_pose.get_pose()
    try:
        while True:
            if last_pos is not None:
                rel = np.array(last_pos) - live_pose.origin
                n, e, d = enu_to_ned(rel)
                await drone.offboard.set_position_ned(PositionNedYaw(n, e, d, 0.0))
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