
import asyncio
import math
import numpy as np
from mavsdk import System
from mavsdk.offboard import PositionNedYaw, OffboardError

from env_checker import MapEnvironment
from rrt_planner import RRTStar, smooth_path, validate_smoothed_path

# ── Coordinate Convention ────────────────────────────────────
#   Custom (ENU)       Gazebo Source       Direction
#   ──────────────     ──────────────      ─────────────────
#   X  (forward)    =  Gazebo  Y           along the course
#   Y  (lateral)    = −Gazebo  X           +Y = left
#   Z  (up)         =  Gazebo  Z           +Z = up
# ─────────────────────────────────────────────────────────────

MAP_FILE  = "world_map.bt"

# Drone spawns at Gazebo (3.0, -16.3, 1.0) → Custom (-16.3, -3.0, 1.0)
START_POS = [-16.3, -3.0, 1.0]

# Corridor center = Custom Y ≈ 0.0 (Gazebo X=0)
# Corridor lateral span: Custom Y ∈ [-1.65, 1.65] (between the leg posts)
# The drone spawns at Custom Y = -3.0, so Segment 0 aligns it laterally first.

# SDF-derived obstacle heights (Custom Z = Gazebo Z):
#   exit_wall blue window:  Z ∈ [2.827, 3.993], center Z=3.41
#   red_bar:                Z = 4.356  (fly OVER it)
#   blue_bar1 (Y=-7.7):    Z = 0.88   (fly UNDER it)
#   blue_bar2 (Y=-5.5):    Z = 0.88   (fly UNDER it)
#   tube_B horiz_lo:        Z = 1.01   (fly OVER it)
#   obs_wall blue window:   Z ∈ [2.827, 3.993], center Z=3.41

SEGMENTS = [
    {
        "label":  "Lateral Align → Corridor",
        "goal":   [-16.3, -3.0, 3.2],
        "radius": 0.25,
        "bounds": [(-17.5, -15.0), (-4.0, -2.0), (0.5, 4.0)],
    },
    {
        "label":  "Window 1 (Exit Wall - Blue)",
        "goal":   [-16.1, -3.2, 3.41],
        "radius": 0.15,
        "bounds": [(-17.5, -15.0), (-4.0, -2.0), (2.5, 4.0)],
    },
    {
        "label":  "Ascent to Red-Bar Height",
        "goal":   [-14.0, -3.66, 3.3],
        "radius": 0.25,
        "bounds": [(-17.0, -13.5), (-4.7, -2.0), (2.5, 5.0)],
    },
    {
        "label":  "Over Red Bar",
        "goal":   [-12.87, -3.66, 4.9],
        "radius": 0.25,
        "bounds": [(-15.5, -12.0), (-4.7, -2.0), (4.4, 5.5)],
    },
    {
        "label":  "Descent to Low Altitude 1",
        "goal":   [-11.90, -3.66, 4.25],
        "radius": 0.25,
        "bounds": [(-14.0, -11.0), (-4.7, -2.7), (2.5, 4.5)],
    },
    {
        "label":  "Descent to Low Altitude 2",
        "goal":   [-11.40, -3.66, 0.33],
        "radius": 0.25,
        "bounds": [(-14.0, -10.0), (-4.7, -2.7), (0.3, 0.80)],
    },
    {
        "label":  "Under Blue Bars",
        "goal":   [-8.5, -3.66, 0.30],
        "radius": 0.20,
        "bounds": [(-12.0, -7.5), (-4.7, -2.7), (0.3, 0.50)],
    },
    {
        "label":  "Bar Tube Intermediate",
        "goal":   [-6.0, -3.5, 0.34],
        "radius": 0.20,
        "bounds": [(-9.0, -5.0), (-4.5, -2.8), (0.3, 0.6)],
    },
    {
        "label":  "Tube Passage",
        "goal":   [-5.0, -3.45, 1.5],
        "radius": 0.20,
        "bounds": [(-9.5, -4.0), (-4.5, -2.8), (0.5, 3.0)],
    },
    {
        "label":  "Window 2 (Obs Wall - Blue)",
        "goal":   [-0.7, -3.10, 3.41],
        "radius": 0.15,
        "bounds": [(-6.0, 0.5), (-4.7, -2.6), (1.5, 4.2)],
    },
    {
        "label":  "Final Hold",
        "goal":   [1.0, -3.10, 3.41],
        "radius": 0.25,
        "bounds": [(-1.7, 2.0), (-4.0, -2.6), (2.5, 4.2)],
    },
]

ARRIVAL_RADIUS_M = 0.6
WP_TIMEOUT_S = 25.0
TAKEOFF_ALT_M = 3.0   # Raised to window height — windows are at Z≈3.41

def enu_to_ned(enu_relative):
    """Custom convention → PX4 NED.
    North = custom +X (forward)
    East  = -custom +Y (right = -left)
    Down  = -custom +Z (down = -up)
    """
    return (
        float(enu_relative[0]),   
        float(-enu_relative[1]),  
        float(-enu_relative[2])   
    )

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

# FIX 2 & 3: Pass yaw_deg into the function, and remove the sleep bottleneck
async def await_waypoint(drone, wp_ned, arrival_m, timeout_s, wp_label, yaw_deg):
    target = PositionNedYaw(wp_ned[0], wp_ned[1], wp_ned[2], yaw_deg)
    t0 = asyncio.get_event_loop().time()

    async for pv in drone.telemetry.position_velocity_ned():
        await drone.offboard.set_position_ned(target)
        dist = math.sqrt(
            (pv.position.north_m - wp_ned[0]) ** 2 +
            (pv.position.east_m  - wp_ned[1]) ** 2 +
            (pv.position.down_m  - wp_ned[2]) ** 2
        )
        if dist < arrival_m:
            print(f"    ✓ {wp_label} — arrived (dist={dist:.2f} m)")
            return True

        elapsed = asyncio.get_event_loop().time() - t0
        if elapsed > timeout_s:
            print(f"    ⚠ {wp_label} — timeout after {timeout_s:.0f}s (dist={dist:.2f} m)")
            return False
            
        # No artificial delays here. Telemetry stream governs the loop.
    return False

def clamp_path_to_bounds(path, bounds):
    """Clamp every point in the smoothed path to stay within segment bounds.
    This prevents B-spline overshoot from pushing the drone off-corridor.
    """
    clamped = path.copy()
    for i in range(len(clamped)):
        for axis in range(3):
            lo, hi = bounds[axis]
            clamped[i, axis] = np.clip(clamped[i, axis], lo, hi)
    return clamped

async def run_mission():
    print("=" * 65)
    print("  Autonomous Indoor Obstacle Course Navigation")
    print("  Strategy: 80/20 Guided-RRT* | Dynamic Altitude Control")
    print("=" * 65)

    env = MapEnvironment(MAP_FILE)

    print("\n[PRE-CHECK] Validating start and final goal …")
    env.debug_point(START_POS, "START")
    env.debug_point(SEGMENTS[-1]["goal"], "FINAL GOAL")

    full_path_enu = [np.array(START_POS, dtype=np.float64)]
    current_start = list(START_POS)

    for i, seg in enumerate(SEGMENTS):
        label = seg["label"]
        print(f"\n[SEG {i+1}/{len(SEGMENTS)}] {label}")
        print(f"  Start : {[round(v,2) for v in current_start]}")
        print(f"  Goal  : {seg['goal']}   radius={seg['radius']} m")

        if not env.is_sphere_free(np.array(current_start), seg["radius"]):
            print(f"  [WARN] Segment start is in collision at r={seg['radius']}!")
            print(f"         Trying reduced radius r=0.10 …")
            if not env.is_sphere_free(np.array(current_start), 0.10):
                print(f"  [CRITICAL] Start is inside an obstacle. Aborting.")
                return

        planner = RRTStar(
            env,
            start=current_start,
            goal=seg["goal"],
            bounds=seg["bounds"],
            step_size=0.4,
            search_radius=1.2,
            max_iter=6000,
            drone_radius=seg["radius"],
        )
        raw_path = planner.plan()

        if raw_path is None:
            print(f"  [CRITICAL] RRT* failed for segment {i+1} ({label}).")
            return

        smoothed = smooth_path(raw_path, num_points=12, bounds=seg["bounds"])

        # ── CRITICAL FIX: Clamp smoothed path to segment bounds ──────────
        # The B-spline can overshoot laterally (especially the Y axis),
        # pushing the drone off the corridor onto an adjacent strip.
        smoothed = clamp_path_to_bounds(smoothed, seg["bounds"])

        if not validate_smoothed_path(env, smoothed, seg["radius"]):
            print(f"  [WARN] Smoothed path clips obstacle — falling back to raw path.")
            smoothed = np.array(raw_path)

        full_path_enu.extend(smoothed[1:])
        last_pt = smoothed[-1]
        current_start = [seg["goal"][0], seg["goal"][1], float(last_pt[2])]
        print(f"  Planned {len(raw_path)} raw → {len(smoothed)} smoothed waypoints.")

    total_wps = len(full_path_enu)
    print(f"\n[MISSION] Full path planned: {total_wps} ENU waypoints across {len(SEGMENTS)} segments.")

    # FIX 1: Set origin Z to 0.0! The drone spawned on the ground, not at Z=1.0m.
    origin = np.array([START_POS[0], START_POS[1], 0.0], dtype=np.float64)
    waypoints_ned = [enu_to_ned(np.array(wp) - origin) for wp in full_path_enu]

    print("\n[MISSION] NED waypoints (first 5 / last 1 for sanity check):")
    for j, wp in enumerate(waypoints_ned[:5]):
        print(f"  WP {j:02d}: N={wp[0]:+.2f}  E={wp[1]:+.2f}  D={wp[2]:+.2f}  (alt={-wp[2]:.1f} m)")
    last = waypoints_ned[-1]
    print(f"  WP {total_wps-1:02d}: N={last[0]:+.2f}  E={last[1]:+.2f}  D={last[2]:+.2f}  (alt={-last[2]:.1f} m)  ← final goal")

    drone = System()
    print("\n[MISSION] Connecting to PX4 SITL …")
    await drone.connect(system_address="udpin://127.0.0.1:14540")
    
    async for state in drone.core.connection_state():
        if state.is_connected:
            print("[MISSION] Connected!")
            break

    print("[MISSION] Waiting for global position estimate …")
    async for health in drone.telemetry.health():
        if health.is_global_position_ok and health.is_home_position_ok:
            print("[MISSION] EKF2 converged — position OK.")
            break
        await asyncio.sleep(0.5)

    await drone.action.set_takeoff_altitude(TAKEOFF_ALT_M)
    print(f"[MISSION] Arming …")
    await drone.action.arm()
    print(f"[MISSION] Taking off to {TAKEOFF_ALT_M} m AGL …")
    await drone.action.takeoff()

    await await_altitude(drone, TAKEOFF_ALT_M, tolerance=0.85, poll_hz=5.0)
    await asyncio.sleep(2.0)

    # ── 6. Hand over to offboard ──────────────────────────────────────────────
    async for pos in drone.telemetry.position_velocity_ned():
        start_n = pos.position.north_m
        start_e = pos.position.east_m
        start_d = pos.position.down_m
        break

    await drone.offboard.set_position_ned(PositionNedYaw(start_n, start_e, start_d, 0.0))
    
    try:
        await drone.offboard.start()
        print("[MISSION] Offboard mode active.")
    except OffboardError as e:
        print(f"[ERROR] Offboard start failed: {e}")
        await drone.action.land()
        return

    # ── 7. Execute trajectory ─────────────────────────────────────────────────
    print(f"\n[MISSION] Executing {total_wps} waypoints …")
    for i, wp in enumerate(waypoints_ned):
        if i < len(waypoints_ned) - 1:
            nxt = waypoints_ned[i + 1]
            yaw_deg = math.degrees(math.atan2(nxt[1] - wp[1], nxt[0] - wp[0]))
        else:
            yaw_deg = 0.0

        label = f"WP {i+1:02d}/{total_wps}  N={wp[0]:+.2f} E={wp[1]:+.2f} D={wp[2]:+.2f} (alt={-wp[2]:.1f}m)"
        print(f"  → {label}")

        await await_waypoint(drone, wp, ARRIVAL_RADIUS_M, WP_TIMEOUT_S, label, yaw_deg)

    # ── 8. Hold final position ────────────────────────────────────────────────
    last_wp = waypoints_ned[-1]
    print("\n[MISSION] ✓ Course complete! Holding final position. Ctrl+C to land.")
    try:
        while True:
            await drone.offboard.set_position_ned(PositionNedYaw(last_wp[0], last_wp[1], last_wp[2], 0.0))
            await asyncio.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[MISSION] Landing …")
        await drone.action.land()

if __name__ == "__main__":
    asyncio.run(run_mission())