#!/bin/bash
# ═════════════════════════════════════════════════════════════════════════════
# Autonomous UAV Obstacle Avoidance — PX4 SITL Launch Script
# ═════════════════════════════════════════════════════════════════════════════
#
# This script is a clean wrapper around the ROS 2 launch file.
# It ensures the environment is clean (conda deactivated, old processes killed)
# before handing over to spawn_x500.launch.py.
#
# COORDINATE ALIGNMENT:
#   The launch file spawns the drone at: X = -4.4, Y = -14.3, Z = 0.5 (ENU)
#   Make sure your fly_mission.py uses these as the start coordinates!
# ═════════════════════════════════════════════════════════════════════════════

set -euo pipefail

WORKSPACE_DIR="$(pwd)"

# ── Ensure PX4 build runs OUTSIDE Conda ──────────────
if [ -n "${CONDA_DEFAULT_ENV:-}" ] && [ "$CONDA_DEFAULT_ENV" != "base" ]; then
    echo "[LAUNCH] WARNING: Conda env '$CONDA_DEFAULT_ENV' is active."
    echo "         Deactivating Conda to avoid library conflicts …"
    conda deactivate 2>/dev/null || true
fi

# ── Source ROS 2 Jazzy ────────
if [ -f /opt/ros/jazzy/setup.bash ]; then
    set +u
    source /opt/ros/jazzy/setup.bash
    set -u
    echo "[LAUNCH] ROS 2 Jazzy sourced."
else
    echo "[LAUNCH] ERROR: /opt/ros/jazzy/setup.bash not found!"
    exit 1
fi

# Pin Gazebo transport to loopback: extra interfaces (Cloudflare WARP,
# VPNs) break discovery, so the GUI/spawner never find the server.
export GZ_IP=127.0.0.1

echo "[LAUNCH] Cleaning up stale processes …"
killall -9 px4 ruby gz gzserver gzclient mavsdk_server MicroXRCEAgent 2>/dev/null || true
sleep 1
rm -rf /tmp/px4* 2>/dev/null || true

echo ""
echo "[LAUNCH] ══════════════════════════════════════════════════════"
echo "[LAUNCH]  World : imav2026_scaled.sdf"
echo "[LAUNCH]  Model : description/x500_drone.urdf.xacro"
echo "[LAUNCH]  Spawn : X=-4.4  Y=-14.3  Z=0.5 (ENU)"
echo "[LAUNCH]  Bridge: MicroXRCE-DDS (ROS 2 Native) + MAVLink"
echo "[LAUNCH] ══════════════════════════════════════════════════════"
echo ""

echo "[LAUNCH] Executing ros2 launch spawn_x500.launch.py ..."
ros2 launch "${WORKSPACE_DIR}/spawn_x500.launch.py"