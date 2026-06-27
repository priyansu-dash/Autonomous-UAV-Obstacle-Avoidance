#!/bin/bash
# ═════════════════════════════════════════════════════════════════════════════
# Autonomous UAV Obstacle Avoidance PX4 SITL Launch Script
# ═════════════════════════════════════════════════════════════════════════════
#
# Convention: -Y=right, +Z=up, +X=forward 
#
# COORDINATE ALIGNMENT:
#   START_POS in fly_mission.py MUST match X/Y here.
#   Current: X=3.0  Y=-16.3  Z(spawn)=1.0
# ═════════════════════════════════════════════════════════════════════════════

set -euo pipefail

WORKSPACE_DIR="$(pwd)"
PX4_DIR="$HOME/PX4-Autopilot"

echo "[LAUNCH] Cleaning up stale processes …"
killall -9 px4 ruby gz gzserver gzclient mavsdk_server 2>/dev/null || true
sleep 1
rm -rf /tmp/px4* 2>/dev/null || true

export GZ_SIM_RESOURCE_PATH="${WORKSPACE_DIR}:${PX4_DIR}/Tools/simulation/gz/models:${GZ_SIM_RESOURCE_PATH:-}"

echo "[LAUNCH] GZ_SIM_RESOURCE_PATH set to:"
echo "         ${GZ_SIM_RESOURCE_PATH}" | tr ':' '\n' | sed 's/^/           /'

ln -sf "${WORKSPACE_DIR}/obstacle_course.sdf" "${PX4_DIR}/Tools/simulation/gz/worlds/obstacle_course.sdf"
echo "[LAUNCH] World SDF symlinked."

export PX4_GZ_WORLD="obstacle_course"

# 1.4m right of Window 1, strip centre, approach position
export PX4_GZ_MODEL_POSE="3.0,-16.3,1.0,0,0,0"

echo ""
echo "[LAUNCH] ═══════════════════════════════════════"
echo "[LAUNCH]  World : obstacle_course"
echo "[LAUNCH]  Model : gz_x500_depth"
echo "[LAUNCH]  Spawn : X=3.0  Y=-16.3  Z=1.0"
echo "[LAUNCH] ═══════════════════════════════════════"
echo ""

cd "${PX4_DIR}"
make px4_sitl gz_x500_depth