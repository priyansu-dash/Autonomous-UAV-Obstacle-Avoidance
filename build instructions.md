# Build & Run Instructions

## Prerequisites
- Ubuntu 24.04 LTS
- ROS 2 Jazzy Jalisco installed at `/opt/ros/jazzy/`
- PX4-Autopilot at `~/PX4-Autopilot`
- Gazebo Harmonic (ships with ROS 2 Jazzy)
- Conda environment `drone_env` (Python 3.12) created from `drone_env.yml`

---

## Architecture Summary

The mission uses a **two-layer control architecture**:
- **Deliberative layer:** RRT\* replanning (~0.7 Hz) against a live rolling OctoMap built from stereo depth + ground lidar.
- **Reactive layer:** Fast tangential/vertical escape supervisor (~15 Hz) for imminent obstacle threats (Santos et al. 2015).

See [architecture_new.md](architecture_new.md) for full design details.

---

## Quick Start

### Terminal 1 — Launch PX4 SITL + Gazebo Harmonic

> **IMPORTANT:** Do NOT activate Conda here. The PX4 build must use system cmake.

```bash
# Source ROS 2 Jazzy (required for Gazebo Harmonic)
jazzy    # alias for: source /opt/ros/jazzy/setup.bash

cd path/to/Autonomous-UAV-Obstacle-Avoidance
./launch_sim.sh
```

### Terminal 2 — (Optional) Open the Gazebo GUI to monitor the drone

```bash
gz sim -g
```

### Terminal 3 — Run the Python Mission Script

> **IMPORTANT:** Always source ROS 2 **before** activating Conda.

```bash
# 1. Source ROS 2 Jazzy
jazzy    # alias for: source /opt/ros/jazzy/setup.bash

# 2. Activate Conda
source ~/miniconda3/bin/activate
conda activate drone_env

# 3. Run the mission
cd path/to/Autonomous-UAV-Obstacle-Avoidance
python3 fly_mission.py
```

The mission will:
1. Connect to PX4 SITL and wait for EKF2 convergence.
2. Arm and take off to 2.0 m AGL.
3. Start the sensor bus (stereo depth, ground lidar, optical flow).
4. Begin building the rolling OctoMap from live sensor data.
5. Launch background tasks: telemetry → pose, map decay, reactive escape.
6. Navigate toward each coarse goal via continuous RRT\* replanning.
7. Hold final position until Ctrl+C → land.

### Stop the Simulation

Press `Ctrl+C` in Terminal 3 to land the drone, then `Ctrl+C` in Terminal 1 to stop PX4 SITL.

---

## Cleanup

Use the cleanup script to free disk space from build artifacts, logs, and caches:

```bash
cd path/to/Autonomous-UAV-Obstacle-Avoidance
./clean_px4.sh
```

### Manual Cleanup Steps

```bash
# 1. Nuke PX4 build artifacts
cd ~/PX4-Autopilot
make clean
# Or aggressively: rm -rf build/*

# 2. Clear compiler cache
ccache -C

# 3. Delete accumulated flight logs (.ulg files)
rm -rf build/px4_sitl_default/rootfs/log/*

# 4. Purge ROS 2 logs
rm -rf ~/.ros/log/*
```

---

## Sensor Configuration Notes

The drone model requires a URDF with four sensors:
- **Forward-facing RGB-D / stereo camera** → publishes `sensor_msgs/PointCloud2`
- **Down-facing ground lidar** → publishes `sensor_msgs/Range`
- **Forward-facing optical flow** → publishes body-frame velocity
- **Down-facing Logitech webcam** → auxiliary (not yet wired into the pipeline)

Sensor extrinsics (`cam_R`, `cam_t` in `fly_mission.py:build_sensor_bus()`) must match the actual URDF mount poses. Adjust these when changing the drone model.

---

## Porting to Real Hardware

1. Write a `HardwareSensorSource` class with `fetch_cloud`/`fetch_range`/`fetch_flow` backed by real ROS2 subscribers.
2. Re-measure camera-to-body extrinsics for the actual mount.
3. Change the MAVSDK connection string from `udpin://127.0.0.1:14540` to the real flight controller's MAVLink endpoint.
4. Everything else runs unmodified.

See [architecture_new.md](architecture_new.md) § 5 for details.