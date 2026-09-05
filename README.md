# Autonomous Indoor Drone Obstacle Navigation

Real-time autonomous drone navigation through an indoor obstacle course using **live-sensed RRT\* replanning** with a **reactive escape layer** (Santos et al. 2015), running on **PX4 SITL** with **Gazebo Sim**.

The system uses a **two-layer control architecture**: a deliberative planner (~0.7 Hz RRT\* replanning against a rolling local OctoMap) and a fast reactive supervisor (~15 Hz tangential/vertical escape) for imminent obstacle threats.

---

## 1. Project Files

| File | Description |
|------|-------------|
| `fly_mission.py` | Main mission runner — builds a live sensor bus, wires a rolling OctoMap, runs background RRT\* replanning toward coarse task-level goals, and overlays a reactive escape supervisor. Commands the drone via PX4 offboard control (MAVSDK). |
| `sensor_interface.py` | Hardware-agnostic sensor bus. Defines `SensorBus` + per-sensor `*Backend` classes (stereo depth, ground lidar, optical flow). Swapping Gazebo for real hardware means writing new backends, not touching the rest of the codebase. |
| `mapping.py` | Glue module: transforms raw sensor point clouds from body frame → world frame using the current pose, and feeds them into the rolling OctoMap (`env_checker.MapEnvironment`). |
| `env_checker.py` | Rolling local OctoMap — `MapEnvironment` ingests live point clouds (stereo depth + ground lidar), provides the same query interface as the old static map (`is_point_occupied`, `is_sphere_free`, `is_line_free`), plus `nearest_obstacle()` for the reactive layer. Voxels decay over time so moving obstacles don't leave permanent ghosts. |
| `reactive_escape.py` | Fast reactive layer implementing Santos et al. 2015 (Section III). Computes safety-zone function `D(ρ, ρ̇)` and vertical/lateral escape points at ~15 Hz. Preempts the planner's setpoint when an obstacle enters the safety zone. |
| `rrt_planner.py` | RRT\* path planner — **unchanged** from the static-map version. Goal-biased + midline-biased sampling, B-spline smoothing, path validation. Talks to `env` only through `is_line_free`/`is_sphere_free`. |
| `launch_sim.sh` | Bash script to launch PX4 SITL with the custom Gazebo world. Handles process cleanup, resource path setup, world SDF symlinking, and drone spawn position. |
| `obstacle_course.sdf` | Gazebo SDF world file describing the full obstacle course. |
| `architecture_new.md` | Detailed design document explaining the two-layer architecture, sensor fusion pipeline, and hardware porting notes. |
| `drone_env.yml` | Conda environment spec (Python 3.12, conda-forge) with all dependencies. |
| `clean_px4.sh` | Utility script to purge PX4 build artifacts, ccache, flight logs, and ROS 2 logs. |

---

## 2. Architecture Overview

```
                     ┌─────────────────────────────┐
                     │   Rolling Local OctoMap      │
                     │   (env_checker.py)           │
                     │   fed by stereo depth +      │
                     │   ground lidar, decays stale │
                     │   voxels over time            │
                     └───────────┬─────────────────┘
                                 │ is_point_occupied / is_sphere_free / is_line_free
              ┌──────────────────┼───────────────────────┐
              │                  │                        │
   ┌──────────▼─────────┐   ┌────▼─────────────────┐      │
   │ Deliberative layer  │   │ Reactive layer        │      │
   │ RRT* replanning     │   │ (reactive_escape.py)  │      │
   │ (ReplanningNavigator│   │ tangential/vertical   │      │
   │  in fly_mission.py) │   │ escape, Santos 2015    │      │
   │ ~0.7 Hz (1.5s period│   │ Sec III supervisor     │      │
   │  or on invalidation)│   │ ~15 Hz                 │      │
   └──────────┬──────────┘   └───────┬───────────────┘      │
              │ setpoint              │ override (if triggered)
              └──────────┬────────────┘
                         ▼
              drone.offboard.set_position_ned(...)
```

### Sensor Suite

| Sensor | Facing | Role | Backend Class |
|--------|--------|------|---------------|
| RGB-D / Stereo Camera | Forward | Primary obstacle geometry → point cloud → OctoMap | `GazeboStereoDepthBackend` |
| Ground Lidar | Down | AGL altitude + floor occupancy in map | `GazeboGroundLidarBackend` |
| Optical Flow | Forward | Body-frame velocity → feeds ρ̇ (collision velocity) | `GazeboOpticalFlowBackend` |
| Logitech Webcam | Down | Auxiliary — stub for future visual odometry / marker detection | *(not yet wired)* |

### Data Flow (one depth frame)

1. `GazeboStereoDepthBackend` acquires a point cloud in the **camera optical frame** at ~10 Hz.
2. Applies the fixed camera→body extrinsic (`cam_R`, `cam_t`) to get body-frame points.
3. `SensorBus` forwards the cloud to `MapUpdateBridge.handle_cloud`, which fetches the current pose from `LivePose` and applies body→world transform (`mapping.body_cloud_to_world`).
4. The world-frame cloud goes into `MapEnvironment.ingest_point_cloud` (OctoMap raycasting: marks endpoints occupied, rays as free space).
5. Voxels not re-observed within `decay_s` (8 s) are cleared by `decay_stale_voxels()` — this handles moving obstacles.

---

## 3. Coordinate Transformations & PX4 Pitfalls

### The Three Coordinate Frames

```
┌─────────────┐     ┌─────────────────┐     ┌──────────────┐
│   Gazebo     │     │  Custom (ENU)   │     │   PX4 (NED)  │
│  X, Y, Z    │ ──► │  X, Y, Z        │ ──► │  N, E, D     │
└─────────────┘     └─────────────────┘     └──────────────┘
```

**Gazebo → Custom (ENU):**

| Custom Axis | Gazebo Source | Direction             |
|-------------|---------------|-----------------------|
| X (forward) | Gazebo **Y**  | Along the course      |
| Y (lateral) | −Gazebo **X** | Left = positive       |
| Z (up)      | Gazebo **Z**  | Up = positive         |

**Custom (ENU) → PX4 (NED):**

```
North =  Custom X
East  = −Custom Y
Down  = −Custom Z
```

### PX4 SITL Pitfalls & How the Launch Script Solves Them

| Pitfall | What goes wrong | How `launch_sim.sh` fixes it |
|---------|----------------|-------------------------------------|
| **Stale processes** | Previous `px4`, `gz` etc. linger and block ports. | `killall -9 px4 ruby gz gzserver gzclient mavsdk_server` + `/tmp/px4*` cleanup |
| **Missing world SDF** | PX4 can't find the custom world. | Symlinks SDF into PX4 tools dir, sets `GZ_SIM_RESOURCE_PATH`. |
| **Spawn position mismatch** | Wrong ENU→NED offset math. | Exports `PX4_GZ_MODEL_POSE` matching `START_POS` in `fly_mission.py`. |
| **Origin Z assumption** | NED origin is at arming altitude. | `fly_mission.py` sets `origin Z = 0.0` so altitudes are relative to ground. |

> **Critical rule:** If you change `PX4_GZ_MODEL_POSE` in the launch script, you **must** update `START_POS` in `fly_mission.py`:  
> `START_POS = [Gazebo_Y, -Gazebo_X, Gazebo_Z]`

---

## 4. Mission Goals & Tuning

### Coarse Goals (Not Hardcoded Waypoints)

Unlike the old per-segment system, the new pipeline uses **coarse task-level goals** — high-level intent like "cross the corridor" rather than hand-tuned obstacle-hugging waypoints. The planner + reactive layer discover the actual route live from sensor data.

```python
COARSE_GOALS = [
    {"label": "Cross corridor", "goal": [1.0, -3.10, 3.0], "radius": 0.25},
]
```

A single generous `GLOBAL_BOUNDS` box replaces the old per-segment bounds. The rolling map + reactive layer are what keep the drone safe inside this volume.

### Tuning Guide

- **`REPLAN_PERIOD_S` (1.5s):** How often RRT\* re-plans. Lower = more responsive but more CPU. Path is also re-planned immediately when the remaining path clips a newly-occupied voxel.
- **`REACTIVE_TICK_HZ` (15 Hz):** Fast escape loop rate. Trades CPU for response latency.
- **`MAP_DECAY_PERIOD_S` (1.0s):** How often stale voxels are cleared. Shorter = faster clearing of moved obstacles, but more churn.
- **`SafetyZoneParams`:** Paper's D(ρ, ρ̇) constants — `rho0` (baseline safety radius), `k_rho`/`k_rho_dot` (velocity sensitivity), `z_max` (max escape altitude).
- **RRT\* parameters** (`step_size=0.4`, `search_radius=1.2`, `max_iter=6000`): unchanged from the static version.

---

## 5. Porting to Real Hardware

Everything above the `GazeboSensorSource` class in `fly_mission.py` is sensor-and-simulator-agnostic. To move to real hardware:

1. **Write a `HardwareSensorSource`** with the same `fetch_cloud`/`fetch_range`/`fetch_flow` methods, subscribing to real ROS2 sensor topics.
2. **Re-measure `cam_R`/`cam_t`** in `build_sensor_bus()` to match the real camera's mount pose.
3. **Swap the MAVSDK connection string** from `udpin://127.0.0.1:14540` (SITL) to your real MAVLink endpoint.
4. Everything else (`MapEnvironment`, `MapUpdateBridge`, `ReplanningNavigator`, `ReactiveEscapeSupervisor`, RRT\*) runs unmodified.

See [architecture_new.md](architecture_new.md) for full hardware porting details.

---

## 6. Running the Mission

Full step-by-step instructions are in **[build instructions.md](build%20instructions.md)**.

### 6.1 Prerequisites

- **Ubuntu 24.04 LTS**
- **ROS 2 Jazzy Jalisco** installed at `/opt/ros/jazzy/`
- **PX4-Autopilot** cloned at `~/PX4-Autopilot`
- **Gazebo Harmonic** (ships with ROS 2 Jazzy)
- **Miniconda** with `conda-forge` channel

### 6.2 Setting Up the Conda Environment

```bash
source ~/miniconda3/bin/activate
conda env create -f drone_env.yml
conda activate drone_env
```

Link ROS 2 Jazzy's Python packages into the Conda environment:

```bash
conda activate drone_env
CONDA_SITE_PACKAGES=$(python -c "import site; print(site.getsitepackages()[0])")
echo "/opt/ros/jazzy/lib/python3.12/site-packages" | sudo tee $CONDA_SITE_PACKAGES/ros2_jazzy.pth > /dev/null
```

> **Note:** To rebuild from scratch: `conda env remove -n drone_env -y` then re-create. Do **not** use `conda env update` across Python versions.

### 6.3 Quick Start

> **Critical rule:** Always source ROS 2 Jazzy **before** activating Conda. Never run `make px4_sitl` inside Conda.

```bash
# ──────────────────────────────────────────────────────────────
# Terminal 1 — Launch PX4 SITL + Gazebo (NO Conda here)
# ──────────────────────────────────────────────────────────────
jazzy    # alias for: source /opt/ros/jazzy/setup.bash
cd path/to/Autonomous-UAV-Obstacle-Avoidance
./launch_sim.sh

# ──────────────────────────────────────────────────────────────
# Terminal 2 — (Optional) Open the Gazebo GUI to watch the drone
# ──────────────────────────────────────────────────────────────
gz sim -g

# ──────────────────────────────────────────────────────────────
# Terminal 3 — Run the mission (ROS 2 first, then Conda)
# ──────────────────────────────────────────────────────────────
jazzy    # alias for: source /opt/ros/jazzy/setup.bash
source ~/miniconda3/bin/activate
conda activate drone_env
cd path/to/Autonomous-UAV-Obstacle-Avoidance
python3 fly_mission.py

# ──────────────────────────────────────────────────────────────
# After the mission — Clean up disk space
# ──────────────────────────────────────────────────────────────
./clean_px4.sh
```

Press `Ctrl+C` in Terminal 1 to stop the simulation when done.

---

## 7. Known Limitations

- **Obstacle orientation (α):** `reactive_escape.py` assumes α=0 (simple ±90° tangent) rather than estimating orientation from the point cloud. See architecture_new.md § 6 for details.
- **`nearest_obstacle()`:** Uses a coarse grid scan; would benefit from a KD-tree for larger search radii.
- **Yaw command:** Fixed at 0° rather than computed from direction of travel, to simplify multi-source setpoint arbitration.
- **Ground-facing webcam:** Present in the sensor bus pattern but not wired to any pipeline — lidar + optical flow already cover AGL and velocity.
