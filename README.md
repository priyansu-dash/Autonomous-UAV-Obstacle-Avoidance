# Autonomous Indoor UAV — IMAV 2026 Obstacle Course

A GPS-free quadrotor that flies the IMAV 2026 indoor course end to end in **PX4 SITL + Gazebo Harmonic**:
through a window, over a bar, under two low bars, over a tube bar, around a column and through a
second window, using only an on-board depth camera, a downward ToF lidar and optical flow.

The core idea: **don't trust the state estimate, measure the course.** A flow-only EKF drifts in
position, scale (×2–3 under-read when flying low) and heading (5–10°). Every stage therefore
*detects* its structure with the depth camera, *anchors* the mission frame on the structure's known
course position, and only then *moves* in short, verified straight legs.

## Demo

Full autonomous run of the course (window → over red bar → under blue bars → over tube bar →
around the column → window 2), no GPS:

**▶ [Watch the full mission (media/imav_m1.mp4)](media/imav_m1.mp4)**

---

## Highlights

| Area | What it does |
|------|--------------|
| **Sensing** | OAK-D Lite depth camera (15° nose-down), downward ToF lidar, downward optical-flow camera. PX4 EKF2 fuses flow + lidar + IMU (no GPS). |
| **State correction** | Lidar height calibration and continuous low-altitude height tracking; mission-frame X / Y / yaw anchoring on measured structures; online flow-scale estimation from camera range. |
| **Perception** | Window opening from "rays that land behind the wall" + per-edge Kalman filter; bar detection and height filtering with a known-height plausibility check; post-pair lateral tracking; column detection; wall-face plane fitting for heading. |
| **Navigation** | Position-resolved stage machine; DETECT → ANCHOR → MOVE gate cycle; bar passes tracked in *course* coordinates rather than EKF X. |
| **Backup planning** | Rolling OctoMap built live from depth + lidar; **RRT\*** background replanning + **reactive escape layer** (Santos et al. 2015) take over if a straight leg fails; map scouting is the fallback for gate detection. RViz visualisation of map, path and setpoints. |

---

## Repository layout

| Path | Purpose |
|------|---------|
| `fly_mission.py` | Mission runner: PX4 offboard control (MAVSDK), sensor bus, pose/frame management, height calibration, stage machine, course definition (`SEGMENTS`). |
| `gate_traversal.py` | Perception-driven gates: windows, over/under bars, column. Detectors, frame anchoring, bar-following, verification. |
| `sensor_interface.py` | Hardware-agnostic sensor bus (`SensorBus` + per-sensor backends). Porting to hardware = new backends. |
| `mapping.py` | Body → world transform of depth clouds and lidar into the map. |
| `env_checker.py` | Rolling local OctoMap (`pyoctomap`): occupancy, free-space and line/sphere queries, nearest obstacle, voxel decay. |
| `rrt_planner.py` | RRT\* with goal/midline-biased sampling, B-spline smoothing and path validation. |
| `reactive_escape.py` | Reactive safety-zone supervisor (Santos et al. 2015, Sec. III): lateral/vertical escape points. |
| `viz_publisher.py` | ROS 2 publishers for RViz: map, path, goal/setpoint markers, pose TF (`imav.rviz`). |
| `spawn_x500.launch.py`, `launch_sim.sh` | Launch PX4 SITL + Gazebo world + drone, PX4 EKF parameters. |
| `description/` | Drone URDF/xacro: x500 frame, OAK-D Lite, ToF lidar, optical flow. |
| `imav/` | IMAV 2026 Gazebo world (`imav2026_scaled.sdf`) and models. |
| `docs/` | Design documentation (below). |

## Documentation

| Document | Contents |
|----------|----------|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System overview, data flow, frames, stage machine, control loop. |
| [docs/SENSORS_AND_FUSION.md](docs/SENSORS_AND_FUSION.md) | Sensor design and placement, PX4 EKF setup, and every correction layered on top of it. |
| [docs/PERCEPTION.md](docs/PERCEPTION.md) | Window, bar, post, column and wall detection; filtering and rejection of false detections. |
| [docs/PLANNING_AND_CONTROL.md](docs/PLANNING_AND_CONTROL.md) | Gate cycle, course-coordinate bar following, direct legs, OctoMap + RRT\* + reactive backup. |
| [docs/DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md) | Thought process: failures seen in simulation, their root causes, and the fixes. |
| [docs/BUILD.md](docs/BUILD.md) | Build, run and cleanup instructions. |
| [docs/ENV_MIGRATION_UBUNTU24.md](docs/ENV_MIGRATION_UBUNTU24.md) | Conda environment migration to Ubuntu 24.04 / ROS 2 Jazzy. |

---

## Quick start

```bash
# Terminal 1 — PX4 SITL + Gazebo (no Conda here)
source /opt/ros/jazzy/setup.bash
./launch_sim.sh

# Terminal 2 — mission (ROS first, then Conda)
source /opt/ros/jazzy/setup.bash
conda activate drone_env
python3 fly_mission.py | tee mission_log.txt
```

`Ctrl+C` in the mission terminal lands the drone. Full details: [docs/BUILD.md](docs/BUILD.md).

## Course (mission frame, metres)

| Stage | Structure | Position | Task |
|------:|-----------|----------|------|
| 0 | Takeoff pad → Window 1 viewpoint | start (-14.3, 4.4) | straight legs |
| 1 | Window 1 (exit wall) | X = -12.1 | through the opening |
| 2 | Red bar | X = -9.9, Z = 4.36 | over |
| 3 | Blue bars 1 + 2 | X = -7.7, -5.5, Z ≈ 0.88 | under (one stage) |
| 4 | Tube bar | X = -2.2, Z = 1.01 | over |
| 5 | Column | X = 0, Y = 0 | pass on its left |
| 6 | Window 2 viewpoint → Window 2 | X = 3.3 | climb, then through |

Mission frame: X forward along the course (= Gazebo Y), Y left (= −Gazebo X), Z up.
