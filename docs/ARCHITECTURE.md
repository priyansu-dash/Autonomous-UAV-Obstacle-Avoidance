# Architecture

## 1. Design philosophy

The drone has no GPS and no external positioning. PX4's EKF2 estimates pose from IMU, a downward
optical-flow camera and a downward ToF lidar. That estimate is good for *short-term* stabilisation
but not for threading a 1.3 m window or passing 0.26 m under a bar:

* **Scale:** optical flow is converted to velocity using the height above the surface. Low over the
  floor, or when the lidar sees an obstacle instead of the floor, the speed is under-read ×2–3.
* **Drift:** X/Y accumulate metres of error over the course.
* **Heading:** the yaw estimate is off by 5–10°, so a "+X" leg slowly walks sideways.

So the system is built around one rule: **every stage measures its own structure and corrects the
mission frame against the known course before moving.** The EKF is only trusted over the few metres
of a single straight leg.

## 2. Layers

```
 ┌──────────────────────────────── fly_mission.py ────────────────────────────────┐
 │  Stage machine (position-resolved)                                              │
 │     ├── direct leg ──────────────► fly_direct  ──(fails)──► RRT* backup leg     │
 │     └── gate ────────────────────► GateTraverser.traverse  (gate_traversal.py)  │
 │                                                                                 │
 │  Frame manager (LivePose): origin shift X/Y/Z, yaw rotation about the drone     │
 │  Height: calibrate_height (HCAL) + height_track_loop (HTRACK)                   │
 │  send_setpoint: slew-limited position setpoints → PX4 offboard (NED)            │
 └─────────────────────────────────────────────────────────────────────────────────┘
        ▲ pose (EKF)            ▲ depth cloud / lidar / flow          │ setpoints
        │                       │                                      ▼
   PX4 EKF2 (IMU+flow+lidar)  sensor_interface.SensorBus ──► mapping ──► env_checker (OctoMap)
                                                                       ▲        │
                                         rrt_planner (RRT*) ───────────┘        │
                                         reactive_escape (15 Hz) ◄──────────────┘
```

* **Mission layer** (`fly_mission.py`): connection, takeoff, speed limits, the stage loop.
* **Gate layer** (`gate_traversal.py`): the DETECT → ANCHOR → MOVE cycle per structure.
* **Map layer** (`env_checker.py`, `mapping.py`): a rolling OctoMap built live the whole flight.
* **Backup planning** (`rrt_planner.py`, `reactive_escape.py`): RRT\* replanning and reactive escape,
  used when a straight leg fails, and map scouting when gate detection fails.
* **Visualisation** (`viz_publisher.py`): RViz map/path/markers.

## 3. Coordinate frames

| Frame | X | Y | Z |
|-------|---|---|---|
| Gazebo | — | — | up |
| **Mission (ENU)** | forward = Gazebo Y | left = −Gazebo X | up |
| PX4 local (NED) | North = mission X | East = −mission Y | Down = −Z |

The mission frame is the EKF frame plus a correction: `LivePose` keeps an **origin offset** and a
**rotation**. `shift_frame(err, axis)` moves the origin (and the last setpoint with it, so the drone
does not jump); `rotate_frame(dθ)` rotates about the drone's current position. All perception
anchoring works through these two operations. The camera is pitched 15° down
(`description/oakd_lite.xacro` ↔ `CAM_PITCH_DOWN_DEG`).

## 4. Stage machine

`SEGMENTS` lists the course: either a direct leg (`goal`, `direct: True`) or a `Gate`. The active
stage is chosen from **where the drone is along X** (`resolve_stage`), not from a counter:

* a stage is behind the drone once X passes its end (`stage_end_x`), so a stage that succeeded
  early, or a drone knocked forward, resumes at the right place;
* moving back less than 1 m never regresses a stage (oscillation);
* a stage is retried up to `MAX_STAGE_RUNS` times, then skipped (loop guard);
* if knocked out of the course corridor (`COURSE_Y`) the drone first re-centres sideways, if the map
  says the path is clear.

## 5. Control loop

All motion goes through `send_setpoint`, a slew limiter that turns a fixed target into a constant-
velocity ramp (≈0.5 m/s vertical). PX4 horizontal limits are capped (`MPC_XY_VEL_MAX` 1.0 m/s) because
the flow EKF loses track above ~1 m/s at 3–4 m height. "Arrived" always means *close and slow*
(< 0.12 m/s), because arriving while still moving overshot by 0.5 m.

Inside a gate, motion is either a `_goto`/`_settle` to a fixed point, or a **servo** on a live
measurement (camera range to a bar or column), never a blind long leg at low altitude.
