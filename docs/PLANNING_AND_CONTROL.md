# Planning and control

## 1. Primary navigation: DETECT → ANCHOR → MOVE

Each gate (`GateTraverser.traverse`) follows the same cycle:

1. **Height calibration** (lidar) so every depth point is at the right height.
2. **Detect** the structure (window, bar, column) while hovering.
3. **Anchor** the mission frame X / Y / yaw on it.
4. **Move** in short straight legs to fixed points: align at the viewing X, advance to the standoff,
   verify the corridor with the camera, pass.

Straight "direct" legs (`fly_direct`) connect stages: vertical first, then horizontal (or a custom
axis order), each leg ending only when the drone is close *and* slow. Their goals are computed from
the next gate's viewpoint geometry, so the gate can start detecting immediately on arrival.

## 2. Bar passes in course coordinates: `_follow_bars`

Low over the floor the flow EKF under-reads speed ×2–3, so a pass measured in EKF X ends metres off.
Progress is tracked in **course coordinates** instead:

```
course_x = landmark_x − camera_range(landmark)          (any bar / landmark ≥ 0.8 m ahead)
course_x = fix + k · (ekf_x − ekf_fix)                  (dead reckoning between fixes)
k        = Δcourse / ΔEKF over ≥ 0.4 m                  (learned flow scale)
bar passed ⇔ course_x ≥ bar_x + bar radius + drone radius + 5 cm
```

* Fixes far from the prediction are rejected unless 3 agree (relock).
* Height is held on the lidar every tick.
* **Over passes:** progress is pinned to the bar when the lidar sees it directly below, and is never
  allowed to go backward. Before the bar, the drone does not advance while the lidar shows it below
  the bar top; it climbs first. The pass height is at least bar top + 0.5 m.
* **Under passes:** slower forward lead (0.22 m vs 0.35 m) for better flow, longer timeouts, and a
  hover-stop at the exit before the next stage.
* At the end, the frame X is corrected to course coordinates.

## 3. Column pass

Detect the column drone-relative (never backing off toward the tube bar behind), anchor X/Y, servo
sideways on its live lateral offset until it is 0.66 m to the right, then forward on camera range.
Once it leaves the field of view, a short final leg sized by the measured scale finishes the pass.

## 4. Backup: rolling OctoMap + RRT\* + reactive escape

The map layer runs for the whole flight:

* **`env_checker.MapEnvironment`**: rolling OctoMap (10 cm). Depth clouds are ray-cast (endpoints
  occupied, rays free), the lidar marks the floor, and stale voxels decay. Queries:
  `is_point_occupied`, `is_sphere_free`, `is_line_free`, `nearest_obstacle`.
* **`rrt_planner.RRTStar`**: goal- and midline-biased sampling, rewiring, B-spline smoothing
  (`smooth_path`) and re-validation (`validate_smoothed_path`).
* **`ReplanningNavigator`** (background thread): plans first only through *observed* free space near
  the drone (pessimistic horizon 1.5 m), then over unknown-as-free space. It re-validates the path
  ahead every 1.5 s, replaces it when blocked or stalled, and keeps a fresh path for at least 3 s.
* **`reactive_escape.ReactiveEscapeSupervisor`** (15 Hz): safety-zone function D(ρ, ρ̇) from Santos
  et al. 2015; it preempts the planner's setpoint with a lateral or vertical escape when an obstacle
  enters the zone.

**When it is used:** if a straight leg fails (timeout: blocked or pushed off), `fly_rrt_backup`
re-flies it with this planner, with a planning box around the start and goal. Gate detection failures
fall back to map scouting (see PERCEPTION.md §5). In a nominal run neither triggers, but the map, path
and setpoints are always published to RViz (`imav.rviz`).
