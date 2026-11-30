# Development log: thought process

The system evolved from "build a map, plan RRT\* through it" to "measure each structure and anchor
on it". This log records the main failures seen in simulation, why they happened, and what changed.
Each fix was scoped to the stage that failed, so working stages kept their behaviour.

## Phase 1: map + RRT\* everywhere

The first version planned every leg with RRT\* on a rolling OctoMap, with a reactive escape layer.
It worked in open space but not through the gates. With the EKF off by tens of centimetres, a path
"through" a 1.3 m window, or 0.26 m under a bar, was planned in the wrong place; random RRT\* paths
also changed shape at every replan. **Lesson:** at gate scale the error is in the *state*, not in the
plan. Planning stayed as the backup for free space; gates became perception-driven.

## Phase 2: perception-driven gates

* **Windows:** occupancy in the map was too sparse and too late. The "rays landing behind the wall"
  cue gives the opening from a single depth frame; a per-edge filter, with moving the viewpoint toward
  cut edges, makes it robust.
* **Bars:** bars are thin (r ≈ 4–5 cm). They are detected directly in the depth cloud with height
  filtering, and the pass height follows from the task.

## Phase 3: the state estimate is the real problem

| Symptom | Root cause | Fix |
|---------|-----------|-----|
| Blue-bar pass reported done with the drone really at the tube bar | flow EKF under-reads ×2.5–7 near the floor | progress in course coordinates from camera range; learned scale k; frame X corrected after the stage |
| Every "+X" leg drifted left | 5–10° yaw error | heading from bar/wall skew; frame rotation about the drone |
| Window viewpoint 0.6 m from the wall | 0.9 m X error | wall-face anchor before choosing the viewpoint |
| Drone rose into bar 2 | PX4 height wandered 0.2–0.3 m near the floor | height held on the lidar during passes; HTRACK |
| Lateral fixes swung ±1.5 m and steered into the posts | single-post / partial-view fixes | pairs only, FOV-range check, agreement, innovation and budget limits |

## Phase 4: hardening the full run

| Run observation | Root cause | Fix |
|-----------------|-----------|-----|
| Large X drift after the red bar; the drone ended past the blue bars | the lidar read the bar (0.55 m) instead of the floor, PX4 flow scaling collapsed, and the EKF X jumped back 0.4 m while the drone flew on | over passes: pin progress to the bar on the lidar hit, progress never decreases |
| Drifted under the tube bar before stage 4 started | forward momentum at low height, not seen by the flow EKF | under passes: slower forward lead (0.22 m), hover-stop at the exit, longer timeouts |
| Column not detected; the drone backed off behind the tube bar | search window fixed in frame X (frame off > 0.7 m); 0.4 m back-off steps | drone-relative search, no back-off (look from another height instead) |
| Early "bar 2 passed", left/right slide out of the course | a loosened lateral tracker accepted a −0.73 m centre from the tube posts seen *past* bar 2 | never look past a nearer, different frame; innovation 0.5 m; budget 0.6 m |
| Flew *under* the tube bar on an over pass | false bar at Z 0.57 (true 1.01) while the frame height was 0.76 m off; lidar ignored by the height hold | known-height check in true (lidar) height; minimum over-pass height; lidar climb-before-advance |
| Low servo lost the tube bar and crept on | bar leaves the top of the pitched image at close range | give up after 0.8 s without creeping, climb in place, re-servo from above |
| Column pass timed out mid-manoeuvre | slow low-altitude sideways servo | timeout 40 s → 90 s |

## Principles that came out of it

1. Trust the EKF only over one short leg; re-anchor on every structure.
2. Prefer drone-relative measurements (range, offset) over frame positions.
3. Gate every correction: agreement, plausibility against the course, rate and budget.
4. The lidar is the height truth; reason explicitly about when it is *not* seeing the floor.
5. Detect → decide → move: never measure while moving, never re-plan while moving.
6. Scope each fix to the failing stage and check that the other stages' code paths are unchanged.
