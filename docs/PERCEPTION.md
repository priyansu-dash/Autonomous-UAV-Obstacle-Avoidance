# Perception

All detectors work on the depth camera's point cloud transformed into the mission frame
(`bridge.last_cloud_world`), one frame at a time, and are combined over frames by simple filters.

## 1. Window opening: `WindowFinder` + `GapEstimator`

**Cue:** a ray that reaches a surface *behind* the wall plane must have passed through the opening.
Intersecting those rays with the plane paints the opening in (Y, Z). With measured depth this is
metric directly; no pixel-size assumptions are needed.

* **Edges and image borders:** if the painted region touches the edge of the field of view, the
  opening continues beyond what is visible ("cut left"). The caller moves the viewpoint toward the cut
  side and only trusts the size once all four edges are inside the image.
* **`GapEstimator`:** a per-edge Kalman filter (y_lo, y_hi, z_lo, z_hi). It commits when all edges
  converge (σ below threshold) and the size matches the expected window.
* **`visual_align`:** an explicit VIEW → OBSERVE → DECIDE → COMMIT loop. The drone never moves while
  measuring and never re-plans while moving.
* **Wall anchor:** before choosing the viewpoint, `wall_anchor` finds the wall face as the dominant
  depth plane in the window's Y/Z region, so the viewpoint is at the right distance even with a
  0.9 m X error. `heading_fix` uses the same face's slope for yaw.

## 2. Bars: `measure_beam`, `beam_align`

* Horizontal-bar points near the expected X and height window are clustered; the bar's X (front
  face) and Z are measured per frame.
* `beam_align`: scan viewpoints until the bar is seen, then a scalar Kalman filter on Z and X with an
  outlier gate (3σ). It commits when σz < 4 cm over ≥ 8 measurements.
* **Known-height check:** each measurement is converted to true height with the lidar
  (`bz − (z_ekf − z_lidar)`) and rejected if more than 0.3 m from the known bar height. This stops
  post feet or floor clutter from being taken for the bar when the frame height is wrong.
* **Range servo** (`_servo_range`): close in on the bar by camera range rather than EKF X; at low
  height it gives up quickly when the bar leaves the top of the image and climbs in place.
* Pass height follows from the task: over = bar top + legs clearance; under = midway between the
  floor and the bar underside.

## 3. Posts and columns: `measure_posts`, `post_centre`, `_see_column`

* Vertical structures are found as 5 cm Y-slices whose points span ≥ 0.25 m in Z (a horizontal bar
  or a diagonal never qualifies), merged into clusters.
* **Post pairs:** two clusters ≈ 2 × half-spacing apart → course centre Y. With one post visible, the
  side is decided from which way the bar runs from it.
* **Lateral tracking guards:** only full pairs, only from a range where both posts are inside the
  field of view, never looking *past* a nearer frame with different post spacing (bar 2's posts in
  front of the tube's gave a false −0.73 m centre), 3 agreeing fixes, innovation ≤ 0.5 m, ≤ 0.1 m per
  update, ≤ 0.6 m per pass.
* **Column:** the nearest vertical cluster 0.3–3 m ahead of the drone near the course centre line,
  confirmed over 3 frames. The pass servos on its live lateral offset and range.

## 4. Verification before every pass

`corridor_clear` checks the latest depth frames for any point inside the lane corridor (lane
half-width, pass height band) between the drone and the plane. If blocked, `_recenter`/`_sidestep`
try a corrected lane before falling back to map scouting.

## 5. Map-based fallback

If live detection fails, `scout` sweeps the camera over the gate region, the obstacle points of a slab
around the plane are cached from the OctoMap, and `find_midline` chooses the observed-free cell with
the largest clearance to every obstacle and unobserved cell.
