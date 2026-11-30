# Sensors and fusion

## 1. Sensor suite

| Sensor | Mount | Rate | Used for |
|--------|-------|------|----------|
| OAK-D Lite stereo depth (`StereoOV7251`) | forward, **15° nose-down**, HFOV 73° | 15 Hz | all structure detection, ranging, map building |
| OAK-D Lite RGB (`IMX214`) | forward | 15 Hz | (available; not used by the pipeline) |
| ToF lidar (single beam) | downward, 5.5 cm below base_link | 50 Hz | true height (AGL), PX4 flow scaling, bar-below detection |
| Optical-flow camera | downward | 50 Hz | PX4 EKF horizontal velocity |

**Why a pitched camera:** the course mixes bars at 0.9 m with windows at 3–4 m. With the camera
pitched 15° down, the low bars stay in view while flying high, and a viewpoint above the window
centre sees the whole window. The geometry of the pitched frustum is used explicitly to compute
viewpoints (`GateTraverser.viewpoint`, `view_z`, `view_distance`).

**Why a downward lidar:** it is the only absolute measurement in the system. It gives true height,
and it is what PX4 multiplies the flow by. Its failure mode, reading an obstacle under the drone
instead of the floor, is both a hazard and a usable landmark (see §4).

The sensors reach the code through `sensor_interface.SensorBus` with per-sensor backends; porting to
hardware means writing new backends and re-measuring the camera extrinsic, nothing else.

## 2. PX4 EKF2 configuration

Set in `spawn_x500.launch.py`: GPS fusion off (`EKF2_GPS_CTRL 0`), optical flow on (`EKF2_OF_CTRL 1`),
range aiding on (`EKF2_RNG_CTRL 1`), baro as height reference (`EKF2_HGT_REF 0`; the floor has bars
and boxes, so the range finder cannot be the primary height source). A local EKF origin is set at
start-up. Horizontal speed/acceleration are capped after takeoff to keep flow tracking.

## 3. Known EKF errors and where they are corrected

| Error | Cause | Correction (where) |
|-------|-------|--------------------|
| Height offset 0.1–0.8 m | baro drift; EKF origin on the pad | **HCAL** `calibrate_height`: steady lidar sample vs estimate → shift frame Z; run before every gate and before every pass. |
| Height wander when low | baro + flow interplay near the floor | **HTRACK** `height_track_loop`: continuous low-gain correction below 1.6 m when the lidar is steady. In bar passes the height is held **directly on the lidar** (`_lidar_z_cmd`). |
| X drift / scale under-read ×2–3 when low | flow scaled by a short range | Course-coordinate progress from **camera range** to known bars/landmarks; online scale `k = Δrange / ΔEKF`; frame X corrected after each bar stage (`_follow_bars`), and on each anchored structure (`anchor_x`). |
| EKF X jumps backward over a bar | lidar reads the bar (0.55 m) instead of the floor (4.9 m) | Over passes: progress pinned to the bar when the lidar sees it, and never allowed to decrease (`over_guard`). |
| Y drift | flow drift, yaw error | `anchor_y` on window centres, post pairs and the column; `_lateral_track` on post pairs during low passes (agreement, innovation and budget gated). |
| Heading 5–10° | flow-only yaw | `heading_fix`: skew of a bar / wall face measured in the depth cloud → rotate the mission frame; continuous low-gain tracking during approaches (`_bar_yaw_tick`, `wall_yaw_tick`). |

## 4. Fusion principles

1. **Measure relative, not absolute.** Depth gives drone-relative range, which is immune to EKF
   error. Every detector searches drone-relative where possible (e.g. the column search window is
   0.3–3 m ahead of the drone, not around the frame's expected X).
2. **Known course + measurement = frame correction.** A detected structure at measured frame
   position `m` whose course position is `c` shifts the frame by `m − c`.
3. **Gate every correction.** A correction must agree over several frames, be within a plausible
   innovation, and (for continuous tracking) be rate- and budget-limited. A single false pair of posts
   once steered the drone 0.54 m sideways when these limits were loosened.
4. **Use priors as plausibility checks.** A bar's measured height is converted to true height with the
   lidar and rejected if it is more than 0.3 m from the course's bar height.
5. **The lidar is ground truth for height.** Over passes require the lidar to show the drone above
   the bar top before moving toward it.
