# Autonomous Indoor Drone Obstacle Navigation

Autonomous drone navigation through an indoor obstacle course using **RRT\*** path planning with OctoMap-based collision checking, running on **PX4 SITL** with **Gazebo Sim**.

---

## 1. Project Files

| File | Description |
|------|-------------|
| `fly_mission.py` | Main mission script — defines the obstacle course as a sequence of segments, runs RRT* planning per-segment, smooths paths with B-splines, and executes them via PX4 offboard control (MAVSDK). |
| `launch_sim.sh` | Bash script to launch PX4 SITL with the custom Gazebo world. Handles process cleanup, resource path setup, world SDF symlinking, and drone spawn position. |
| `rrt_planner.py` | RRT* path planner implementation with goal-biased sampling, B-spline smoothing, and path validation against the OctoMap. |
| `env_checker.py` | OctoMap environment wrapper — loads the `.bt` octree file and provides sphere-based collision checking (`is_sphere_free`). |
| `world_map.bt` | Pre-built OctoMap of the arena. The RRT* planner uses this for collision queries. |
| `obstacle_course.sdf` | Gazebo SDF world file describing the full obstacle course (walls, bars, tubes, windows). |
| `clean_px4.sh` | Utility script to purge PX4 build artifacts, ccache, flight logs (`.ulg`), and ROS 2 logs to recover disk space. |
| `build instructions.md` | Step-by-step guide for launching the simulation and running the mission. |

---

## 2. Coordinate Transformations & PX4 Pitfalls

### The Three Coordinate Frames

This project juggles **three different coordinate systems**, and getting them wrong is the #1 source of crashes:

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

So a Gazebo coordinate `(3.0, -16.3, 1.0)` maps to Custom `(-16.3, -3.0, 1.0)`.

**Custom (ENU) → PX4 (NED):**

PX4 uses North-East-Down internally. The `enu_to_ned()` function converts:
```
North =  Custom X
East  = −Custom Y
Down  = −Custom Z
```

### The −4 m Forward Offset

The SDF model coordinates for the first blue window (exit_wall) predict Custom X ≈ −12.1, but in the actual simulation the window sits at Custom X ≈ **−16.1**. This ~4 m offset is baked into every segment goal. If you reposition obstacles in the SDF, you must re-measure and update all segment X coordinates accordingly.

### PX4 SITL Pitfalls & How the Launch Script Solves Them

| Pitfall | What goes wrong | How `launch_sim.sh` fixes it |
|---------|----------------|----------------------------------|
| **Stale processes** | Previous `px4`, `gz`, `gzserver` processes linger and block ports or corrupt state. | `killall -9 px4 ruby gz gzserver gzclient mavsdk_server` + cleanup of `/tmp/px4*` |
| **Missing world SDF** | PX4 can't find the custom Gazebo world file. | Symlinks the SDF into `PX4-Autopilot/Tools/simulation/gz/worlds/` and sets `GZ_SIM_RESOURCE_PATH`. |
| **Spawn position mismatch** | The drone spawns at origin instead of the intended position, causing the ENU→NED offset math to be wrong. | Exports `PX4_GZ_MODEL_POSE="3.0,-16.3,1.0,0,0,0"` which must match `START_POS` in `fly_mission.py`. |
| **Origin Z assumption** | PX4's NED origin is where the drone was armed (ground level), but `START_POS` has Z=1.0 (the Gazebo floor). | `fly_mission.py` sets `origin Z = 0.0` when computing NED offsets, so altitudes are relative to the arming point, not the SDF floor. |

> **Critical rule:** If you change `PX4_GZ_MODEL_POSE` in the launch script, you **must** update `START_POS` in `fly_mission.py` using the same coordinate transform:  
> `START_POS = [Gazebo_Y, -Gazebo_X, Gazebo_Z]`

---

## 3. Mission Segments & Fine-Tuning

### How Segments Work

The obstacle course is divided into **segments** — each one is an independent RRT* planning problem. Every segment has:

```python
{
    "label":  "Human-readable name",
    "goal":   [X, Y, Z],        # Target position in Custom ENU
    "radius": 0.20,              # Drone collision sphere radius (metres)
    "bounds": [(Xmin, Xmax), (Ymin, Ymax), (Zmin, Zmax)],  # RRT sampling box
}
```

- **`goal`** — Where the drone should end up after this segment.
- **`radius`** — The collision sphere used for obstacle clearance checks. Tighter passages need smaller radii (e.g., 0.15 for windows).
- **`bounds`** — The 3D box within which RRT* randomly samples points. **This is the most important tuning parameter.**

### Current Segment Sequence (11 segments)

```
1. Lateral Align       → Lift off to window height
2. Window 1            → Fly through first blue window
3. Ascent              → Climb toward red bar height
4. Over Red Bar        → Clear the red bar at Z=5.0
5. Descent 1           → Begin dropping altitude
6. Descent 2           → Drop to Z=0.36 (near ground)
7. Under Blue Bars     → Duck under bars at Z=0.88
8. Bar Tube Intermed.  → Stay low past the bars
9. Tube Passage        → Rise and pass through tube
10. Window 2           → Fly through second blue window
11. Final Hold         → Hold position beyond the course
```

### Fine-Tuning Guide

**Why tight bounds matter:**  
RRT* samples points *uniformly* within the bounds. Large bounds waste samples in irrelevant regions, leading to slower convergence and paths that thread too close to obstacles. Always make bounds as tight as possible around the intended flight corridor.

**Example — Fixing a drone that clips the blue bars:**

The blue bars sit at Z=0.88. Suppose your "Under Blue Bars" segment has:
```python
{
    "goal":   [-8.5, -3.66, 0.5],
    "bounds": [(-12.0, -7.5), (-4.7, -2.7), (0.3, 2.0)],  # ← Z upper bound too high!
}
```
The Z bounds go up to 2.0, so RRT* might generate waypoints at Z=1.5 — above the bars. Fix by tightening the Z upper bound:
```python
{
    "goal":   [-8.5, -3.66, 0.4],
    "bounds": [(-12.0, -7.5), (-4.7, -2.7), (0.3, 0.65)],  # ← Z capped below bar height
}
```

**General tuning tips:**

1. **Big altitude changes → split into multiple segments.** Going from Z=5.0 to Z=0.4 in one segment requires huge Z bounds. Split it into "Descent 1" and "Descent 2" with progressively tighter Z ranges.
2. **Tight passages (windows) → reduce `radius` to 0.15.** This gives the planner more room to find valid paths through narrow openings.
3. **Watch B-spline overshoot.** The path smoother can push waypoints outside bounds. The code clamps them back (`clamp_path_to_bounds`), but if the overshoot is severe, RRT* falls back to the raw (unsmoothed) path.
4. **Run and observe.** Check the terminal output — if a segment keeps timing out or falling back to raw paths, its bounds likely need adjusting.

---

## 4. Running the Mission

The full step-by-step instructions are in **[build instructions.md](build%20instructions.md)**.

### 4.1 Setting Up the Conda Environment

The repository includes a `drone_env.yaml` file that captures all Python dependencies. To recreate the environment on a fresh machine:

```bash
# Create the environment from the YAML file
conda env create -f drone_env.yaml

# Activate it
conda activate drone_env
```

If the environment already exists and you want to update it to match the YAML:

```bash
conda env update -f drone_env.yaml --prune
```

> **Note:** The `--prune` flag removes any packages from the existing environment that are not listed in the YAML, keeping it in sync with the repo.

### 4.2 Quick Start

Quick summary:

```bash
# Terminal 1 — Activate environment & launch simulation
source ~/miniconda3/bin/activate
conda activate drone_env
cd path/to/Autonomous-UAV-Obstacle-Avoidance
./launch_sim.sh

# Terminal 2 — Open the Gazebo GUI to watch the drone
gz sim -g

# Terminal 3 — Run the mission
cd path/to/Autonomous-UAV-Obstacle-Avoidance
python3 fly_mission.py

# After the mission — Clean up disk space
./clean_px4.sh
```

Press `Ctrl+C` in Terminal 1 to stop the simulation when done.
