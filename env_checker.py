# pyrefly: ignore [missing-import]
import pyoctomap
import numpy as np
import threading
import time


class MapEnvironment:
    """
    Same public interface as the original static-map version
    (`is_point_occupied`, `is_sphere_free`, `is_line_free`, `debug_point`),
    so rrt_planner.py needs ZERO changes.

    What's different: instead of loading a pre-built world_map.bt once,
    this now owns a live OctoMap that grows/updates as `ingest_point_cloud`
    is called from the sensor bus (stereo depth + ground lidar). This is
    the "rolling local map" — it only needs to be locally accurate around
    the drone, not a full pre-surveyed map, which is what makes it usable
    on real hardware where you don't have a ground-truth .bt file.

    A max-range / decay policy keeps the map from growing unbounded and
    lets stale voxels (e.g. a person who has walked away) clear over time.
    """

    def __init__(self, drone_radius=0.25, resolution=0.10,
                 max_range_m=6.0, decay_s=8.0):
        print("[ENV] Initializing live rolling OctoMap "
              f"(res={resolution} m, max_range={max_range_m} m)...")

        self.tree = pyoctomap.OcTree(resolution)
        self.radius = drone_radius
        self.resolution = resolution
        self.max_range_m = max_range_m
        self.decay_s = decay_s

        self._lock = threading.RLock()
        self._last_seen = {}  # voxel key -> timestamp, for decay/clearing

        print(f"[ENV] Resolution: {self.resolution:.4f} m | Default radius: {self.radius} m")
        print("[ENV] Live map ready (empty until first sensor ingest).")

    # ── Live map ingestion ──────────────────────────────────────────

    def ingest_point_cloud(self, points_world, sensor_origin_world, stamp=None):
        """
        Fuse one stereo-depth point cloud into the rolling OctoMap.

        points_world       : Nx3 array, already transformed into the
                              world/ENU frame (see mapping.py for the
                              body->world transform using current pose).
        sensor_origin_world : [x, y, z] of the camera in world frame,
                              needed for OctoMap raycasting (marks free
                              space along the ray, not just the endpoint).
        """
        if points_world is None or len(points_world) == 0:
            return
        stamp = stamp or time.time()

        # Discard points beyond max sensor range or clearly spurious (NaN/inf)
        valid = np.all(np.isfinite(points_world), axis=1)
        pts = points_world[valid]
        if len(pts) == 0:
            return
        dists = np.linalg.norm(pts - sensor_origin_world, axis=1)
        pts = pts[dists < self.max_range_m]
        if len(pts) == 0:
            return

        with self._lock:
            origin = pyoctomap.Vector3(*[float(v) for v in sensor_origin_world])
            pc = pyoctomap.Pointcloud()
            for p in pts:
                pc.push_back(float(p[0]), float(p[1]), float(p[2]))
            # insertPointCloud rayscasts from origin to each point:
            # marks the ray as free, the endpoint as occupied.
            self.tree.insertPointCloud(pc, origin, maxrange=self.max_range_m)

            for p in pts:
                key = self._voxel_key(p)
                self._last_seen[key] = stamp

    def ingest_ground_range(self, altitude_agl, drone_pos_world):
        """
        Ground lidar gives a single downward range. We use it mainly for
        AGL/altitude control (consumed directly by fly_mission.py), but
        we also mark the ground voxel occupied so RRT* naturally treats
        "too close to floor" as a collision, matching how the static map
        used to encode the floor.
        """
        if altitude_agl is None:
            return
        ground_pt = np.array([drone_pos_world[0], drone_pos_world[1],
                               drone_pos_world[2] - altitude_agl])
        with self._lock:
            key = pyoctomap.OcTreeKey()
            node_pt = pyoctomap.Vector3(*[float(v) for v in ground_pt])
            self.tree.updateNode(node_pt, True)  # True = occupied
            self._last_seen[self._voxel_key(ground_pt)] = time.time()

    def decay_stale_voxels(self):
        """
        Call periodically (e.g. 1 Hz) from the mission loop. Clears
        voxels not re-observed within `decay_s`, so moving obstacles
        (people, the other test drone) don't leave permanent "ghost"
        occupied cells the planner can never route through again.
        """
        now = time.time()
        with self._lock:
            stale = [k for k, t in self._last_seen.items() if now - t > self.decay_s]
            for key in stale:
                pt = self._key_to_point(key)
                node_pt = pyoctomap.Vector3(*[float(v) for v in pt])
                self.tree.updateNode(node_pt, False)  # False = free
                del self._last_seen[key]

    def _voxel_key(self, p):
        r = self.resolution
        return (round(p[0] / r), round(p[1] / r), round(p[2] / r))

    def _key_to_point(self, key):
        r = self.resolution
        return np.array([key[0] * r, key[1] * r, key[2] * r])

    # ── Query interface (UNCHANGED from the static version) ─────────
    # rrt_planner.py calls these exactly as before; it has no idea the
    # underlying map is now live and updating.

    def is_point_occupied(self, point):
        try:
            with self._lock:
                node = self.tree.search(float(point[0]), float(point[1]), float(point[2]))
                if node is not None:
                    return self.tree.is_node_occupied(node)
                return False  # unknown space treated as free (typical for local rolling maps)
        except Exception:
            return False

    def is_sphere_free(self, point, radius_override=None):
        r = radius_override if radius_override is not None else self.radius
        step = self.resolution
        offsets = np.arange(-r, r + step, step)

        for dx in offsets:
            for dy in offsets:
                for dz in offsets:
                    if (dx**2 + dy**2 + dz**2) > r**2:
                        continue
                    check_pt = [point[0] + dx, point[1] + dy, point[2] + dz]
                    if self.is_point_occupied(check_pt):
                        return False
        return True

    def is_line_free(self, p1, p2, radius_override=None, verbose_on_fail=False):
        r = radius_override if radius_override is not None else self.radius
        p1 = np.array(p1, dtype=np.float64)
        p2 = np.array(p2, dtype=np.float64)
        dist = np.linalg.norm(p2 - p1)

        if dist == 0:
            return self.is_sphere_free(p1, r)

        step_dist = max(r / 2.0, self.resolution)
        steps = int(dist / step_dist) + 1

        for i in range(steps + 1):
            pt = p1 + (p2 - p1) * (i / steps)
            if not self.is_sphere_free(pt, r):
                if verbose_on_fail:
                    print(f"  [BLOCKED] at {pt} (r={r:.3f}m, step {i}/{steps})")
                return False
        return True

    def debug_point(self, point, label="POINT"):
        pt = np.array(point, dtype=np.float64)
        occ = self.is_point_occupied(pt)
        status = "OCCUPIED" if occ else "FREE"
        print(f"  [{label}] {pt} -> {status}")

    def nearest_obstacle(self, from_point, search_radius=3.0, coarse_step=None):
        """
        NEW: used by the reactive escape layer. Scans outward from
        `from_point` for the closest occupied voxel within
        `search_radius`. This is a coarse/cheap scan (not exhaustive
        OctoMap iteration) — good enough for the reactive layer, which
        only needs "where's the nearest threat" at ~10-20 Hz, not a
        precise map query.
        """
        step = coarse_step or (2 * self.resolution)
        best_pt, best_dist = None, search_radius
        offsets = np.arange(-search_radius, search_radius + step, step)
        fx, fy, fz = from_point
        with self._lock:
            for dx in offsets:
                for dy in offsets:
                    for dz in offsets:
                        d = np.sqrt(dx**2 + dy**2 + dz**2)
                        if d > search_radius or d < 1e-6:
                            continue
                        pt = [fx + dx, fy + dy, fz + dz]
                        if self.is_point_occupied(pt) and d < best_dist:
                            best_dist = d
                            best_pt = np.array(pt)
        return best_pt, best_dist