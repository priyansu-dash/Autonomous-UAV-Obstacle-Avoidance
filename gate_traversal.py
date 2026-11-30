"""
gate_traversal.py
────────────────────────────────────────────────────────────────────────
Perception-driven passage through a "gate": a window, or the gap above /
below a bar. Replaces "plan RRT* through it and hope" with an explicit
scout → cache → midline → lane → verify → pass sequence:

  1. APPROACH  Fly (via the caller's planner) to a standoff point in front
               of the gate plane.
  2. SCOUT     Sweep vertically at the standoff so the forward depth camera
               (which only sees about ±28° vertically) observes the whole
               gate region: frame, bar, floor and the free space between.
  3. CACHE     Snapshot the obstacle points in a thin slab around the gate
               plane. They are kept for the whole traversal and no longer
               depend on the rolling map's decay or the current field of view.
  4. MIDLINE   In the gate plane (Y–Z), choose the observed-FREE cell with
               the largest clearance to every cached obstacle AND to every
               unobserved cell: the middle of the opening (window centre,
               halfway between the bar and the floor). Position noise is
               absorbed by that clearance margin.
  5. LANE      Lock Y and Z to the midline. The lane half-width is the
               clearance minus the drone radius; progress along X is
               allowed only while the drone is inside the lane.
  6. VERIFY    Once aligned, check the live depth cloud: no obstacle points
               inside the lane corridor between the drone and the plane
               (the gate's edges must be OUTSIDE the corridor). Otherwise
               re-scout.
  7. PASS      Advance along X in small steps through the plane to the exit
               point, re-centring whenever the drone drifts out of the lane.

Gate definitions only give the plane's X, which side to prefer (a coarse
Y/Z search window) and standoff/exit distances. The actual opening is
measured from sensor data, not hard-coded.
"""

import asyncio
import math
import os
import time
import numpy as np
from scipy import ndimage


class WindowFinder:
    """
    Detects the opening of a gate from ONE live depth frame.

    Cue: a ray that reaches a surface BEHIND the gate plane must have gone
    through the opening. Intersecting those rays with the plane paints the
    opening in (Y, Z); pinhole geometry with measured depth, so the gap's
    real width/height come out in metres (w = Δpixels · Z / f, done here in
    3D directly).

    If the painted region touches the edge of the camera's field of view,
    the opening continues beyond what is visible — e.g. frame seen on the
    left, region cut off by the right image edge ⇒ "gap continues RIGHT".
    The caller then moves that way (region of interest), and only trusts
    the size once the whole opening is inside the image.
    """
    HFOV = 1.274                                     # oakd_lite.xacro depth camera
    VFOV = 2 * math.atan(math.tan(HFOV / 2) * 480 / 640)
    PITCH_DOWN = math.radians(15.0)                  # = CAM_PITCH_DOWN_DEG
    EDGE_MARGIN = math.radians(3.0)
    CAM_OFFSET = np.array([0.13, 0.0, 0.02])         # camera vs base_link
    BEHIND_M = 0.4                                   # "behind the plane" threshold
    CELL = 0.05
    MIN_HITS = 40

    def measure(self, cloud, drone_pos, gate, context=0.6):
        if cloud is None or len(cloud) == 0 or drone_pos is None:
            return None
        c = np.asarray(drone_pos, float) + self.CAM_OFFSET
        px = gate.plane_x
        if c[0] > px - 0.2:
            return None
        q = cloud[cloud[:, 0] > px + self.BEHIND_M]
        if len(q) < self.MIN_HITS:
            return None
        t = (px - c[0]) / (q[:, 0] - c[0])
        hits = c + t[:, None] * (q - c)                     # ray ∩ gate plane
        (ylo, yhi), (zlo, zhi) = gate.y_range, gate.z_range
        m = (hits[:, 1] > ylo - context) & (hits[:, 1] < yhi + context) & \
            (hits[:, 2] > zlo - context) & (hits[:, 2] < zhi + context)
        hits = hits[m]
        if len(hits) < self.MIN_HITS:
            return None

        # Rasterise and keep the connected blob nearest the expected centre
        # (rejects rays that slip over/around the wall).
        y0, z0 = ylo - context, zlo - context
        iy = ((hits[:, 1] - y0) / self.CELL).astype(int)
        iz = ((hits[:, 2] - z0) / self.CELL).astype(int)
        grid = np.zeros((iy.max() + 1, iz.max() + 1), bool)
        grid[iy, iz] = True
        # pad first: erosion at the array border would eat the top/right rows
        grid = ndimage.binary_closing(np.pad(grid, 3), iterations=2)[3:-3, 3:-3] | grid
        # Wall cells BLOCK the blob. The exit wall is open air below its
        # boards and the window's bottom board is only ~0.15 m thick: closing
        # bridged it, the window blob merged with the open space under the
        # wall and its bottom edge always looked "cut" (log 17:27).
        wall_pts = cloud[np.abs(cloud[:, 0] - px) < 0.2]
        if len(wall_pts):
            wy = ((wall_pts[:, 1] - y0) / self.CELL).astype(int)
            wz = ((wall_pts[:, 2] - z0) / self.CELL).astype(int)
            ok = (wy >= 0) & (wy < grid.shape[0]) & (wz >= 0) & (wz < grid.shape[1])
            wall = np.zeros_like(grid)
            wall[wy[ok], wz[ok]] = True
            wall = ndimage.binary_dilation(wall, iterations=1)
            grid &= ~wall
        lab, n = ndimage.label(grid)
        if n == 0:
            return None
        hint = np.array([(ylo + yhi) / 2, (zlo + zhi) / 2])
        best, best_score = None, -1e9
        for k in range(1, n + 1):
            cells = np.argwhere(lab == k)
            if len(cells) < 10:
                continue
            cen = cells.mean(0) * self.CELL + [y0, z0]
            score = len(cells) * self.CELL ** 2 - 0.5 * np.linalg.norm(cen - hint)
            if score > best_score:
                best, best_score = k, score
        if best is None:
            return None
        sel = (lab[iy, iz] == best)
        hy, hz = hits[sel, 1], hits[sel, 2]
        if len(hy) < self.MIN_HITS:
            return None
        y_a, y_b = np.percentile(hy, [2, 98])
        z_a, z_b = np.percentile(hz, [2, 98])

        # Structure edges: rays through the LOWER part of a window go to a
        # floor beyond depth range and return nothing, so the hit blob stops
        # short of the real frame. The frame itself is visible though: snap
        # each side to the nearest wall point just beyond the blob.
        wall = cloud[np.abs(cloud[:, 0] - px) < 0.2]
        snapped = set()
        if len(wall):
            wy, wz = wall[:, 1], wall[:, 2]
            in_y = (wy > y_a + 0.08) & (wy < y_b - 0.08)
            in_z = (wz > z_a + 0.08) & (wz < z_b - 0.08)
            reach = 0.6
            below = wz[in_y & (wz < z_a + 0.05) & (wz > z_a - reach)]
            above = wz[in_y & (wz > z_b - 0.05) & (wz < z_b + reach)]
            right = wy[in_z & (wy < y_a + 0.05) & (wy > y_a - reach)]
            left = wy[in_z & (wy > y_b - 0.05) & (wy < y_b + reach)]
            if len(below) >= 5: z_a = float(np.percentile(below, 95)); snapped.add("down")
            if len(above) >= 5: z_b = float(np.percentile(above, 5)); snapped.add("up")
            if len(right) >= 5: y_a = float(np.percentile(right, 95)); snapped.add("right")
            if len(left) >= 5: y_b = float(np.percentile(left, 5)); snapped.add("left")

        # Field-of-view edge test, in camera angles.
        dx = px - c[0]
        az = np.arctan2(hy - c[1], dx)                       # + = left
        el = np.arctan2(hz - c[2], dx) + self.PITCH_DOWN     # camera-frame elevation
        h2, v2, e = self.HFOV / 2, self.VFOV / 2, self.EDGE_MARGIN
        extend = set()
        if az.max() > h2 - e:  extend.add("left")
        if az.min() < -h2 + e: extend.add("right")
        if el.max() > v2 - e:  extend.add("up")
        if el.min() < -v2 + e: extend.add("down")
        # An edge sitting on the search-window clip is the clip, not the gap's
        # frame (e.g. open air under/beside the wall) — not a real edge.
        clip = 1.5 * self.CELL
        if y_b > yhi + context - clip: extend.add("left")
        if y_a < ylo - context + clip: extend.add("right")
        if z_b > zhi + context - clip: extend.add("up")
        if z_a < zlo - context + clip: extend.add("down")
        extend -= snapped                # frame seen ⇒ that edge is real
        return {"cy": float((y_a + y_b) / 2), "cz": float((z_a + z_b) / 2),
                "w": float(y_b - y_a), "h": float(z_b - z_a),
                "y_lo": float(y_a), "y_hi": float(y_b), "z_lo": float(z_a), "z_hi": float(z_b),
                "extend": extend, "n": int(sel.sum())}


class GapEstimator:
    """
    Static-landmark Kalman filter on the gap's four edges (Falanga et al.,
    ICRA 2017, Sec. IV-A in spirit): the gap is fixed in the odometry frame,
    so each edge is a constant state with a little process noise (absorbs
    EKF drift). Measurement noise grows QUADRATICALLY with distance to the
    gap, so close-range views dominate. A Mahalanobis gate rejects detections
    that jump (open air under the wall, the neighbouring window, ...).

    Edges cut by the image border are not measured — the pitched camera
    can't always see the whole window, so the box is assembled per edge.
    """
    SIDES = {"y_lo": "right", "y_hi": "left", "z_lo": "down", "z_hi": "up"}
    SIGMA0 = 0.03          # edge noise (m) at D0
    D0 = 1.0
    Q = 0.0001             # process noise per update (m^2)
    RESET_AFTER = 6        # consecutive rejections ⇒ the edge was initialised wrong
    GATE_K = 3.0           # reject innovations beyond K sigma ...
    GATE_FLOOR = 0.12      # ... but never tighter than this (m)

    def __init__(self):
        self.mu, self.var, self.n, self.streak = {}, {}, {}, {}
        self.rejected = 0

    def update(self, m, dist):
        r = (self.SIGMA0 * (1.0 + (max(dist, 0.3) / self.D0) ** 2)) ** 2
        for key, side in self.SIDES.items():
            if side in m["extend"]:
                continue
            z = m[key]
            if key not in self.mu or self.streak.get(key, 0) >= self.RESET_AFTER:
                self.mu[key], self.var[key], self.n[key], self.streak[key] = z, r, 1, 0
                continue
            P = self.var[key] + self.Q
            S = P + r
            if abs(z - self.mu[key]) > max(self.GATE_K * math.sqrt(S), self.GATE_FLOOR):
                self.rejected += 1
                self.streak[key] = self.streak.get(key, 0) + 1
                self.var[key] = P
                continue
            self.streak[key] = 0
            K = P / S
            self.mu[key] += K * (z - self.mu[key])
            self.var[key] = (1 - K) * P
            self.n[key] += 1

    def complete(self, min_n=1):
        if len(self.mu) < 4:
            return False
        if self.mu["y_hi"] - self.mu["y_lo"] < 0.1 or self.mu["z_hi"] - self.mu["z_lo"] < 0.1:
            # inconsistent box (an edge latched on garbage): drop the worst-supported edge
            k = min(self.n, key=self.n.get)
            for d in (self.mu, self.var, self.n, self.streak):
                d.pop(k, None)
            return False
        return min(self.n.values()) >= min_n

    def sigma(self):
        return math.sqrt(max(self.var.values())) if self.var else float("inf")

    OPPOSITE = {"y_lo": ("y_hi", 0), "y_hi": ("y_lo", 0), "z_lo": ("z_hi", 1), "z_hi": ("z_lo", 1)}

    def fill_from_size(self, size, min_n=3):
        """Exactly one edge never measured but its opposite is solid: place
        it at opposite ∓ known size. Returns the filled key or None."""
        missing = [k for k in self.SIDES if k not in self.mu]
        if size is None or len(missing) != 1:
            return None
        k = missing[0]
        opp, axis = self.OPPOSITE[k]
        if self.n.get(opp, 0) < min_n:
            return None
        sign = -1 if k in ("y_lo", "z_lo") else 1
        self.mu[k] = self.mu[opp] + sign * size[axis]
        self.var[k] = self.var[opp] + 0.05 ** 2     # prior size uncertainty
        self.n[k] = min_n
        self.streak[k] = 0
        return k

    def box(self):
        e = self.mu
        return ((e["y_lo"] + e["y_hi"]) / 2, (e["z_lo"] + e["z_hi"]) / 2,
                e["y_hi"] - e["y_lo"], e["z_hi"] - e["z_lo"])


class Gate:
    def __init__(self, label, plane_x, y_range, z_range,
                 standoff=1.2, exit_dist=0.9, scout_z=None, kind="bar",
                 detect_context=None, task=None, beam_z=None, beam_r=0.044,
                 size=None, extra_bars=None, landmarks=None, post_half=None, course_y=None,
                 pass_y=None):
        self.label = label
        self.size = size                  # known opening (w, h) in m, for windows (prior)
        # Further bars of the SAME height/task right after this one, by
        # nominal (course) X. They are passed in the same stage on one lane.
        self.extra_bars = list(extra_bars or [])
        # Extra horizontal bars FURTHER AHEAD usable as X references while
        # flying this stage: [(course_x, z, radius), ...].
        self.landmarks = list(landmarks or [])
        # Lateral references (course layout): bars hang between two vertical
        # posts at Y = course_y ± post_half; a window's centre is course_y;
        # a column (kind="column") stands at course_y and is passed at pass_y.
        self.post_half = post_half
        self.course_y = course_y
        self.pass_y = pass_y
        self.task = task                  # beams: "over" | "under" (see BEAM_TASKS)
        self.beam_z = beam_z              # expected beam height (search prior only)
        self.beam_r = beam_r
        self.kind = kind                  # "window" (closed frame) | "bar" (open sideways)
        # Detector context outside the search window. Windows: tight, so rays
        # through the open air under / beside the wall never join the blob.
        self.detect_context = detect_context if detect_context is not None else \
            (0.2 if kind == "window" else 0.6)
        self.nominal_x = plane_x         # from the course layout
        self.plane_x = plane_x           # refined by perception while scouting
        self.structure_seen = None
        self.y_range = y_range            # coarse search window in the gate plane
        self.z_range = z_range
        self.standoff = standoff          # metres before the plane (approach from -X)
        self.exit_dist = exit_dist        # metres past the plane
        # Heights to sweep while scouting; default spans the search window.
        lo, hi = z_range
        self.scout_z = scout_z or list(np.linspace(hi, lo, max(2, int((hi - lo) / 0.4) + 1)))

    @property
    def standoff_x(self):
        return self.plane_x - self.standoff

    @property
    def span(self):
        """Course distance from the first to the last bar of this stage."""
        return (self.extra_bars[-1] - self.nominal_x) if self.extra_bars else 0.0

    @property
    def exit_x(self):
        return self.plane_x + self.span + self.exit_dist

    def hint_center(self):
        return np.array([self.standoff_x,
                         0.5 * (self.y_range[0] + self.y_range[1]),
                         0.5 * (self.z_range[0] + self.z_range[1])])


class GateTraverser:
    SLAB_HALF_X = 0.30       # obstacle points within ±this of the plane belong to the gate
    GRID = 0.05              # Y–Z grid for the midline search (m)
    CONTEXT = 0.6            # how far outside the search window obstacles still count (m)
    SAFETY_MARGIN = 0.08     # extra clearance beyond the drone radius (m)
    STEP_X = 0.25            # pass step along X (m)
    STEP_X_NEAR = 0.12       # slower steps within NEAR_PLANE_X of the plane (m)
    NEAR_PLANE_X = 0.6
    ALIGN_TOL = 0.10         # Y/Z alignment tolerance before verify/pass (m)
    DISPLACED_OFF = 0.55     # off-lane by more than this during pass ⇒ knocked off (collision)
    PLANE_SEARCH_X = 0.6     # search ± this around the nominal plane for the structure
    MIN_STRUCT_PTS = 15

    def __init__(self, env, live_pose, bridge, send_setpoint, radius=0.25, viz=None, hcal=None,
                 shift_x=None, agl_fn=None, shift_y=None, rotate_yaw=None):
        self.rotate_yaw = rotate_yaw         # fn(dθ): rotate the mission frame (heading fix)
        self.shift_y = shift_y               # fn(err): mission-frame Y was too high by err
        self.shift_x = shift_x               # fn(err): mission-frame X was too high by err
        self.agl_fn = agl_fn                 # fn() -> true base_link Z from the lidar, or None
        self.hcal = hcal                     # async fn(label): lidar height calibration
        self.env = env
        self.live_pose = live_pose
        self.bridge = bridge                 # mapping.MapUpdateBridge (latest world cloud)
        self._send_raw = send_setpoint       # async fn(pos_enu)
        self.last_target = None
        self.radius = radius
        self.viz = viz
        self.cache = None                    # cached gate obstacle points (Nx3)
        self.last_pass = None                # {"gate", "y", "z", "half"} of the last passed gate
        self.finder = WindowFinder()
        self.k_hint = None                   # (height, EKF scale k) learned on the last servo / bar pass

    def live_plane_x(self, gate):
        """Wall plane X from the CURRENT depth frame (drone-relative, so it
        absorbs odometry drift). Smoothed into gate.plane_x."""
        cloud = getattr(self.bridge, "last_cloud_world", None)
        if cloud is None or len(cloud) == 0:
            return
        (ylo, yhi), (zlo, zhi) = gate.y_range, gate.z_range
        m = (np.abs(cloud[:, 0] - gate.nominal_x) < 0.7) & \
            (cloud[:, 1] > ylo - 0.4) & (cloud[:, 1] < yhi + 0.4) & \
            (cloud[:, 2] > zlo - 0.4) & (cloud[:, 2] < zhi + 0.4)
        if m.sum() < 30:
            return
        xs = cloud[m, 0]
        x_front = float(np.percentile(xs, 10)) + 0.055     # front face → board centre
        gate.plane_x = x_front if gate.structure_seen is None else 0.8 * gate.plane_x + 0.2 * x_front
        gate.structure_seen = True

    def see_gate(self, gate):
        """Live detection, used by the mission to hand over to this stage."""
        if gate.kind == "window":
            self.live_plane_x(gate)
        return self.finder.measure(getattr(self.bridge, "last_cloud_world", None),
                                   self._pos(), gate, context=gate.detect_context)

    def plausible(self, gate, m):
        """Reject detections that cannot be this gap: cut on BOTH opposite
        sides (wider than the view ⇒ open space, not a window) or bigger than
        the search window allows."""
        if gate.kind != "window":
            return True, ""
        ex = m["extend"]
        if {"left", "right"} <= ex or {"up", "down"} <= ex:
            return False, f"cut on both sides {sorted(ex)}"
        c = gate.detect_context
        if m["w"] > gate.y_range[1] - gate.y_range[0] + 2 * c + 0.05 or \
                m["h"] > gate.z_range[1] - gate.z_range[0] + 2 * c + 0.05:
            return False, f"too large ({m['w']:.2f}x{m['h']:.2f})"
        return True, ""

    def view_z(self, z_c, dist):
        """Active vision: height that puts a point at z_c on the pitched
        camera's optical axis from `dist` metres away."""
        return z_c + dist * math.tan(self.finder.PITCH_DOWN)

    # ── viewpoint geometry ──────────────────────────────────────────
    VIEW_MARGIN_RAD = math.radians(4.0)   # keep every edge this far inside the image
    VIEW_PAD_M = 0.15                     # frame thickness / box uncertainty around the window

    def _view_angles(self):
        """(tan of max elevation ABOVE horizontal, tan of max depression
        BELOW horizontal) that the pitched camera sees, with margin."""
        f = self.finder
        up = f.VFOV / 2 - f.PITCH_DOWN - self.VIEW_MARGIN_RAD
        dn = f.VFOV / 2 + f.PITCH_DOWN - self.VIEW_MARGIN_RAD
        return math.tan(up), math.tan(dn)

    def view_distance(self, z_lo, z_hi):
        """Smallest camera→plane distance at which the whole [z_lo, z_hi]
        span (+pad) fits in the vertical FOV, plus a little slack."""
        tu, td = self._view_angles()
        h = (z_hi - z_lo) + 2 * self.VIEW_PAD_M
        return h / (tu + td) + 0.25

    def viewpoint(self, gate, z_lo, z_hi, y_c, dist=None):
        """Drone position (base_link) from which the window box is fully in
        view. The pitched camera sees far more below than above horizontal,
        so the drone has to sit ABOVE the window centre:
            z_cam ≥ z_hi + pad - d·tan(up)    (top edge inside the image)
            z_cam ≤ z_lo - pad + d·tan(dn)    (bottom edge inside the image)
        Take the middle of that interval."""
        f = self.finder
        if dist is None:
            dist = max(gate.standoff, self.view_distance(z_lo, z_hi))
        d_cam = dist - f.CAM_OFFSET[0]
        tu, td = self._view_angles()
        lo = z_hi + self.VIEW_PAD_M - d_cam * tu
        hi = z_lo - self.VIEW_PAD_M + d_cam * td
        z_cam = 0.5 * (lo + hi) if hi >= lo else lo       # infeasible ⇒ favour the top edge
        return np.array([gate.plane_x - dist, y_c, z_cam - f.CAM_OFFSET[2]]), dist

    # ── low-level helpers ───────────────────────────────────────────
    async def send(self, target):
        self.last_target = np.asarray(target, dtype=float).copy()
        await self._send_raw(self.last_target)

    def _pos(self):
        p, _ = self.live_pose.get_pose()
        return None if p is None else np.array(p)

    def _speed(self):
        f = getattr(self.live_pose, "speed", None)
        return f() if f is not None else 0.0

    async def _goto(self, target, tol=0.15, timeout=8.0, hz=10.0):
        """Stream a fixed setpoint until reached (or timeout)."""
        t0 = time.time()
        target = np.asarray(target, dtype=float)
        while time.time() - t0 < timeout:
            await self.send(target)
            p = self._pos()
            if p is not None and np.linalg.norm(p - target) < tol and self._speed() < 0.15:
                return True       # close AND settled (no fly-through "arrivals")
            await asyncio.sleep(1.0 / hz)
        return False

    async def _hold(self, target, seconds, hz=10.0):
        t0 = time.time()
        while time.time() - t0 < seconds:
            await self.send(np.asarray(target, dtype=float))
            await asyncio.sleep(1.0 / hz)

    # ── 2–3. scout + cache ──────────────────────────────────────────
    async def scout(self, gate, y):
        print(f"  [GATE] scouting {gate.label}: sweeping z {['%.2f' % z for z in gate.scout_z]}")
        for z in gate.scout_z:
            target = np.array([gate.standoff_x, y, z])
            await self._goto(target, tol=0.2, timeout=6.0)
            await self._hold(target, 0.8)          # let several depth frames integrate
        self._refine_plane_x(gate)
        self.cache = self._slab_points(gate)
        print(f"  [GATE] cached {len(self.cache)} obstacle points at the gate plane")

    def _refine_plane_x(self, gate):
        """Perception cross-check of the position-based stage: look for the
        expected structure near the nominal plane. If found, snap plane_x to
        where the camera actually sees it (absorbs EKF X drift); if nothing is
        there, warn — the stage estimate may be wrong."""
        pts = self.env.occupied_points()
        (ylo, yhi), (zlo, zhi), c = gate.y_range, gate.z_range, self.CONTEXT
        if len(pts):
            m = (np.abs(pts[:, 0] - gate.nominal_x) <= self.PLANE_SEARCH_X) & \
                (pts[:, 1] >= ylo - c) & (pts[:, 1] <= yhi + c) & \
                (pts[:, 2] >= zlo - c) & (pts[:, 2] <= zhi + c)
            near = pts[m]
        else:
            near = pts
        if len(near) < self.MIN_STRUCT_PTS:
            gate.structure_seen = False
            gate.plane_x = gate.nominal_x
            print(f"  [GATE] ⚠ expected structure NOT seen near X={gate.nominal_x:.2f} "
                  f"({len(near)} pts) — stage/position may be off")
            return
        gate.structure_seen = True
        measured = float(np.median(near[:, 0]))
        gate.plane_x = measured
        print(f"  [GATE] structure seen: plane X nominal {gate.nominal_x:.2f} → measured "
              f"{measured:.2f} (Δ={measured - gate.nominal_x:+.2f} m, {len(near)} pts)")

    def _slab_points(self, gate):
        pts = self.env.occupied_points()
        if len(pts) == 0:
            return pts
        (ylo, yhi), (zlo, zhi), c = gate.y_range, gate.z_range, self.CONTEXT
        m = (np.abs(pts[:, 0] - gate.plane_x) <= self.SLAB_HALF_X) & \
            (pts[:, 1] >= ylo - c) & (pts[:, 1] <= yhi + c) & \
            (pts[:, 2] >= zlo - c) & (pts[:, 2] <= zhi + c)
        return pts[m]

    # ── 4. midline ──────────────────────────────────────────────────
    def find_midline(self, gate):
        """Return (y, z, clearance) of the most open observed-free point in
        the gate plane, or None. Unobserved cells count as obstacles, so
        the drone never commits to a gap it has not actually seen."""
        (ylo, yhi), (zlo, zhi), c, g = gate.y_range, gate.z_range, self.CONTEXT, self.GRID
        ys = np.arange(ylo - c, yhi + c + 1e-9, g)
        zs = np.arange(zlo - c, zhi + c + 1e-9, g)
        Y, Z = np.meshgrid(ys, zs, indexing="ij")

        # Observed state of every grid cell in the plane (sampled at plane_x).
        known_free = np.zeros(Y.shape, dtype=bool)
        for i in range(len(ys)):
            for j in range(len(zs)):
                p = np.array([gate.plane_x, ys[i], zs[j]])
                node = self.env.tree.search(p)
                known_free[i, j] = node is not None and not self.env.tree.isNodeOccupied(node)

        blockers = [np.stack([Y[~known_free], Z[~known_free]], axis=1)]
        if self.cache is not None and len(self.cache):
            blockers.append(self.cache[:, 1:3])
        B = np.concatenate(blockers, axis=0)
        if len(B) == 0:
            return None

        in_win = (Y >= ylo) & (Y <= yhi) & (Z >= zlo) & (Z <= zhi) & known_free
        cand = np.stack([Y[in_win], Z[in_win]], axis=1)
        if len(cand) == 0:
            return None
        # clearance = distance to the nearest blocker (chunked to bound memory)
        clear = np.empty(len(cand))
        for k in range(0, len(cand), 512):
            d = np.linalg.norm(cand[k:k + 512, None, :] - B[None, :, :], axis=2)
            clear[k:k + 512] = d.min(axis=1)
        # Tie-break toward the search-window centre (e.g. along a long bar
        # every Y has equal clearance): small penalty per metre off-centre.
        centre = np.array([(ylo + yhi) / 2, (zlo + zhi) / 2])
        score = clear - 0.03 * np.linalg.norm(cand - centre, axis=1)
        best = int(np.argmax(score))
        return float(cand[best, 0]), float(cand[best, 1]), float(clear[best])


    # ── visual alignment (window detector) ──────────────────────────
    async def _settle(self, target, tol=0.12, timeout=10.0, hold=0.8):
        """Fly straight to `target` (slew-limited ⇒ straight line), then hover
        `hold` s so the depth frames are taken from a still camera."""
        ok = await self._goto(target, tol=tol, timeout=timeout)
        await self._hold(target, hold)
        return ok

    def _dump_frame(self, gate, p):
        dump = os.environ.get("GATE_DUMP_DIR")
        now = time.time()
        if dump and now - getattr(self, "_last_dump", 0) > 0.5:
            self._last_dump = now
            cl = getattr(self.bridge, "last_cloud_world", None)
            if cl is not None:
                np.savez_compressed(f"{dump}/{gate.label[:8].replace(' ', '_')}_{now:.1f}.npz",
                                    cloud=cl, pos=p, plane_x=gate.plane_x)

    async def visual_align(self, gate, max_views=6, observe_s=3.0):
        """
        Window detection as an explicit DETECT → DECIDE → MOVE cycle. The
        drone is never moved while it is measuring, and never re-planned
        while it is moving:

          1. VIEW     Compute (geometrically) the viewpoint from which the
                      whole expected window fits in the pitched camera's FOV
                      (drone ABOVE the window centre, ~1.8 m back) and fly
                      there in a straight line; hover until settled.
          2. OBSERVE  Hover for `observe_s` and feed every plausible
                      detection into the GapEstimator (edge-wise KF).
          3. DECIDE   • all 4 edges converged → COMMIT the box.
                      • an edge is cut by the image border → compute the
                        viewpoint for the box seen so far, shifted toward the
                        cut side (up/down/left/right), or back off if cut on
                        both opposite sides → go to 1.
                      • nothing seen → back off 0.3 m and retry.
          4. COMMIT   Return the window centre; the caller descends onto it
                      at the standoff and passes straight along X.
        Returns (y, z, half_open, sigma) or None.
        """
        need = 2 * (self.radius + self.SAFETY_MARGIN)
        (ylo, yhi), (zlo, zhi) = gate.y_range, gate.z_range
        box = {"y_lo": ylo, "y_hi": yhi, "z_lo": zlo, "z_hi": zhi}   # prior = search window
        y_c = 0.5 * (ylo + yhi)
        target, dist = self.viewpoint(gate, zlo, zhi, y_c)
        est = GapEstimator()
        shift = 0.25
        for view in range(1, max_views + 1):
            target[2] = float(np.clip(target[2], 0.6, 5.2))
            print(f"  [VIS] view {view}: X={target[0]:.2f} Y={target[1]:.2f} Z={target[2]:.2f} "
                  f"({dist:.2f} m from plane)")
            await self._settle(target)

            # ── OBSERVE (hovering) ───────────────────────────────────
            cut, seen, why = set(), 0, ""
            t0 = time.time()
            while time.time() - t0 < observe_s:
                await self.send(target)
                p = self._pos()
                if p is not None:
                    self._dump_frame(gate, p)
                    m = self.see_gate(gate)
                    if m is not None:
                        ok, why = self.plausible(gate, m)
                        if ok:
                            est.update(m, gate.plane_x - p[0])
                            cut |= m["extend"]
                            seen += 1
                        elif "both sides" in why:
                            cut |= m["extend"]
                await asyncio.sleep(0.2)
            edges = sorted(est.mu)
            print(f"  [VIS]   {seen} detections, edges {edges}, cut {sorted(cut) or '-'}"
                  f"{', ' + why if why and not seen else ''}")

            # ── DECIDE ───────────────────────────────────────────────
            if view >= 2:
                k = est.fill_from_size(gate.size)
                if k:
                    print(f"  [VIS]   edge {k} never seen — placed from the known window "
                          f"size {gate.size} at {est.mu[k]:.2f}")
            if est.complete(min_n=3) and est.sigma() < 0.08:
                cy, cz, w, h = est.box()
                print(f"  [VIS] ✓ window {w:.2f} x {h:.2f} m at Y={cy:.2f} Z={cz:.2f} "
                      f"(σ={est.sigma():.3f}, need {need:.2f})")
                if w >= need and h >= need:
                    return cy, cz, min(w, h) / 2, est.sigma()
                print("  [VIS] opening too small for the drone — rejecting")
                return None

            box.update({k: v for k, v in est.mu.items()})
            if {"left", "right"} <= cut or {"up", "down"} <= cut:
                dist += 0.3                                  # wider than the view: back off
            elif seen == 0:
                dist += 0.3
            target, dist = self.viewpoint(gate, box["z_lo"], box["z_hi"],
                                          0.5 * (box["y_lo"] + box["y_hi"]),
                                          dist=min(dist, gate.standoff + 1.5))
            # Nudge toward any side still cut (the edge lies beyond the image).
            if "up" in cut:    target[2] += shift
            if "down" in cut:  target[2] -= shift
            if "left" in cut:  target[1] += shift
            if "right" in cut: target[1] -= shift
            target[1] = float(np.clip(target[1], ylo - 0.8, yhi + 0.8))
        print(f"  [VIS] no converged window after {max_views} views (edges {sorted(est.mu)})")
        return None

    # ── beams: detect the bar, then map it to its task ──────────────
    # Task table: which side of a beam to pass, keyed by the beam's task tag
    # (set per gate from the course rules; colour classification can fill
    # it in later from the RGB stream).
    # Airframe vertical extent relative to base_link (x500): the landing gear
    # reaches 0.23 m BELOW (base sits at Z=0.25 on a 0.022 floor), the props
    # ~0.10 m ABOVE. Passing under a bar must centre the BODY, not base_link:
    # base at "midway floor↔bar" (0.39) left 0.14 m under the legs.
    BODY_BELOW = 0.23
    BODY_ABOVE = 0.10
    FLOOR_Z = 0.022
    BEAM_TASKS = {
        "over":  lambda zb, rb, floor, r: zb + rb + 0.23 + 0.30,           # legs 0.30 m above the bar
        "under": lambda zb, rb, floor, r: 0.5 * ((floor + 0.23) + (zb - rb - 0.10)),
    }

    YBIN = 0.05
    VERT_MIN_ZEXT = 0.25     # a slice spanning this much Z is a vertical structure

    def _vertical_bins(self, pts):
        """Y-slices (5 cm) whose points span ≥ VERT_MIN_ZEXT in Z: posts and
        columns. A horizontal bar (or the 45° diagonal) spans only a few cm
        of Z within one slice, so it is never flagged."""
        if len(pts) == 0:
            return np.zeros(0, int), {}
        idx = np.floor(pts[:, 1] / self.YBIN).astype(int)
        vert = {}
        for b in np.unique(idx):
            z = pts[idx == b, 2]
            if len(z) >= 6 and np.percentile(z, 95) - np.percentile(z, 5) >= self.VERT_MIN_ZEXT:
                vert[int(b)] = True
        return idx, vert

    def measure_posts(self, x_center, x_win=0.5, avoid_z=None, y_center=0.0, y_half=2.5):
        """Vertical structures (posts / columns) near X=x_center in the live
        frame → list of (y, x_front, n) per cluster, nearest Y first."""
        cloud = getattr(self.bridge, "last_cloud_world", None)
        if cloud is None or len(cloud) == 0:
            return []
        m = (np.abs(cloud[:, 0] - x_center) < x_win) & (cloud[:, 2] > 0.15) & \
            (np.abs(cloud[:, 1] - y_center) < y_half)
        if avoid_z is not None:
            m &= np.abs(cloud[:, 2] - avoid_z) > 0.12          # leave the bar out
        pts = cloud[m]
        idx, vert = self._vertical_bins(pts)
        if not vert:
            return []
        out, run = [], []
        for b in sorted(vert) + [None]:
            if run and (b is None or b != run[-1] + 1):
                sel = np.isin(idx, run)
                c = pts[sel]
                out.append((float(np.median(c[:, 1])), float(np.percentile(c[:, 0], 10)), int(sel.sum())))
                run = []
            if b is not None:
                run.append(b)
        return out

    def post_centre(self, x_center, half, avoid_z=None, y_pred=0.0):
        """Course-centre Y (in the current frame) from the post pair of a bar
        at X≈x_center with posts at ±half. Two posts ≈2·half apart → their
        midpoint; one post near a predicted side → that post ∓ half."""
        posts = self.measure_posts(x_center, avoid_z=avoid_z, y_center=y_pred, y_half=half + 0.8)
        if not posts:
            return None
        ys = sorted(p[0] for p in posts)
        best = None
        for i in range(len(ys)):
            for j in range(i + 1, len(ys)):
                d = ys[j] - ys[i]
                if abs(d - 2 * half) < 0.25:
                    c = 0.5 * (ys[i] + ys[j])
                    if best is None or abs(c - y_pred) < abs(best - y_pred):
                        best = c
        if best is not None:
            return best, 2
        # Single post: decide WHICH post from the bar it carries. The bar
        # runs from the post toward the course centre, so bar points on the
        # post's −Y side ⇒ LEFT post (centre = y − half), +Y side ⇒ RIGHT.
        # Works for any drift (13_xx run: frame off 1.0–1.2 m, the left post
        # sat in the lane at frame Y 0.45 and was taken for an obstacle).
        if avoid_z is not None:
            for y in ys:
                side = self._bar_side(x_center, y, avoid_z)
                if side is not None:
                    return (y - half if side < 0 else y + half), 1
        for y in ys:                                   # no bar seen: nearest prediction
            for c in (y - half, y + half):
                if abs(c - y_pred) < 0.35:
                    return c, 1
        return None

    def _bar_side(self, x_center, y_post, bar_z, reach=0.8):
        """−1 / +1: side of the post (in Y) the horizontal bar at bar_z
        extends to, or None if not clear-cut."""
        cloud = getattr(self.bridge, "last_cloud_world", None)
        if cloud is None or len(cloud) == 0:
            return None
        m = (np.abs(cloud[:, 0] - x_center) < 0.5) & (np.abs(cloud[:, 2] - bar_z) < 0.08) & \
            (np.abs(cloud[:, 1] - y_post) < reach) & (np.abs(cloud[:, 1] - y_post) > 0.08)
        dy = cloud[m, 1] - y_post
        neg, pos = int((dy < 0).sum()), int((dy > 0).sum())
        if max(neg, pos) < 15 or min(neg, pos) > 0.15 * max(neg, pos):
            return None
        return -1 if neg > pos else 1

    def anchor_y(self, label, measured, course):
        """Shift the mission frame so `measured` (frame Y of a known course
        feature) lands on `course`. Returns the applied error."""
        err = float(measured - course)
        if self.shift_y is None or abs(err) < self.ANCHOR_MIN_M:
            return 0.0
        err = float(np.clip(err, -1.5, 1.5))
        self.shift_y(err)
        print(f"  [ANCHOR-Y] {label}: measured Y {measured:.2f} vs course {course:.2f} → "
              f"frame Y corrected by {-err:+.2f} m")
        return err

    async def lateral_fix(self, gate, frames=4):
        """Average the post-pair centre over a few live frames and anchor Y."""
        if gate.post_half is None:
            return 0.0
        cs, kinds = [], []
        seq = getattr(self.bridge, "cloud_seq", 0)
        t0 = time.time()
        while len(cs) < frames and time.time() - t0 < 3.0:
            if getattr(self.bridge, "cloud_seq", 0) != seq:
                seq = self.bridge.cloud_seq
                r = self.post_centre(gate.plane_x, gate.post_half, avoid_z=gate.beam_z,
                                     y_pred=gate.course_y or 0.0)
                if r is not None:
                    cs.append(r[0])
                    kinds.append(r[1])
            if self.last_target is not None:
                await self.send(self.last_target)
            await asyncio.sleep(0.1)
        if len(cs) < 2 or np.ptp(cs) > 0.25:
            print(f"  [ANCHOR-Y] {gate.label}: course centre not measured consistently "
                  f"({len(cs)} frames) — Y not anchored")
            return 0.0
        print(f"  [ANCHOR-Y] {gate.label}: {'post pair' if min(kinds) == 2 else 'single post + bar end'}"
              f" in {len(cs)} frames")
        return self.anchor_y(gate.label, float(np.median(cs)), gate.course_y or 0.0)

    def measure_beam(self, gate, x_center=None, x_win=0.8, z_center=None, r=None):
        """One live depth frame → (plane_x, z_beam, y_left, y_right, n) of a
        thin HORIZONTAL structure near the gate plane, or None.
        A beam is: many points spread wide in Y, tight in Z, at one X."""
        cloud = getattr(self.bridge, "last_cloud_world", None)
        if cloud is None or len(cloud) == 0:
            return None
        zh = gate.beam_z if z_center is None else z_center
        r_b = gate.beam_r if r is None else r
        xc = gate.nominal_x if x_center is None else x_center
        m = (np.abs(cloud[:, 0] - xc) < x_win) & \
            (cloud[:, 1] > gate.y_range[0] - 0.6) & (cloud[:, 1] < gate.y_range[1] + 0.6) & \
            (np.abs(cloud[:, 2] - zh) < 0.5) & (cloud[:, 2] > 0.15)
        pts = cloud[m]
        if len(pts) < 15:
            return None
        # Remove vertical structures (the bar's own support posts at the course
        # edge) so a post seen at the right edge can never pass as "the bar".
        idx, vert = self._vertical_bins(pts)
        if vert:
            keep = ~np.isin(idx, list(vert))
            # also drop the slices right next to a post (its round flanks)
            near = set(b + d for b in vert for d in (-1, 1))
            keep &= ~np.isin(idx, list(near))
            pts = pts[keep]
            if len(pts) < 15:
                return None
        # densest 10 cm Z band = the beam
        bins = np.arange(zh - 0.5, zh + 0.55, 0.05)
        hist, edges = np.histogram(pts[:, 2], bins)
        k = int(np.argmax(hist[:-1] + hist[1:]))
        band = pts[(pts[:, 2] >= edges[k]) & (pts[:, 2] < edges[k + 2])]
        if len(band) < 12:
            return None
        y_span = np.percentile(band[:, 1], 97) - np.percentile(band[:, 1], 3)
        if y_span < 0.6:                               # not a beam (a post, a blob)
            return None
        return (float(np.percentile(band[:, 0], 10)) + r_b,
                float(np.median(band[:, 2])),
                float(np.percentile(band[:, 1], 97)), float(np.percentile(band[:, 1], 3)),
                len(band))

    BEAM_PRIOR_TOL = 0.30    # measured bar height must be within this of the course's
                             # (red 4.35 vs 4.36, blue 0.91 vs 0.88 in good runs)

    async def beam_align(self, gate, timeout=35.0):
        """Active vision on a beam: hold a viewpoint with the beam on the
        optical axis, KF its height + plane X (noise ∝ d², gated), then turn
        it into a pass point using the beam's task. Returns (y, z, half_lane)."""
        x_view = gate.standoff_x
        servo_x = None
        target = np.array([x_view, gate.hint_center()[1],
                           self.view_z(gate.beam_z, gate.standoff)])
        # APPROACH in two straight legs: horizontal at the current height to
        # the viewing X, THEN vertical to the viewing height. A diagonal
        # descent from the previous gate's exit height could cut over the bar.
        p = self._pos()
        if p is not None:
            if p[0] > x_view + 0.05:
                print(f"  [BEAM] {gate.label}: at x={p[0]:.2f}, past the viewpoint "
                      f"X={x_view:.2f} — backing off at Z={p[2]:.2f} first")
            if target[2] > p[2] + 0.1:
                # going UP (e.g. from the low blue-bar lane to the tube bar):
                # climb first — moving forward low (flow under-reads ×2.5)
                # could slide under the next bar before the climb.
                # Starting LOW (after the blue bars): the bar ahead is in view
                # from here (it was ranged all through the bar pass), but was
                # lost after climbing first (08:34). Close in by camera range
                # at THIS height, then climb straight up at the standoff.
                # Range-servoing cannot slide under the bar.
                if p[2] < 1.0 and self.measure_beam(gate, x_center=p[0] + gate.standoff + 1.0,
                                                    x_win=2.5) is not None:
                    print(f"  [BEAM] {gate.label}: bar in view from Z={p[2]:.2f} — "
                          f"servo at this height, then climb")
                    # Low down the bar leaves the top of the image as we close
                    # in (09:xx: lost at 1.78 m, then crept on and the fallback
                    # mis-detected): NO creeping, give up after 0.8 s unseen.
                    ok_low = await self._servo_range(gate, gate.standoff, target[1], float(p[2]),
                                                     creep=False, lost_s=0.8)
                    q = self._pos()
                    if ok_low:
                        await self._goto(np.array([q[0], q[1], target[2]]), tol=0.15, timeout=12.0)
                        target[0], target[1] = q[0], q[1]
                        servo_x = gate.plane_x
                        p = None
                    else:
                        # lost: climb RIGHT HERE (not back at the start point),
                        # then range-servo from the climbed height below
                        print(f"  [BEAM] {gate.label}: lost the bar low — climbing at "
                              f"X={q[0]:.2f} to Z={target[2]:.2f}")
                        p = q
                if p is not None:
                    await self._goto(np.array([p[0], p[1], target[2]]), tol=0.15, timeout=12.0)
                # Then close in on the bar by CAMERA RANGE, not EKF X: low
                # down the flow EKF under-reads ×2–3, and a blind 1.8 m leg
                # carried the drone ~5 m, past the tube bar (08:05 run).
                if p is None:
                    pass                                # already at the standoff
                elif await self._servo_range(gate, gate.standoff, target[1], target[2]):
                    target[0] = gate.standoff_x
                    servo_x = gate.plane_x                # bar seen here (frame X may be off)
                else:
                    target[0] = self._pos()[0]          # hold where it stopped, scan from here
            else:
                # going DOWN (e.g. from the red bar): horizontal first, then
                # descend, so the descent never cuts over the bar.
                await self._goto(np.array([x_view, target[1], p[2]]), tol=0.15, timeout=12.0)
                await self._goto(target, tol=0.15, timeout=12.0)
        est = {"z": None, "x": None}
        var = {"z": 1.0, "x": 1.0}
        lat = {"seq": getattr(self.bridge, "cloud_seq", 0), "t": 0.0, "errs": []}
        yst = self.yaw_state()
        n, rej, last_log = 0, 0, 0.0
        # SEARCH: at the viewpoint, step up/down until the beam shows up
        # (the pitched camera's vertical window is narrow close to a bar).
        z_view0, x_view0 = float(target[2]), float(target[0])
        # (dx, dz) around the viewpoint; the back-offs (dx<0) recover a
        # viewpoint that ended up too close to / over the bar.
        scan = [(0.0, 0.0), (0.0, 0.3), (0.0, -0.3), (-0.5, 0.0), (-0.5, 0.3),
                (-0.5, -0.3), (-1.0, 0.0), (-1.0, 0.4), (0.0, 0.6)]
        scan_i, scan_t, arrived = 0, None, False
        DWELL = 1.5
        t0 = time.time()
        while time.time() - t0 < timeout:
            p = self._pos()
            if p is None:
                await asyncio.sleep(0.1)
                continue
            if gate.post_half is not None:
                self._lateral_track([(gate.plane_x, gate.beam_z, gate.beam_r, gate.post_half)],
                                    p[0], p, lat)
            # search around where the servo actually saw the bar; red/blue
            # bars (no servo) keep searching around the course position.
            mb = self.measure_beam(gate, x_center=servo_x)
            if mb is not None and est["x"] is not None:
                self._bar_yaw_tick(gate, p, yst)
            if mb is not None and gate.beam_z is not None:
                # Plausibility vs the KNOWN bar height, in TRUE height (frame Z
                # corrected by the lidar): 09:xx run took something at true
                # ≈-0.2 m (frame 0.58, frame 0.76 m off) for the tube bar
                # (1.01), "passed over" at true 0.39 m — i.e. under it.
                zl = self.agl_fn() if self.agl_fn is not None else None
                bz_true = mb[1] - (p[2] - zl) if zl is not None else mb[1]
                if abs(bz_true - gate.beam_z) > self.BEAM_PRIOR_TOL:
                    rej += 1
                    if time.time() - last_log > 1.0:
                        print(f"  [BEAM] {gate.label}: rejected beam at true Z={bz_true:.2f} "
                              f"(known {gate.beam_z:.2f})")
                    mb = None
            if mb is not None:
                bx, bz, _, _, cnt = mb
                d = max(bx - p[0], 0.3)
                r = (0.02 * (1 + d ** 2)) ** 2
                for key, val in (("z", bz), ("x", bx)):
                    if est[key] is None:
                        est[key], var[key] = val, r
                        continue
                    P = var[key] + 1e-4
                    if abs(val - est[key]) > max(3 * math.sqrt(P + r), 0.12):
                        rej += 1
                        var[key] = P
                        continue
                    K = P / (P + r)
                    est[key] += K * (val - est[key])
                    var[key] = (1 - K) * P
                n += 1
                gate.plane_x = est["x"]
                target[0] = gate.standoff_x
                target[2] = self.view_z(est["z"], gate.standoff)
            elif est["z"] is None:
                # nothing yet: run the vertical scan around the viewpoint
                if not arrived and np.linalg.norm(p - target) < 0.2:
                    arrived, scan_t = True, time.time()
                if arrived and time.time() - scan_t > DWELL:
                    scan_i = (scan_i + 1) % len(scan)
                    dx, dz = scan[scan_i]
                    target[0] = x_view0 + dx
                    target[2] = max(0.35, self.view_z(gate.beam_z, gate.plane_x - target[0]) + dz)
                    arrived, scan_t = False, None
                    print(f"  [BEAM] {gate.label}: scanning — viewpoint X={target[0]:.2f} "
                          f"Z={target[2]:.2f}")
            sig = math.sqrt(var["z"])
            now = time.time()
            if now - last_log > 1.0:
                last_log = now
                if est["z"] is None:
                    print(f"  [BEAM] {gate.label}: no beam in view — viewpoint "
                          f"X={target[0]:.2f} Z={target[2]:.2f}")
                else:
                    print(f"  [BEAM] {gate.label}: beam Z={est['z']:.2f} plane X={est['x']:.2f} "
                          f"σz={sig:.3f} n={n} rej={rej}")
            if est["z"] is not None and n >= 8 and sig < 0.04 and \
                    np.linalg.norm(p - target) < 0.25:
                zb, floor = est["z"], self.FLOOR_Z
                z_pass = self.BEAM_TASKS[gate.task](zb, gate.beam_r, floor, self.radius)
                if gate.task == "under":
                    # vertical clearance on each side of the body
                    half = 0.5 * ((zb - gate.beam_r - self.BODY_ABOVE) - (floor + self.BODY_BELOW))
                else:
                    half = 0.25 + self.radius
                print(f"  [BEAM] ✓ {gate.label}: beam Z={zb:.2f} (σ={sig:.3f}) → task "
                      f"'{gate.task}' → pass at Z={z_pass:.2f}, clearance {half:.2f} m")
                return target[1], z_pass, half
            await self.send(target)
            await asyncio.sleep(0.2)
        print(f"  [BEAM] {gate.label}: beam not confirmed (n={n}, rej={rej})")
        return None

    # ── 6. verify with the live camera ──────────────────────────────
    async def fresh_cloud(self, n=2, timeout=3.0):
        """Wait until `n` new depth clouds have been transformed (taken after
        the drone settled), so a check never uses a frame from mid-motion."""
        seq0 = getattr(self.bridge, "cloud_seq", None)
        if seq0 is None:
            return
        t0 = time.time()
        while time.time() - t0 < timeout and self.bridge.cloud_seq < seq0 + n:
            hold = self.last_target if self.last_target is not None else self._pos()
            if hold is not None:
                await self.send(hold)              # keep streaming the hold setpoint
            await asyncio.sleep(0.1)

    def _dump_blocked(self, gate, y, z, from_x, inl):
        """Diagnostics for a BLOCKED lane: raw body-frame cloud, the pose
        used to place it, the drone pose now, and the lane, so the next run
        shows whether blocked points are real or a transform artefact."""
        try:
            d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate_dumps")
            os.makedirs(d, exist_ok=True)
            pu = getattr(self.bridge, "last_pose_used", (None, None))
            f = os.path.join(d, f"blocked_{gate.label.replace(' ', '_')}_{time.time():.0f}.npz")
            np.savez_compressed(
                f, cloud_world=self.bridge.last_cloud_world,
                cloud_body=getattr(self.bridge, "last_cloud_body", np.zeros((0, 3))),
                pose_used=pu[0] if pu[0] is not None else np.full(3, np.nan),
                yaw_used=pu[1] if pu[1] is not None else np.nan,
                drone_now=self._pos(), lane=np.array([y, z, from_x, gate.plane_x]), inliers=inl)
            print(f"    [VERIFY] blocked-lane dump → {f}")
        except Exception as e:
            print(f"    [VERIFY] dump failed: {e}")

    def corridor_clear(self, gate, y, z, from_x, quiet=False):
        self.last_inliers = np.zeros((0, 3))
        cloud = getattr(self.bridge, "last_cloud_world", None)
        if cloud is None or len(cloud) == 0:
            return False, "no camera data"
        r = self.radius + self.SAFETY_MARGIN
        m = (cloud[:, 0] >= from_x) & (cloud[:, 0] <= gate.plane_x + gate.span + self.SLAB_HALF_X)
        seg = cloud[m]
        if len(seg) == 0:
            return True, "no points in corridor"
        # Body-shaped corridor: ±(radius+margin) sideways, legs below / props
        # above (+margin) vertically — a 0.33 m sphere flagged a bar 0.34 m
        # above base_link as blocking although the props clear it by 0.24 m.
        mz = 0.05
        inside = (np.abs(seg[:, 1] - y) < r) & \
            (seg[:, 2] > z - self.BODY_BELOW - mz) & (seg[:, 2] < z + self.BODY_ABOVE + mz)
        inl = seg[inside]
        self.last_inliers = inl
        n_in = len(inl)
        if n_in and not quiet:
            q = np.percentile(inl, [5, 50, 95], axis=0)
            print(f"    [VERIFY] lane pts x {q[0,0]:.2f}/{q[1,0]:.2f}/{q[2,0]:.2f} "
                  f"y {q[0,1]:.2f}/{q[1,1]:.2f}/{q[2,1]:.2f} z {q[0,2]:.2f}/{q[1,2]:.2f}/{q[2,2]:.2f} "
                  f"(plane {gate.plane_x:.2f}, from {from_x:.2f}, drone {self._pos()})")
        if n_in > 3 and not quiet:
            self._dump_blocked(gate, y, z, from_x, inl)
        return n_in <= 3, (f"{n_in} points inside the lane (±{r:.2f} m, "
                           f"Z {z - self.BODY_BELOW - mz:.2f}..{z + self.BODY_ABOVE + mz:.2f})")

    # ── camera-range servo (no blind legs near structures) ──────────
    SERVO_GAIN = 0.3         # EKF metres per real metre of range error (k may be 3)
    SERVO_STEP = 0.15        # max X step per tick (EKF m)
    SERVO_CREEP = 0.10       # bar not seen yet: creep forward this much per second
    SERVO_LOST_S = 4.0

    def k_at(self, z):
        """EKF scale (real m per EKF m) to assume at height z."""
        if self.k_hint is not None and abs(self.k_hint[0] - z) < 0.3:
            return self.k_hint[1]
        return self.K_PRIOR_LOW if z < 0.8 else (1.5 if z < 2.0 else 1.0)

    async def _servo_range(self, gate, dist, y, z, timeout=30.0, creep=True, lost_s=None):
        """Fly along X until the camera's range to the gate's bar is `dist`.
        The range is in REAL metres, so EKF scale errors only slow the
        convergence instead of carrying the drone past the bar. Y is held on
        the post pair (hardened _lateral_track). True when converged."""
        marks = [(gate.plane_x, gate.beam_z, gate.beam_r, gate.post_half)]
        lat = {"seq": getattr(self.bridge, "cloud_seq", 0), "t": 0.0, "errs": []}
        t0, good, last_seen, crept = time.time(), 0, time.time(), 0.0
        first = None                                    # (EKF x, range) for the scale
        yst = self.yaw_state()
        p0 = self._pos()
        hold = np.array([p0[0], y, z])
        last_log = 0.0
        while time.time() - t0 < timeout:
            p = self._pos()
            if p is None:
                await asyncio.sleep(0.05)
                continue
            mb = self.measure_beam(gate, x_center=p[0] + dist + 1.0, x_win=2.5)
            if mb is not None and abs(mb[1] - gate.beam_z) < 0.25 and mb[0] - p[0] > 0.4:
                rng = float(mb[0] - p[0])
                if first is None:
                    first = (float(p[0]), rng)
                elif abs(p[0] - first[0]) > 0.15:
                    # real metres flown (range shrink) per EKF metre
                    k = (first[1] - rng) / (p[0] - first[0])
                    if self.SCALE_MIN <= k <= self.SCALE_MAX:
                        self.k_hint = (float(p[2]), float(k))
                gate.plane_x = float(mb[0])
                marks[0] = (gate.plane_x, gate.beam_z, gate.beam_r, gate.post_half)
                last_seen = time.time()
                err = rng - dist
                good = good + 1 if abs(err) < 0.10 else 0
                if good >= 5:
                    print(f"  [SERVO] {gate.label}: at {rng:.2f} m from the bar (plane X={mb[0]:.2f})")
                    return True
                hold = np.array([p[0] + float(np.clip(self.SERVO_GAIN * err,
                                                      -self.SERVO_STEP, self.SERVO_STEP)), y, z])
                if time.time() - last_log > 1.0:
                    last_log = time.time()
                    print(f"  [SERVO] {gate.label}: range {rng:.2f} m → {dist:.2f} m")
            elif time.time() - last_seen > (self.SERVO_LOST_S if lost_s is None else lost_s):
                print(f"  [SERVO] {gate.label}: bar not in view — holding (crept {crept:.2f} m)")
                await self._hold(self._pos(), 0.5)
                return False
            elif creep and crept < 1.0 and time.time() - last_seen > 1.0:
                # not seen yet: creep slowly (the bar may still be out of view)
                d = self.SERVO_CREEP * 0.1
                hold = np.array([hold[0] + d, y, z])
                crept += d
            if gate.post_half is not None:
                self._lateral_track(marks, p[0], p, lat)
            if mb is not None:
                self._bar_yaw_tick(gate, p, yst)
            await self.send(hold)
            await asyncio.sleep(0.1)
        return False

    async def wall_anchor(self, gate, frames=5):
        """Window walls: find the wall face as the dominant depth plane in
        the window's Y/Z region (any X ahead), anchor the frame X on it.
        Drone-relative depth, so it is immune to the EKF X error."""
        (ylo, yhi), (zlo, zhi) = gate.y_range, gate.z_range
        xs, seq, t0 = [], getattr(self.bridge, "cloud_seq", 0), time.time()
        hold = self._pos()
        while len(xs) < frames and time.time() - t0 < 3.0:
            if getattr(self.bridge, "cloud_seq", 0) != seq:
                seq = self.bridge.cloud_seq
                cloud = getattr(self.bridge, "last_cloud_world", None)
                p = self._pos()
                if cloud is not None and len(cloud) and p is not None:
                    m = (cloud[:, 0] > p[0] + 0.3) & (cloud[:, 0] < p[0] + 4.0) & \
                        (cloud[:, 1] > ylo - 1.0) & (cloud[:, 1] < yhi + 1.0) & \
                        (cloud[:, 2] > zlo - 0.5) & (cloud[:, 2] < zhi + 0.5)
                    c = cloud[m, 0]
                    if len(c) >= 150:
                        h, e = np.histogram(c, bins=np.arange(c.min(), c.max() + 0.05, 0.05))
                        i = int(np.argmax(h))
                        if h[i] >= 100:
                            face = c[(c >= e[i] - 0.05) & (c <= e[i + 1] + 0.05)]
                            xs.append(float(np.percentile(face, 10)) + 0.055)
            await self.send(hold)
            await asyncio.sleep(0.1)
        if len(xs) < 3 or np.ptp(xs) > 0.15:
            print(f"  [WALL] {gate.label}: wall face not measured ({len(xs)} frames)")
            return False
        x = float(np.median(xs))
        if abs(x - gate.nominal_x) > 2.0:
            print(f"  [WALL] {gate.label}: wall at X={x:.2f} implausible — ignored")
            return False
        print(f"  [WALL] {gate.label}: wall face at frame X={x:.2f} ({len(xs)} frames)")
        gate.plane_x = x
        self.anchor_x(gate)
        gate.structure_seen = None
        return True

    # ── heading (yaw) fix ───────────────────────────────────────────
    YAW_MIN_DEG = 1.0        # smaller errors are left alone
    YAW_MAX_DEG = 20.0       # bigger "errors" are a mis-detection
    YAW_FRAMES = 5

    def _structure_slope(self, gate):
        """dX/dY of a structure that is square to the course in the live
        frame (a horizontal bar, or the wall face of a window), or None."""
        cloud = getattr(self.bridge, "last_cloud_world", None)
        if cloud is None or len(cloud) == 0:
            return None
        if gate.kind == "window":
            (zlo, zhi) = gate.z_range
            m = (np.abs(cloud[:, 0] - gate.plane_x) < 0.4) & \
                (cloud[:, 2] > zlo - 0.6) & (cloud[:, 2] < zhi + 0.6) & \
                (np.abs(cloud[:, 1] - 0.5 * sum(gate.y_range)) < 2.0)
        else:
            return self._bar_slope(gate.plane_x, gate.beam_z, gate.y_range)
        return self._fit_slope(cloud[m])

    def _bar_slope(self, x_center, z, y_range, x_win=0.5):
        """dX/dY of the horizontal bar at (x_center, z) in the live frame."""
        cloud = getattr(self.bridge, "last_cloud_world", None)
        if cloud is None or len(cloud) == 0:
            return None
        m = (np.abs(cloud[:, 0] - x_center) < x_win) & (np.abs(cloud[:, 2] - z) < 0.07) & \
            (cloud[:, 1] > y_range[0] - 1.5) & (cloud[:, 1] < y_range[1] + 1.5)
        return self._fit_slope(cloud[m])

    @staticmethod
    def _fit_slope(pts):
        if len(pts) < 80 or np.ptp(np.percentile(pts[:, 1], [2, 98])) < 0.8:
            return None
        y, x = pts[:, 1], pts[:, 0]
        k, b = np.polyfit(y, x, 1)
        for _ in range(2):                                  # drop posts / clutter
            keep = np.abs(x - (k * y + b)) < 0.06
            if keep.sum() < 60:
                return None
            k, b = np.polyfit(y[keep], x[keep], 1)
        return float(k)

    YAW_TRACK_GAIN = 0.5     # in-flight: correct half the measured skew ...
    YAW_TRACK_PERIOD = 1.5   # ... at most this often (s), once 3 frames agree

    def _yaw_track(self, marks, cx, p, ys):
        """During the low multi-bar pass: measure the skew of the next bar
        ahead on every new frame; when 3 agree (spread ≤2°), rotate the frame
        by half of it. Non-blocking (called from the follow loop)."""
        if self.rotate_yaw is None or getattr(self.bridge, "cloud_seq", 0) == ys["seq"]:
            return
        ys["seq"] = self.bridge.cloud_seq
        for (mx, mz, mr, _h) in marks:
            if mx - cx < self.FIX_MIN_RANGE:
                continue
            k = self._bar_slope(p[0] + (mx - cx), mz, (-0.4, 1.0))
            if k is not None:
                ys["errs"].append(math.degrees(math.atan(k)))
            break
        now = time.time()
        e3 = ys["errs"][-3:]
        if len(e3) == 3 and np.ptp(e3) <= 2.0 and now - ys["t"] > self.YAW_TRACK_PERIOD:
            e = float(np.median(e3))
            ys["errs"], ys["t"] = [], now
            if self.YAW_MIN_DEG <= abs(e) <= self.YAW_MAX_DEG:
                step = self.YAW_TRACK_GAIN * e
                self.rotate_yaw(math.radians(step))
                print(f"  [YAW] in pass: bar ahead skewed {e:+.1f}° → frame rotated {step:+.1f}°")
        elif len(ys["errs"]) > 6:
            ys["errs"] = ys["errs"][-3:]

    def _yaw_feed(self, ys, deg, tag):
        """Common accept/apply for continuous heading tracking: 3 readings
        within 2°, half gain, at most every YAW_TRACK_PERIOD s."""
        if deg is not None:
            ys["errs"].append(deg)
        now = time.time()
        e3 = ys["errs"][-3:]
        if len(e3) == 3 and np.ptp(e3) <= 2.0 and now - ys["t"] > self.YAW_TRACK_PERIOD:
            e = float(np.median(e3))
            ys["errs"], ys["t"] = [], now
            if self.YAW_MIN_DEG <= abs(e) <= self.YAW_MAX_DEG:
                step = self.YAW_TRACK_GAIN * e
                self.rotate_yaw(math.radians(step))
                print(f"  [YAW] {tag}: skewed {e:+.1f}° → frame rotated {step:+.1f}°")
        elif len(ys["errs"]) > 6:
            ys["errs"] = ys["errs"][-3:]

    @staticmethod
    def yaw_state():
        return {"seq": -1, "t": time.time(), "errs": []}

    def _wall_face_slope(self, gate, p, rmin=1.0, rmax=4.5):
        """dX/dY of a window wall's face found as the dominant depth plane in
        the window's Y/Z region ahead (independent of the frame X error)."""
        cloud = getattr(self.bridge, "last_cloud_world", None)
        if cloud is None or len(cloud) == 0:
            return None
        (ylo, yhi), (zlo, zhi) = gate.y_range, gate.z_range
        m = (cloud[:, 0] > p[0] + rmin) & (cloud[:, 0] < p[0] + rmax) & \
            (cloud[:, 1] > ylo - 1.0) & (cloud[:, 1] < yhi + 1.0) & \
            (cloud[:, 2] > zlo - 0.5) & (cloud[:, 2] < zhi + 0.5)
        c = cloud[m]
        if len(c) < 150:
            return None
        h, e = np.histogram(c[:, 0], bins=np.arange(c[:, 0].min(), c[:, 0].max() + 0.1, 0.1))
        i = int(np.argmax(h))
        face = c[(c[:, 0] >= e[i] - 0.15) & (c[:, 0] <= e[i + 1] + 0.15)]
        return self._fit_slope(face)

    def wall_yaw_tick(self, gate, ys):
        """Non-blocking: heading tracking on the next window's wall while
        flying a direct leg toward it (called every setpoint tick)."""
        if self.rotate_yaw is None or getattr(self.bridge, "cloud_seq", 0) == ys["seq"]:
            return
        ys["seq"] = self.bridge.cloud_seq
        p = self._pos()
        if p is None:
            return
        k = self._wall_face_slope(gate, p)
        self._yaw_feed(ys, None if k is None else math.degrees(math.atan(k)),
                       f"leg to {gate.label}, wall")

    def _bar_yaw_tick(self, gate, p, ys):
        """Non-blocking: heading tracking on THIS gate's bar while approaching
        / hovering to measure it (bar ≥ FIX_MIN_RANGE ahead)."""
        if self.rotate_yaw is None or gate.beam_z is None or \
                getattr(self.bridge, "cloud_seq", 0) == ys["seq"]:
            return
        ys["seq"] = self.bridge.cloud_seq
        if gate.plane_x - p[0] < self.FIX_MIN_RANGE:
            return
        k = self._bar_slope(gate.plane_x, gate.beam_z, gate.y_range)
        self._yaw_feed(ys, None if k is None else math.degrees(math.atan(k)),
                       f"{gate.label} approach, bar")

    async def heading_fix(self, gate):
        """A bar / wall square to the course looks skewed by the EKF heading
        error (flow-only EKF: 5–10°, which made every '+X' leg drift left).
        Measure it over a few still frames and rotate the mission frame."""
        if self.rotate_yaw is None:
            return 0.0
        ks, seq, t0 = [], getattr(self.bridge, "cloud_seq", 0), time.time()
        hold = self._pos()
        while len(ks) < self.YAW_FRAMES and time.time() - t0 < 3.0:
            if getattr(self.bridge, "cloud_seq", 0) != seq:
                seq = self.bridge.cloud_seq
                k = self._structure_slope(gate)
                if k is not None:
                    ks.append(math.degrees(math.atan(k)))
            await self.send(self.last_target if self.last_target is not None else hold)
            await asyncio.sleep(0.1)
        if len(ks) < 3 or np.ptp(ks) > 3.0:
            print(f"  [YAW] {gate.label}: heading not measured ({len(ks)} frames"
                  f"{', spread %.1f°' % np.ptp(ks) if ks else ''})")
            return 0.0
        e = float(np.median(ks))
        if abs(e) < self.YAW_MIN_DEG or abs(e) > self.YAW_MAX_DEG:
            print(f"  [YAW] {gate.label}: heading error {e:+.1f}° — "
                  f"{'OK' if abs(e) < self.YAW_MIN_DEG else 'implausible, ignored'}")
            return 0.0
        self.rotate_yaw(math.radians(e))
        print(f"  [YAW] {gate.label}: structure skewed {e:+.1f}° ({len(ks)} frames) → "
              f"mission frame rotated {e:+.1f}° about the drone")
        p = self._pos()
        if p is not None:
            self.last_target = None
            await self._hold(p, 1.0)                    # let the nose turn
        await self.fresh_cloud()
        return e

    # ── full sequence ───────────────────────────────────────────────
    async def traverse(self, gate, max_attempts=3):
        print(f"\n[GATE] {gate.label}: plane X={gate.plane_x:.2f}")
        p = self._pos()
        if p is not None and p[0] >= gate.exit_x - 0.10:
            print(f"  [GATE] already past {gate.label} (x={p[0]:.2f}) — skipping")
            return True
        chained = await self._try_chain(gate)
        if chained is not None:
            return chained
        if gate.extra_bars and p is not None and gate.plane_x - self.radius - 0.10 < p[0]:
            print(f"  [GATE] already under/after bar 1 of {gate.label} (x={p[0]:.2f}) — "
                  f"following the remaining bars at Z={p[2]:.2f}")
            r = await self._follow_bars(gate, float(p[1]), float(p[2]), start_bar=1)
            return r == "ok"
        if p is not None and p[0] > gate.plane_x - self.radius - 0.10:
            # Already in/under the structure (e.g. knocked off-lane mid-pass):
            # flying back to the standoff would drag the drone back through
            # the bar. Finish FORWARD at the current height instead.
            print(f"  [GATE] already inside {gate.label} (x={p[0]:.2f}, plane "
                  f"{gate.plane_x:.2f}) — finishing forward at Z={p[2]:.2f}")
            await self._goto(np.array([gate.exit_x, p[1], p[2]]), tol=0.2, timeout=10.0)
            self.last_pass = {"gate": gate, "y": float(p[1]), "z": float(p[2]),
                              "half": max(0.05, 0.5 * (gate.beam_z or 1.0) - self.radius)}
            return True
        if self.hcal is not None:
            # Height must be right BEFORE measuring the gap: a baro offset puts
            # the camera (and every depth point) at the wrong height.
            await self.hcal(gate.label)
        if gate.kind == "column":
            return await self.column_pass(gate)
        # Primary: live window detector (follow the opening, then size it).
        if gate.kind == "window":
            # Anchor X on the wall's measured distance BEFORE choosing the
            # viewpoint: with a 0.9 m X error (08:43) view 1 was 0.6 m from
            # the wall, the window overflowed the image and failed.
            if await self.wall_anchor(gate):
                vp, _ = self.viewpoint(gate, *gate.z_range, 0.5 * sum(gate.y_range))
                await self._settle(vp, tol=0.15, hold=0.5)
            await self.heading_fix(gate)
            vis = await self.visual_align(gate)
            if vis is not None:
                self.anchor_x(gate)
                if gate.course_y is not None:
                    ey = self.anchor_y(gate.label, vis[0], gate.course_y)
                    vis = (vis[0] - ey, vis[1], vis[2], vis[3])
                # MOVE (fixed plan, no replanning): two straight legs.
                #  a) at the viewing X, shift in Y/Z onto the window centre
                #  b) advance in X to the standoff, then _pass locks the lane.
                y_c, z_c = vis[0], vis[1]
                p = self._pos()
                print(f"  [GATE] plan: align Y={y_c:.2f} Z={z_c:.2f} at X={p[0]:.2f} → "
                      f"standoff X={gate.standoff_x:.2f} → through to X={gate.exit_x:.2f}")
                await self._settle(np.array([p[0], y_c, z_c]), tol=self.ALIGN_TOL, hold=0.5)
                await self._settle(np.array([gate.standoff_x, y_c, z_c]), tol=self.ALIGN_TOL, hold=0.5)
        else:
            vis = await self.beam_align(gate)
            if vis is not None:
                await self.heading_fix(gate)
                self.anchor_x(gate)
                # Frame now in course coordinates; the lane (vis[0]) is the
                # planned course lane, so it stays as is.
                await self.lateral_fix(gate)
                vis = (vis[0], vis[1], vis[2], 0.0)   # half_lane = clearance - radius
                # descend/climb to the pass height at the standoff before moving in X
                await self._goto(np.array([gate.standoff_x, vis[0], vis[1]]), tol=0.12, timeout=8.0)
                if self.hcal is not None:
                    # Re-check height right before the pass; the frame shift
                    # applies to the pass height measured in the old frame.
                    err = await self.hcal(f"{gate.label} (pre-pass)")
                    if err:
                        vis = (vis[0], vis[1] - err, vis[2], vis[3])
                        await self._goto(np.array([gate.standoff_x, vis[0], vis[1]]),
                                         tol=0.12, timeout=6.0)
        if vis is not None:
            y_c, z_c, half_open, _sig = vis
            half_lane = half_open - self.radius
            # VERIFY → (if blocked) RECENTER → VERIFY again, staying at the
            # standoff. Map scouting is only the last resort.
            for check in range(1, self.RECENTER_TRIES + 2):
                await self.fresh_cloud()      # frames captured after settling
                ok, why = self.corridor_clear(gate, y_c, z_c, self._pos()[0] + 0.2)
                print(f"  [GATE] camera verify: {'CLEAR' if ok else 'BLOCKED'} ({why})")
                if ok:
                    r = await self._commit(gate, y_c, z_c, half_lane)
                    if r is not None:
                        return r
                    break                                   # pass timed out
                if check > self.RECENTER_TRIES:
                    break
                rc = self._recenter(gate, y_c, z_c, self.last_inliers)
                if rc is None:
                    print("  [GATE] no clear recentre found from the camera / map")
                    break
                y_n, z_n, how = rc
                print(f"  [GATE] recentre {check}/{self.RECENTER_TRIES} ({how}): "
                      f"Y {y_c:.2f}→{y_n:.2f}  Z {z_c:.2f}→{z_n:.2f}")
                p = self._pos()
                await self._settle(np.array([p[0], y_n, z_n]), tol=self.ALIGN_TOL, hold=0.6)
                y_c, z_c = y_n, z_n
        print("  [GATE] visual alignment failed — falling back to map scouting")

        hint = gate.hint_center()
        y_scout = hint[1]

        for attempt in range(1, max_attempts + 1):
            await self.scout(gate, y_scout)
            mid = self.find_midline(gate)
            if mid is None:
                print(f"  [GATE] attempt {attempt}: no observed opening yet — re-scouting")
                continue
            y_c, z_c, clearance = mid
            half_lane = clearance - self.radius
            print(f"  [GATE] midline Y={y_c:.2f} Z={z_c:.2f}  clearance={clearance:.2f} m "
                  f"→ lane ±{half_lane:.2f} m")
            if half_lane < self.SAFETY_MARGIN:
                print("  [GATE] opening too tight for the drone radius — re-scouting")
                y_scout = y_c
                continue
            if self.viz:
                self.viz.publish_markers([gate.plane_x, y_c, z_c], None, None, None, False,
                                         f"{gate.label} midline")

            # 5. align on the lane at the standoff
            align = np.array([gate.standoff_x, y_c, z_c])
            await self._goto(align, tol=self.ALIGN_TOL, timeout=8.0)
            await self._hold(align, 0.8)

            # 6. verify: the gate edges must be outside the corridor
            await self.fresh_cloud()      # frames captured after settling
            ok, why = self.corridor_clear(gate, y_c, z_c, gate.standoff_x + 0.2)
            print(f"  [GATE] camera verify: {'CLEAR' if ok else 'BLOCKED'} ({why})")
            if not ok:
                y_scout = y_c
                continue

            # 7. pass, locked to the lane
            r = await self._commit(gate, y_c, z_c, half_lane)
            if r is not None:
                return r
            print("  [GATE] pass timed out — re-scouting")
        print(f"  [GATE] ⚠ {gate.label}: giving up after {max_attempts} attempts")
        return False

    # ── commit + recentre helpers ───────────────────────────────────
    RECENTER_TRIES = 3
    SIDESTEP_MARGIN = 0.06   # extra air beyond the lane half-width when sidestepping
    VERT_LANE_ZEXT = 0.18    # blocked points spanning this much Z in a narrow Y = a post
    VERT_LANE_YW = 0.25

    async def _commit(self, gate, y_c, z_c, half_lane):
        """Pass the gate on a verified lane. Multi-bar stages ALWAYS go
        through _follow_bars (course-coordinate progress + frame fix): a
        plain _pass on EKF X under-reads ×2.5 when low and reported the blue
        bars done at EKF -6.16 with the drone really at the tube bar.
        Returns True / False, or None on a pass timeout (caller may retry)."""
        if gate.task is not None:
            # Single bars too: progress from camera range + learned EKF scale,
            # then the frame X is corrected (the tube bar sits 2.2 m before
            # the column; a ×2 EKF under-read there means a collision).
            result = await self._follow_bars(gate, y_c, z_c)
            if result != "ok":
                # Never fly back to the standoff across bar 1: the stage
                # resolver re-enters with "already after bar 1 → forward".
                print(f"  [GATE] ⚠ {gate.label}: bar follow {result} — re-entering stage")
                return False
        else:
            result = await self._pass(gate, y_c, z_c, half_lane)
        if result == "ok":
            print(f"  [GATE] ✓ passed {gate.label}")
            self.last_pass = {"gate": gate, "y": y_c, "z": z_c, "half": half_lane}
            return True
        if result == "displaced":
            print("  [GATE] ⚠ displaced during pass — returning to stage resolver")
            return False
        return None

    def _y_limits(self, gate):
        return gate.y_range[0] - 0.4, gate.y_range[1] + 0.4

    def _sidestep(self, gate, y_c, z_c, inl):
        """Blocked by a VERTICAL structure (post / support) on one side of the
        lane: move away from it until the lane edge clears it. Post on the
        left (+Y) → move right; mirrored for the right. Posts on both sides →
        centre between them if the gap is wide enough."""
        if len(inl) < 4:
            return None
        r = self.radius + self.SAFETY_MARGIN + self.SIDESTEP_MARGIN
        left, right = inl[inl[:, 1] >= y_c], inl[inl[:, 1] < y_c]

        def vertical(pts):
            return len(pts) >= 3 and np.ptp(pts[:, 2]) >= self.VERT_LANE_ZEXT and \
                np.ptp(np.percentile(pts[:, 1], [5, 95])) <= self.VERT_LANE_YW
        vl, vr = vertical(left), vertical(right)
        if len(left) >= 3 and len(right) >= 3:
            if not (vl and vr):
                return None
            yl, yr = np.percentile(left[:, 1], 5), np.percentile(right[:, 1], 95)
            if yl - yr < 2 * r:
                return None
            return 0.5 * (yl + yr), "between posts"
        if vl and len(right) < 3:
            return float(np.percentile(left[:, 1], 5) - r), "post on the left → moving right"
        if vr and len(left) < 3:
            return float(np.percentile(right[:, 1], 95) + r), "post on the right → moving left"
        return None

    def _recenter(self, gate, y_c, z_c, inl):
        """New lane (y, z, how) to re-verify from, or None. Candidates, in
        order: sidestep away from a vertical post seen in the blocked lane,
        then the map midline of the gate plane. Each is pre-checked against
        the current camera cloud so the drone only moves to a lane that is
        already clear in the frame it has."""
        lo, hi = self._y_limits(gate)
        cands = []
        ss = self._sidestep(gate, y_c, z_c, inl)
        if ss is not None:
            cands.append((float(np.clip(ss[0], lo, hi)), z_c, ss[1]))
        mid = self.find_midline(gate)
        if mid is not None:
            my, mz, clr = mid
            # beams: the pass height comes from the measured bar + task, keep it;
            # windows: take the midline height too.
            z_m = mz if gate.kind == "window" else z_c
            cands.append((float(np.clip(my, lo, hi)), z_m, f"map midline (clearance {clr:.2f} m)"))
        from_x = self._pos()[0] + 0.2
        for y, z, how in cands:
            if abs(y - y_c) < 0.04 and abs(z - z_c) < 0.04:
                continue
            ok, _ = self.corridor_clear(gate, y, z, from_x, quiet=True)
            if ok:
                return y, z, how
            print(f"  [GATE]   candidate Y={y:.2f} Z={z:.2f} ({how}) still blocked in this frame")
        return None

    # ── chaining identical consecutive bars ─────────────────────────
    CHAIN_DZ = 0.08          # beams within this height of each other are "the same height"
    CHAIN_POS_TOL = 0.25     # drone must still be on the previous pass lane (Y/Z)

    def _chain_ok(self, prev, gate, p):
        if prev is None or p is None:
            return False
        g0 = prev["gate"]
        return (g0.kind != "window" and gate.kind != "window" and g0.task == gate.task
                and g0.beam_z is not None and gate.beam_z is not None
                and abs(g0.beam_z - gate.beam_z) < self.CHAIN_DZ
                and g0.plane_x < p[0] < gate.plane_x               # between the two bars
                and abs(p[1] - prev["y"]) < self.CHAIN_POS_TOL
                and abs(p[2] - prev["z"]) < self.CHAIN_POS_TOL)

    async def _try_chain(self, gate):
        """Bar N+1 at the same height and same task as bar N (both blue
        bars: 'under'): keep the lane of bar N and fly straight on under
        bar N+1 — no climb back up, no re-scan.
        Where bar N+1 is: its nominal X shifted by the offset measured at
        bar N (cancels the EKF X drift); replaced by a live measurement if the
        camera sees the bar on the way in. Passed = drone X beyond that
        plane + bar radius + drone radius."""
        prev, p = self.last_pass, self._pos()
        if not self._chain_ok(prev, gate, p):
            return None
        g0 = prev["gate"]
        drift = g0.plane_x - g0.nominal_x
        gate.plane_x = gate.nominal_x + drift
        y_c, z_c, half = prev["y"], prev["z"], prev["half"]
        print(f"  [CHAIN] {g0.label} → {gate.label}: same height ({gate.beam_z:.2f} m) and task "
              f"'{gate.task}' — continuing on the lane Y={y_c:.2f} Z={z_c:.2f}")
        print(f"  [CHAIN] predicted plane X={gate.plane_x:.2f} (nominal {gate.nominal_x:.2f} "
              f"+ drift {drift:+.2f} from {g0.label}), cleared at X={self.cleared_x(gate):.2f}")
        # opportunistic live fix of the plane while still far enough to see the bar
        mb = self.measure_beam(gate)
        if mb is not None and abs(mb[0] - gate.plane_x) < 0.5 and abs(mb[1] - gate.beam_z) < 0.25:
            print(f"  [CHAIN] bar seen live at X={mb[0]:.2f} Z={mb[1]:.2f} — using it")
            gate.plane_x = mb[0]
        await self.fresh_cloud()      # frames captured after settling
        ok, why = self.corridor_clear(gate, y_c, z_c, p[0] + 0.2)
        print(f"  [CHAIN] camera verify: {'CLEAR' if ok else 'BLOCKED'} ({why})")
        if not ok:
            print("  [CHAIN] lane not clear — falling back to the full gate sequence")
            return None
        result = await self._pass(gate, y_c, z_c, half, x_start=float(p[0]))
        q = self._pos()
        if result == "ok" and q is not None and q[0] >= self.cleared_x(gate):
            print(f"  [CHAIN] ✓ x={q[0]:.2f} ≥ {self.cleared_x(gate):.2f}: passed under "
                  f"{g0.label} AND {gate.label}")
            self.last_pass = {"gate": gate, "y": y_c, "z": z_c, "half": half}
            return True
        print(f"  [CHAIN] ⚠ chained pass {result} at x={q[0] if q is not None else float('nan'):.2f}"
              f" — handing back to the stage resolver")
        return False

    # ── multi-bar stage: course-coordinate tracking ─────────────────
    FOLLOW_STEP = 0.35       # forward lead in REAL metres (÷k in the EKF frame); 0.15 crawled at ~0.04 m/s
    FOLLOW_STEP_UNDER = 0.22 # UNDER passes (low, flow under-reads): slower → better flow, less overshoot
    UNDER_BAR_TIMEOUT = 120.0  # per bar, UNDER passes (slower, so more time)
    UNDER_EXIT_TIMEOUT = 20.0  # exit leg, UNDER passes (default 10 s)
    SCALE_MIN, SCALE_MAX = 0.8, 8.0
    K_PRIOR_LOW = 2.5        # true m per EKF m when flying low (flow under-reads)

    def _lidar_z_cmd(self, z_c, p, state):
        """Height command in the (EKF) frame that puts the TRUE height on
        z_c, using the lidar directly: PX4's height wandered 0.2-0.3 m within
        seconds near the floor and the drone rose into bar 2 (13_00_55)."""
        zl = self.agl_fn() if self.agl_fn is not None else None
        if zl is not None and abs(p[2] - zl) < 0.4:
            off = p[2] - zl                                  # EKF − true
            state["off"] = off if state.get("off") is None else 0.6 * state["off"] + 0.4 * off
        return z_c + (state.get("off") or 0.0)

    LAT_FOV_HALF_DEG = 36.5  # depth camera horizontal half-FOV
    LAT_MAX_INNOV = 0.50     # a fix claiming more than this is a mis-detection (m)
                             # (1.2 let a -0.73 m tube-pair fix through, 09:xx run)
    LAT_BUDGET = 0.60        # max total in-pass Y correction (m); unbounded steered
                             # the drone +0.54 m sideways out of the lane
    LAT_FAR = 1.5            # use a pair only up to min range + this (was 2.5)
    LAT_AGREE = 0.12         # 3 consecutive fixes must agree within this (m)
    LAT_STEP = 0.10          # max frame-Y correction per update (m) ...
    LAT_PERIOD = 0.7         # ... at most this often (s) → ≤0.14 m/s, follows real drift

    def _lateral_track(self, marks, cx, p, lat):
        """While flying low, keep the frame's Y on the course from the post
        PAIR of the next bar ahead. Hardened after a run where single-post /
        partial-view fixes swung +1.56 → +0.9 → −0.6 m within 3 s and steered
        the drone into both supports of bar 2:
          • only full PAIRS, and only from a range where both posts are in
            the camera's FOV (half/tan(FOV/2) + 0.3 m);
          • 3 consecutive fixes agreeing within 0.12 m (the bad run's fixes
            jumped 0.5–1 m frame to frame; real drift is smooth), |fix| ≤1.2 m;
          • rate-limited, NO total budget: a steady real drift (08:34, the
            exit of the blue bars) must be followed all the way, and the old
            ±0.30 m gate / 0.40 m budget locked it out once it grew."""
        if self.shift_y is None or getattr(self.bridge, "cloud_seq", 0) == lat["seq"]:
            return
        lat["seq"] = self.bridge.cloud_seq
        nearer_half = None
        for (mx, mz, mr, half) in marks:
            if half is None:
                continue
            rng = mx - cx
            min_rng = half / math.tan(math.radians(self.LAT_FOV_HALF_DEG)) + 0.3
            if rng < min_rng:
                if rng > 0.3 and nearer_half is None:
                    nearer_half = half                     # this structure is still AHEAD
                continue                                   # posts not both in view
            if nearer_half is not None and abs(nearer_half - half) > 0.1:
                break      # don't look PAST a different, nearer frame (bar 2's posts
                           # in front of the tube's gave a false −0.73 m centre)
            if rng > min_rng + self.LAT_FAR:
                break                                      # too far for a precise fix
            r = self.post_centre(p[0] + rng, half, avoid_z=mz, y_pred=0.0)
            if r is not None and r[1] == 2 and abs(r[0]) <= self.LAT_MAX_INNOV:
                lat["errs"].append(r[0])
            elif r is not None:
                lat["rej"] = lat.get("rej", 0) + 1
            break
        lat["errs"] = lat["errs"][-3:]
        now = time.time()
        if len(lat["errs"]) == 3 and np.ptp(lat["errs"]) <= self.LAT_AGREE and \
                now - lat["t"] > self.LAT_PERIOD:
            e = float(np.median(lat["errs"]))
            lat["errs"], lat["t"] = [], now
            used = lat.get("used", 0.0)
            if abs(e) > 0.04:
                step = float(np.clip(0.6 * e, -self.LAT_STEP, self.LAT_STEP))
                step = float(np.clip(step, -self.LAT_BUDGET - used, self.LAT_BUDGET - used))
                if abs(step) > 0.01:
                    self.shift_y(step)
                    lat["used"] = used + step
                    print(f"  [LAT] post pair centre at frame Y {e:+.2f} → frame Y corrected "
                          f"by {-step:+.2f} m (pass total {-lat['used']:+.2f})")

    FIX_MIN_RANGE = 0.8      # closer bars are seen too steeply to range reliably
    FIX_GATE_M = 0.5         # reject fixes this far from the prediction ...
    FIX_RELOCK = 3           # ... unless this many in a row agree
    K_BASELINE_M = 0.4

    async def _follow_bars(self, gate, y_c, z_c, start_bar=0, timeout=60.0):
        """
        Fly on (y_c, z_c) under ALL bars of the stage, tracking progress in
        COURSE coordinates (the fixed layout), not EKF X — near the floor the
        flow EKF under-reads speed 2.5-7x (12_13_47, 13_00_55).

          course_x = landmark_x − (camera range to it), from ANY horizontal
                     bar still ahead and ≥0.8 m away: bar 1, bar 2, and the
                     tube bar beyond (visible after bar 2 leaves the image),
                     so dead reckoning is only a short gap filler.
          fixes far from the prediction are rejected unless 3 agree (relock).
          k        = Δcourse/ΔEKF over a ≥0.4 m baseline, for the gaps.
          height   = held on the LIDAR every tick (not the drifting EKF).
        Bar i passed ⇔ course_x ≥ bar_i + bar radius + drone radius.
        Finally the mission frame's X is corrected to course coordinates.
        """
        under = gate.task == "under"
        step = self.FOLLOW_STEP_UNDER if under else self.FOLLOW_STEP
        if under:
            timeout = max(timeout, self.UNDER_BAR_TIMEOUT)
        exit_timeout = self.UNDER_EXIT_TIMEOUT if under else 10.0
        bars = [gate.nominal_x] + gate.extra_bars
        marks = [(x, gate.beam_z, gate.beam_r, gate.post_half) for x in bars] + \
            [tuple(m) + (None,) * (4 - len(m)) for m in gate.landmarks]
        lat = {"seq": getattr(self.bridge, "cloud_seq", 0), "t": 0.0, "errs": []}
        yst = {"seq": getattr(self.bridge, "cloud_seq", 0), "t": time.time(), "errs": []}
        off = gate.plane_x - gate.nominal_x       # ekf_x − course_x, from bar 1 seen up high
        k = self.k_at(z_c)
        anchor, rejects = None, []
        zstate = {}
        p0 = self._pos()
        while p0 is None:
            await asyncio.sleep(0.05)
            p0 = self._pos()
        fix = (float(p0[0]), float(p0[0] - off))

        def course_of(px):
            return fix[1] + k * (px - fix[0])

        # OVER passes only (red bar, tube bar): while the down lidar looks at
        # the bar (AGL ≈ pass height − bar height) PX4 scales flow by that
        # short range and the EKF X jumped BACK 0.4 m while the drone flew on
        # (09:15 run: EKF -9.98 → -10.37 over the red bar, real drone ended
        # past the blue bars). We only ever command forward, so on these
        # passes course progress is (a) pinned to the bar when the lidar sees
        # it directly below and (b) never allowed to go backward.
        over = gate.task == "over"
        prog = {"max": None, "hit": set()}
        if over and gate.beam_z is not None:
            z_min = gate.beam_z + gate.beam_r + self.radius + 0.25     # TRUE (lidar) height
            if z_c < z_min:
                print(f"  [BARS] pass height {z_c:.2f} below the safe {z_min:.2f} over the "
                      f"known bar — raised")
                z_c = z_min

        def over_guard(p, cx, bar_x):
            if not over:
                return cx
            zl = self.agl_fn() if self.agl_fn is not None else None
            if bar_x is not None and zl is not None and bar_x not in prog["hit"] and \
                    abs(zl - (z_c - gate.beam_z)) < 0.25:
                prog["hit"].add(bar_x)
                if cx < bar_x:
                    print(f"  [BARS] lidar sees the bar below (AGL {zl:.2f}) → course X "
                          f"{cx:.2f} → {bar_x:.2f}")
                    cx = bar_x
            if prog["max"] is not None and cx < prog["max"]:
                cx = prog["max"]                               # EKF went back, drone did not
            prog["max"] = cx
            return cx

        for i in range(start_bar, len(bars)):
            t0 = time.time()                                   # time limit PER bar
            clear_at = bars[i] + gate.beam_r + self.radius + 0.05
            print(f"  [BARS] bar {i + 1}/{len(bars)}: course X={bars[i]:.2f}, "
                  f"cleared at {clear_at:.2f}")
            last_log, fixes = 0.0, 0
            while True:
                if time.time() - t0 > timeout:
                    print(f"  [BARS] ⚠ timeout before bar {i + 1}")
                    return "timeout"
                p = self._pos()
                if p is None:
                    await asyncio.sleep(0.05)
                    continue
                cx = course_of(p[0])
                seen = None
                for (mx, mz, mr, _h) in marks:
                    if mx - cx < self.FIX_MIN_RANGE:
                        continue                                  # behind / too close
                    pred = p[0] + (mx - cx)                       # depth is in real metres
                    mb = self.measure_beam(gate, x_center=pred, x_win=0.9, z_center=mz, r=mr)
                    if mb is None or abs(mb[1] - mz) > 0.25 or mb[0] - p[0] < self.FIX_MIN_RANGE:
                        continue
                    seen = (mx, mx - (mb[0] - p[0]))
                    break
                if seen is not None:
                    course = seen[1]
                    if abs(course - cx) > self.FIX_GATE_M:
                        rejects.append(course)
                        if len(rejects) >= self.FIX_RELOCK and \
                                np.ptp(rejects[-self.FIX_RELOCK:]) < 0.2:
                            print(f"  [BARS] relock: {self.FIX_RELOCK} fixes agree on "
                                  f"{course:.2f} (prediction was {cx:.2f})")
                            fix, anchor, rejects = (float(p[0]), float(course)), None, []
                        seen = None
                    else:
                        rejects = []
                        if anchor is None:
                            anchor = (float(p[0]), float(course))
                        elif p[0] - anchor[0] > self.K_BASELINE_M:
                            k_new = (course - anchor[1]) / (p[0] - anchor[0])
                            k = float(np.clip(0.5 * k + 0.5 * k_new, self.SCALE_MIN, self.SCALE_MAX))
                            anchor = (float(p[0]), float(course))
                        fix = (float(p[0]), float(course))
                        fixes += 1
                    cx = course_of(p[0])
                if seen is not None:
                    prog["max"] = cx                           # camera fix is the truth
                g = cx if seen is not None else over_guard(p, cx, bars[i])
                if g != cx:
                    cx, fix = g, (float(p[0]), float(g))
                z_cmd = self._lidar_z_cmd(z_c, p, zstate)
                self._yaw_track(marks, cx, p, yst)
                self._lateral_track(marks, cx, p, lat)
                now = time.time()
                if now - last_log > 1.0:
                    last_log = now
                    src = f"camera on X={seen[0]:.2f}" if seen else "dead-reckoned"
                    zl = self.agl_fn() if self.agl_fn else None
                    print(f"  [BARS] course X={cx:.2f} ({src}, k={k:.2f}, fixes={fixes})  "
                          f"EKF x={p[0]:.2f}  lidar Z={zl if zl is None else round(zl, 2)}")
                if cx >= clear_at:
                    print(f"  [BARS] ✓ bar {i + 1} passed: course X={cx:.2f} ≥ {clear_at:.2f}")
                    break
                # OVER passes: never advance toward the bar while the LIDAR
                # (true height; before the bar it sees the floor) says we are
                # below the bar top. _lidar_z_cmd ignores the lidar when it is
                # >0.4 m from the EKF, and a 0.76 m frame error flew the
                # drone UNDER the tube bar. Climb on the lidar, then go.
                fwd = step / max(k, 1.0)
                if over and cx < bars[i] - 0.3:
                    zl = self.agl_fn() if self.agl_fn is not None else None
                    if zl is not None and zl < gate.beam_z + gate.beam_r + self.radius:
                        fwd = 0.0
                        z_need = max(z_c, gate.beam_z + gate.beam_r + self.radius + 0.25)
                        z_cmd = p[2] + float(np.clip(z_need - zl, 0.0, 0.4))
                        if now - prog.get("low_log", 0.0) > 1.0:
                            prog["low_log"] = now
                            print(f"  [BARS] too low for the bar (lidar {zl:.2f} < "
                                  f"{gate.beam_z + gate.beam_r + self.radius:.2f}) — "
                                  f"holding X, climbing to {z_need:.2f}")
                await self.send(np.array([p[0] + fwd, y_c, z_cmd]))
                await asyncio.sleep(0.1)
        # exit a little further at the same (lidar-held) height, then fix the frame
        target = bars[-1] + gate.exit_dist
        t1 = time.time()
        while time.time() - t1 < exit_timeout:
            p = self._pos()
            if p is None:
                await asyncio.sleep(0.05)
                continue
            cx = course_of(p[0])
            # keep ranging the bar ahead (tube) on the exit leg: dead
            # reckoning here left the frame X ~1.3 m off for stage 4
            for (mx, mz, mr, _h) in marks:
                if mx - cx < self.FIX_MIN_RANGE:
                    continue
                mb = self.measure_beam(gate, x_center=p[0] + (mx - cx), x_win=0.9, z_center=mz, r=mr)
                if mb is not None and abs(mb[1] - mz) < 0.25 and mb[0] - p[0] >= self.FIX_MIN_RANGE:
                    course = mx - (mb[0] - p[0])
                    if abs(course - cx) <= self.FIX_GATE_M:
                        fix = (float(p[0]), float(course))
                        cx = course
                break
            g = over_guard(p, cx, None)
            if g != cx:
                cx, fix = g, (float(p[0]), float(g))
            self._lateral_track(marks, cx, p, lat)
            if cx >= target - 0.1:
                break
            await self.send(np.array([p[0] + step / max(k, 1.0), y_c,
                                      self._lidar_z_cmd(z_c, p, zstate)]))
            await asyncio.sleep(0.1)
        # UNDER passes only (blue bars): brake and hover at the exit before
        # the next stage. Low down the flow EKF under-reads speed, so the
        # drone was still carrying forward momentum and slid under the tube
        # bar before stage 4 started. Hold the position where we stopped
        # (lidar-held height) until nearly still.
        if gate.task == "under":
            q = self._pos()
            if q is not None:
                hold = np.array([q[0], y_c, self._lidar_z_cmd(z_c, q, zstate)])
                t2, still = time.time(), 0
                while time.time() - t2 < 4.0:
                    q = self._pos()
                    if q is not None:
                        hold[2] = self._lidar_z_cmd(z_c, q, zstate)
                    await self.send(hold)
                    sp = self._speed()
                    still = still + 1 if (sp is not None and sp < 0.08) else 0
                    if still >= 10 and time.time() - t2 > 1.5:
                        break
                    await asyncio.sleep(0.1)
                print(f"  [BARS] exit hover: stopped ({time.time() - t2:.1f} s)")
        p = self._pos()
        cx = course_of(p[0])
        self.k_hint = (float(z_c), float(k))
        err = float(p[0] - cx)
        if self.shift_x is not None and abs(err) > 0.05:
            self.shift_x(err)
            print(f"  [BARS] frame X corrected by {-err:+.2f} m (EKF {p[0]:.2f} → course {cx:.2f})")
        gate.plane_x = gate.nominal_x             # the frame is now in course coordinates
        return "ok"

    ANCHOR_MIN_M = 0.05

    async def column_pass(self, gate, observe_s=2.5, timeout=60.0):
        """
        Single column: DETECT it as one vertical cluster ahead, ANCHOR X and
        Y on it (its course position is known), then MOVE in straight legs:
        sideways to its left (gate.pass_y, = the next window's centre line),
        straight past it to the exit, at the current height.
        """
        p = self._pos()
        z = float(p[2])
        view = np.array([max(gate.standoff_x, float(p[0]) - 0.05), p[1], z])  # never back toward the tube bar
        print(f"  [COL] {gate.label}: viewpoint X={view[0]:.2f} Y={view[1]:.2f} Z={z:.2f}")
        await self._settle(view, tol=0.15, hold=0.5)
        # Search DRONE-RELATIVE (0.3–3.0 m ahead of where we are), not in a
        # ±0.7 m window around the frame's plane X: after the low tube-bar
        # exit the frame X is dead-reckoned and can be off by more than that,
        # so the column fell outside the window and was never "seen". And
        # never back off: behind us is the tube bar (the old 0.4 m back-off
        # steps reached X=-2.60, BEHIND the tube at -2.2). Instead hold the
        # X and look from a slightly different height.
        ys, xs = [], []
        seq = getattr(self.bridge, "cloud_seq", 0)
        t0 = time.time()
        for attempt, dz in enumerate((0.0, 0.3, -0.25)):
            while time.time() - t0 < observe_s * (attempt + 1):
                if getattr(self.bridge, "cloud_seq", 0) != seq:
                    seq = self.bridge.cloud_seq
                    q = self._pos()
                    if q is not None:
                        for (y, x, n) in self.measure_posts(q[0] + 1.65, x_win=1.35,
                                                            y_center=gate.course_y, y_half=0.8):
                            if n < 6 or x - q[0] < 0.3 or abs(x + 0.05 - gate.plane_x) > 1.6:
                                continue
                            ys.append(y)
                            xs.append(x + 0.05)             # front face → axis
                            break
                await self.send(view)
                await asyncio.sleep(0.1)
            if len(ys) >= 3 and np.ptp(xs[-3:]) < 0.25:
                break
            if attempt < 2:
                nz = z + (0.3, -0.25)[attempt]
                if nz < 0.9:
                    continue
                view[2] = nz
                print(f"  [COL] column not confirmed — same X={view[0]:.2f}, looking from Z={nz:.2f}")
                await self._settle(view, tol=0.15, hold=0.3)
        if len(ys) >= 3 and view[2] != z:
            view[2] = z                                     # back to the pass height
            await self._settle(view, tol=0.15, hold=0.3)
        if len(ys) >= 3:
            cy, cx = float(np.median(ys)), float(np.median(xs))
            print(f"  [COL] column at X={cx:.2f} Y={cy:.2f} ({len(ys)} frames)")
            gate.plane_x = cx
            self.anchor_x(gate)
            self.anchor_y(gate.label, cy, gate.course_y)
        else:
            print("  [COL] ⚠ column not seen — passing on the course lane by coordinates")
        print(f"  [COL] plan: servo sideways until the column is {gate.pass_y:.2f} m to the right, "
              f"then forward past it")
        return await self._column_servo_pass(gate, z)

    COL_SEEN_MIN = 3

    def _see_column(self, p, y_win=1.2):
        """(lateral offset column−drone, range) in REAL metres from the
        live frame, nearest vertical cluster ahead, or None."""
        best = None
        for (y, x, n) in self.measure_posts(p[0] + 1.3, x_win=1.2, y_center=p[1], y_half=y_win):
            if n < 6 or x + 0.05 - p[0] < 0.25:
                continue
            rel = (y - p[1], x + 0.05 - p[0])
            if best is None or abs(rel[0]) < abs(best[0]):
                best = rel
        return best

    async def _column_servo_pass(self, gate, z, timeout=90.0):   # 40 s timed out mid-pass (slow low flight)
        """Pass a single column by servoing on IT (depth = real metres), not
        on scaled EKF legs: the old version divided the sideways leg by the
        low-altitude flow scale (k=3.3), moved ~0.27 m instead of 0.66 m,
        'corrected' X by +1.5 m and the next climb hit the column (08:22)."""
        want = -float(gate.pass_y - gate.course_y)     # column this far to the RIGHT (−Y)
        t0, good, last, lost_t = time.time(), 0, None, None
        p = self._pos()
        tgt = np.array([p[0], p[1], z])
        phase = "side"
        fwd0 = None                                     # (EKF x, range) at the start of "fwd"
        while time.time() - t0 < timeout:
            p = self._pos()
            if p is None:
                await asyncio.sleep(0.05)
                continue
            m = self._see_column(p)
            if m is not None:
                rel, rng = m
                last, lost_t = (float(p[0]), float(p[1]), rel, rng), None
                d = rel - want                          # real metres the drone must move in +Y
                tgt[1] = p[1] + float(np.clip(0.4 * d, -0.10, 0.10))
                if phase == "side":
                    good = good + 1 if abs(d) < 0.06 else 0
                    if good >= 5:
                        phase = "fwd"
                        if self.shift_y is not None:   # frame Y onto the course
                            self.shift_y(p[1] - (gate.course_y - rel))
                            tgt[1] = gate.course_y - rel
                        print(f"  [COL] lateral: column {-rel:.2f} m to the right at range "
                              f"{rng:.2f} m → going forward")
                if phase == "fwd":
                    if fwd0 is None:
                        fwd0 = (float(p[0]), float(rng))
                    tgt[0] = p[0] + 0.12
            else:
                if lost_t is None:
                    lost_t = time.time()
                if phase == "side" and time.time() - lost_t > 3.0:
                    print("  [COL] ⚠ column lost while aligning sideways — holding")
                    return False
                if phase == "fwd" and last is not None:
                    # Beside the column it leaves the FOV: finish blind by a
                    # SHORT EKF leg (≥0.6 real m for any scale ≥1), with the
                    # frame X put on the course from the last sighting.
                    x_e, y_e, rel, rng = last
                    if self.shift_x is not None:
                        self.shift_x(x_e - (gate.plane_x - rng))
                    # real distance to put the body past the column, in EKF
                    # metres via the scale measured on the way in (range
                    # shrink per EKF metre); no measurement → 1.0 EKF m.
                    need = rng + 0.05 + self.radius + 0.35
                    k = None
                    if fwd0 is not None and x_e - fwd0[0] > 0.08:
                        k = (fwd0[1] - rng) / (x_e - fwd0[0])
                    leg = need / float(np.clip(k, 1.0, 4.0)) if k else 1.0
                    q = self._pos()
                    end = np.array([q[0] + leg, q[1], z])
                    print(f"  [COL] column out of view (last range {rng:.2f} m, lateral "
                          f"{-rel:.2f} m, scale k={'%.2f' % k if k else '?'}) → final {leg:.2f} EKF m leg "
                          f"(≈{need:.2f} m real)")
                    await self._goto(end, tol=0.15, timeout=10.0)
                    if self.shift_x is not None and k:
                        # frame X onto the course: EKF advanced `leg`, real `need`
                        self.shift_x(leg - need)
                    print(f"  [GATE] ✓ passed {gate.label} on its left")
                    return True
            await self.send(tgt)
            await asyncio.sleep(0.1)
        print("  [COL] ⚠ column servo timed out")
        return False

    def anchor_x(self, gate):
        """The structure was measured at gate.plane_x (EKF frame) but sits at
        gate.nominal_x on the fixed course layout. Shift the mission frame by
        the difference so EVERY later stage (standoffs, viewpoints, the stage
        resolver) is in course coordinates. Without it the red bar's -0.67 m
        offset carried on and the blue-bar viewpoint landed above bar 1."""
        err = float(gate.plane_x - gate.nominal_x)
        if self.shift_x is None or abs(err) < self.ANCHOR_MIN_M:
            return 0.0
        self.shift_x(err)
        gate.plane_x = gate.nominal_x
        print(f"  [ANCHOR] {gate.label}: measured plane {gate.nominal_x + err:.2f} vs course "
              f"{gate.nominal_x:.2f} → frame X corrected by {-err:+.2f} m")
        return err

    def cleared_x(self, gate):
        """X beyond which the whole airframe is past the gate structure."""
        half_t = gate.beam_r if gate.kind != "window" else 0.06
        return gate.plane_x + half_t + self.radius + 0.05

    async def _pass(self, gate, y_c, z_c, half_lane, timeout=40.0, x_start=None):
        lane_tol = max(0.05, min(half_lane, 0.20))
        x_cmd = gate.standoff_x if x_start is None else x_start
        t0 = time.time()
        while time.time() - t0 < timeout:
            p = self._pos()
            if p is None:
                await asyncio.sleep(0.05)
                continue
            off = np.hypot(p[1] - y_c, p[2] - z_c)
            if p[0] >= self.cleared_x(gate):
                # Body already past the structure: a bump/sag now (e.g. ground
                # effect when passing low under a bar) is not a failed pass.
                # Finish straight to the exit at the current height.
                await self._goto(np.array([gate.exit_x, p[1], max(p[2], z_c)]), tol=0.2, timeout=6.0)
                return "ok"
            if off > self.DISPLACED_OFF:
                return "displaced"
            if off <= lane_tol:
                # in lane: advance the X setpoint once the drone has caught up
                if p[0] >= x_cmd - 0.10:
                    near = abs(x_cmd - gate.plane_x) < self.NEAR_PLANE_X
                    step = self.STEP_X_NEAR if near else self.STEP_X
                    x_cmd = min(x_cmd + step, gate.exit_x)
            else:
                # out of lane: stop advancing (hold X) and re-centre on Y/Z
                x_cmd = max(min(x_cmd, p[0] + 0.05), gate.standoff_x)
            await self.send(np.array([x_cmd, y_c, z_c]))
            if p[0] >= gate.exit_x - 0.10:
                return "ok"
            await asyncio.sleep(0.1)
        return "timeout"
