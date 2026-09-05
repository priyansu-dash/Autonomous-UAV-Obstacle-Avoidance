"""
reactive_escape.py
────────────────────────────────────────────────────────────────────────
Implements the fast reactive layer from:

  Santos, Santana, Brandão, Sarcinelli-Filho,
  "UAV Obstacle Avoidance using RGB-D System", ICUAS 2015.

This runs at high rate (target ~10-20 Hz) on top of whatever waypoint
RRT* is currently steering toward. It does NOT replace the planner —
it can *preempt* the planner's current setpoint for one or more control
ticks when an obstacle enters the safety zone, per the paper's
supervisor logic (Eq. 13, Section III-A/III-B).

Why this layer exists at all: RRT* replanning (even "continuous"
replanning) runs in tens-to-hundreds of milliseconds and reasons over
the whole rolling map. A person stepping into the corridor 1.5 m in
front of the drone needs a response in the next control tick, not
after the next planning cycle finishes. This module is that response.
"""

import math
import numpy as np
from dataclasses import dataclass


@dataclass
class SafetyZoneParams:
    """Matches the paper's D(rho, rho_dot) = rho0 + (k_rho/2)(1+tanh(k_rho_dot * rho_dot))"""
    rho0: float = 0.75       # baseline safety radius (m)
    k_rho: float = 0.6       # saturation constant
    k_rho_dot: float = -8.5  # saturation constant (paper uses negative sign convention)
    z_max: float = 5.0       # max altitude the escape logic is allowed to use


class ReactiveEscapeSupervisor:
    """
    Call `update()` once per control tick with the current drone state
    and the nearest-obstacle estimate (from env.nearest_obstacle or a
    dedicated stereo-depth "closest point" reducer). It returns either
    None (no override — let the planner's waypoint stand) or an
    override position (the virtual escape point ξ_v / ξ_90°) that
    fly_mission.py should command instead, for this tick.
    """

    def __init__(self, params: SafetyZoneParams = None):
        self.p = params or SafetyZoneParams()
        self._prev_rho = None
        self._prev_t = None

    def _safety_radius(self, rho, rho_dot):
        p = self.p
        return p.rho0 + (p.k_rho / 2.0) * (1 + math.tanh(p.k_rho_dot * rho_dot))

    def _collision_velocity(self, rho, now):
        if self._prev_rho is None or self._prev_t is None:
            rho_dot = 0.0
        else:
            dt = max(now - self._prev_t, 1e-3)
            rho_dot = (rho - self._prev_rho) / dt
        self._prev_rho = rho
        self._prev_t = now
        return rho_dot

    def update(self, drone_pos, desired_pos, obstacle_pos, now):
        """
        drone_pos, desired_pos, obstacle_pos : np.array([x, y, z]) in
            the custom ENU/world frame used throughout fly_mission.py.
        Returns: (override_pos_or_None, debug_info_dict)
        """
        if obstacle_pos is None:
            self._prev_rho = None  # reset so rho_dot doesn't spike when an obstacle reappears
            return None, {"triggered": False}

        rho_vec = drone_pos - obstacle_pos
        rho = float(np.linalg.norm(rho_vec))
        rho_dot = self._collision_velocity(rho, now)
        D = self._safety_radius(rho, rho_dot)

        info = {"triggered": False, "rho": rho, "rho_dot": rho_dot, "D": D}

        if rho >= D:
            return None, info  # outside safety zone — planner's waypoint stands

        # ── Decide vertical vs lateral escape (paper Section III-A/B) ──
        z_obs = obstacle_pos[2]
        z_drone = drone_pos[2]
        can_go_vertical = (z_obs < z_drone) and (z_obs + D < self.p.z_max)

        if can_go_vertical:
            escape = np.array([desired_pos[0], desired_pos[1], self.p.z_max])
            info["triggered"] = True
            info["mode"] = "vertical"
            return escape, info

        # ── Lateral tangential escape (Eq. 15/16) ───────────────────
        escape = self._lateral_escape(drone_pos, desired_pos, obstacle_pos)
        info["triggered"] = True
        info["mode"] = "lateral"
        return escape, info

    def _lateral_escape(self, drone_pos, desired_pos, obstacle_pos):
        """
        Rotates the reference vector by +/-90 deg (plus the obstacle's
        orientation alpha) to get a virtual point tangent to the
        obstacle, per Eq. 15/16 in the paper. `alpha` (obstacle
        orientation) isn't directly observable from a point cloud
        without shape fitting; we approximate it with 0 here, which
        reduces the rotation to a clean +/-90 deg tangent — a
        reasonable simplification for point-obstacle avoidance (as
        opposed to the paper's tracked rigid obstacles). If you later
        add obstacle shape/orientation estimation, feed it in as
        `alpha_deg` below.
        """
        alpha = 0.0
        x_r, y_r = drone_pos[0], drone_pos[1]
        x_obs, y_obs = obstacle_pos[0], obstacle_pos[1]
        x, y = desired_pos[0], desired_pos[1]

        if (x_obs > x_r and y_obs > y) or (x_obs < x and y_obs < y):
            gamma = math.radians(-90 + alpha)
        else:
            gamma = math.radians(90 + alpha)

        cg, sg = math.cos(gamma), math.sin(gamma)
        R = np.array([[cg, -sg, 0],
                      [sg,  cg, 0],
                      [0,    0, 1]])
        ref_vec = np.array([x_r - x, y_r - y, 0.0])
        rotated = R @ ref_vec
        escape_xy = np.array([x, y, 0.0]) + rotated
        return np.array([escape_xy[0], escape_xy[1], drone_pos[2]])