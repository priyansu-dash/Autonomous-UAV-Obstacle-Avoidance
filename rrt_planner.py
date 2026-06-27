import numpy as np
import random
from scipy.interpolate import splprep, splev


class Node:
    def __init__(self, point):
        self.point = np.array(point, dtype=np.float64)
        self.parent = None
        self.cost = 0.0


class RRTStar:
    def __init__(self, env, start, goal, bounds,
                 step_size=0.5, search_radius=1.5, max_iter=3000,
                 drone_radius=None):
        """
        drone_radius : float or None
            Collision-check radius passed to env.is_line_free/is_sphere_free.
            None → use the MapEnvironment instance default.
            Set to 0.15 for window "squeeze" segments.
        """
        self.env = env
        self.start = Node(start)
        self.goal  = Node(goal)
        self.bounds = bounds
        self.step_size = step_size
        self.search_radius = search_radius
        self.max_iter = max_iter
        self.drone_radius = drone_radius   # None = env default
        self.nodes = [self.start]

    def get_random_point(self):
        # 20% goal bias to strongly drive the search toward the goal
        if random.random() < 0.2:
            return self.goal.point.copy()

        # 30% midline bias — sample near the corridor centerline (Y≈goal_Y)
        # to prevent excessive lateral wandering
        if random.random() < 0.3:
            # Bias the lateral axis (index 1) toward the goal's Y value
            goal_y = self.goal.point[1]
            lateral_spread = 0.5  # ±0.5m around goal Y
            return np.array([
                random.uniform(self.bounds[0][0], self.bounds[0][1]),
                np.clip(
                    random.gauss(goal_y, lateral_spread),
                    self.bounds[1][0], self.bounds[1][1]
                ),
                random.uniform(self.bounds[2][0], self.bounds[2][1])
            ])

        # 50% uniform random within bounds
        return np.array([
            random.uniform(self.bounds[0][0], self.bounds[0][1]),
            random.uniform(self.bounds[1][0], self.bounds[1][1]),
            random.uniform(self.bounds[2][0], self.bounds[2][1])
        ])

    def get_nearest_node(self, point):
        distances = [np.linalg.norm(node.point - point) for node in self.nodes]
        return self.nodes[np.argmin(distances)]

    def plan(self):
        for _ in range(self.max_iter):
            rand_point   = self.get_random_point()
            nearest_node = self.get_nearest_node(rand_point)

            direction = rand_point - nearest_node.point
            length = np.linalg.norm(direction)
            if length == 0:
                continue

            direction /= length
            new_point = nearest_node.point + direction * min(self.step_size, length)

            # Clamp to bounds — prevent the tree from growing outside the corridor
            for axis in range(3):
                new_point[axis] = np.clip(
                    new_point[axis], self.bounds[axis][0], self.bounds[axis][1]
                )

            if not self.env.is_line_free(nearest_node.point, new_point, self.drone_radius):
                continue

            new_node = Node(new_point)
            new_node.parent = nearest_node
            new_node.cost   = nearest_node.cost + np.linalg.norm(new_point - nearest_node.point)
            self.nodes.append(new_node)

            # Rewire nearby nodes if cheaper through new_node
            for node in self.nodes[:-1]:  # exclude new_node itself
                dist = np.linalg.norm(node.point - new_point)
                if dist < self.search_radius:
                    candidate_cost = new_node.cost + dist
                    if (candidate_cost < node.cost and
                            self.env.is_line_free(node.point, new_point, self.drone_radius)):
                        node.parent = new_node
                        node.cost   = candidate_cost

            # Check if reached the goal
            dist_to_goal = np.linalg.norm(new_node.point - self.goal.point)
            if (dist_to_goal <= self.step_size and
                    self.env.is_line_free(new_node.point, self.goal.point, self.drone_radius)):
                self.goal.parent = new_node
                self.goal.cost   = new_node.cost + dist_to_goal
                self.nodes.append(self.goal)
                print(f"    [RRT*] Path found in {len(self.nodes)} nodes.")
                return self.extract_path()

        print(f"    [RRT*] FAILED after {self.max_iter} iterations.")
        return None

    def extract_path(self):
        path = []
        current = self.goal
        while current is not None:
            path.append(current.point)
            current = current.parent
        return path[::-1]


def smooth_path(path, num_points=15, bounds=None):
    """
    Fits a B-spline through the RRT* waypoints.

    s=0.1  → tight fit; preserves true Z-height so the drone does NOT
              flatten its path into a wall (the s=5.0 bug).
    
    If bounds are provided, clamps all smoothed points to stay within them.
    """
    path = np.array(path)
    # Remove exact duplicates (can cause splprep singularity)
    _, idx = np.unique(path, axis=0, return_index=True)
    path = path[np.sort(idx)]

    if len(path) < 3:
        return path

    x, y, z = path[:, 0], path[:, 1], path[:, 2]
    k_val = min(3, len(path) - 1)

    tck, _ = splprep([x, y, z], s=0.1, k=k_val)
    u_new = np.linspace(0, 1, num_points)
    x_new, y_new, z_new = splev(u_new, tck)

    smoothed = np.vstack((x_new, y_new, z_new)).T

    # ── CRITICAL: Clamp smoothed points to bounds ────────────────────────
    # The B-spline can overshoot laterally, especially when the raw path
    # has significant lateral variation. This prevents the drone from
    # drifting onto adjacent strips.
    if bounds is not None:
        for axis in range(3):
            lo, hi = bounds[axis]
            smoothed[:, axis] = np.clip(smoothed[:, axis], lo, hi)

    return smoothed


def validate_smoothed_path(env, smoothed_path, radius_override=None):
    """
    Re-checks every point on the spline against the OctoMap.
    Call this after smooth_path(); if it returns False, fall back to
    the raw RRT* path to avoid corner-cutting through obstacles.
    """
    for pt in smoothed_path:
        if not env.is_sphere_free(pt, radius_override):
            return False
    return True