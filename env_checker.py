# pyrefly: ignore [missing-import]
import pyoctomap
import numpy as np

class MapEnvironment:
    def __init__(self, map_file, drone_radius=0.25):
        print(f"[ENV] Loading OctoMap from {map_file}...")
        
        # Using pyoctomap with the C++ bytes fix
        self.tree = pyoctomap.OcTree(map_file.encode('utf-8'))
        self.radius = drone_radius
        
        # Safely fetch resolution (handling pyoctomap's specific API)
        try:
            self.resolution = self.tree.getResolution()
        except AttributeError:
            try:
                self.resolution = self.tree.get_resolution()
            except AttributeError:
                self.resolution = 0.1 # Safe default if the wrapper hides the method
                
        print(f"[ENV] Resolution: {self.resolution:.4f} m | Default radius: {self.radius} m")
        print("OctoMap loaded successfully!")

    def is_point_occupied(self, point):
        """Checks a single exact voxel safely using pyoctomap's coordinate search."""
        try:
            # pyoctomap requires individual x, y, z coordinates
            node = self.tree.search(float(point[0]), float(point[1]), float(point[2]))
            if node is not None:
                return self.tree.is_node_occupied(node)
            return False
        except Exception:
            return False

    def is_sphere_free(self, point, radius_override=None):
        """
        Checks a sphere around `point` to ensure drone clearance.
        """
        r = radius_override if radius_override is not None else self.radius
        step = self.resolution
        offsets = np.arange(-r, r + step, step)
 
        for dx in offsets:
            for dy in offsets:
                for dz in offsets:
                    # Prune cubic grid to inscribed sphere
                    if (dx**2 + dy**2 + dz**2) > r**2:
                        continue
                    
                    check_pt = [point[0] + dx, point[1] + dy, point[2] + dz]
                    if self.is_point_occupied(check_pt):
                        return False
        return True
 
    def is_line_free(self, p1, p2, radius_override=None, verbose_on_fail=False):
        """
        Raycasts between two points using overlapping sphere checks.
        """
        r = radius_override if radius_override is not None else self.radius
        p1 = np.array(p1, dtype=np.float64)
        p2 = np.array(p2, dtype=np.float64)
        dist = np.linalg.norm(p2 - p1)
        
        if dist == 0:
            return self.is_sphere_free(p1, r)
 
        # Ensure overlapping coverage: step <= radius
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
        """Prints full diagnostics for a single 3D position."""
        pt = np.array(point, dtype=np.float64)
        occ = self.is_point_occupied(pt)
        status = "OCCUPIED" if occ else "FREE"
        print(f"  [{label}] {pt} -> {status}")