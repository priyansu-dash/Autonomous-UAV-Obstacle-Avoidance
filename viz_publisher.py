"""
viz_publisher.py
────────────────────────────────────────────────────────────────────────
Publishes the planner's internal state to ROS 2 for live viewing in RViz.
All data is in the mission's world frame `map` (custom ENU: X forward,
Y left, Z up — same frame as START_POS / SEGMENTS in fly_mission.py).

Topics:
  /planner/map       sensor_msgs/PointCloud2   occupied OctoMap voxels (1 Hz)
  /planner/path      nav_msgs/Path             current RRT* path
  /planner/markers   visualization_msgs/MarkerArray
                       goal (green sphere), goal bounds (box),
                       planner setpoint (blue), commanded setpoint
                       (red when the reactive escape layer overrides)
  /tf                map -> base_link from the live pose estimate, so the
                       RobotModel and raw camera cloud line up with the map.

Publishing is best-effort: any ROS error is swallowed so visualisation can
never take down the flight loop.
"""

import numpy as np


class VizPublisher:
    FRAME = "map"

    def __init__(self):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, DurabilityPolicy
        from sensor_msgs.msg import PointCloud2
        from nav_msgs.msg import Path
        from visualization_msgs.msg import MarkerArray
        from tf2_ros import TransformBroadcaster

        if not rclpy.ok():
            rclpy.init()
        from rclpy.parameter import Parameter
        # Sim time (from the bridged /clock) so our TF/markers share a
        # timeline with the Gazebo sensor messages; spun so /clock arrives.
        self.node = Node("fly_mission_viz",
                         parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        import threading
        from rclpy.executors import SingleThreadedExecutor
        ex = SingleThreadedExecutor()   # own executor: two nodes spin in separate threads
        ex.add_node(self.node)
        threading.Thread(target=ex.spin, daemon=True).start()
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.node.create_publisher(PointCloud2, "/planner/map", latched)
        self.path_pub = self.node.create_publisher(Path, "/planner/path", latched)
        self.mk_pub = self.node.create_publisher(MarkerArray, "/planner/markers", 10)
        self.tf = TransformBroadcaster(self.node)
        print("[VIZ] Publishing /planner/map, /planner/path, /planner/markers, tf map->base_link")

    def _stamp(self):
        return self.node.get_clock().now().to_msg()

    def _header(self):
        from std_msgs.msg import Header
        return Header(stamp=self._stamp(), frame_id=self.FRAME)

    # ── map ─────────────────────────────────────────────────────────
    def publish_map(self, points):
        try:
            from sensor_msgs_py import point_cloud2
            pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
            self.map_pub.publish(point_cloud2.create_cloud_xyz32(self._header(), pts.tolist()))
        except Exception as e:
            print(f"[VIZ] map publish failed: {e}")

    # ── path ────────────────────────────────────────────────────────
    def publish_path(self, path):
        try:
            from nav_msgs.msg import Path
            from geometry_msgs.msg import PoseStamped
            msg = Path(header=self._header())
            if path is not None:
                for p in path:
                    ps = PoseStamped(header=msg.header)
                    ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, p[:3])
                    ps.pose.orientation.w = 1.0
                    msg.poses.append(ps)
            self.path_pub.publish(msg)
        except Exception as e:
            print(f"[VIZ] path publish failed: {e}")

    # ── markers ─────────────────────────────────────────────────────
    def publish_markers(self, goal, bounds, setpoint, command, overridden, label=""):
        try:
            from visualization_msgs.msg import Marker, MarkerArray
            h = self._header()
            arr = MarkerArray()

            def sphere(mid, pos, rgba, size):
                m = Marker(header=h, ns="planner", id=mid, type=Marker.SPHERE, action=Marker.ADD)
                m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, pos)
                m.pose.orientation.w = 1.0
                m.scale.x = m.scale.y = m.scale.z = size
                m.color.r, m.color.g, m.color.b, m.color.a = rgba
                return m

            if goal is not None:
                arr.markers.append(sphere(0, goal, (0.1, 0.9, 0.1, 0.9), 0.30))
                t = Marker(header=h, ns="planner", id=4, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
                t.pose.position.x, t.pose.position.y = float(goal[0]), float(goal[1])
                t.pose.position.z = float(goal[2]) + 0.4
                t.pose.orientation.w = 1.0
                t.scale.z = 0.25
                t.color.r = t.color.g = t.color.b = t.color.a = 1.0
                t.text = label
                arr.markers.append(t)
            if bounds is not None:
                b = Marker(header=h, ns="planner", id=1, type=Marker.CUBE, action=Marker.ADD)
                lo = np.array([r[0] for r in bounds]); hi = np.array([r[1] for r in bounds])
                c, s = (lo + hi) / 2, hi - lo
                b.pose.position.x, b.pose.position.y, b.pose.position.z = map(float, c)
                b.pose.orientation.w = 1.0
                b.scale.x, b.scale.y, b.scale.z = map(float, s)
                b.color.r, b.color.g, b.color.b, b.color.a = 0.2, 0.8, 0.2, 0.08
                arr.markers.append(b)
            if setpoint is not None:
                arr.markers.append(sphere(2, setpoint, (0.2, 0.4, 1.0, 0.9), 0.15))
            if command is not None:
                rgba = (1.0, 0.1, 0.1, 1.0) if overridden else (1.0, 1.0, 1.0, 0.6)
                arr.markers.append(sphere(3, command, rgba, 0.12))
            self.mk_pub.publish(arr)
        except Exception as e:
            print(f"[VIZ] marker publish failed: {e}")

    # ── tf ──────────────────────────────────────────────────────────
    def publish_pose_tf(self, pos, yaw_rad):
        if pos is None:
            return
        try:
            from geometry_msgs.msg import TransformStamped
            t = TransformStamped()
            t.header.stamp = self._stamp()
            t.header.frame_id = self.FRAME
            t.child_frame_id = "base_link"
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, pos)
            t.transform.rotation.z = float(np.sin(yaw_rad / 2))
            t.transform.rotation.w = float(np.cos(yaw_rad / 2))
            self.tf.sendTransform(t)
        except Exception as e:
            print(f"[VIZ] tf publish failed: {e}")
