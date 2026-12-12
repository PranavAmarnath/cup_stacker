"""ROS 2 wrapper around cup_detector.

Subscribes:  /camera/camera/depth/color/points   (RealSense, same topic as Lab 5)
Publishes:   /cups              cup_interfaces/CupArray  (base_link)
             /cup_markers       visualization_msgs/MarkerArray  (RViz)
             /cup_debug_image   sensor_msgs/Image  (top-down height map with detections)

The camera -> base_link transform comes from TF (static wrist_3_link -> camera publisher
from Lab 5 plus the robot's joint states), so the arm must be still while we look.

Offline development: set dump_dir to save the base_link cloud as .npy files, then run
tools/run_on_npy.py on your laptop.
"""
import os
import time
from dataclasses import replace
import cv2
from cup_perception.cup_detector import UNKNOWN, refit_toppled, refit_upright

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import Image, PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
from geometry_msgs.msg import Point, Vector3
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformException, TransformListener

from cup_interfaces.msg import Cup, CupArray
from cup_perception.cup_detector import (CupSpec, DetectorParams, detect_cups, draw_debug,
                                         UPRIGHT, TOPPLED)

STATE_TO_MSG = {UPRIGHT: Cup.UPRIGHT, TOPPLED: Cup.TOPPLED}


def view_box(node):
    """Bounding box of the cup workspace and the stack zone (x_range, y_range), from params
    (declared here if the node has not declared them already)."""
    def get(k, d):
        if node.has_parameter(k):
            return node.get_parameter(k).value
        return node.declare_parameter(k, d).value
    v = {k: float(get(k, d)) for k, d in [
        ('workspace_x_min', -0.27), ('workspace_x_max', 0.30),
        ('workspace_y_min', 0.45), ('workspace_y_max', 0.82),
        ('stack_zone_x_min', 0.36), ('stack_zone_x_max', 0.56),
        ('stack_zone_y_min', 0.45), ('stack_zone_y_max', 0.72)]}
    return ((min(v['workspace_x_min'], v['stack_zone_x_min']),
             max(v['workspace_x_max'], v['stack_zone_x_max'])),
            (min(v['workspace_y_min'], v['stack_zone_y_min']),
             max(v['workspace_y_max'], v['stack_zone_y_max'])))


def cups_to_msg(cups, table_z, header) -> CupArray:
    """Detector output -> CupArray (shared with tools/fake_cups.py)."""
    out = CupArray(header=header, table_z=float(table_z), num_cups=len(cups))
    for c in cups:
        out.cups.append(Cup(
            state=STATE_TO_MSG.get(c.state, Cup.UNKNOWN),
            cup_type=c.cup_type,
            rim_center=Point(x=float(c.rim_center[0]), y=float(c.rim_center[1]),
                             z=float(c.rim_center[2])),
            axis=Vector3(x=float(c.axis[0]), y=float(c.axis[1]), z=float(c.axis[2])),
            rim_radius=float(c.rim_radius),
            length=float(c.length),
            footprint_center=Point(x=float(c.footprint_xy[0]), y=float(c.footprint_xy[1]),
                                   z=float(table_z)),
            footprint_radius=float(c.footprint_radius),
            confidence=float(c.confidence)))
    return out


class CupPerception(Node):
    def __init__(self):
        super().__init__('cup_perception')
        dp = self.declare_parameter
        self.target_frame = dp('target_frame', 'base_link').value
        self.period = 1.0 / float(dp('rate_hz', 2.0).value)
        self.dump_dir = dp('dump_dir', '').value
        self.dump_period = float(dp('dump_period', 2.0).value)

        names = list(dp('cup_names', ['solo16']).value)
        rims = list(dp('cup_rim_radius', [0.04875]).value)
        bases = list(dp('cup_base_radius', [0.03165]).value)
        heights = list(dp('cup_height', [0.120]).value)
        specs = [CupSpec(n, r, b, h) for n, r, b, h in zip(names, rims, bases, heights)]

        # Look at the cup workspace and the stack zone (the box around both).
        xr, yr = view_box(self)
        # The stack strip: anything seen there is the stack, which is always upright.
        self.stack_zone = tuple(float(self.get_parameter(k).value) for k in (
            'stack_zone_x_min', 'stack_zone_x_max', 'stack_zone_y_min', 'stack_zone_y_max'))
        self.params = DetectorParams(
            table_z_prior=float(dp('table_z', -0.16).value),
            x_range=xr,
            y_range=yr,
            resolution=float(dp('resolution', 0.003).value),
            min_object_height=float(dp('min_object_height', 0.012).value),
            toppled_min_confidence=float(dp('toppled_min_confidence', 0.85).value),
            unknown_as_upright=bool(dp('unknown_as_upright', True).value),
            cup_specs=specs,
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.sub = self.create_subscription(
            PointCloud2, dp('cloud_topic', '/camera/camera/depth/color/points').value,
            self.on_cloud, 1)
        self.cups_pub = self.create_publisher(CupArray, '/cups', 1)
        self.marker_pub = self.create_publisher(MarkerArray, '/cup_markers', 1)
        self.image_pub = self.create_publisher(Image, '/cup_debug_image', 1)

        self.last_run = 0.0
        self.last_dump = 0.0
        if self.dump_dir:
            os.makedirs(self.dump_dir, exist_ok=True)
        self.get_logger().info(
            f'Cup perception up. TABLE_Z prior {self.params.table_z_prior:.3f} m, '
            f'workspace x {self.params.x_range}, y {self.params.y_range}')

    # ------------------------------------------------------------------
    def on_cloud(self, msg: PointCloud2):
        now = time.monotonic()
        if now - self.last_run < self.period:
            return
        self.last_run = now

        try:
            tf = self.tf_buffer.lookup_transform(
                self.target_frame, msg.header.frame_id, Time.from_msg(msg.header.stamp),
                timeout=Duration(seconds=0.1))
        except TransformException:
            try:  # fall back to the latest transform (fine while the arm is still)
                tf = self.tf_buffer.lookup_transform(self.target_frame, msg.header.frame_id,
                                                     Time())
            except TransformException as ex:
                self.get_logger().warn(f'No TF {msg.header.frame_id} -> {self.target_frame}: {ex}',
                                       throttle_duration_sec=2.0)
                return

        raw = pc2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        pts = np.column_stack((raw['x'], raw['y'], raw['z'])).astype(np.float64)
        q = tf.transform.rotation
        t = tf.transform.translation
        pts = R.from_quat([q.x, q.y, q.z, q.w]).apply(pts) + np.array([t.x, t.y, t.z])

        if self.dump_dir and now - self.last_dump > self.dump_period:
            self.last_dump = now
            fn = os.path.join(self.dump_dir, f'cloud_{int(time.time() * 1000)}.npy')
            np.save(fn, pts.astype(np.float32))
            self.get_logger().info(f'Saved {fn}')

        cups, table_z, hm = detect_cups(pts, self.params)
        hsv = self.point_colors_hsv(msg)
        if hsv is not None and len(hsv) == len(pts):
            h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
            red = ((h <= 10) | (h >= 170)) & (s >= 100) & (v >= 50)   # red wraps around hue 0
            white = (s <= 40) & (v >= 170)                               # inside and rolled lip
            cups = [self.check_color(c, pts, red, white, hm, table_z) for c in cups]
        cups = [self.stack_is_upright(c, hm, table_z) for c in cups]
        if abs(table_z - self.params.table_z_prior) > 0.015:
            self.get_logger().warn(
                f'Measured table z {table_z:.3f} differs from table_z param '
                f'{self.params.table_z_prior:.3f}. Update config for this arm.',
                throttle_duration_sec=5.0)

        header = msg.header
        header.frame_id = self.target_frame
        out = cups_to_msg(cups, table_z, header)
        self.cups_pub.publish(out)
        self.publish_markers(out)
        self.publish_image(draw_debug(hm, cups), header)

    # ------------------------------------------------------------------
    def publish_markers(self, arr: CupArray):
        ma = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        colors = {Cup.UPRIGHT: (0.1, 0.9, 0.1), Cup.TOPPLED: (1.0, 0.6, 0.0),
                  Cup.UNKNOWN: (0.5, 0.5, 0.5)}
        for i, c in enumerate(arr.cups):
            col = colors[c.state]
            rim = np.array([c.rim_center.x, c.rim_center.y, c.rim_center.z])
            ax = np.array([c.axis.x, c.axis.y, c.axis.z])

            arrow = Marker(header=arr.header, ns='cup_axis', id=i, type=Marker.ARROW)
            arrow.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                            for p in (rim - c.length * ax, rim + 0.03 * ax)]
            arrow.scale = Vector3(x=0.008, y=0.016, z=0.02)
            arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = (*col, 1.0)
            ma.markers.append(arrow)

            rim_m = Marker(header=arr.header, ns='cup_rim', id=i, type=Marker.SPHERE)
            rim_m.pose.position = c.rim_center
            rim_m.pose.orientation.w = 1.0
            rim_m.scale = Vector3(x=0.015, y=0.015, z=0.015)
            rim_m.color.r, rim_m.color.g, rim_m.color.b, rim_m.color.a = (1.0, 0.0, 0.0, 1.0)
            ma.markers.append(rim_m)

            txt = Marker(header=arr.header, ns='cup_label', id=i, type=Marker.TEXT_VIEW_FACING)
            txt.pose.position = Point(x=c.rim_center.x, y=c.rim_center.y,
                                      z=c.rim_center.z + 0.05)
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.025
            txt.color.r = txt.color.g = txt.color.b = txt.color.a = 1.0
            names = {Cup.UPRIGHT: 'upright', Cup.TOPPLED: 'toppled', Cup.UNKNOWN: '?'}
            txt.text = f'{i} {names[c.state]} {c.confidence:.2f}'
            ma.markers.append(txt)
        self.marker_pub.publish(ma)

    def publish_image(self, bgr: np.ndarray, header):
        img = Image(header=header, height=bgr.shape[0], width=bgr.shape[1],
                    encoding='bgr8', is_bigendian=0, step=bgr.shape[1] * 3)
        img.data = np.ascontiguousarray(bgr).tobytes()
        self.image_pub.publish(img)

    def point_colors_hsv(self, msg):
        if 'rgb' not in [f.name for f in msg.fields]:
            return None
        pts = pc2.read_points(msg, field_names=('x', 'y', 'z', 'rgb'), skip_nans=False)
        valid = ~(np.isnan(pts['x']) | np.isnan(pts['y']) | np.isnan(pts['z']))
        packed = np.ascontiguousarray(pts['rgb'][valid], dtype=np.float32).view(np.uint32)
        rgb = np.stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255], axis=1).astype(np.uint8)
        return cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)

    def stack_is_upright(self, c, hm, table_z):
        """In the stack strip, a blob is the stack, and a stack is always upright: seen at an
        angle its blob can look like a lying cup, so fit it as upright (rim circle)."""
        x0, x1, y0, y1 = self.stack_zone
        fx, fy = c.footprint_xy
        if c.state == UPRIGHT or not (x0 <= fx <= x1 and y0 <= fy <= y1):
            return c
        u = refit_upright(c, hm, table_z, self.params)
        return u if u is not None else c

    def check_color(self, c, pts, red, white, hm, table_z, red_min=0.5, white_min=0.5):
        """Solo cups are red outside, white inside and on the rolled lip. Seen from above:
        - upright cup: mostly white (inside, lip). A blob called toppled that is mostly white
          is an upright cup.
        - cup on its side: mostly red (outer wall). A blob called upright that is mostly red is
          re-fit as toppled.
        - on a toppled cup the white (lip, a bit of the inside) is at the opening end. If it
          is on the end the taper fit called the base, the cup's direction is flipped."""
        near = ((np.linalg.norm(pts[:, :2] - c.footprint_xy, axis=1) < c.footprint_radius)
                & (pts[:, 2] > table_z + 0.02))
        n = np.count_nonzero(near)
        if n < 50:
            return c
        red_frac = np.count_nonzero(red & near) / n
        white_frac = np.count_nonzero(white & near) / n
        self.get_logger().info(f'Cup at {np.round(c.footprint_xy, 3)} ({c.state}): '
                               f'{red_frac:.0%} red, {white_frac:.0%} white',
                               throttle_duration_sec=1.0)
        if c.state == UPRIGHT and red_frac >= red_min:
            t = refit_toppled(c, hm, table_z, self.params)
            if t is None:
                return c
            c = t
        elif c.state == TOPPLED and white_frac >= white_min:
            u = refit_upright(c, hm, table_z, self.params)
            return u if u is not None else c
        if c.state != TOPPLED:
            return c
        w = white & near
        if np.count_nonzero(w) < 20:
            return c
        u_xy = np.asarray(c.axis[:2], float)
        u_xy = u_xy / (np.linalg.norm(u_xy) + 1e-9)
        if float((pts[w, :2].mean(axis=0) - c.footprint_xy) @ u_xy) < -0.02:
            f = refit_toppled(c, hm, table_z, self.params, force_dir=-u_xy)
            if f is not None:
                self.get_logger().info(f'Cup at {np.round(c.footprint_xy, 3)}: the white lip is '
                                       'at the other end; flipped which end is the opening')
                return f
        return c

def main(args=None):
    rclpy.init(args=args)
    node = CupPerception()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
