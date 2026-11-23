"""Static TF wrist_3_link -> camera_depth_optical_frame (the Lab 5 wrist camera mount).

Same numbers as Lab 5's static_tf_transform.py. If detected cups are consistently offset in
RViz, adjust camera_xyz / camera_rpy in params.yaml rather than editing this file.
"""
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R
from tf2_ros import StaticTransformBroadcaster


class CameraTF(Node):
    def __init__(self):
        super().__init__('camera_tf')
        xyz = [float(v) for v in self.declare_parameter('camera_xyz', [-0.025, 0.13, 0.0]).value]
        rpy = [float(v) for v in self.declare_parameter('camera_rpy', [0.0, 0.0, 0.0]).value]
        parent = self.declare_parameter('camera_parent', 'wrist_3_link').value
        child = self.declare_parameter('camera_frame', 'camera_depth_optical_frame').value

        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = parent
        t.child_frame_id = child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = xyz
        q = R.from_euler('xyz', rpy).as_quat()
        (t.transform.rotation.x, t.transform.rotation.y,
         t.transform.rotation.z, t.transform.rotation.w) = (float(v) for v in q)
        self.br = StaticTransformBroadcaster(self)
        self.br.sendTransform(t)
        # Republish like Lab 5's node (20 Hz there). The RealSense driver also parents
        # camera_depth_optical_frame (to camera_depth_frame) unless publish_tf is false, and tf2
        # keeps whichever static parent arrived last. bringup sets publish_tf false; republishing
        # keeps this one winning if the camera is ever launched some other way.
        self.tf = t
        self.create_timer(1.0, self._republish)
        self.get_logger().info(f'{parent} -> {child}: xyz={xyz}, rpy={np.round(rpy, 3).tolist()}')

    def _republish(self):
        self.tf.header.stamp = self.get_clock().now().to_msg()
        self.br.sendTransform(self.tf)


def main():
    rclpy.init()
    node = CameraTF()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
