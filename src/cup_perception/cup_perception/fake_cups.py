"""Stand-in for the camera + gripper, to test the task with the UR driver's fake hardware.

    ros2 run cup_perception fake_cups --ros-args --params-file <params.yaml> -p scene:=random:4:1

Publishes /cups from a synthetic scene run through the real detector (same message as
cup_perception), and serves a fake /toggle_gripper. When the gripper closes, the cup nearest
the fingertips is removed from the scene, as if it had been picked up, so multi-cup phases end.

scene: "default" (2 upright + 2 toppled) or "random:<n>:<seed>".
"""
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation as R
from std_srvs.srv import Trigger
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener

from cup_interfaces.msg import CupArray
from cup_perception.cup_detector import DetectorParams, detect_cups
from cup_perception.perception_node import cups_to_msg
from cup_perception.synthetic import make_scene

DEFAULT = [('upright', (-0.15, 0.48), 0.0), ('upright', (0.12, 0.72), 0.0),
           ('toppled', (0.12, 0.48), 0.8), ('toppled', (-0.12, 0.72), 2.6)]


def random_scene(n, seed, x_range, y_range):
    rng = np.random.default_rng(seed)
    lo = [x_range[0] + 0.08, y_range[0] + 0.08]
    hi = [x_range[1] - 0.08, y_range[1] - 0.08]
    cups = []
    for _ in range(1000):
        if len(cups) == n:
            break
        xy = rng.uniform(lo, hi)
        if all(np.linalg.norm(xy - np.array(c[1])) > 0.14 for c in cups):
            cups.append((str(rng.choice(['upright', 'toppled'])), tuple(xy),
                         float(rng.uniform(-np.pi, np.pi))))
    return cups


class FakeCups(Node):
    def __init__(self):
        super().__init__('fake_cups')
        dp = self.declare_parameter
        table_z = float(dp('table_z', -0.16).value)
        xr = (float(dp('workspace_x_min', -0.30).value), float(dp('workspace_x_max', 0.30).value))
        yr = (float(dp('workspace_y_min', 0.35).value), float(dp('workspace_y_max', 0.85).value))
        self.gripper_length = float(dp('gripper_length', 0.09).value)
        scene_arg = str(dp('scene', 'default').value)

        if scene_arg.startswith('random'):
            _, n, seed = (scene_arg.split(':') + ['4', '0'])[:3]
            scene = random_scene(int(n), int(seed), xr, yr)
        else:
            scene = DEFAULT
        pts = make_scene(scene, table_z=table_z, x_range=xr, y_range=yr)
        self.cups, self.table_z, _ = detect_cups(
            pts, DetectorParams(table_z_prior=table_z, x_range=xr, y_range=yr))
        self.get_logger().info(
            f'Fake scene: {[(s, tuple(np.round(xy, 2))) for s, xy, _ in scene]} -> detected '
            f'{[c.state for c in self.cups]}')

        self.pub = self.create_publisher(CupArray, '/cups', 1)
        self.create_timer(0.5, self.publish)

        self.is_open = bool(dp('gripper_starts_open', True).value)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        if bool(dp('fake_gripper', True).value):
            self.create_service(Trigger, '/toggle_gripper', self.toggle)

    def publish(self):
        header = Header(frame_id='base_link', stamp=self.get_clock().now().to_msg())
        self.pub.publish(cups_to_msg(self.cups, self.table_z, header))

    def toggle(self, _req, res):
        self.is_open = not self.is_open
        res.success, res.message = True, 'open' if self.is_open else 'closed'
        self.get_logger().info(f'Gripper {res.message}')
        if not self.is_open:
            self.remove_grasped()
        return res

    def remove_grasped(self):
        try:
            tf = self.tf_buffer.lookup_transform('base_link', 'wrist_3_link', Time())
        except TransformException as ex:
            self.get_logger().warn(f'No TF to wrist_3_link, cannot tell which cup was taken: {ex}')
            return
        t, q = tf.transform.translation, tf.transform.rotation
        tip = (np.array([t.x, t.y, t.z])
               + self.gripper_length * R.from_quat([q.x, q.y, q.z, q.w]).apply([0, 0, 1]))
        if not self.cups:
            return
        d = [np.linalg.norm(c.rim_center - tip) for c in self.cups]
        i = int(np.argmin(d))
        if d[i] < 0.08:                       # fingertip is within a rim radius or so
            c = self.cups.pop(i)
            self.get_logger().info(f'Picked {c.state} cup at {np.round(c.rim_center, 3)} '
                                   f'(fingertip {d[i] * 1000:.0f} mm from rim center)')
        else:
            self.get_logger().warn(f'Gripper closed {d[i] * 1000:.0f} mm from the nearest rim '
                                   'center; no cup taken (the grasp would have missed)')


def main(args=None):
    rclpy.init(args=args)
    node = FakeCups()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
