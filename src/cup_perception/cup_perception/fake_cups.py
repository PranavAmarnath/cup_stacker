"""Stand-in for the camera + gripper, to test the task with the UR driver's fake hardware.

    ros2 run cup_perception fake_cups --ros-args --params-file <params.yaml> -p scene:=random:4:1

Publishes /cups from a synthetic scene run through the real detector (same message as
cup_perception), and serves a fake /toggle_gripper. When the gripper closes, the cup nearest
the fingertips goes with the gripper; when it opens, the cup is stacked (over the stack) or put
back on the table in its new pose (upright if it was turned mouth-up), so recoveries are tested.

scene: "default" (2 upright + 2 toppled), "random:<n>:<seed>", or an exact layout
"cups:<state>,<x>,<y>,<yaw>;..." (yaw = direction the opening faces, toppled only).
"""
from dataclasses import replace

import numpy as np
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation as R
from std_srvs.srv import Trigger
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener

from cup_interfaces.msg import CupArray
from cup_perception.cup_detector import DetectorParams, detect_cups, UNKNOWN, UPRIGHT
from cup_perception.perception_node import cups_to_msg, view_box
from cup_perception.synthetic import make_scene

# 2 upright + 2 toppled where the README says to put them (toppled: x < 0, near, facing the robot).
DEFAULT = [('upright', (0.10, 0.62), 0.0), ('upright', (0.18, 0.75), 0.0),
           ('toppled', (-0.12, 0.56), -1.36), ('toppled', (-0.17, 0.70), -1.33)]


def random_scene(n, seed, x_range, y_range):
    rng = np.random.default_rng(seed)
    lo = [x_range[0] + 0.05, y_range[0] + 0.05]
    hi = [x_range[1] - 0.05, y_range[1] - 0.05]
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
        xr = (float(dp('workspace_x_min', -0.27).value), float(dp('workspace_x_max', 0.30).value))
        yr = (float(dp('workspace_y_min', 0.45).value), float(dp('workspace_y_max', 0.82).value))
        view_x, view_y = view_box(self)
        # The "real" stack, deliberately not at stack_x/stack_y, so the task has to find it.
        self.stack_xy = np.array([float(dp('fake_stack_x', 0.48).value),
                                  float(dp('fake_stack_y', 0.66).value)])
        n_stack = int(dp('fake_stack_count', 0).value)
        self.pitch = float(dp('nest_pitch', 0.0065).value)
        self.gripper_length = float(dp('gripper_length', 0.160).value)
        scene_arg = str(dp('scene', 'default').value)

        if scene_arg.startswith('random'):
            _, n, seed = (scene_arg.split(':') + ['4', '0'])[:3]
            scene = random_scene(int(n), int(seed), xr, yr)
        elif scene_arg.startswith('cups:'):     # cups:toppled,-0.1,0.68,-1.7;upright,0.1,0.7,0
            scene = []
            for item in scene_arg[5:].split(';'):
                st, x, y, yaw = item.split(',')
                scene.append((st.strip(), (float(x), float(y)), float(yaw)))
        else:
            scene = DEFAULT
        stack = [('stack', tuple(self.stack_xy), n_stack)] if n_stack > 0 else []
        pts = make_scene(scene + stack, table_z=table_z, x_range=view_x, y_range=view_y,
                         pitch=self.pitch)
        self.cups, self.table_z, _ = detect_cups(
            pts, DetectorParams(table_z_prior=table_z, x_range=view_x, y_range=view_y))
        self.get_logger().info(
            f'Fake scene: {[(s, tuple(np.round(xy, 2))) for s, xy, _ in scene]} + stack of '
            f'{n_stack} at {tuple(np.round(self.stack_xy, 2))} -> detected '
            f'{[c.state for c in self.cups]}')

        self.pub = self.create_publisher(CupArray, '/cups', 1)
        self.create_timer(0.5, self.publish)

        self.is_open = bool(dp('gripper_starts_open', True).value)
        self.held = None
        self.cup_height = float(dp('cup_height', [0.120]).value[0])
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        if bool(dp('fake_gripper', True).value):
            self.create_service(Trigger, '/toggle_gripper', self.toggle)
        # Test disturbances: `ros2 param set /fake_cups stack_shift "[dx, dy]"` nudges the stack.
        dp('stack_shift', [0.0, 0.0])
        self.add_on_set_parameters_callback(self._on_params)

    def _on_params(self, params):
        for prm in params:
            if prm.name == 'stack_shift':
                d = np.array([float(v) for v in prm.value][:2])
                st = [i for i, c in enumerate(self.cups)
                      if np.linalg.norm(c.footprint_xy - self.stack_xy) < 0.03]
                if st:
                    c = self.cups[st[0]]
                    self.cups[st[0]] = replace(
                        c, rim_center=c.rim_center + [d[0], d[1], 0.0],
                        footprint_xy=c.footprint_xy + d)
                self.stack_xy = self.stack_xy + d
                self.get_logger().info(f'Stack shifted by {np.round(d, 3)} to '
                                       f'{np.round(self.stack_xy, 3)}')
        return SetParametersResult(successful=True)

    def publish(self):
        header = Header(frame_id='base_link', stamp=self.get_clock().now().to_msg())
        self.pub.publish(cups_to_msg(self.cups, self.table_z, header))

    def toggle(self, _req, res):
        self.is_open = not self.is_open
        res.success, res.message = True, 'open' if self.is_open else 'closed'
        self.get_logger().info(f'Gripper {res.message}')
        if self.is_open:
            self.put_back()
        else:
            self.take()
        return res

    def wrist(self):
        try:
            tf = self.tf_buffer.lookup_transform('base_link', 'wrist_3_link', Time())
        except TransformException as ex:
            self.get_logger().warn(f'No TF to wrist_3_link: {ex}')
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        return np.array([t.x, t.y, t.z]), R.from_quat([q.x, q.y, q.z, q.w])

    def take(self):
        """Gripper closed: the cup nearest the fingertips goes with the gripper."""
        w = self.wrist()
        if w is None or not self.cups:
            return
        tip = w[0] + self.gripper_length * w[1].apply([0, 0, 1])
        d = [np.linalg.norm(c.rim_center - tip) for c in self.cups]
        i = int(np.argmin(d))
        if d[i] < 0.08:                       # fingertip is within a rim radius or so
            c = self.cups.pop(i)
            self.held = (c, *w)
            self.get_logger().info(f'Picked {c.state} cup at {np.round(c.rim_center, 3)} '
                                   f'(fingertip {d[i] * 1000:.0f} mm from rim center)')
        else:
            self.get_logger().warn(f'Gripper closed {d[i] * 1000:.0f} mm from the nearest rim '
                                   'center; no cup taken (the grasp would have missed)')

    def put_back(self):
        """Gripper opened: the held cup moved rigidly with the wrist. Over the stack it counts
        as stacked; anywhere else it lands upright (mouth-up) or on its side."""
        if self.held is None:
            return
        c, p0, r0 = self.held
        self.held = None
        w = self.wrist()
        if w is None:
            return
        rel = w[1] * r0.inv()
        rim = w[0] + rel.apply(c.rim_center - p0)
        axis = rel.apply(c.axis)
        if np.linalg.norm(rim[:2] - self.stack_xy) < 0.12:
            err = np.linalg.norm(rim[:2] - self.stack_xy) * 1000
            st = [i for i, s in enumerate(self.cups)
                  if np.linalg.norm(s.footprint_xy - self.stack_xy) < 0.03]
            if st:                                  # the stack grows by one nest pitch
                s = self.cups[st[0]]
                self.cups[st[0]] = replace(s, rim_center=s.rim_center + [0, 0, self.pitch],
                                           length=s.length + self.pitch)
            else:                                   # no stack yet: this cup starts it
                self.stack_xy = rim[:2].copy()
                self.cups.append(replace(
                    c, state=UPRIGHT, axis=np.array([0.0, 0.0, 1.0]),
                    rim_center=np.array([rim[0], rim[1], self.table_z + self.cup_height]),
                    length=self.cup_height, footprint_xy=rim[:2].copy(),
                    footprint_radius=c.rim_radius + 0.005, confidence=0.9))
                self.get_logger().info(f'New stack started at {np.round(rim[:2], 3)}')
            self.get_logger().info(f'Released over the stack: stacked (cup center {err:.1f} mm '
                                   f'from the stack axis, cup axis tilt '
                                   f'{np.degrees(np.arccos(np.clip(axis[2], -1, 1))):.1f} deg)')
            return
        if axis[2] > 0.9:
            new = replace(c, state=UPRIGHT, axis=np.array([0.0, 0.0, 1.0]),
                          rim_center=np.array([rim[0], rim[1], self.table_z + self.cup_height]),
                          length=self.cup_height, footprint_xy=rim[:2].copy(),
                          footprint_radius=c.rim_radius + 0.005, confidence=0.9)
        elif abs(axis[2]) < 0.4:
            shift = rim[:2] - c.rim_center[:2]
            new = replace(c, rim_center=np.array([rim[0], rim[1], c.rim_center[2]]),
                          footprint_xy=c.footprint_xy + shift)
        else:
            new = replace(c, state=UNKNOWN, rim_center=rim, footprint_xy=rim[:2].copy())
        self.cups.append(new)
        self.get_logger().info(f'Released away from the stack: cup back on the table, '
                               f'{new.state} at {np.round(new.rim_center, 3)}')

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
