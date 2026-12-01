"""Blocking MoveIt / controller / gripper helpers for a node spun by a MultiThreadedExecutor.

Built from the Lab 3 (Cartesian path, controller switch) and Lab 5 (IK, joint planning,
gripper toggle) code, but every call blocks on its future from a worker thread instead of
chaining callbacks, so the task logic reads top to bottom.

IMPORTANT: call these from a worker thread, never from inside a ROS callback, and spin the
node with a MultiThreadedExecutor (see stack_task.main).
"""
import threading
import time

import numpy as np
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import Constraints, JointConstraint
from moveit_msgs.srv import GetCartesianPath, GetMotionPlan, GetPositionIK
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

GROUP = 'ur_manipulator'
IK_LINK = 'wrist_3_link'      # same IK target as Lab 5
BASE = 'base_link'


def wait_future(future, timeout: float):
    """Block until a future finishes (the executor resolves it on another thread)."""
    end = time.monotonic() + timeout
    while not future.done():
        if time.monotonic() > end:
            return None
        time.sleep(0.005)
    return future.result()


def make_pose(pos, quat) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in pos)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (float(v) for v in quat)
    return p


class Motion:
    def __init__(self, node, velocity_scale: float = 0.2,
                 controller: str = 'scaled_joint_trajectory_controller',
                 max_joint_jump: float = 0.35):
        self.node = node
        self.log = node.get_logger()
        self.velocity_scale = velocity_scale
        self.controller = controller
        self.max_joint_jump = max_joint_jump     # rad between consecutive Cartesian points
        cb = ReentrantCallbackGroup()
        self.ik_cli = node.create_client(GetPositionIK, '/compute_ik', callback_group=cb)
        self.plan_cli = node.create_client(GetMotionPlan, '/plan_kinematic_path', callback_group=cb)
        self.cart_cli = node.create_client(GetCartesianPath, '/compute_cartesian_path',
                                           callback_group=cb)
        self.switch_cli = node.create_client(SwitchController,
                                             '/controller_manager/switch_controller',
                                             callback_group=cb)
        self.exec_ac = ActionClient(node, FollowJointTrajectory,
                                    f'/{controller}/follow_joint_trajectory',
                                    callback_group=cb)
        self._js = None
        self._js_lock = threading.Lock()
        node.create_subscription(JointState, '/joint_states', self._on_js, 10, callback_group=cb)

    # ------------------------------------------------------------------ state
    def _on_js(self, msg):
        with self._js_lock:
            self._js = msg

    def joint_state(self, timeout=5.0) -> JointState:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._js_lock:
                if self._js is not None:
                    return self._js
            time.sleep(0.02)
        raise RuntimeError('No /joint_states. Is the UR driver running and enable_comms on?')

    def wait_for_servers(self, timeout=120.0):
        # Launched together with MoveIt (bringup), so MoveIt may still be starting up.
        end = time.monotonic() + timeout
        for cli, name in [(self.ik_cli, '/compute_ik'), (self.plan_cli, '/plan_kinematic_path'),
                          (self.cart_cli, '/compute_cartesian_path')]:
            while not cli.wait_for_service(timeout_sec=5.0):
                if time.monotonic() > end:
                    raise RuntimeError(f'{name} not available. Is MoveIt running?')
                self.log.info(f'Waiting for MoveIt ({name})...')

    def switch_to_trajectory_controller(self):
        """After freedrive, the trajectory controller may be inactive (Lab 3/5)."""
        if not self.switch_cli.wait_for_service(timeout_sec=3.0):
            self.log.warn('No controller_manager; assuming trajectory controller is active')
            return
        req = SwitchController.Request()
        others = {'scaled_joint_trajectory_controller', 'joint_trajectory_controller'}
        req.activate_controllers = [self.controller]
        req.deactivate_controllers = ['freedrive_mode_controller', 'forward_position_controller',
                                      'forward_velocity_controller',
                                      *sorted(others - {self.controller})]
        req.strictness = SwitchController.Request.BEST_EFFORT
        req.activate_asap = True
        res = wait_future(self.switch_cli.call_async(req), 5.0)
        if res is None or not res.ok:
            self.log.warn(f'Could not switch to {self.controller}')

    # ------------------------------------------------------------------ planning
    def ik(self, pos, quat, seed: JointState = None, avoid_collisions=True, attached=()):
        """IK for wrist_3_link at (pos, quat xyzw). Returns JointState or None.
        attached: extra AttachedCollisionObjects (e.g. a cup we will be holding there)."""
        req = GetPositionIK.Request()
        r = req.ik_request
        r.group_name = GROUP
        r.ik_link_name = IK_LINK
        r.robot_state.joint_state = seed if seed is not None else self.joint_state()
        # is_diff: apply the seed on top of MoveIt's current state. With is_diff=False MoveIt
        # drops the attached gripper/camera/cup boxes, so IK would not check them for collisions.
        r.robot_state.is_diff = True
        r.robot_state.attached_collision_objects = list(attached)
        r.pose_stamped = PoseStamped()
        r.pose_stamped.header.frame_id = BASE
        r.pose_stamped.pose = make_pose(pos, quat)
        r.avoid_collisions = avoid_collisions
        r.timeout = DurationMsg(sec=1)
        res = wait_future(self.ik_cli.call_async(req), 5.0)
        if res is None or res.error_code.val != res.error_code.SUCCESS:
            return None
        return nearest_equivalent(res.solution.joint_state, r.robot_state.joint_state)

    def plan_to_joints(self, target: JointState, tol=0.01):
        req = GetMotionPlan.Request()
        m = req.motion_plan_request
        m.group_name = GROUP
        m.allowed_planning_time = 5.0
        m.num_planning_attempts = 3
        m.planner_id = 'RRTConnectkConfigDefault'
        m.max_velocity_scaling_factor = self.velocity_scale
        m.max_acceleration_scaling_factor = self.velocity_scale
        c = Constraints()
        arm_joints = [n for n in target.name if n in (
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')]
        for name, pos in zip(target.name, target.position):
            if name in arm_joints:
                c.joint_constraints.append(JointConstraint(
                    joint_name=name, position=float(pos), tolerance_above=tol,
                    tolerance_below=tol, weight=1.0))
        m.goal_constraints.append(c)
        res = wait_future(self.plan_cli.call_async(req), 10.0)
        if res is None or res.motion_plan_response.error_code.val != 1:
            return None
        return res.motion_plan_response.trajectory.joint_trajectory

    def cartesian(self, poses, max_step=0.005, avoid_collisions=True):
        """Straight-line path for wrist_3_link through poses [(pos, quat), ...].

        Returns (joint_trajectory, fraction). Starts from the current state (Lab 3 style).
        """
        req = GetCartesianPath.Request()
        req.header.frame_id = BASE
        req.header.stamp = self.node.get_clock().now().to_msg()
        req.start_state.is_diff = True
        req.group_name = GROUP
        req.link_name = IK_LINK
        req.waypoints = [make_pose(p, q) for p, q in poses]
        req.max_step = max_step
        req.jump_threshold = 0.0
        req.avoid_collisions = avoid_collisions
        res = wait_future(self.cart_cli.call_async(req), 10.0)
        if res is None:
            return None, 0.0
        traj = res.solution.joint_trajectory
        # jump_threshold 0 disables MoveIt's own check, so an IK branch flip between two
        # waypoints would execute as a fast wrist swing. Reject those paths.
        if len(traj.points) > 1:
            q = np.array([pt.positions for pt in traj.points])
            jump = float(np.max(np.abs(np.diff(q, axis=0))))
            if jump > self.max_joint_jump:
                self.log.error(f'Cartesian path has a {jump:.2f} rad joint jump; not using it')
                return None, 0.0
        return self._slow_down(traj), float(res.fraction)

    # ------------------------------------------------------------------ execution
    def execute(self, traj, timeout=60.0) -> bool:
        if traj is None or len(traj.points) == 0:
            return False
        if not self.exec_ac.wait_for_server(timeout_sec=5.0):
            self.log.error('Trajectory controller action server not available')
            return False
        goal = FollowJointTrajectory.Goal(trajectory=traj)
        handle = wait_future(self.exec_ac.send_goal_async(goal), 5.0)
        if handle is None or not handle.accepted:
            self.log.error('Trajectory goal rejected')
            return False
        res = wait_future(handle.get_result_async(), timeout)
        if res is None:
            self.log.error('Trajectory timed out; cancelling')
            handle.cancel_goal_async()
            return False
        ok = res.result.error_code == FollowJointTrajectory.Result.SUCCESSFUL
        if not ok:
            self.log.error(f'Trajectory failed: {res.result.error_string}')
        return ok

    def _slow_down(self, traj):
        """Humble's /compute_cartesian_path has no velocity scaling, so its paths come back
        at full speed. Stretch them in time by 1/velocity_scale."""
        k = 1.0 / max(self.velocity_scale, 0.05)
        for pt in traj.points:
            t = (pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9) * k
            pt.time_from_start = DurationMsg(sec=int(t), nanosec=int((t % 1) * 1e9))
            pt.velocities = [v / k for v in pt.velocities]
            pt.accelerations = [a / k ** 2 for a in pt.accelerations]
        return traj

    def move_joints(self, target: JointState, attempts: int = 3) -> bool:
        # RRTConnect is randomized: a 5 s attempt that fails often succeeds right after.
        for i in range(attempts):
            traj = self.plan_to_joints(target)
            if traj is not None:
                return self.execute(traj)
            self.log.warn(f'Joint-space planning attempt {i + 1}/{attempts} failed')
        self.log.error('Joint-space planning failed')
        return False

    def move_linear(self, poses, min_fraction=0.95, avoid_collisions=True, attempts=3) -> bool:
        # The Cartesian path uses randomized IK too: a partial path often completes on retry.
        for i in range(attempts):
            traj, frac = self.cartesian(poses, avoid_collisions=avoid_collisions)
            if traj is not None and frac >= min_fraction:
                return self.execute(traj)
            self.log.warn(f'Cartesian path only {frac * 100:.0f}% feasible '
                          f'(attempt {i + 1}/{attempts})')
        self.log.error('Cartesian path failed')
        return False


class Gripper:
    """Lab 5 /toggle_gripper wrapper that remembers whether the gripper is open.

    The service only toggles, so the starting state must be right: make sure the gripper is
    open before starting (call /toggle_gripper once if not), or set gripper_starts_open:=false.
    """

    def __init__(self, node, service='/toggle_gripper', starts_open=True, settle=1.0):
        self.node = node
        self.cli = node.create_client(Trigger, service,
                                      callback_group=ReentrantCallbackGroup())
        self.is_open = starts_open
        self.settle = settle

    def _toggle(self) -> bool:
        if not self.cli.wait_for_service(timeout_sec=5.0):
            self.node.get_logger().error('Gripper service not available')
            return False
        res = wait_future(self.cli.call_async(Trigger.Request()), 5.0)
        time.sleep(self.settle)
        if res is None:
            return False
        self.is_open = not self.is_open
        return True

    def open(self) -> bool:
        return True if self.is_open else self._toggle()

    def close(self) -> bool:
        return True if not self.is_open else self._toggle()


# ur_description joint limits (UR7e): +/-2pi except the elbow, which is limited to +/-pi.
JOINT_LIMITS = {'elbow_joint': np.pi}


def nearest_equivalent(sol: JointState, seed: JointState, margin: float = 0.5) -> JointState:
    """UR joints turn +/-2pi, so q and q +/- 2pi are the same pose. IK can return either; take
    the one nearest the seed so the planner is not asked to spin a joint a full turn (a long,
    sweeping move that may hit the wall or computer). Prefer values at least `margin` inside
    the joint limit, so the straight-line moves that follow have room to turn."""
    ref = dict(zip(seed.name, seed.position))
    out = []
    for n, q in zip(sol.name, sol.position):
        if n in ref:
            lim = JOINT_LIMITS.get(n, 2 * np.pi)
            opts = [q + 2 * np.pi * k for k in (-1, 0, 1) if abs(q + 2 * np.pi * k) <= lim]
            roomy = [o for o in opts if abs(o) <= lim - margin] or opts
            q = min(roomy, key=lambda o: abs(o - ref[n]))
        out.append(float(q))
    sol.position = out
    return sol


def joint_distance(a: JointState, b: JointState) -> float:
    da = dict(zip(a.name, a.position))
    return float(max(abs(da[n] - p) for n, p in zip(b.name, b.position) if n in da))


def np3(p):
    return np.array([p.x, p.y, p.z])
