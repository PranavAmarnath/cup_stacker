"""Blocking MoveIt / controller / gripper helpers for a node spun by a MultiThreadedExecutor.

Motion is deterministic, no random search (RRT): every move is either
  PTP: all joints interpolated together from start to goal (like Pilz PTP), or
  LIN: a straight line of the gripper (MoveIt's /compute_cartesian_path, like Pilz LIN).
Both are collision-checked against MoveIt's planning scene before the arm moves. If the
check fails the move is refused, never replaced by a detour.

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
from moveit_msgs.srv import GetCartesianPath, GetPositionFK, GetPositionIK, GetStateValidity
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

GROUP = 'ur_manipulator'
IK_LINK = 'wrist_3_link'      # same IK target as Lab 5
BASE = 'base_link'
ARM = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
       'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
VEL_MAX = np.pi     # rad/s per joint, UR7e
ACC_MAX = 5.0       # rad/s^2 per joint, ur_moveit_config joint_limits.yaml
# Safety caps on every move, whatever velocity_scale says.
VEL_CAP = np.radians(60.0)      # rad/s per joint
ACC_CAP = np.radians(120.0)     # rad/s^2 per joint
# Largest turn of each joint allowed in one joint (PTP) move. Bigger turns are big sweeping
# motions (the base is limited separately, around the scan pose).
MAX_TURN = {'shoulder_lift_joint': np.radians(120), 'elbow_joint': np.radians(120),
            'wrist_1_joint': np.radians(200), 'wrist_2_joint': np.radians(200),
            'wrist_3_joint': np.radians(200)}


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
        # Hard limit on the base joint: never more than base_window from base_center (the scan
        # pose's base angle), so the arm can't swing around toward the space behind the table.
        self.base_center = None
        self.base_window = np.radians(70.0)
        cb = ReentrantCallbackGroup()
        self.ik_cli = node.create_client(GetPositionIK, '/compute_ik', callback_group=cb)
        self.valid_cli = node.create_client(GetStateValidity, '/check_state_validity',
                                            callback_group=cb)
        self.fk_cli = node.create_client(GetPositionFK, '/compute_fk', callback_group=cb)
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
        raise RuntimeError('No /joint_states. Check the UR driver and enable_comms')

    def wait_for_servers(self, timeout=10.0):
        for cli, name in [(self.ik_cli, '/compute_ik'), (self.valid_cli, '/check_state_validity'),
                          (self.fk_cli, '/compute_fk'), (self.cart_cli, '/compute_cartesian_path')]:
            if not cli.wait_for_service(timeout_sec=timeout):
                raise RuntimeError(f'{name} not available. Make sure MoveIt is running.')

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

    # Planning with IK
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
        r.timeout = DurationMsg(sec=1)   # 0.25 s was too short for sideways (toppled) grasp poses
        res = wait_future(self.ik_cli.call_async(req), 5.0)
        if res is None or res.error_code.val != res.error_code.SUCCESS:
            return None
        return nearest_equivalent(res.solution.joint_state, r.robot_state.joint_state)

    def fk(self, js: JointState):
        """Forward kinematics: wrist_3_link (position, quaternion xyzw) in base_link, or None."""
        req = GetPositionFK.Request()
        req.header.frame_id = BASE
        req.fk_link_names = [IK_LINK]
        req.robot_state.joint_state = js
        res = wait_future(self.fk_cli.call_async(req), 5.0)
        if res is None or res.error_code.val != res.error_code.SUCCESS or not res.pose_stamped:
            return None
        q = res.pose_stamped[0].pose
        return (np.array([q.position.x, q.position.y, q.position.z]),
                np.array([q.orientation.x, q.orientation.y, q.orientation.z, q.orientation.w]))

    def state_valid(self, positions, attached=()):
        """Collision check of one arm configuration (ARM order) against MoveIt's planning
        scene, including the attached gripper/camera boxes and a held cup. (ok, reason)."""
        req = GetStateValidity.Request()
        req.group_name = GROUP
        req.robot_state.joint_state.name = list(ARM)
        req.robot_state.joint_state.position = [float(v) for v in positions]
        req.robot_state.is_diff = True          # keep the attached objects
        req.robot_state.attached_collision_objects = list(attached)
        res = wait_future(self.valid_cli.call_async(req), 5.0)
        if res is None:
            return False, 'no answer from /check_state_validity'
        if res.valid:
            return True, ''
        c = res.contacts[0] if res.contacts else None
        return False, (f'{c.contact_body_1} touches {c.contact_body_2}' if c else 'invalid state')

    def base_ok(self, pan) -> bool:
        """Base angle within the allowed window around the scan pose's base angle."""
        if self.base_center is None:
            return True
        return abs(wrap(pan - self.base_center)) <= self.base_window

    def ptp_clear(self, start: JointState, goal: JointState, attached=(), step=0.02,
                  goal_q=None):
        """Is the straight joint-space path from start to goal allowed and collision-free?
        Checked every `step` rad of the largest joint change. Returns (ok, reason, q0, q1)."""
        a, b = dict(zip(start.name, start.position)), dict(zip(goal.name, goal.position))
        q0 = np.array([a[n] for n in ARM])
        q1 = shortest_goal(q0, np.array([b[n] for n in ARM])) if goal_q is None else goal_q
        # The base moves steadily from q0 to q1, so checking the goal is enough (a start outside
        # the window is allowed, so the arm can always move back into it).
        for i, n in enumerate(ARM):
            if n in MAX_TURN and abs(q1[i] - q0[i]) > MAX_TURN[n]:
                return (False, f'{n} would turn {np.degrees(abs(q1[i] - q0[i])):.0f} deg in one '
                        f'move (limit {np.degrees(MAX_TURN[n]):.0f})', q0, q1)
        if not self.base_ok(q1[0]):
            return (False, f'base would turn {np.degrees(wrap(q1[0] - self.base_center)):.0f} deg '
                    f'from the scan pose (limit {np.degrees(self.base_window):.0f})', q0, q1)
        n = int(np.ceil(float(np.max(np.abs(q1 - q0))) / step))
        for k in range(1, n + 1):
            ok, why = self.state_valid(q0 + (q1 - q0) * k / n, attached)
            if not ok:
                return False, f'blocked at {100 * k / n:.0f}% of the way: {why}', q0, q1
        return True, '', q0, q1

    def ptp(self, target: JointState) -> bool:
        """Point-to-point joint move: every joint goes straight from where it is to its target
        value, all starting and finishing together. Checked for collisions before moving and
        refused (no detour) if anything is hit."""
        start = self.joint_state()
        ok, why, q0, q1 = self.ptp_clear(start, target)
        if float(np.max(np.abs(q1 - q0))) < 1e-3:
            return True
        if not ok:
            # A joint about half a turn off is the same distance either way round; if the
            # slightly shorter way is blocked, the other way is checked the same way (it must
            # also respect MAX_TURN, so it can never be a long sweep).
            for i, n in enumerate(ARM):
                if not 2.5 <= abs(q1[i] - q0[i]) <= np.pi:
                    continue
                alt = q1.copy()
                alt[i] += -2 * np.pi if alt[i] > q0[i] else 2 * np.pi
                if abs(alt[i]) > JOINT_LIMITS.get(n, 2 * np.pi) - LIMIT_MARGIN.get(n, 0.5):
                    continue
                ok2, _, _, _ = self.ptp_clear(start, target, goal_q=alt)
                if ok2:
                    self.log.info(f'PTP: {n} is half a turn off; turning it the other way '
                                  f'({np.degrees(abs(alt[i] - q0[i])):.0f} deg)')
                    ok, q1 = True, alt
                    break
        if not ok:
            self.log.error(f'PTP move {why}; not moving. From {np.round(q0, 2).tolist()} '
                           f'to {np.round(q1, 2).tolist()}')
            return False
        return self.execute(ptp_trajectory(q0, q1, self.velocity_scale))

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
        if len(traj.points) > 0:
            # The path must start where the arm is (no full-turn jump at the first point).
            now = dict(zip(*(lambda js: (js.name, js.position))(self.joint_state())))
            first = dict(zip(traj.joint_names, traj.points[0].positions))
            jump0 = max(abs(first[n] - now[n]) for n in first if n in now)
            if jump0 > self.max_joint_jump:
                self.log.error(f'Cartesian path starts {jump0:.2f} rad away from the arm; '
                               'not using it')
                return None, 0.0
        if any(not self.base_ok(pt.positions[traj.joint_names.index('shoulder_pan_joint')])
               for pt in traj.points):
            self.log.error('Cartesian path turns the base past its limit; not using it')
            return None, 0.0
        # jump_threshold 0 disables MoveIt's own check, so an IK branch flip between two
        # waypoints would execute as a fast wrist swing. Reject those paths.
        if len(traj.points) > 1:
            q = np.array([pt.positions for pt in traj.points])
            jump = float(np.max(np.abs(np.diff(q, axis=0))))
            if jump > self.max_joint_jump:
                self.log.error(f'Cartesian path has a {jump:.2f} rad joint jump; not using it')
                return None, 0.0
        return self._slow_down(traj), float(res.fraction)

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
        at full speed. Stretch them in time by 1/velocity_scale, and more if any joint would
        still exceed VEL_CAP (near a singularity a straight line can need fast joints)."""
        k = 1.0 / max(self.velocity_scale, 0.05)
        if len(traj.points) > 1:
            t = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9
                          for p in traj.points]) * k
            q = np.array([p.positions for p in traj.points])
            dt = np.maximum(np.diff(t), 1e-6)
            vpeak = float(np.max(np.abs(np.diff(q, axis=0)) / dt[:, None]))
            if vpeak > VEL_CAP:
                k *= vpeak / VEL_CAP
        for pt in traj.points:
            t = (pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9) * k
            pt.time_from_start = DurationMsg(sec=int(t), nanosec=int((t % 1) * 1e9))
            pt.velocities = [v / k for v in pt.velocities]
            pt.accelerations = [a / k ** 2 for a in pt.accelerations]
        return traj

    def move_joints(self, target: JointState) -> bool:
        return self.ptp(target)

    def move_linear(self, poses, min_fraction=0.95, avoid_collisions=True, attempts=3) -> bool:
        # The Cartesian path uses randomized IK too: a partial path often completes on retry.
        start = self.joint_state()
        traj, frac = None, 0.0
        for i in range(attempts):
            traj, frac = self.cartesian(poses, avoid_collisions=avoid_collisions)
            if traj is not None and frac >= min_fraction:
                return self.execute(traj)
            self.log.warn(f'Cartesian path only {frac * 100:.0f}% feasible '
                          f'(attempt {i + 1}/{attempts})')
        why = self.why_line_stops(start, poses[-1], traj, frac) if traj is not None else ''
        self.log.error('Cartesian path failed' + (f': at {frac * 100:.0f}% {why}' if why else ''))
        return False

    def why_line_stops(self, start: JointState, goal, traj, frac) -> str:
        """Why a straight line stopped: test the first step past the last reachable point.
        IK there (without collision checking): none -> out of reach / singular; a big jump ->
        another arm configuration; else the state's joint-limit, collision or wrist checks."""
        try:
            p0 = self.fk(start)
            if p0 is None:
                return ''
            g_pos, g_quat = np.asarray(goal[0], float), np.asarray(goal[1], float)
            length = float(np.linalg.norm(g_pos - p0[0]))
            t = min(1.0, frac + (0.005 / length if length > 0.01 else 0.02))
            pos = p0[0] + t * (g_pos - p0[0])
            quat = Slerp([0, 1], Rotation.from_quat([p0[1], g_quat]))(t).as_quat()
            now = dict(zip(start.name, start.position))
            last = JointState(name=list(traj.joint_names),
                              position=(list(traj.points[-1].positions) if traj.points
                                        else [now[n] for n in traj.joint_names]))
            sol = self.ik(pos, quat, seed=last, avoid_collisions=False)
            if sol is None:
                return 'no IK solution for the next step (out of reach or at a singularity)'
            a, b = dict(zip(last.name, last.position)), dict(zip(sol.name, sol.position))
            jumps = {n: abs(b[n] - a[n]) for n in ARM if n in a and n in b}
            j, d = max(jumps.items(), key=lambda kv: kv[1])
            if d > self.max_joint_jump:
                return f'the next step needs another arm configuration ({j} jumps {d:.2f} rad)'
            for n in ARM:
                lim = JOINT_LIMITS.get(n, 2 * np.pi)
                if abs(b[n]) > lim - 0.05:
                    return f'{n} reaches its limit ({b[n]:.2f} rad)'
            ok, why = self.state_valid([b[n] for n in ARM])
            if not ok:
                return f'collision: {why}'
            if abs(np.sin(b['wrist_2_joint'])) < 0.1:
                return 'near the wrist singularity (wrist 2 close to 0 or 180 deg)'
            return 'IK step failed (likely near a singularity, or timed out)'
        except Exception as e:      # diagnosis must never break the task
            return '(could not diagnose: ' + repr(e) + ')'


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
# How far inside its limit a joint is kept. Not the base: it has its own window (base_window)
# around the scan pose, and on the real arm the scan pose reads 4.71 rad, so stack-side cups
# need the base up to ~5.9 rad, within 0.5 rad of +2pi.
LIMIT_MARGIN = {'shoulder_pan_joint': 0.0}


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
            mg = LIMIT_MARGIN.get(n, margin)
            roomy = [o for o in opts if abs(o) <= lim - mg] or opts
            q = min(roomy, key=lambda o: abs(o - ref[n]))
        out.append(float(q))
    sol.position = out
    return sol


def wrap(a):
    """Angle wrapped to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def shortest_goal(q0, q1, margin=0.5):
    """Per joint, the goal angle q1 or q1 +/- 2pi nearest the start q0: the same pose, reached
    without turning a joint a full circle. Angles at least `margin` inside the joint limit are
    preferred (a joint parked at its limit can't turn further, and the next straight-line move
    then needs another arm configuration)."""
    out = np.array(q1, float)
    for i, n in enumerate(ARM):
        lim = JOINT_LIMITS.get(n, 2 * np.pi)
        opts = [q1[i] + 2 * np.pi * k for k in (-1, 0, 1) if abs(q1[i] + 2 * np.pi * k) <= lim]
        mg = LIMIT_MARGIN.get(n, margin)
        roomy = [o for o in opts if abs(o) <= lim - mg] or opts
        out[i] = min(roomy, key=lambda o: abs(o - q0[i]))
    return out


def ptp_trajectory(q0, q1, velocity_scale=1.0, dt=0.02) -> JointTrajectory:
    """Joint trajectory from q0 to q1 (ARM order) along a straight line in joint space, with a
    smooth quintic time profile (zero speed and acceleration at both ends). Duration: the
    slowest joint stays within VEL_MAX and ACC_MAX scaled by velocity_scale."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = q1 - q0
    dmax = float(np.max(np.abs(d)))
    k = max(velocity_scale, 0.05)
    vmax, amax = min(VEL_MAX * k, VEL_CAP), min(ACC_MAX * k, ACC_CAP)
    # quintic s(tau) = 10t^3 - 15t^4 + 6t^5: peak speed 1.875 d/T, peak accel 5.77 d/T^2
    T = max(1.875 * dmax / vmax, np.sqrt(5.7735 * dmax / amax), 0.5)
    traj = JointTrajectory(joint_names=list(ARM))
    n = max(2, int(np.ceil(T / dt)))
    for i in range(1, n + 1):
        tau = i / n
        sp = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
        sv = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / T
        sa = (60 * tau - 180 * tau ** 2 + 120 * tau ** 3) / T ** 2
        t = tau * T
        pt = JointTrajectoryPoint(positions=[float(v) for v in q0 + d * sp],
                                  velocities=[float(v) for v in d * sv],
                                  accelerations=[float(v) for v in d * sa])
        pt.time_from_start = DurationMsg(sec=int(t), nanosec=int((t % 1) * 1e9))
        traj.points.append(pt)
    return traj


def joint_distance(a: JointState, b: JointState) -> float:
    da = dict(zip(a.name, a.position))
    return float(max(abs(da[n] - p) for n, p in zip(b.name, b.position) if n in da))


def np3(p):
    return np.array([p.x, p.y, p.z])
