"""Cup stacking task node.

Loop:  look (scan pose) -> pick the allowed cup closest to the stack -> carry -> nest on the stack -> look
Re-detecting after every cup makes it closed-loop: knocked or missed cups get picked up again.

Phases (the `phase` parameter, by name or number, matching the project plan):
  1  one_upright   one upright cup -> stack
  2  all_upright   all upright cups -> stack
  3  plan_only     detection + grasp planning only, nothing moves (check in RViz)
     scan_pose     only move the arm to scan_joints, then exit (setup and calibration)
  4  one_toppled   one toppled cup: side pinch through the opening, rotate mouth-up, -> stack
  5  all_cups      everything: upright and toppled cups -> stack
  custom         use allowed_states / max_cups / dry_run as given

The scan pose is scan_joints (the lab tuck pose by default), or the current pose if unset.
"""
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseArray, Vector3
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from cup_interfaces.msg import Cup, CupArray
from cup_manipulation import grasp_geometry as gg
from cup_manipulation.motion import Gripper, Motion, make_pose, np3
from cup_manipulation.scene import Scene, held_cup_object

ARM_JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
              'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
STATE_NAMES = {Cup.UPRIGHT: 'upright', Cup.TOPPLED: 'toppled', Cup.UNKNOWN: 'unknown'}
# name: (allowed states, max cups (0 = all), dry run)
PHASES = {
    'one_upright': (['upright'], 1, False),
    'all_upright': (['upright'], 0, False),
    'plan_only': (['upright', 'toppled'], 0, True),
    'one_toppled': (['toppled'], 1, False),
    'all_cups': (['upright', 'toppled'], 0, False),
}
PHASE_NUMBERS = {str(i + 1): name for i, name in enumerate(PHASES)}


class PickPlacePlan:
    """Everything needed to execute one cup, all IK-checked before the arm moves."""

    def __init__(self):
        self.grasp = None
        self.above_js = None          # above the pre-grasp at carry height (None: not needed)
        self.pregrasp_pose = None
        self.pregrasp_js = None
        self.grasp_pose = None
        self.lift_pose = None
        self.lift_js = None
        self.reorient_pose = None     # toppled only
        self.reorient_js = None
        self.wrist_turn = False       # mouth-up is a single wrist-joint turn
        self.carry_stack_js = None    # over the stack at carry height
        self.above_stack_js = None
        self.above_stack_pose = None
        self.release_pose = None
        self.righting = False         # toppled_mode right_in_place: set down upright, no stack
        self.setdown_pose = None
        self.setdown_rim_xy = None
        self.backoff_pose = None
        self.fingertips = []          # for RViz


class StackTask(Node):
    def __init__(self):
        super().__init__('stack_task')
        dp = self.declare_parameter
        phase = str(dp('phase', 'plan_only',
                       ParameterDescriptor(dynamic_typing=True)).value)
        phase = PHASE_NUMBERS.get(phase, phase)          # accept 1-5 too
        if phase not in PHASES and phase not in ('custom', 'scan_pose'):
            raise ValueError(f'Unknown phase "{phase}". Use one of {list(PHASES)}, scan_pose '
                             'or custom.')
        allowed = list(dp('allowed_states', ['upright']).value)
        max_cups = int(dp('max_cups', 1).value)
        dry_run = bool(dp('dry_run', False).value)
        if phase in PHASES:
            allowed, max_cups, dry_run = PHASES[phase]
            dry_run = dry_run or bool(self.get_parameter('dry_run').value)
        self.phase, self.allowed, self.max_cups, self.dry_run = phase, allowed, max_cups, dry_run

        self.table_z = float(dp('table_z', -0.16).value)
        # Added to every height perception reports (camera TF height error), see README.
        self.z_offset = float(dp('perception_z_offset', 0.0).value)
        self.cup_height = float(dp('cup_height', [0.120]).value[0])
        self.cup_rim_r = float(dp('cup_rim_radius', [0.04875]).value[0])
        self.pitch = float(dp('nest_pitch', 0.0065).value)
        # detect_stack false (default, simplest): the stack is started empty at stack_x/stack_y
        # and its height is counted. true: it is found in the point cloud inside the stack zone
        # every scan (position, height, cup count); stack_x/stack_y are then only the fallback.
        self.detect_stack = bool(dp('detect_stack', False).value)
        # track_stack (with detect_stack false): follow the stack's POSITION in the point cloud
        # each scan (it may be nudged), but keep COUNTING its height (measuring it is unreliable).
        self.track_stack = bool(dp('track_stack', True).value)
        # Before planning a cup, check once that the gripper can get over the stack.
        self.check_stack_reach = bool(dp('check_stack_reach', True).value)
        # Stack height: measured and self-calibrated (the camera under-reads rims, so the offset
        # is learned right after each placement, when the count is known for sure).
        self.stack_bias = None          # true top - measured top (m)
        self._count_votes = []          # measured counts that disagreed, last scans
        self.stack_zone = (float(dp('stack_zone_x_min', 0.40).value),
                           float(dp('stack_zone_x_max', 0.56).value),
                           float(dp('stack_zone_y_min', 0.45).value),
                           float(dp('stack_zone_y_max', 0.72).value))
        self.stack_xy = np.array([float(dp('stack_x', 0.48).value),
                                  float(dp('stack_y', 0.56).value)])
        # 0 = no starter cups: if no stack is seen, the first cup starts one at stack_x/stack_y.
        self.stack_count = int(dp('stack_initial_count', 0).value)
        self.stack_top = None          # measured top rim z (None = not seen yet)
        self.stack_id = None           # the Cup message seen as the stack this scan
        cam = [float(v) for v in dp('camera_xyz', [-0.025, 0.13, 0.0]).value]
        self.gripper_model = gg.GripperModel(
            length=float(dp('gripper_length', 0.160).value),
            jaw_axis_angle_deg=float(dp('jaw_axis_angle_deg', 0.0).value),
            open_width=float(dp('gripper_stroke', 0.050).value),
            mount_dir=(cam[0], cam[1], 0.0))   # camera mount offset in wrist_3_link (Lab 5 TF)
        self.gripper_width = float(dp('gripper_width', 0.075).value)
        # Grip the wall below the rolled lip, not the lip: the finger pads end lip_clearance
        # below the lip, and the pinch is aimed at the wall radius at mid-pad.
        lip_w = float(dp('rim_lip_width', 0.0035).value)
        lip_h = float(dp('rim_lip_height', 0.0038).value)
        pad_h = float(dp('finger_pad_height', 0.020).value)
        lip_clear = float(dp('lip_clearance', 0.005).value)
        self.depth = float(dp('grasp_depth', 0.0).value) or gg.lip_clear_depth(
            lip_h, lip_clear, pad_h)
        cup_base_r = float(dp('cup_base_radius', [0.03165]).value[0])
        self.pinch_inset = gg.wall_inset(self.cup_rim_r, cup_base_r, self.cup_height, lip_w,
                                         lip_h, self.depth - pad_h / 2)
        self.get_logger().info(
            f'Grasp: finger ends {self.depth * 1000:.1f} mm below the rim, pad top '
            f'{(self.depth - pad_h - lip_h) * 1000:.1f} mm below the lip, aimed '
            f'{self.pinch_inset * 1000:.1f} mm inside the rim radius (at the wall)')
        
        self.standoff = float(dp('pregrasp_standoff', 0.08).value)
        self.carry_height = float(dp('carry_height', 0.30).value)
        # Toppled cups are lifted this much higher, so they can swing down mouth-up.
        self.toppled_extra_lift = float(dp('toppled_extra_lift', 0.12).value)
        self.release_clearance = float(dp('release_clearance', 0.01).value)
        self.min_conf = float(dp('min_confidence', 0.3).value)
        self.toppled_mode = str(dp('toppled_mode', 'right_in_place').value)
        if self.toppled_mode not in ('right_in_place', 'right_and_stack'):
            raise ValueError('right_in_place or right_and_stack are the only options')
        
        self.ws = (float(dp('workspace_x_min', -0.27).value), float(dp('workspace_x_max', 0.30).value),
                   float(dp('workspace_y_min', 0.45).value), float(dp('workspace_y_max', 0.82).value))
        self.righted_xy = []
        # Straight below the camera at the scan pose it looks INTO an upright cup and sees only
        # the thin rim, so it may miss it: righted cups are never set down within this radius.
        self.camera_blind_radius = float(dp('camera_blind_radius', 0.12).value)
        self.cam_xy = None
        # Righted cups are set down at least this far from the robot (y), well inside the view.
        self.setdown_y_min = float(dp('setdown_y_min', 0.48).value)
        self.settle = float(dp('settle_time', 1.0).value)
        self.scan_joints = list(dp('scan_joints', [0.0]).value)
        self.camera_box = (list(dp('camera_box_size', [0.10, 0.08, 0.06]).value),
                           list(dp('camera_box_center', [0.025, 0.10, 0.0]).value))
        names = list(dp('obstacle_names', ['wall', 'computer']).value)
        boxes = [float(v) for v in dp('obstacle_boxes', [2.0, 0.5, 3.0, 0.0, -1.0, 0.5,
                                                         0.35, 0.25, 1.0, 0.1, 1.0, 0.02]).value]
        if len(boxes) != 6 * len(names):
            raise ValueError('obstacle_boxes needs 6 numbers (size xyz, center xyz) per name')
        self.obstacles = [(n, boxes[6 * i:6 * i + 3], boxes[6 * i + 3:6 * i + 6])
                          for i, n in enumerate(names)]
        vel = float(dp('velocity_scale', 0.2).value)
        starts_open = bool(dp('gripper_starts_open', True).value)
        self.test_fail_step = str(dp('test_fail_step', '').value)

        # scaled_joint_trajectory_controller on the real arm; joint_trajectory_controller for
        # the driver's fake hardware (see README "Test without the robot").
        controller = str(dp('trajectory_controller', 'scaled_joint_trajectory_controller').value)
        self.motion = Motion(self, velocity_scale=vel, controller=controller)
        self.motion.base_window = np.radians(float(dp('max_base_turn_deg', 70.0).value))
        self.gripper = Gripper(self, starts_open=starts_open)
        self.scene = Scene(self)

        cb = ReentrantCallbackGroup()
        self._cups = None
        self._cups_lock = threading.Lock()
        self.create_subscription(CupArray, '/cups', self._on_cups, 1, callback_group=cb)
        self.plan_pub = self.create_publisher(MarkerArray, '/grasp_plan', 1)
        self.wrist_pub = self.create_publisher(PoseArray, '/grasp_wrist_poses', 1)
        self.failed_xy = []
        self.halted = False            # set when a held cup could not be set down safely
        self._scene_cups, self._scene_stack = [], None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.get_logger().info(
            f'Phase {phase}: allowed={allowed}, max_cups={max_cups or "all"}, '
            f'dry_run={dry_run}, stack at {self.stack_xy} with {self.stack_count} cup(s) '
            f'({"found in the point cloud each scan" if self.detect_stack else "counted; detection off"})')

    # ------------------------------------------------------------------ perception
    def _on_cups(self, msg):
        with self._cups_lock:
            self._cups = msg

    def fresh_cups(self, timeout=10.0):
        """First /cups message stamped at least settle_time after now (arm has stopped)."""
        t_min = self.get_clock().now().nanoseconds + int(self.settle * 1e9)
        end = time.monotonic() + timeout + self.settle
        while time.monotonic() < end:
            with self._cups_lock:
                msg = self._cups
            if msg is not None and Time.from_msg(msg.header.stamp).nanoseconds >= t_min:
                return msg
            time.sleep(0.05)
        return None

    # ------------------------------------------------------------------ main loop
    def run(self):
        try:
            self._run()
        except Exception as e:  # keep the error visible in the terminal
            self.get_logger().error(f'Task stopped: {e!r}')
            raise

    def _run(self):
        m = self.motion
        m.wait_for_servers()
        m.switch_to_trajectory_controller()
        if self.phase == 'scan_pose':              # just move to scan_joints (for setup)
            self.dry_run = False
            self._scan_pose()
            self.get_logger().info('At the scan pose.')
            return
        n = self.scene.clear_leftovers()
        if n:
            self.get_logger().info(f'Removed {n} cup/stack object(s) left in MoveIt by an earlier run')
        scan = self._scan_pose()
        self.scene.setup_static(self.table_z, self.gripper_model.length, self.gripper_width,
                                self.camera_box, self.obstacles)
        if not self.dry_run:
            self.gripper.open()

        picked, righted, table_set, just_stacked = 0, 0, False, False
        while rclpy.ok():
            if (picked > 0 or righted > 0) and not self.dry_run:
                self._rise()
                if not m.move_joints(scan):
                    self.get_logger().error('Could not get back to the scan pose; stopping so it '
                                            "doesn't look at the table from the wrong place. "
                                            'Move the arm near the scan pose, then restart.')
                    return
            arr = self.fresh_cups()
            if arr is None:
                self.get_logger().error('No fresh /cups. Is cup_perception running?')
                return
            if self.cam_xy is None:
                self.cam_xy = self._camera_xy()
            if not table_set:
                self.table_z = arr.table_z + self.z_offset
                self.scene.setup_static(self.table_z, self.gripper_model.length,
                                        self.gripper_width, self.camera_box, self.obstacles)
                table_set = True

            if self.detect_stack:
                self._update_stack(arr, expect_one_more=just_stacked)
            elif self.track_stack and self.stack_count > 0:
                self._track_stack(arr, just_placed=just_stacked)
            elif self.track_stack and self.stack_count == 0:
                self._find_existing_stack(arr)
            just_stacked = False
            on_table = [c for c in arr.cups if c is not self.stack_id
                        and not self._in_zone(np3(c.footprint_center), self.stack_zone)]
            n_seen = len(on_table)
            cups = [c for c in on_table if c.confidence >= self.min_conf
                    and np.linalg.norm(np3(c.footprint_center)[:2] - self.stack_xy) > 0.12
                    and not self._failed_twice(c, n_seen)]
            targets = [c for c in cups if STATE_NAMES[c.state] in self.allowed
                       or (c.state == Cup.UPRIGHT and self._was_righted(c))]
            self.get_logger().info(
                f'Saw {n_seen} cups ({", ".join(STATE_NAMES[c.state] for c in on_table)}); '
                f'{len(targets)} to pick. Table z {arr.table_z:.3f}')
            if not targets:
                self.get_logger().info('Nothing left to pick. Done.')
                break

            if self.dry_run:
                self._dry_run(targets, cups)
                return

            # Upright cups always first (clears obstacles around the toppled ones): no toppled
            # cup while any upright one is on the table, even one that failed planning.
            uprights_left = [c for c in on_table if c.state == Cup.UPRIGHT
                             and STATE_NAMES[c.state] in self.allowed
                             and np.linalg.norm(np3(c.footprint_center)[:2] - self.stack_xy) > 0.12]
            if uprights_left and not any(c.state == Cup.UPRIGHT for c in targets):
                c0 = uprights_left[0]
                self.get_logger().error(
                    f'Upright cup at {np.round(np3(c0.footprint_center)[:2], 3)} could not be '
                    'planned (see the messages above). Stopping before any toppled cup, as '
                    'uprights go first. Move that cup, then restart.')
                break
            # Then the one closest to the stack, so later cups are carried over clear table.
            target = min(targets, key=lambda c: (c.state != Cup.UPRIGHT,
                                                 np.linalg.norm(np3(c.footprint_center)[:2]
                                                                - self.stack_xy)))
            # Every other cup is an obstacle, including ones we are skipping for now.
            others = [c for c in on_table if c is not target]
            plan = self.plan(target, others)
            if plan is None:
                self._mark_failed(target, n_seen)
                continue
            self.publish_plan([plan])
            if self.execute(plan, target):
                if plan.righting:
                    righted += 1
                    self.righted_xy.append(plan.setdown_rim_xy)
                    self.get_logger().info(
                        f'Righted a toppled cup at {np.round(plan.setdown_rim_xy, 3)}; '
                        'it will be stacked as an upright cup.')
                    continue
                self.stack_count += 1
                if self.stack_top is not None:
                    self.stack_top += self.pitch
                just_stacked = True
                picked += 1
                self.get_logger().info(f'Stacked cup {picked}. Stack now {self.stack_count}.')
            else:
                if self.halted:
                    self.get_logger().error(
                        'Stopped while holding a cup that could not be set down safely. '
                        'Take it out of the gripper by hand (or toggle the gripper), then restart.')
                    return
                self._mark_failed(target, n_seen)
                if not self._recover(scan):
                    return
            if self.max_cups and picked >= self.max_cups:
                break
        if not self.dry_run:
            self._rise()
            m.move_joints(scan)
        self.get_logger().info(f'Finished: {picked} cup(s) stacked'
                               + (f', {righted} righted in place.' if righted else '.'))

    def _scan_pose(self) -> JointState:
        js = JointState()
        if len(self.scan_joints) == 6:
            js.name, js.position = list(ARM_JOINTS), [float(v) for v in self.scan_joints]
            self.motion.base_center = float(self.scan_joints[0])
            self.get_logger().info('Moving to scan_joints from config')
            if not self.dry_run and not self.motion.move_joints(js):
                raise RuntimeError('Could not move to scan_joints (see the PTP message above). '
                                   'Move the arm near the scan pose (pendant or freedrive), then '
                                   'restart.')
            return js
        cur = self.motion.joint_state()
        d = dict(zip(cur.name, cur.position))
        js.name = list(ARM_JOINTS)
        js.position = [d[n] for n in ARM_JOINTS]
        self.motion.base_center = float(js.position[0])
        self.get_logger().info(
            'Recorded current pose as scan pose. To reuse it, set in params.yaml:\n'
            f'    scan_joints: [{", ".join(f"{p:.4f}" for p in js.position)}]')
        return js

    # ------------------------------------------------------------------ planning
    def _cup_pose(self, c: Cup) -> gg.CupPose:
        rim = np3(c.rim_center) + np.array([0.0, 0.0, self.z_offset])
        if c.state == Cup.UPRIGHT:
            rim[2] = self.table_z + self.cup_height
        elif c.state == Cup.TOPPLED:
            rim[2] += 0.018 # Increase the toppled grasp height to avoid collision with cup
        return gg.CupPose(rim, np3(c.axis), self.cup_rim_r, c.length, STATE_NAMES[c.state])

    def _obstacle(self, c: Cup):
        # Lying cup: its opening end stands ~2 rim radii tall (measured radius; perception's is low).
        h = 2 * self.cup_rim_r if c.state == Cup.TOPPLED else max(c.length, 0.03)
        return (np3(c.footprint_center)[:2], c.footprint_radius, h)

    def plan(self, target: Cup, others):
        cup = self._cup_pose(target)
        obstacles = [(o[0], o[1]) for o in map(self._obstacle, others)]
        if self.stack_top is not None:
            stack_top = self.stack_top
        elif self.stack_count > 0:
            stack_top = gg.stack_rim_z(self.table_z, self.cup_height, self.stack_count, self.pitch)
        else:
            stack_top = None                      # no stack yet: this cup starts it
        self._scene_cups = [self._obstacle(c) for c in others]
        self._scene_stack = (None if stack_top is None else
                             (self.stack_xy, self.cup_rim_r + 0.005, stack_top - self.table_z))
        self.scene.set_cups(self.table_z, self._scene_cups, self._scene_stack)
        g_model = self.gripper_model
        seed = self.motion.joint_state()
        if self.check_stack_reach and not self._stack_reachable(seed, stack_top):
            return None

        cands = gg.grasp_candidates(cup, g_model, self.depth, self.standoff, obstacles,
                                    pinch_inset=self.pinch_inset)
        if cup.state == 'toppled' and cands and cands[0].score < 0.5:
            self.get_logger().warn(
                'Camera mount cannot point up for this sideways grasp. Check jaw_axis_angle_deg '
                'and camera_xyz (the mount direction).')
        fails = {}

        def fail(step):
            fails[step] = fails.get(step, 0) + 1

        for g in cands:
            p = PickPlacePlan()
            p.grasp = g
            # Free moves happen at carry height: PTP to straight above the pre-grasp, then a
            # straight line down to it.
            f_above = g.pregrasp.copy()
            f_above[2] = max(f_above[2], self.table_z + self.carry_height)
            pre_seed = seed
            if f_above[2] > g.pregrasp[2] + 0.01:
                p.above_js = self._ik_ptp(g.wrist_pose(g_model, fingertip=f_above), seed)
                if p.above_js is None:
                    fail('above-cup IK / clear path')
                    continue
                pre_seed = p.above_js
            p.pregrasp_pose = g.wrist_pose(g_model, fingertip=g.pregrasp)
            p.pregrasp_js = self._ik_ptp(p.pregrasp_pose, pre_seed,
                                         check_path=p.above_js is None)
            if p.pregrasp_js is None:
                fail('pre-grasp IK')
                continue
            p.grasp_pose = g.wrist_pose(g_model)
            if self.motion.ik(*p.grasp_pose, seed=p.pregrasp_js) is None:
                fail('grasp IK')
                continue
            held = [self._held_cup(g, target)]   # check every carrying pose with the cup on
            lift_f = g.fingertip.copy()
            lift_f[2] = max(lift_f[2] + 0.05, self.table_z + self.carry_height)
            p.lift_pose = g.wrist_pose(g_model, fingertip=lift_f)
            lift_js = self._ik_ptp(p.lift_pose, p.pregrasp_js, held, check_path=False)
            if lift_js is None:
                fail('lift IK')
                continue
            p.lift_js = lift_js
            rot_hold = g.rot
            if cup.state == 'toppled':
                # First choice: turn about the fingertips (the cup stays where it is).
                rot_hold, hang_f = gg.rotate_approach_down(g.rot), lift_f
                p.reorient_pose = g.wrist_pose(g_model, fingertip=lift_f, rot=rot_hold)
                p.reorient_js = self._ik_ptp(p.reorient_pose, lift_js, held)
                if p.reorient_js is None:
                    # Fallback: turn only the wrist (the cup swings ~10 cm), lifted a bit higher
                    # if it needs the room, and only if the cup stays over the table.
                    turn = None
                    for extra in (0.0, self.toppled_extra_lift / 2, self.toppled_extra_lift):
                        f = lift_f.copy()
                        f[2] += extra
                        js = self._ik_ptp(g.wrist_pose(g_model, fingertip=f), p.pregrasp_js, held,
                                          check_path=False)
                        if js is None:
                            break
                        turn = self._plan_wrist_turn(g, js, held)
                        if turn is not None:
                            p.lift_js, p.lift_pose, lift_f = js, g.wrist_pose(g_model, fingertip=f), f
                            break
                    if turn is None:
                        fail('mouth-up IK')
                        continue
                    p.reorient_js, rot_hold, hang_f = turn
                    p.reorient_pose = g.wrist_pose(g_model, fingertip=hang_f, rot=rot_hold)
                    p.wrist_turn = True
                if self.toppled_mode == 'right_in_place':
                    why = self._plan_setdown(p, g, rot_hold, hang_f, p.reorient_js, held,
                                             prefer_xy=np3(target.footprint_center)[:2])
                    if why:
                        fail(why)
                        continue
                    p.fingertips = [g.pregrasp, g.fingertip, lift_f] + p.fingertips
                    self.get_logger().info(
                        f'Planned righting toppled cup at {np.round(cup.rim_center, 3)}, '
                        f'pinch {np.round(g.fingertip, 3)}, set down upright at '
                        f'{np.round(p.setdown_rim_xy, 3)}')
                    return p
            place_seed = p.reorient_js if p.reorient_js is not None else lift_js
            if not self._plan_place(p, g, rot_hold, stack_top, seed=place_seed, attached=held):
                fail('stack IK')
            else:
                p.fingertips = [g.pregrasp, g.fingertip, lift_f]
                self.get_logger().info(
                    f'Planned {cup.state} cup at {np.round(cup.rim_center, 3)}, '
                    f'pinch {np.round(g.fingertip, 3)}')
                return p
        self.get_logger().warn(f'No reachable grasp for {cup.state} cup at '
                               f'{np.round(cup.rim_center, 3)} ({len(cands)} candidates; '
                               f'failed at: {fails})')
        if fails and max(fails, key=fails.get) == 'stack IK':
            self.get_logger().warn(
                f'The stack at {np.round(self.stack_xy, 3)} is out of reach for placing '
                f'({np.linalg.norm(self.stack_xy):.2f} m from the base). Move it closer to the '
                'robot (about 0.75 m or less: e.g. x 0.47 with y up to ~0.60).')
        return None

    def _plan_wrist_turn(self, g: gg.Grasp, lift_js, held, min_up=0.94):
        """Mouth-up by turning only the wrist (wrist 1, fine-tuned with wrist 2) from the lift
        pose; base, shoulder and elbow stay still. Searches the angles that point the held cup
        closest to straight up; accepted if within ~20 deg of vertical (cos 20 = 0.94) and the
        turn is collision-free with the cup in hand. Returns (joints, wrist rotation,
        fingertip position) or None."""
        L = self.gripper_model.length
        base = dict(zip(lift_js.name, lift_js.position))

        def try_angles(d1, d2):
            q = dict(base)
            q['wrist_1_joint'] += d1
            q['wrist_2_joint'] += d2
            if max(abs(q['wrist_1_joint']), abs(q['wrist_2_joint'])) > 2 * np.pi:
                return None
            js = JointState(name=list(q), position=[float(v) for v in q.values()])
            fk = self.motion.fk(js)
            if fk is None:
                return None
            rot = R.from_quat(fk[1])
            return gg.held_cup_axis(g, rot)[2], js, rot, fk[0]

        deg = np.radians
        coarse = [r for d1 in deg(np.arange(-150, 151, 5)) if (r := try_angles(d1, 0.0))]
        if not coarse:
            return None
        coarse.sort(key=lambda r: -r[0])
        cands = []
        for up, js, _, _ in coarse[:3]:            # refine the best few with wrist 2
            d1 = dict(zip(js.name, js.position))['wrist_1_joint'] - base['wrist_1_joint']
            for d1f in deg(np.arange(-4, 5, 2)):
                for d2 in deg(np.arange(-40, 41, 5)):
                    r = try_angles(d1 + d1f, d2)
                    if r and r[0] >= min_up:
                        cands.append(r)
        cands.sort(key=lambda r: -r[0])
        if not cands:
            self.get_logger().info(f'   wrist-only turn: cup gets at best {coarse[0][0]:.2f} up '
                                   f'(need {min_up})')
            return None
        x0, x1, y0, y1 = self.ws
        for up, js, rot, pos in cands[:6]:
            tip = pos + L * rot.apply([0.0, 0.0, 1.0])
            c = tip + rot.apply(g.cup_offset_tool)          # where the held cup ends up
            if not (x0 <= c[0] <= x1 and y0 <= c[1] <= y1):
                self.get_logger().info(f'   wrist-only turn: the cup would end up at '
                                       f'{np.round(c[:2], 3)}, off the table area')
                continue
            ok, why, _, _ = self.motion.ptp_clear(lift_js, js, held)
            if ok:
                self.get_logger().info(f'   wrist-only turn: cup {np.degrees(np.arccos(up)):.0f} '
                                       'deg from vertical')
                return js, rot, pos + L * rot.apply([0.0, 0.0, 1.0])
            self.get_logger().info(f'   wrist-only turn blocked: {why}')
        return None

    def _stack_reachable(self, seed, stack_top) -> bool:
        """Quick check, once per cup, that a cup can actually be released on the stack: the
        gripper pointing down with its fingertips at the wall radius (as when holding an
        upright cup), at the release height for the stack's current size, from any of 8 sides.
        If no side works, every grasp would fail at the stack: say so right away."""
        if stack_top is None:                       # first cup: set down on the table
            rel_z = self.table_z + self.cup_height + self.release_clearance
        else:
            rel_z = gg.release_rim_z(stack_top, self.pitch, self.depth, 0.02)
        f_z = rel_z - self.depth                    # fingertip height at release
        r = self.cup_rim_r - self.pinch_inset
        for k in range(8):
            phi = k * np.pi / 4
            n = np.array([np.cos(phi), np.sin(phi), 0.0])
            f = np.array([self.stack_xy[0], self.stack_xy[1], f_z]) + r * n
            rot = gg.tool_rotation(np.array([0.0, 0.0, -1.0]), n,
                                   self.gripper_model.jaw_axis_angle_deg)
            pos = gg.wrist_position(f, rot, self.gripper_model.length)
            if self.motion.ik(pos, rot.as_quat(), seed=seed) is not None:
                return True
        self.get_logger().error(
            f'The stack at {np.round(self.stack_xy, 3)} ({self.stack_count} cup(s)) is out of '
            f'reach for releasing a cup ({np.linalg.norm(self.stack_xy):.2f} m from the base). '
            'Slide it toward the robot (about 0.74 m or less, e.g. x 0.46 with y up to ~0.58).')
        return False

    def _ik_ptp(self, pose, seed, attached=(), tries=8, check_path=True):
        """IK for a pose that is reached by a PTP (joint-space) move from `seed`. Keep only a
        solution that (1) keeps the arm's shape: the elbow bends to the same side, and the base
        and shoulder each turn less than ~90 deg (a UR reaches most poses up to 8 ways; a
        flipped one means a big sweeping move), and (2) has a collision-free straight joint path from the
        seed. IK restarts are random, so a rejected solution is retried; None if none passes."""
        a = dict(zip(seed.name, seed.position))
        why = 'no IK solution'
        for _ in range(tries):
            js = self.motion.ik(*pose, seed=seed, attached=attached)
            if js is None:
                break
            b = dict(zip(js.name, js.position))
            turns = {j: round(b[j] - a[j], 2) for j in ('shoulder_pan_joint', 'shoulder_lift_joint')}
            if (np.sign(b['elbow_joint']) != np.sign(a['elbow_joint'])
                    or max(abs(t) for t in turns.values()) >= 1.6):
                why = f'arm would change shape (elbow {b["elbow_joint"]:.2f}, turns {turns})'
                continue
            if check_path:
                ok, reason, _, _ = self.motion.ptp_clear(seed, js, attached)
                if not ok:
                    why = f'joint path {reason}'
                    continue
            return js
        self.get_logger().info(f'   no usable arm configuration: {why}')
        return None

    def _plan_setdown(self, p: PickPlacePlan, g: gg.Grasp, rot_hold: R, lift_f, seed, attached,
                      prefer_xy=None):
        """right_in_place: put the mouth-up cup down upright on the table. First choice: straight
        below where it hangs, moved inside the workspace if needed (a cup that lay facing the
        robot near the workspace edge would otherwise land where the camera can't see it). If
        that spot is blocked (another cup, the stack), try spots 5-10 cm around it. Every spot
        is checked: inside the workspace, clear of the stack, and IK + collisions with the cup
        in the gripper. Returns '' if planned, else the reason (for the failure log)."""
        hang = lift_f + rot_hold.apply(g.cup_offset_tool)
        r = self.cup_rim_r
        x0, x1, y0, y1 = self.ws
        m = r + 0.02                       # whole cup inside the workspace, 2 cm to spare
        if x1 - x0 < 2 * m or y1 - y0 < 2 * m:
            return 'workspace too small to set a cup down'
        a = rot_hold.apply([0, 0, 1])                                     # tool axis (down)
        z_rim = self.table_z + self.cup_height + self.release_clearance
        reasons = []
        # First choice: where the cup was lying (clear, and well inside the camera view).
        spots = [] if prefer_xy is None else [(float(prefer_xy[0]), float(prefer_xy[1]))]
        spots += [(hang[0] + dx, hang[1] + dy) for dx, dy in
                  [(0, 0), (0, 0.05), (0.05, 0), (-0.05, 0), (0.05, 0.05), (-0.05, 0.05),
                   (0, 0.10), (0.10, 0), (-0.10, 0), (0, -0.05),
                   (0.15, 0), (-0.15, 0), (0, 0.15), (0.15, 0.10), (-0.15, 0.10)]]
        for sx, sy in spots:
            x = float(np.clip(sx, x0 + m, x1 - m))
            y = float(np.clip(sy, max(y0 + m, self.setdown_y_min), y1 - m))
            if (np.linalg.norm(np.array([x, y]) - self.stack_xy) < 0.12 + r
                    or self._in_zone((x, y), self.stack_zone, margin=r)):
                reasons.append('stack')
                continue
            if (self.cam_xy is not None
                    and np.linalg.norm(np.array([x, y]) - self.cam_xy) < self.camera_blind_radius):
                reasons.append('under the camera')
                continue
            f_down = gg.place_fingertip(g, rot_hold, [x, y, z_rim])
            pose = g.wrist_pose(self.gripper_model, fingertip=f_down, rot=rot_hold)
            if self.motion.ik(*pose, seed=seed, attached=attached) is None:  # neighbors, table
                reasons.append('IK')
                continue
            p.righting = True
            p.setdown_pose = pose
            p.setdown_rim_xy = np.array([x, y])
            p.backoff_pose = g.wrist_pose(self.gripper_model, fingertip=f_down - 0.08 * a,
                                          rot=rot_hold)
            p.fingertips = [f_down]
            return ''
        return ('no free set-down spot (too close to the stack)' if set(reasons) == {'stack'}
                else 'no free set-down spot (blocked or out of reach)')

    @staticmethod
    def _in_zone(p, zone, margin=0.0) -> bool:
        x0, x1, y0, y1 = zone
        return x0 - margin <= p[0] <= x1 + margin and y0 - margin <= p[1] <= y1 + margin

    def _update_stack(self, arr: CupArray, expect_one_more: bool):
        """Find the stack (tallest upright cup in the stack zone): its xy, its top rim height and
        how many cups it holds. After a placement, check the count went up by one."""
        cands = [c for c in arr.cups if c.state == Cup.UPRIGHT
                 and self._in_zone(np3(c.footprint_center), self.stack_zone)]
        if not cands:
            self.stack_id = None
            if self.stack_top is None and self.stack_count == 0:
                self.get_logger().info(
                    f'No stack in the stack zone: the first cup starts a new stack at '
                    f'{np.round(self.stack_xy, 3)} (stack_x/stack_y).', throttle_duration_sec=30.0)
            elif self.stack_top is None:
                self.get_logger().warn(
                    f'No stack seen in the stack zone {self.stack_zone}; using stack_x/stack_y '
                    f'{np.round(self.stack_xy, 3)} with {self.stack_count} cup(s). Put the starter '
                    'cup(s) inside the zone, or fix the zone in params.yaml.',
                    throttle_duration_sec=30.0)
            else:
                self.get_logger().warn('Stack not seen this scan; keeping the last measurement.')
            return
        if len(cands) > 1:
            self.get_logger().warn(f'{len(cands)} upright cups in the stack zone; using the tallest.')
        st = max(cands, key=lambda c: c.rim_center.z)
        self.stack_id = st
        top = st.rim_center.z + self.z_offset
        n = gg.stack_count_from_rim(top, self.table_z, self.cup_height, self.pitch)
        if expect_one_more and n != self.stack_count:
            self.get_logger().warn(f'Placement check: stack has {n} cup(s), expected '
                                   f'{self.stack_count}. Using the measured height.')
        elif self.stack_top is None:
            self.get_logger().info(f'Stack found at {np.round(np3(st.rim_center)[:2], 3)} with '
                                   f'{n} cup(s) (top rim z {top:.3f}).')
        self.stack_xy = np3(st.rim_center)[:2]
        self.stack_count, self.stack_top = n, top

    def _track_stack(self, arr: CupArray, just_placed=False):
        """Follow the stack: whatever perception sees inside the stack zone (the strip where
        only the stack goes), nearest the last known spot. Position and top height are the
        median over three camera frames. The height is self-calibrated: right after a
        placement the count is known, which fixes the camera's offset; on later scans the
        measured count replaces the counted one if two scans in a row agree on it."""
        def find(a):
            inside = [c for c in a.cups if self._in_zone(np3(c.footprint_center), self.stack_zone)]
            if not inside:
                return None, None
            c = min(inside, key=lambda c: np.linalg.norm(np3(c.footprint_center)[:2]
                                                         - self.stack_xy))
            xy = np3(c.rim_center)[:2] if c.state == Cup.UPRIGHT else np3(c.footprint_center)[:2]
            top = c.rim_center.z + self.z_offset if c.state == Cup.UPRIGHT else None
            return c, (xy, top)
        st, first = find(arr)
        if st is None:
            self.stack_id = None
            self.get_logger().warn(f'Stack not seen in the stack zone; keeping its last position '
                                   f'{np.round(self.stack_xy, 3)}.')
            return
        samples = [first] + [x for x in (find(a)[1] for a in self._more_cups(2)) if x is not None]
        xy = np.median(np.array([sm[0] for sm in samples]), axis=0)
        if np.linalg.norm(xy - self.stack_xy) > 0.01:
            self.get_logger().info(f'Stack moved: now at {np.round(xy, 3)} (was '
                                   f'{np.round(self.stack_xy, 3)}; {len(samples)} frames)')
        self.stack_xy, self.stack_id = xy, st
        tops = [sm[1] for sm in samples if sm[1] is not None]
        if tops:
            self._update_stack_height(float(np.median(tops)), just_placed)

    def _find_existing_stack(self, arr: CupArray):
        """Before the robot has placed anything: a stack already standing in the stack strip.
        Position from perception; cup count from its height relative to the upright cups on
        the table (all exactly cup_height tall, which cancels the camera's under-reading),
        rounded up when unsure (one too many only makes the drop start a little higher)."""
        inside = [c for c in arr.cups if self._in_zone(np3(c.footprint_center), self.stack_zone)]
        if not inside:
            return
        st = max(inside, key=lambda c: c.rim_center.z)
        others = [c.rim_center.z for c in arr.cups if c.state == Cup.UPRIGHT
                  and not self._in_zone(np3(c.footprint_center), self.stack_zone)]
        top = st.rim_center.z
        if others:          # what a single cup reads as, in this same scan
            single = float(np.median(others))
            n = 1 + max(0, int(np.ceil((top - single) / self.pitch - 0.3)))
            how = f'height vs {len(others)} cup(s) on the table'
        else:
            n = max(1, self.stack_count, 1)
            how = 'no upright cups to compare with, assuming 1'
        self.stack_xy = np3(st.rim_center)[:2]
        self.stack_count, self.stack_id = n, st
        self.get_logger().info(f'Found an existing stack at {np.round(self.stack_xy, 3)} with '
                               f'{n} cup(s) ({how})')

    def _update_stack_height(self, measured_top, just_placed):
        expected = gg.stack_rim_z(self.table_z, self.cup_height, self.stack_count, self.pitch)
        if just_placed or self.stack_bias is None:
            # The count is right (just placed one, or nothing has disturbed it yet): learn the
            # camera's offset, averaged with what was learned before.
            b = expected - measured_top
            self.stack_bias = b if self.stack_bias is None else 0.5 * (self.stack_bias + b)
            self._count_votes = []
            return
        n = gg.stack_count_from_rim(measured_top + self.stack_bias, self.table_z,
                                    self.cup_height, self.pitch)
        if n == self.stack_count:
            self._count_votes = []
            return
        self._count_votes = (self._count_votes + [n])[-2:]
        self.get_logger().info(f'Stack height says {n} cup(s), counted {self.stack_count}'
                               + (' (waiting for a second scan to agree)'
                                  if len(self._count_votes) < 2 else ''))
        if len(self._count_votes) == 2 and self._count_votes[0] == self._count_votes[1]:
            self.get_logger().warn(f'Stack changed: now {n} cup(s) (measured twice), was '
                                   f'{self.stack_count}')
            self.stack_count = n
            self._count_votes = []

    def _more_cups(self, n, timeout=2.0):
        """The next n /cups messages (newer than the current one), for averaging."""
        out = []
        with self._cups_lock:
            last = self._cups
        end = time.monotonic() + timeout
        while len(out) < n and time.monotonic() < end:
            with self._cups_lock:
                msg = self._cups
            if msg is not None and msg is not last:
                out.append(msg)
                last = msg
            time.sleep(0.05)
        return out

    def _was_righted(self, c: Cup) -> bool:
        xy = np3(c.footprint_center)[:2]
        return any(np.linalg.norm(xy - r) < 0.04 for r in self.righted_xy)

    def _plan_place(self, p: PickPlacePlan, g: gg.Grasp, rot_hold: R, stack_top, seed,
                    attached=()):
        if stack_top is None:     # first cup: set it down upright on the table (1 cm drop)
            rel_z = self.table_z + self.cup_height + self.release_clearance
            above_z = rel_z + 0.05
        else:
            rel_z = gg.release_rim_z(stack_top, self.pitch, self.depth, 0.02)
            above_z = max(rel_z, stack_top + self.cup_height + 0.03)
        # The held cup keeps its orientation; we may spin the wrist about z to reach the stack.
        for yaw in (0.0, np.pi / 2, -np.pi / 2, np.pi):
            rot = R.from_euler('z', yaw) * rot_hold
            if gg.held_cup_axis(g, rot)[2] < 0.95:
                continue                       # cup would not be mouth-up
            f_rel = gg.place_fingertip(g, rot, [*self.stack_xy, rel_z])
            f_above = gg.place_fingertip(g, rot, [*self.stack_xy, above_z])
            above = g.wrist_pose(self.gripper_model, fingertip=f_above, rot=rot)
            # Carry across at carry height, then straight down to above the stack.
            f_carry = f_above.copy()
            f_carry[2] = max(f_carry[2], self.table_z + self.carry_height)
            carry_js, above_seed = None, seed
            if f_carry[2] > f_above[2] + 0.01:
                carry_js = self._ik_ptp(g.wrist_pose(self.gripper_model, fingertip=f_carry,
                                                     rot=rot), seed, attached)
                if carry_js is None:
                    continue
                above_seed = carry_js
            js = self._ik_ptp(above, above_seed, attached, check_path=carry_js is None)
            if js is None:
                continue
            release = g.wrist_pose(self.gripper_model, fingertip=f_rel, rot=rot)
            if self.motion.ik(*release, seed=js) is None:   # arm checked; cup not modeled
                continue
            p.carry_stack_js = carry_js
            p.above_stack_js, p.above_stack_pose, p.release_pose = js, above, release
            p.fingertips += [f_above, f_rel]
            return True
        return False

    # ------------------------------------------------------------------ execution
    def execute(self, p: PickPlacePlan, target: Cup) -> bool:
        m, grip = self.motion, self.gripper
        g = p.grasp
        held = self._held_cup(g, target)

        # Every arm move is collision-checked. The held cup is added to the model only after
        # it is lifted off the table (it rests on the table at the start of the lift) and taken
        # out just before lowering it into the stack (it is meant to go inside the top cup).

        def to_pregrasp():
            # The cup being picked is an obstacle until the straight-in approach, so the free
            # move can't sweep the gripper through it.
            self.scene.set_cups(self.table_z, self._scene_cups + [self._obstacle(target)],
                                self._scene_stack)
            try:
                if p.above_js is None:
                    return m.move_joints(p.pregrasp_js)
                # Down to the pre-grasp: a straight line, or (still in open air above the cups)
                # the planned joint move to the same pose; both checked before moving.
                return m.move_joints(p.above_js) and (m.move_linear([p.pregrasp_pose])
                                                      or m.move_joints(p.pregrasp_js))
            finally:
                self.scene.set_cups(self.table_z, self._scene_cups, self._scene_stack)

        def to_stack():
            if p.carry_stack_js is None:
                return m.move_joints(p.above_stack_js)
            return m.move_joints(p.carry_stack_js) and m.move_linear([p.above_stack_pose])

        def lift():
            ok = m.move_linear([p.lift_pose], 0.9)
            if ok:
                self.scene.attach_held(held)
            return ok

        def lower():
            self.scene.detach_cup()
            return m.move_linear([p.release_pose])

        def release_and_detach():
            ok = grip.open()
            self.scene.detach_cup()
            return ok

        steps = [
            ('pre-grasp', to_pregrasp),
            ('approach', lambda: m.move_linear([p.grasp_pose])),
            ('close', grip.close),
            ('lift', lift),
        ]
        if target.state == Cup.TOPPLED:
            # Turn about the fingertips. 75% of the turn is enough: the set-down keeps the
            # current orientation, and a cup released up to ~20 deg from vertical still lands
            # upright. If even that can't be done, the joint-space (PTP) move to the planned
            # pose. Both are fixed motions, checked before moving.
            if p.wrist_turn:     # one wrist joint turns; checked with the cup in hand
                steps.append(('rotate mouth-up (wrist)', lambda: m.move_joints(p.reorient_js)))
            else:
                steps.append(('rotate mouth-up', lambda: m.move_linear([p.reorient_pose], 0.75)
                              or m.move_joints(p.reorient_js)))
        if p.righting:
            steps += [
                ('set down upright', lambda: self._lower_to(
                    g, p.setdown_rim_xy, self.table_z + self.cup_height + self.release_clearance)),
                ('release', release_and_detach),
                ('back off', lambda: self._back_off(g)),
            ]
            return self._run_steps(steps, g, target, release_and_detach)
        steps += [
            ('to stack', to_stack),
            ('lower', lower),
            ('release', grip.open),
            ('retreat', lambda: m.move_linear([p.above_stack_pose], 0.9)),
        ]
        return self._run_steps(steps, g, target, release_and_detach)

    def _run_steps(self, steps, g, target, release_and_detach) -> bool:
        holding = False
        for name, fn in steps:
            self.get_logger().info(f'-> {name}')
            if name == self.test_fail_step:          # rehearse recovery: fail this step once
                self.test_fail_step = ''
                self.get_logger().warn(f'test_fail_step: pretending "{name}" failed')
                ok = False
            else:
                ok = fn()
            if not ok:
                self.get_logger().error(f'Step "{name}" failed')
                if holding and name != 'lower':
                    self._set_down(g, target)
                elif holding:
                    # Already over the stack: let it go there rather than carry it back.
                    self.get_logger().warn('Could not lower onto the stack; releasing above it')
                    release_and_detach()
                return False
            js = self.motion.joint_state()
            q = dict(zip(js.name, js.position))
            self.get_logger().info(f'   joints after {name}: '
                                   f'{[round(q[j], 2) for j in ARM_JOINTS]}')
            if name == 'close':
                holding = True
            elif name == 'release':
                holding = False
        return True

    def _held_cup(self, g: gg.Grasp, target: Cup):
        """The cup as a cylinder on wrist_3_link once grasped (center halfway from the rim).
        Measured rim radius, not perception's estimate (low for toppled cups)."""
        u_tool = g.rot.inv().apply(-g.approach)
        center_tool = g.cup_offset_tool - 0.5 * target.length * u_tool
        return held_cup_object(center_tool, u_tool, self.cup_rim_r, target.length)

    def _tool_pose(self):
        """Current (wrist_3_link rotation, fingertip position) from TF, or None."""
        try:
            tf = self.tf_buffer.lookup_transform('base_link', 'wrist_3_link', Time(), timeout=Duration(seconds=1.0))
        except TransformException as ex:
            self.get_logger().error(f'No TF base_link -> wrist_3_link: {ex}')
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        rot = R.from_quat([q.x, q.y, q.z, q.w])
        return rot, np.array([t.x, t.y, t.z]) + self.gripper_model.length * rot.apply([0, 0, 1])

    def _camera_xy(self):
        """Point on the table straight below the camera (at the scan pose), or None."""
        try:
            tf = self.tf_buffer.lookup_transform('base_link', 'camera_depth_optical_frame',
                                                 Time(), timeout=Duration(seconds=1.0))
        except TransformException as ex:
            self.get_logger().warn(f'No camera TF ({ex}); not avoiding the camera blind spot')
            return None
        xy = np.array([tf.transform.translation.x, tf.transform.translation.y])
        self.get_logger().info(f'Camera blind spot: within {self.camera_blind_radius:.2f} m of '
                               f'{np.round(xy, 3)} (no righted cups set down there)')
        return xy

    def _lower_to(self, g, xy, rim_z):
        """Straight down to the planned spot, keeping the gripper's current orientation."""
        pose = self._tool_pose()
        if pose is None:
            return False
        rot, _ = pose
        f_down = gg.place_fingertip(g, rot, [xy[0], xy[1], rim_z])
        return self.motion.move_linear(
            [g.wrist_pose(self.gripper_model, fingertip=f_down, rot=rot)], 0.9)

    def _back_off(self, g):
        """Straight back along the gripper's current axis (up, for a mouth-up cup)."""
        pose = self._tool_pose()
        if pose is None:
            return False
        rot, f = pose
        f_up = f - 0.08 * rot.apply([0, 0, 1])
        return self.motion.move_linear(
            [g.wrist_pose(self.gripper_model, fingertip=f_up, rot=rot)], 0.5)

    def _set_down(self, g: gg.Grasp, target: Cup):
        """A step failed while holding a cup: put it down on the table under where it is now,
        in its current orientation, instead of dropping it from carry height. If it was
        already turned mouth-up it lands upright and the next pass picks it as an upright cup;
        otherwise it goes back down on its side."""
        m, model = self.motion, self.gripper_model
        pose = self._tool_pose()
        ok = False
        if pose is not None:
            rot, f = pose
            rim = f + rot.apply(g.cup_offset_tool)
            if gg.held_cup_axis(g, rot)[2] > 0.9:                     # mouth-up
                rim_z = self.table_z + self.cup_height + self.release_clearance
                how = 'upright'
            else:                                                     # still on its side
                rim_z = target.rim_center.z + self.z_offset + self.release_clearance
                how = 'on its side'
            f_down = gg.place_fingertip(g, rot, [rim[0], rim[1], rim_z])
            self.get_logger().warn(f'Setting the cup down {how} at {np.round(rim[:2], 3)}')
            ok = m.move_linear([g.wrist_pose(model, fingertip=f_down, rot=rot)], 0.9)
        if not ok:
            # Opening here would drop the cup from carry height. Keep holding and stop.
            self.get_logger().error('Could not set the cup down safely; holding it and stopping')
            self.halted = True
            return
        self.gripper.open()
        self.scene.detach_cup()
        if ok:
            # Back out along the tool axis: straight up for a mouth-up cup, out of the opening
            # for one on its side.
            a = rot.apply([0, 0, 1])
            m.move_linear([g.wrist_pose(model, fingertip=f_down - 0.08 * a, rot=rot)], 0.5)

    def _rise(self):
        """Straight up to carry height (keeping the orientation) before a joint move, so the
        move starts clear of the cups."""
        pose = self._tool_pose()
        if pose is None:
            return
        rot, f = pose
        z = self.table_z + self.carry_height
        if f[2] >= z - 0.01:
            return
        f_up = np.array([f[0], f[1], z])
        pos = gg.wrist_position(f_up, rot, self.gripper_model.length)
        self.motion.move_linear([(pos, rot.as_quat())], 0.5)

    def _recover(self, scan):
        """Back off safely: open, go up, return to the scan pose."""
        self.gripper.open()
        self.scene.detach_cup()
        self._rise()
        if not self.motion.move_joints(scan):
            self.get_logger().error('Could not return to the scan pose; stopping. Move the arm '
                                    'near the scan pose (pendant), then restart.')
            return False
        return True

    def _mark_failed(self, c: Cup, n_seen: int):
        self.failed_xy.append((np3(c.footprint_center)[:2], n_seen))

    def _failed_twice(self, c: Cup, n_seen: int):
        """Skip a cup after two failures with the same number of cups on the table. Once
        another cup has been stacked (fewer cups seen), it is tried again: a cup blocked by
        its neighbors often becomes reachable when they are gone."""
        xy = np3(c.footprint_center)[:2]
        return sum(np.linalg.norm(xy - f) < 0.03 and n == n_seen
                   for f, n in self.failed_xy) >= 2

    # ------------------------------------------------------------------ dry run / RViz
    def _dry_run(self, targets, cups):
        plans = []
        for t in sorted(targets, key=lambda c: np.linalg.norm(np3(c.footprint_center)[:2]
                                                         - self.stack_xy)):
            p = self.plan(t, [c for c in cups if c is not t])
            if p is not None:
                plans.append(p)
        self.get_logger().info(f'Dry run: planned {len(plans)}/{len(targets)} cups. '
                               'See /grasp_plan and /grasp_wrist_poses in RViz.')
        for _ in range(20):                   # keep republishing for a while for RViz
            self.publish_plan(plans)
            time.sleep(0.5)

    def publish_plan(self, plans):
        ma, pa = MarkerArray(), PoseArray()
        pa.header.frame_id = 'base_link'
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        i = 0
        for p in plans:
            line = Marker(type=Marker.LINE_STRIP, ns='fingertip_path', id=i)
            line.header.frame_id = 'base_link'
            line.scale.x = 0.004
            line.color.r, line.color.g, line.color.b, line.color.a = 0.2, 0.6, 1.0, 1.0
            line.points = [Point(x=float(f[0]), y=float(f[1]), z=float(f[2]))
                           for f in p.fingertips]
            ma.markers.append(line)
            jaw = Marker(type=Marker.ARROW, ns='jaw_axis', id=i)
            jaw.header.frame_id = 'base_link'
            f, n = p.grasp.fingertip, p.grasp.jaw
            jaw.points = [Point(x=float(v[0]), y=float(v[1]), z=float(v[2]))
                          for v in (f - 0.025 * n, f + 0.025 * n)]
            jaw.scale = Vector3(x=0.003, y=0.008, z=0.01)
            jaw.color.r, jaw.color.a = 1.0, 1.0
            ma.markers.append(jaw)
            for pose in (p.grasp_pose, p.release_pose or p.setdown_pose):
                if pose is not None:
                    pa.poses.append(make_pose(*pose))
            i += 1
        self.plan_pub.publish(ma)
        self.wrist_pub.publish(pa)


def main(args=None):
    rclpy.init(args=args)
    node = StackTask()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    worker = threading.Thread(target=node.run, daemon=True)
    worker.start()
    try:
        while rclpy.ok() and worker.is_alive():
            executor.spin_once(timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    executor.shutdown(timeout_sec=1.0)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
