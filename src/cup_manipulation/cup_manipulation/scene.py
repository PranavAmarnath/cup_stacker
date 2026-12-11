"""MoveIt planning scene: table at the measured TABLE_Z, the stack, the other cups, and the
gripper/camera boxes on the wrist (from Lab 5's obstacles.yaml).

Note: Lab 5's obstacles.yaml put the table box top at z = -0.275, well below the real table
(~ -0.16 judging by the Lab 5 filter limits), so it protected nothing. Here the table box
follows the measured table height.
"""
import numpy as np
from geometry_msgs.msg import Pose
from scipy.spatial.transform import Rotation as Rot
from moveit_msgs.msg import (AttachedCollisionObject, CollisionObject, PlanningScene,
                             PlanningSceneComponents)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from rclpy.callback_groups import ReentrantCallbackGroup
from shape_msgs.msg import SolidPrimitive

from cup_manipulation.motion import wait_future

TOUCH = ['wrist_3_link', 'wrist_2_link', 'wrist_1_link', 'tool0']


def _obj(obj_id, frame, prim_type, dims, center, op=CollisionObject.ADD):
    co = CollisionObject()
    co.id = obj_id
    co.header.frame_id = frame
    co.operation = op
    if op == CollisionObject.ADD:
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = (float(v) for v in center)
        pose.orientation.w = 1.0
        co.primitives.append(SolidPrimitive(type=prim_type, dimensions=[float(d) for d in dims]))
        co.primitive_poses.append(pose)
    return co


class Scene:
    def __init__(self, node):
        self.node = node
        self.cli = node.create_client(ApplyPlanningScene, '/apply_planning_scene',
                                      callback_group=ReentrantCallbackGroup())
        self.get_cli = node.create_client(GetPlanningScene, '/get_planning_scene',
                                          callback_group=ReentrantCallbackGroup())
        self._cup_ids = []

    def clear_leftovers(self) -> int:
        """Remove cups, the stack and a held cup left in MoveIt's scene by an earlier run
        (MoveIt keeps them until it restarts; a stale stack blocks every placement).
        Returns how many objects were removed."""
        if not self.get_cli.wait_for_service(timeout_sec=5.0):
            return 0
        req = GetPlanningScene.Request()
        req.components.components = (PlanningSceneComponents.WORLD_OBJECT_NAMES
                                     | PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)
        res = wait_future(self.get_cli.call_async(req), 5.0)
        if res is None:
            return 0
        ours = lambda i: i == 'stack' or i == 'held_cup' or i.startswith('cup_')
        world = [o.id for o in res.scene.world.collision_objects if ours(o.id)]
        attached = [a.object.id for a in res.scene.robot_state.attached_collision_objects
                    if ours(a.object.id)]
        if not world and not attached:
            return 0
        s = PlanningScene(is_diff=True)
        s.robot_state.is_diff = True
        for oid in attached:
            aco = AttachedCollisionObject(link_name='wrist_3_link')
            aco.object.id = oid
            aco.object.operation = CollisionObject.REMOVE
            s.robot_state.attached_collision_objects.append(aco)
        self._apply(s)
        w = PlanningScene(is_diff=True)
        for oid in set(world) | set(attached):     # a detached object drops into the world
            w.world.collision_objects.append(
                _obj(oid, 'base_link', 0, [], [0, 0, 0], op=CollisionObject.REMOVE))
        self._apply(w)
        return len(set(world) | set(attached))

    def _apply(self, scene: PlanningScene) -> bool:
        if not self.cli.wait_for_service(timeout_sec=5.0):
            self.node.get_logger().warn('/apply_planning_scene not available')
            return False
        res = wait_future(self.cli.call_async(ApplyPlanningScene.Request(scene=scene)), 5.0)
        return bool(res and res.success)

    def setup_static(self, table_z, gripper_length, gripper_width, camera_box, extra_boxes=()):
        """Table + wrist attachments. camera_box = (size[3], center[3]) in wrist_3_link."""
        s = PlanningScene(is_diff=True)
        # Table top 3 mm below the measured surface so near-table moves are still allowed.
        s.world.collision_objects.append(
            _obj('table', 'base_link', SolidPrimitive.BOX, [2.0, 2.5, 0.05],
                 [0.0, 0.0, table_z - 0.003 - 0.025]))
        for obj_id, size, center in extra_boxes:
            s.world.collision_objects.append(
                _obj(obj_id, 'base_link', SolidPrimitive.BOX, size, center))
        s.robot_state.is_diff = True
        # Gripper: box from the flange to just short of the fingertips, so the fingers can
        # reach the wall without "colliding" with a cup we are about to grasp.
        g_len = gripper_length - 0.015
        for obj_id, size, center in [
                ('gripper', [gripper_width, gripper_width, g_len], [0.0, 0.0, g_len / 2]),
                ('camera_mount', camera_box[0], camera_box[1])]:
            s.robot_state.attached_collision_objects.append(AttachedCollisionObject(
                link_name='wrist_3_link',
                object=_obj(obj_id, 'wrist_3_link', SolidPrimitive.BOX, size, center),
                touch_links=TOUCH))
        return self._apply(s)

    def attach_held(self, aco: AttachedCollisionObject) -> bool:
        """Attach the held cup (from held_cup_object) so carry moves avoid hitting things."""
        s = PlanningScene(is_diff=True)
        s.robot_state.is_diff = True
        s.robot_state.attached_collision_objects.append(aco)
        return self._apply(s)

    def detach_cup(self) -> bool:
        s = PlanningScene(is_diff=True)
        s.robot_state.is_diff = True
        aco = AttachedCollisionObject(link_name='wrist_3_link')
        aco.object.id = 'held_cup'
        aco.object.operation = CollisionObject.REMOVE
        s.robot_state.attached_collision_objects.append(aco)
        ok = self._apply(s)
        # MoveIt drops a detached object back into the world; remove it there too.
        w = PlanningScene(is_diff=True)
        w.world.collision_objects.append(
            _obj('held_cup', 'base_link', 0, [], [0, 0, 0], op=CollisionObject.REMOVE))
        return self._apply(w) and ok

    def set_cups(self, table_z, cups, stack=None):
        """cups: list of (xy, radius, height) obstacles; stack: (xy, radius, height) or None."""
        s = PlanningScene(is_diff=True)
        for cid in self._cup_ids:
            s.world.collision_objects.append(
                _obj(cid, 'base_link', 0, [], [0, 0, 0], op=CollisionObject.REMOVE))
        self._cup_ids = []
        items = [(f'cup_{i}', c) for i, c in enumerate(cups)]
        if stack is not None:
            items.append(('stack', stack))
        for cid, (xy, r, h) in items:
            s.world.collision_objects.append(
                _obj(cid, 'base_link', SolidPrimitive.CYLINDER, [h, r],
                     [xy[0], xy[1], table_z + h / 2]))
            self._cup_ids.append(cid)
        return self._apply(s)


def held_cup_object(center_tool, axis_tool, radius, height) -> AttachedCollisionObject:
    """The held cup as a cylinder attached to wrist_3_link (center and axis in that frame).
    Used both in the planning scene while carrying and in IK checks before picking."""
    a = np.asarray(axis_tool, float)
    a = a / np.linalg.norm(a)
    # rotation taking the cylinder's z axis onto the cup axis
    k = np.cross([0, 0, 1], a)
    if np.linalg.norm(k) < 1e-9:
        q = [0.0, 0.0, 0.0, 1.0] if a[2] > 0 else [1.0, 0.0, 0.0, 0.0]
    else:
        ang = np.arccos(np.clip(a[2], -1, 1))
        q = Rot.from_rotvec(k / np.linalg.norm(k) * ang).as_quat()
    co = _obj('held_cup', 'wrist_3_link', SolidPrimitive.CYLINDER, [height, radius], center_tool)
    p = co.primitive_poses[0].orientation
    p.x, p.y, p.z, p.w = (float(v) for v in q)
    return AttachedCollisionObject(link_name='wrist_3_link', object=co, touch_links=TOUCH)
