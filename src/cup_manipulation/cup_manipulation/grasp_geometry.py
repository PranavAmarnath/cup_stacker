"""Rim-pinch grasp geometry. Pure NumPy/SciPy, no ROS.

One grasp model covers both cases:

    pinch point   P = c + (R - i) n    (c = rim center, R = rim radius, i = wall inset, n radial)
    fingertip     f = P - d u          (d = grasp depth below the rim, u = cup axis base->rim)
    approach      a = -u               (tool +z, i.e. wrist_3_link +z, points into the cup)
    jaw axis      n                    (fingers close across the wall: one inside, one out)

Upright cup:  u = +z, so the tool points straight down (Lab 5 orientation) and n is any
              horizontal direction around the wall.
Toppled cup:  u is ~horizontal, so the tool comes in sideways through the opening and pinches
              the wall at the top, left or right, whichever keeps the camera mount pointing up
              (left/right for the lab gripper). Rotating the tool so a points
              down afterwards leaves the cup hanging mouth-up, i.e. the same grasp as an
              upright cup, so placing on the stack is shared code.

Frames: everything in base_link. The IK target is wrist_3_link (as in Lab 5), which sits
gripper_length behind the fingertips along the approach axis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as R

Z = np.array([0.0, 0.0, 1.0])


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


@dataclass
class CupPose:
    rim_center: np.ndarray
    axis: np.ndarray        # base -> rim
    rim_radius: float
    length: float
    state: str              # 'upright' | 'toppled'


@dataclass
class GripperModel:
    length: float = 0.14            # wrist_3_link origin -> fingertip (midway between the
                                    # two finger ENDS). MEASURE IT.
    jaw_axis_angle_deg: float = 0.0   # closing direction in the wrist_3_link xy plane, from +x.
                                      # 0: fingers close along wrist_3_link x (lab gripper).
    open_width: float = 0.050       # Hand-E stroke
    mount_dir: tuple = (0.0, 1.0, 0.0)  # side of wrist_3_link the camera mount sticks out of


@dataclass
class Grasp:
    fingertip: np.ndarray       # where the fingertip (midway between finger ends) goes
    rot: R                      # wrist_3_link orientation in base_link
    approach: np.ndarray        # tool +z in base_link
    jaw: np.ndarray             # closing direction in base_link
    pregrasp: np.ndarray        # fingertip position before the straight-line approach
    cup_offset_tool: np.ndarray  # (rim center - fingertip) in the tool frame
    score: float = 0.0

    def wrist_pose(self, gripper: GripperModel, fingertip=None, rot=None):
        """(position, quaternion xyzw) of wrist_3_link for a fingertip position."""
        f = self.fingertip if fingertip is None else fingertip
        r = self.rot if rot is None else rot
        return wrist_position(f, r, gripper.length), r.as_quat()


def tool_rotation(approach, jaw, jaw_axis_angle_deg: float) -> R:
    """Orientation whose +z is `approach` and whose finger closing axis is `jaw`."""
    a = unit(approach)
    n = unit(jaw - np.dot(jaw, a) * a)
    R0 = np.column_stack([n, np.cross(a, n), a])     # maps tool x -> n, tool z -> a
    th = np.radians(jaw_axis_angle_deg)
    return R.from_matrix(R0) * R.from_euler('z', -th)  # so tool jaw axis maps to n


def wrist_position(fingertip, rot: R, gripper_length: float):
    return np.asarray(fingertip) - gripper_length * rot.apply(Z)


def up_radial(axis):
    """Unit vector ⟂ axis, pointing as close to world +z as possible (top of a toppled cup)."""
    u = unit(axis)
    v = Z - np.dot(Z, u) * u
    if np.linalg.norm(v) < 1e-6:          # axis is vertical; any horizontal direction works
        return np.array([1.0, 0.0, 0.0])
    return unit(v)


def lip_clear_depth(lip_height: float, clearance: float, pad_height: float) -> float:
    """Finger-end depth below the rim top that keeps the whole pad below the lip."""
    return lip_height + clearance + pad_height


def wall_inset(rim_radius, base_radius, height, lip_width, lip_height, z) -> float:
    """How far inside the rim (lip) radius the outer wall surface is, z below the rim top.
    The lip sticks out lip_width past the wall; below it the wall tapers to the base."""
    r_top = rim_radius - lip_width                       # wall just under the lip
    r = r_top - (r_top - base_radius) * (z - lip_height) / (height - lip_height)
    return rim_radius - r


def make_grasp(cup: CupPose, n, gripper: GripperModel, depth: float, standoff: float,
               flip: bool = False, pinch_inset: float = 0.0) -> Grasp:
    """pinch_inset: aim this far inside the rim radius (at the wall, not the lip)."""
    u = unit(cup.axis)
    n = unit(n - np.dot(n, u) * u)
    P = cup.rim_center + (cup.rim_radius - pinch_inset) * n
    f = P - depth * u
    a = -u
    jaw = -n if flip else n                # fingers are symmetric; flipping rolls the wrist 180°
    rot = tool_rotation(a, jaw, gripper.jaw_axis_angle_deg)
    offset_tool = rot.inv().apply(cup.rim_center - f)
    return Grasp(f, rot, a, jaw, f - standoff * a, offset_tool)


def grasp_candidates(cup: CupPose, gripper: GripperModel, depth: float = 0.012,
                     standoff: float = 0.08, obstacles=(), robot_xy=(0.0, 0.0),
                     n_angles: int = 16, pinch_inset: float = 0.0):
    """Ranked grasp candidates.

    obstacles: list of (xy center, radius) footprints of the *other* cups.
    Upright: try n_angles directions around the wall; prefer room for the outer finger,
    then the side facing the robot (shorter reach). Toppled: pinch the top, left or right
    of the wall, whichever keeps the camera mount up.
    """
    out = []
    if cup.state == 'upright':
        for phi in np.linspace(0, 2 * np.pi, n_angles, endpoint=False):
            n = np.array([np.cos(phi), np.sin(phi), 0.0])
            outer = cup.rim_center[:2] + (cup.rim_radius - pinch_inset
                                          + gripper.open_width / 2) * n[:2]
            clear = min([np.linalg.norm(outer - np.asarray(c)) - r for c, r in obstacles],
                        default=0.10)
            reach = np.linalg.norm(outer - np.asarray(robot_xy))
            score = min(clear, 0.06) - 0.1 * reach
            if clear < 0.01:                   # outer finger would hit a neighbor
                score -= 1.0
            for flip in (False, True):
                g = make_grasp(cup, n, gripper, depth, standoff, flip, pinch_inset)
                g.score = score
                out.append(g)
    elif cup.state == 'toppled':
        # The tool is horizontal, so the camera mount must end up on top, away from the
        # table. Which point on the wall allows that depends on the fingers: if they close along
        # the axis the mount sticks out of, pinch the top of the wall; if they close across it
        # (the lab Hand-E: left-right at tuck, mount toward you), pinch the left or right
        # wall. Try top/left/right with both wrist rolls and keep the mount-up ones.
        n_top = up_radial(cup.axis)
        n_side = unit(np.cross(unit(cup.axis), n_top))     # horizontal, across the opening
        cands = [make_grasp(cup, n, gripper, depth, standoff, flip, pinch_inset)
                 for n in (n_top, n_side, -n_side) for flip in (False, True)]
        for g in cands:
            g.score = mount_up(g.rot, gripper)
        best = max(g.score for g in cands)
        out = [g for g in cands if g.score >= best - 0.1]
    else:
        return []
    out.sort(key=lambda g: -g.score)
    return out


def mount_up(rot: R, gripper: GripperModel) -> float:
    """How much the camera mount points up (1 = straight up, -1 = toward the table)."""
    m = np.asarray(gripper.mount_dir, float)
    return float(rot.apply(m / np.linalg.norm(m))[2])


def rotate_approach_down(rot: R) -> R:
    """Smallest rotation that turns the tool's approach axis to point straight down.

    For a toppled-cup grasp this swings the cup mouth-up while it hangs from the wall.
    """
    a = rot.apply(Z)
    target = -Z
    k = np.cross(a, target)
    s, c = np.linalg.norm(k), float(np.dot(a, target))
    if s < 1e-9:
        if c > 0:
            return rot
        k = rot.apply([1.0, 0.0, 0.0])        # 180°: rotate about any horizontal tool axis
        return R.from_rotvec(np.pi * unit(k)) * rot
    return R.from_rotvec(unit(k) * np.arctan2(s, c)) * rot


def held_cup_axis(grasp: Grasp, rot_now: R) -> np.ndarray:
    """Cup axis (base -> rim) in base_link given the current tool orientation."""
    u_tool = grasp.rot.inv().apply(-grasp.approach)
    return rot_now.apply(u_tool)


def place_fingertip(grasp: Grasp, rot_hold: R, target_rim_center) -> np.ndarray:
    """Fingertip position that puts the held cup's rim center at target_rim_center."""
    return np.asarray(target_rim_center) - rot_hold.apply(grasp.cup_offset_tool)


def stack_count_from_rim(rim_z: float, table_z: float, cup_height: float, pitch: float) -> int:
    """Number of nested cups in a stack whose top rim is at rim_z (inverse of stack_rim_z)."""
    return max(1, int(round((rim_z - table_z - cup_height) / pitch)) + 1)


def stack_rim_z(table_z: float, cup_height: float, n_cups: int, pitch: float) -> float:
    """Rim height of the top cup of a stack of n_cups (n_cups >= 1)."""
    return table_z + cup_height + (n_cups - 1) * pitch


def release_rim_z(stack_top_rim_z: float, pitch: float, depth: float,
                  clearance: float = 0.01) -> float:
    """Where the held cup's rim should be when we let go.

    Fully nested, the held rim sits one pitch above the stack's top rim. But the outer
    finger hangs `depth` below the held rim, right above the stack's rim, so we stop early
    and drop the cup; the taper centers it.
    """
    nested = stack_top_rim_z + pitch
    drop = max(0.0, depth - pitch) + clearance
    return nested + drop
