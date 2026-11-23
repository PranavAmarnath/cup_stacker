"""Grasp math checks. Run: pytest src/  (no ROS needed)."""
import numpy as np
from scipy.spatial.transform import Rotation as R

from cup_manipulation import grasp_geometry as gg

G = gg.GripperModel(length=0.14, jaw_axis_angle_deg=90.0)


def upright_cup(xy=(0.0, 0.6), tz=-0.16):
    return gg.CupPose(np.array([xy[0], xy[1], tz + 0.12]), np.array([0, 0, 1.0]),
                      0.0475, 0.12, 'upright')


def toppled_cup(yaw=0.3, tz=-0.16):
    beta = np.arctan2(0.0475 - 0.03, 0.12)
    u = np.array([np.cos(yaw) * np.cos(beta), np.sin(yaw) * np.cos(beta), np.sin(beta)])
    return gg.CupPose(np.array([0.1, 0.6, tz + 0.0475 * np.cos(beta)]), u, 0.0475, 0.12,
                      'toppled')


def test_matches_lab5_down_orientation():
    # Lab 5: quaternion (0, 1, 0, 0) on wrist_3_link = gripper pointing down.
    rot = gg.tool_rotation([0, 0, -1], [0, 1, 0], 90.0)
    assert np.allclose(np.abs(rot.as_quat()), [0, 1, 0, 0], atol=1e-9)
    # ... and the wrist sits gripper_length straight above the fingertips.
    assert np.allclose(gg.wrist_position([0.1, 0.5, -0.1], rot, 0.14), [0.1, 0.5, 0.04])


def test_upright_grasp_geometry():
    cup = upright_cup()
    for g in gg.grasp_candidates(cup, G):
        assert np.allclose(g.approach, [0, 0, -1])
        # fingertip is on the rim wall, grasp_depth below the rim
        d = g.fingertip - cup.rim_center
        assert np.isclose(np.linalg.norm(d[:2]), cup.rim_radius)
        assert np.isclose(d[2], -0.012)
        # closing axis is radial (across the wall) and matches the tool's jaw axis
        assert abs(abs(g.jaw @ d / np.linalg.norm(d[:2])) - 1) < 1e-3
        jaw_tool = [np.cos(np.radians(90)), np.sin(np.radians(90)), 0]
        assert np.allclose(np.abs(g.rot.apply(jaw_tool)), np.abs(g.jaw), atol=1e-9)
        assert g.pregrasp[2] > g.fingertip[2]


def test_upright_avoids_neighbor():
    cup = upright_cup((0.0, 0.6))
    best = gg.grasp_candidates(cup, G, obstacles=[(np.array([0.08, 0.6]), 0.05)])[0]
    # the pinch should be on the side away from the neighbor at +x
    assert best.fingertip[0] < cup.rim_center[0]


def test_toppled_grasp_and_reorient():
    cup = toppled_cup()
    for g in gg.grasp_candidates(cup, G):
        # tool goes in through the opening, pinching the top of the rim
        assert np.allclose(g.approach, -cup.axis)
        assert g.fingertip[2] > cup.rim_center[2]
        assert abs(g.jaw[2]) > 0.95                       # fingers close vertically
        rot_hold = gg.rotate_approach_down(g.rot)
        assert np.allclose(rot_hold.apply([0, 0, 1]), [0, 0, -1], atol=1e-9)
        assert np.allclose(gg.held_cup_axis(g, rot_hold), [0, 0, 1], atol=1e-9)  # mouth up


def test_place_puts_rim_on_target():
    for cup in (upright_cup(), toppled_cup(1.2)):
        g = gg.grasp_candidates(cup, G)[0]
        rot = gg.rotate_approach_down(g.rot)
        rot = R.from_euler('z', 0.7) * rot
        target = np.array([0.45, 0.5, 0.0])
        f = gg.place_fingertip(g, rot, target)
        assert np.allclose(f + rot.apply(g.cup_offset_tool), target)


def test_release_height_clears_stack_rim():
    top = gg.stack_rim_z(-0.16, 0.12, 3, 0.013)
    assert np.isclose(top, -0.16 + 0.12 + 2 * 0.013)
    rel = gg.release_rim_z(top, pitch=0.013, depth=0.012, clearance=0.01)
    finger_bottom = rel - 0.012
    assert finger_bottom >= top + 0.01 - 1e-12        # outer finger stays above the stack rim
    assert rel - (top + 0.013) < 0.03                 # and the drop stays small


def test_toppled_grasp_puts_camera_mount_up():
    # Lab 5 mount sticks out along wrist_3_link +y; fingers close along +y (jaw angle 90).
    g_model = gg.GripperModel(length=0.09, jaw_axis_angle_deg=90.0, mount_dir=(-0.025, 0.13, 0))
    for yaw in np.linspace(-np.pi, np.pi, 7):
        cands = gg.grasp_candidates(toppled_cup(yaw), g_model)
        assert len(cands) == 1
        assert gg.mount_up(cands[0].rot, g_model) > 0.9


def test_toppled_side_pinch_when_fingers_close_across_the_mount():
    # Lab gripper: at tuck the fingers close left-right (wrist_3_link x) and the camera mount
    # sticks out along wrist_3_link +y. Then only a left/right rim pinch keeps the mount up.
    g_model = gg.GripperModel(length=0.14, jaw_axis_angle_deg=0.0, mount_dir=(-0.025, 0.13, 0))
    for yaw in np.linspace(-np.pi, np.pi, 9):
        cup = toppled_cup(yaw)
        cands = gg.grasp_candidates(cup, g_model)
        assert len(cands) == 2                                   # left rim and right rim
        for g in cands:
            assert gg.mount_up(g.rot, g_model) > 0.9
            assert abs(g.jaw[2]) < 0.05                          # fingers close horizontally
            assert np.allclose(g.approach, -cup.axis)            # still in through the opening
            assert abs(g.fingertip[2] - cup.rim_center[2]) < 0.005   # pinch at rim mid-height
            # tool frame jaw axis (x) really maps onto the planned closing direction
            assert abs(abs(g.rot.apply([1, 0, 0]) @ g.jaw) - 1) < 1e-9
            # the mount-up hold still swings the cup mouth-up
            rot_hold = gg.rotate_approach_down(g.rot)
            assert np.allclose(gg.held_cup_axis(g, rot_hold), [0, 0, 1], atol=1e-9)


def test_side_pinch_places_cup_center_on_stack():
    # Left or right rim pinch (lab gripper): the fingertips must end up one rim radius off the
    # stack axis, on the pinched side, so the cup's center (not the fingertips) is over the stack.
    g_model = gg.GripperModel(length=0.14, jaw_axis_angle_deg=0.0, mount_dir=(-0.025, 0.13, 0))
    target = np.array([0.45, 0.50, -0.02])
    for yaw in np.linspace(-np.pi, np.pi, 9):
        for g in gg.grasp_candidates(toppled_cup(yaw), g_model):
            for spin in (0.0, np.pi / 2, -np.pi / 2, np.pi):       # wrist yaw tried at the stack
                rot = R.from_euler('z', spin) * gg.rotate_approach_down(g.rot)
                f = gg.place_fingertip(g, rot, target)
                rim = f + rot.apply(g.cup_offset_tool)
                assert np.allclose(rim, target, atol=1e-9)              # cup center on the stack
                assert np.allclose(gg.held_cup_axis(g, rot), [0, 0, 1], atol=1e-9)
                off = np.linalg.norm(f[:2] - target[:2])
                assert abs(off - 0.0475) < 0.002                        # fingers on the rim wall


def test_grip_wall_below_lip():
    # Measured Solo cup: lip 3.5 mm out x 3.8 mm tall. Pad 15 mm, 2 mm gap under the lip.
    rim_r, base_r, h, lip_w, lip_h, pad, gap = 0.04875, 0.03165, 0.120, 0.0035, 0.0038, 0.015, 0.002
    depth = gg.lip_clear_depth(lip_h, gap, pad)
    assert np.isclose(depth - pad, lip_h + gap)                  # pad top sits under the lip
    inset = gg.wall_inset(rim_r, base_r, h, lip_w, lip_h, depth - pad / 2)
    assert lip_w < inset < lip_w + 0.003                          # wall: inside the lip + taper
    g_model = gg.GripperModel(length=0.14, jaw_axis_angle_deg=0.0, mount_dir=(-0.025, 0.13, 0))
    up = gg.CupPose(np.array([0.0, 0.6, -0.04]), np.array([0, 0, 1.0]), rim_r, h, 'upright')
    beta = np.arctan2(rim_r - base_r, h)
    lying = gg.CupPose(np.array([0.1, 0.6, -0.16 + rim_r * np.cos(beta)]),
                       np.array([np.cos(beta), 0, np.sin(beta)]), rim_r, h, 'toppled')
    for cup in (up, lying):
        for g in gg.grasp_candidates(cup, g_model, depth, 0.08, pinch_inset=inset):
            u = unit = cup.axis / np.linalg.norm(cup.axis)
            v = g.fingertip - cup.rim_center
            radial = np.linalg.norm(v - (v @ unit) * unit)
            assert np.isclose(radial, rim_r - inset)              # fingertips on the wall
            assert np.isclose(-(v @ u), depth)                    # finger ends `depth` down
            rot = gg.rotate_approach_down(g.rot)
            target = np.array([0.45, 0.5, 0.0])
            rim = gg.place_fingertip(g, rot, target) + rot.apply(g.cup_offset_tool)
            assert np.allclose(rim, target)                       # still centered on the stack
