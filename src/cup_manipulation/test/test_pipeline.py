"""End to end without ROS: synthetic cloud -> detector -> grasp planner -> pinch point.

Checks that the planned pinch lands on the real rim wall. The Hand-E fingers open 25 mm each
side of the wall, so errors along the jaw axis must stay well under that.
"""
import numpy as np

from cup_manipulation import grasp_geometry as gg
from cup_perception.cup_detector import DetectorParams, detect_cups, SOLO_16OZ as S
from cup_perception.synthetic import make_scene, true_pose

TZ = -0.16
DEPTH = 0.012


def _scene(rng, n=4):
    cups = []
    while len(cups) < n:
        xy = rng.uniform([-0.22, 0.43], [0.22, 0.77])
        if all(np.linalg.norm(xy - np.array(c[1])) > 0.14 for c in cups):
            cups.append((rng.choice(['upright', 'toppled']), tuple(xy), rng.uniform(-np.pi, np.pi)))
    return cups


def test_pinch_lands_on_rim_wall():
    rng = np.random.default_rng(0)
    g_model = gg.GripperModel(length=0.09)
    jaw_err, axis_err = [], []
    for trial in range(15):
        scene = _scene(rng)
        cups, _, _ = detect_cups(make_scene(scene, table_z=TZ, seed=trial), DetectorParams(y_range=(0.35, 0.85)))
        for state, xy, yaw in scene:
            c = min(cups, key=lambda c: np.linalg.norm(c.footprint_xy - np.array(xy)))
            assert c.state == state
            rim, u = true_pose(S, state, xy, yaw, TZ)
            pose = gg.CupPose(c.rim_center, c.axis, c.rim_radius, c.length, c.state)
            g = gg.grasp_candidates(pose, g_model, DEPTH, 0.08)[0]
            pinch = g.fingertip - DEPTH * g.approach          # back up to the rim plane
            v = pinch - rim
            v_perp = v - (v @ u) * u
            wall = rim + S.rim_radius * v_perp / np.linalg.norm(v_perp)   # nearest true rim pt
            e = pinch - wall
            jaw_err.append(abs(e @ g.jaw))
            axis_err.append(abs(e @ u))
    assert max(jaw_err) < 0.008, f'pinch off the wall by {max(jaw_err) * 1000:.1f} mm'
    assert max(axis_err) < 0.010, f'grasp depth off by {max(axis_err) * 1000:.1f} mm'


def test_stack_is_detected_and_counted():
    # A stack of n nested cups is seen as one upright cup; its rim height gives n back.
    for n in (1, 2, 3, 5):
        scene = [('stack', (0.40, 0.66), n), ('upright', (0.0, 0.65), 0)]
        pts = make_scene(scene, table_z=TZ, x_range=(-0.2, 0.48), y_range=(0.56, 0.85), seed=n)
        cups, tz, _ = detect_cups(pts, DetectorParams(x_range=(-0.2, 0.48), y_range=(0.56, 0.85)))
        st = min(cups, key=lambda c: np.linalg.norm(c.footprint_xy - [0.40, 0.66]))
        assert st.state == 'upright'
        assert np.linalg.norm(st.rim_center[:2] - [0.40, 0.66]) < 0.005
        assert gg.stack_count_from_rim(st.rim_center[2], tz, S.height, 0.0065) == n
