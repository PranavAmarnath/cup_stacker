"""Offline tests on synthetic clouds. Run: pytest src/  (no ROS needed)."""
import numpy as np
import pytest

from cup_perception.cup_detector import (DetectorParams, detect_cups, estimate_table_z,
                                         SOLO_16OZ, UPRIGHT, TOPPLED, UNKNOWN)
from cup_perception.synthetic import make_scene, true_pose

TZ = -0.16


def _match(cups, xy):
    return min(cups, key=lambda c: np.linalg.norm(c.footprint_xy - np.asarray(xy)))


@pytest.mark.parametrize('tz', [-0.16, -0.145, -0.18])
def test_table_height(tz):
    pts = make_scene([('upright', (0.0, 0.6), 0)], table_z=tz)
    assert abs(estimate_table_z(pts, prior=-0.16) - tz) < 0.003


def test_upright_pose():
    pts = make_scene([('upright', (-0.12, 0.55), 0)], table_z=TZ)
    cups, _, _ = detect_cups(pts, DetectorParams(y_range=(0.35, 0.85)))
    assert len(cups) == 1
    c = cups[0]
    rim, _ = true_pose(SOLO_16OZ, 'upright', (-0.12, 0.55), 0, TZ)
    assert c.state == UPRIGHT
    assert np.linalg.norm(c.rim_center[:2] - rim[:2]) < 0.005
    assert abs(c.rim_center[2] - rim[2]) < 0.008
    assert abs(c.rim_radius - SOLO_16OZ.rim_radius) < 0.005


@pytest.mark.parametrize('yaw', np.linspace(-np.pi, np.pi, 9)[:-1])
def test_toppled_direction_and_rim(yaw):
    xy = (0.05, 0.6)
    pts = make_scene([('toppled', xy, yaw)], table_z=TZ, seed=int(yaw * 10) % 7)
    cups, _, _ = detect_cups(pts, DetectorParams(y_range=(0.35, 0.85)))
    assert len(cups) == 1
    c = cups[0]
    rim, axis = true_pose(SOLO_16OZ, 'toppled', xy, yaw, TZ)
    assert c.state == TOPPLED
    ang = np.degrees(np.arccos(np.clip(c.axis @ axis, -1, 1)))
    assert ang < 10, f'axis off by {ang:.1f} deg'
    assert np.linalg.norm(c.rim_center - rim) < 0.012


def test_mixed_scene_and_wrong_table_prior():
    scene = [('upright', (-0.18, 0.45), 0), ('upright', (0.0, 0.48), 0),
             ('toppled', (0.18, 0.5), 1.0), ('toppled', (-0.1, 0.72), -2.0),
             ('upright', (0.15, 0.75), 0)]
    pts = make_scene(scene, table_z=-0.17)
    cups, tz, _ = detect_cups(pts, DetectorParams(table_z_prior=-0.155, y_range=(0.35, 0.85)))
    assert abs(tz + 0.17) < 0.003
    assert len(cups) == len(scene)
    for state, xy, _ in scene:
        assert _match(cups, xy).state == state


def test_merged_blob_is_not_picked():
    # Out of scope, but two touching cups must not turn into one bogus "toppled" cup.
    scene = [('upright', (0.0, 0.6), 0), ('upright', (0.095, 0.6), 0)]
    cups, _, _ = detect_cups(make_scene(scene, table_z=TZ),
                             DetectorParams(unknown_as_upright=False))
    assert all(c.state == UNKNOWN for c in cups)
    # Default: unknown blobs are reported as upright with confidence 0.5 (user's choice).
    cups, _, _ = detect_cups(make_scene(scene, table_z=TZ), DetectorParams(y_range=(0.35, 0.85)))
    assert all(c.state == UPRIGHT and c.confidence == 0.5 for c in cups)


def _flying_pixels(rim_xy, rim_r, rim_z, table_z, toward, n=4000, length=0.04, seed=0):
    """RealSense edge smear: points between the rim and the table behind it, along the view."""
    rng = np.random.default_rng(seed)
    d = np.asarray(toward, float) / np.linalg.norm(toward)
    t = rng.uniform(0, 1, n)                                  # 0 at the rim, 1 at the table
    ang = rng.uniform(-0.6, 0.6, n)                            # on the far side of the rim
    side = np.stack([np.cos(np.arctan2(d[1], d[0]) + ang), np.sin(np.arctan2(d[1], d[0]) + ang)], 1)
    xy = np.asarray(rim_xy) + side * rim_r + d * (t * length)[:, None]
    z = rim_z + (table_z - rim_z) * t
    return np.column_stack([xy, z])


def test_upright_with_smeared_edge_is_still_upright():
    # A real-cloud failure: every upright cup came out "toppled". The rim-to-table smear makes
    # the outline long; height still says upright.
    from cup_perception.cup_detector import UPRIGHT
    for k, toward in enumerate([(0, 1), (1, 0), (-1, 1), (0, -1)]):
        xy = (0.05, 0.66)
        pts = make_scene([('upright', xy, 0)], table_z=TZ, x_range=(-0.2, 0.3), y_range=(0.5, 0.85),
                         seed=k)
        rim, _ = true_pose(SOLO_16OZ, 'upright', xy, 0, TZ)
        smear = _flying_pixels(xy, SOLO_16OZ.rim_radius, rim[2], TZ, toward, seed=k)
        cups, _, _ = detect_cups(np.vstack([pts, smear]).astype(np.float32),
                                 DetectorParams(x_range=(-0.2, 0.3), y_range=(0.5, 0.85)))
        assert len(cups) == 1
        c = cups[0]
        assert c.features['aspect'] > 1.15 or not c.features['round']   # outline really smeared
        assert c.state == UPRIGHT, c.features
        assert np.linalg.norm(c.rim_center[:2] - rim[:2]) < 0.006


def test_low_confidence_toppled_is_upright():
    # Baymax: upright cups came out "toppled" with confidence < 0.6. Reproduce: the camera reads
    # the rim low (a 10 cm cup, so the height rule doesn't fire) and the edge smear stretches the
    # outline. No taper -> low toppled confidence -> refit as upright.
    from cup_perception.cup_detector import CupSpec, UPRIGHT
    short = CupSpec("short", SOLO_16OZ.rim_radius, SOLO_16OZ.base_radius, 0.100)
    for k, toward in enumerate([(0, 1), (1, 0), (-1, 1)]):
        xy = (0.05, 0.66)
        pts = make_scene([('upright', xy, 0)], table_z=TZ, x_range=(-0.2, 0.3),
                         y_range=(0.5, 0.85), seed=k, spec=short)
        # Stretched on two opposite sides: long, but no taper (unlike a one-sided smear, which
        # looks like a confidently toppled cup and is caught by the height rule instead).
        smear = [_flying_pixels(xy, short.rim_radius, TZ + short.height, TZ, sgn * np.array(toward),
                                seed=k + i) for i, sgn in enumerate((1, -1))]
        cups, _, _ = detect_cups(np.vstack([pts, *smear]).astype(np.float32),
                                 DetectorParams(x_range=(-0.2, 0.3), y_range=(0.5, 0.85)))
        assert len(cups) == 1
        c = cups[0]
        assert c.state == UPRIGHT, c.features
        assert 'toppled_conf' in c.features and c.features['toppled_conf'] < 0.6
        assert np.linalg.norm(c.rim_center[:2] - np.array(xy)) < 0.006
