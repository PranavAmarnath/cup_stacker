"""Offline tests on synthetic clouds. Run: pytest src/  (no ROS needed)."""
import numpy as np
import pytest

from cup_perception.cup_detector import (DetectorParams, detect_cups, estimate_table_z,
                                         SOLO_16OZ, UPRIGHT, TOPPLED, UNKNOWN)
from cup_perception.synthetic import add_edge_artifacts, make_scene, true_pose

TZ = -0.16


def _match(cups, xy):
    return min(cups, key=lambda c: np.linalg.norm(c.footprint_xy - np.asarray(xy)))


@pytest.mark.parametrize('tz', [-0.16, -0.145, -0.18])
def test_table_height(tz):
    pts = make_scene([('upright', (0.0, 0.6), 0)], table_z=tz)
    assert abs(estimate_table_z(pts, prior=-0.16) - tz) < 0.003


def test_upright_pose():
    pts = make_scene([('upright', (-0.12, 0.55), 0)], table_z=TZ)
    cups, _, _ = detect_cups(pts, DetectorParams())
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
    cups, _, _ = detect_cups(pts, DetectorParams())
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
    cups, tz, _ = detect_cups(pts, DetectorParams(table_z_prior=-0.155))
    assert abs(tz + 0.17) < 0.003
    assert len(cups) == len(scene)
    for state, xy, _ in scene:
        assert _match(cups, xy).state == state


def test_merged_blob_is_not_picked():
    # Out of scope, but two touching cups must not turn into one bogus "toppled" cup.
    scene = [('upright', (0.0, 0.6), 0), ('upright', (0.095, 0.6), 0)]
    cups, _, _ = detect_cups(make_scene(scene, table_z=TZ), DetectorParams())
    assert all(c.state == UNKNOWN for c in cups)


@pytest.mark.parametrize('xy', [(0.15, 0.74), (0.0, 0.62), (0.2, 0.82), (-0.15, 0.82)])
def test_upright_with_edge_artifacts(xy):
    # Depth-camera edge artifacts stretch the round footprint; it must still read as upright
    # (classified by height, rim fit on the tallest pixels).
    pts = add_edge_artifacts(make_scene([('upright', xy, 0)], table_z=TZ), TZ, frac=0.05)
    cups, _, _ = detect_cups(pts, DetectorParams(x_range=(-0.2, 0.48), y_range=(0.56, 0.85)))
    assert [c.state for c in cups] == [UPRIGHT]
    assert np.linalg.norm(cups[0].rim_center[:2] - np.asarray(xy)) < 0.006


def test_upright_near_view_edge():
    # A cup centered just inside the workspace hangs over its edge; it must be seen whole.
    pts = make_scene([('upright', (0.0, 0.57), 0)], table_z=TZ)
    cups, _, _ = detect_cups(pts, DetectorParams(x_range=(-0.2, 0.48), y_range=(0.56, 0.85)))
    assert [c.state for c in cups] == [UPRIGHT]
