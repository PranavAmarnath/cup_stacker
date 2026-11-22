#!/usr/bin/env python3
"""Run the cup detector on a synthetic scene and save the top-down debug image.

    python3 tools/synth_demo.py                  # default 2 upright + 2 toppled scene
    python3 tools/synth_demo.py --random 6 --seed 3

No ROS needed. Green = upright, orange = toppled (arrow points out of the opening),
magenta = inverted. Red dot = rim center the grasp is planned from.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'cup_perception'))
from cup_perception.cup_detector import DetectorParams, detect_cups, draw_debug  # noqa: E402
from cup_perception.synthetic import make_scene, true_pose, SOLO_16OZ           # noqa: E402

DEFAULT = [('upright', (-0.15, 0.48), 0.0), ('upright', (0.12, 0.72), 0.0),
           ('toppled', (0.12, 0.48), 0.8), ('toppled', (-0.12, 0.72), 2.6)]


def random_scene(n, rng):
    cups = []
    while len(cups) < n:
        xy = rng.uniform([-0.22, 0.42], [0.22, 0.78])
        if all(np.linalg.norm(xy - np.array(c[1])) > 0.13 for c in cups):
            cups.append((rng.choice(['upright', 'toppled']), tuple(xy), rng.uniform(-np.pi, np.pi)))
    return cups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--random', type=int, default=0, help='number of random cups')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--table-z', type=float, default=-0.16)
    ap.add_argument('--out', default='synth_debug.png')
    a = ap.parse_args()

    scene = random_scene(a.random, np.random.default_rng(a.seed)) if a.random else DEFAULT
    pts = make_scene(scene, table_z=a.table_z, seed=a.seed)
    cups, tz, hm = detect_cups(pts, DetectorParams())
    print(f'{len(pts)} points, table z {tz:.4f} (true {a.table_z})')
    for state, xy, yaw in scene:
        c = min(cups, key=lambda c: np.linalg.norm(c.footprint_xy - np.asarray(xy)))
        rim, axis = true_pose(SOLO_16OZ, state, xy, yaw, a.table_z)
        ang = np.degrees(np.arccos(np.clip(c.axis @ axis, -1, 1)))
        print(f'  true {state:8s} -> {c.state:8s}  rim error {np.linalg.norm(c.rim_center - rim) * 1000:5.1f} mm'
              f'  axis error {ang:4.1f} deg  conf {c.confidence:.2f}')
    img = cv2.resize(draw_debug(hm, cups), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(a.out, img)
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
