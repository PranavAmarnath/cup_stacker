#!/usr/bin/env python3
"""Run the cup detector on point clouds saved in the lab (perception dump_dir).

In the lab:   ros2 launch cup_manipulation bringup.launch.py task:=false dump_dir:=$HOME/cup_clouds
At home:      python3 tools/run_on_npy.py ~/cup_clouds/*.npy --table-z -0.16

Writes <file>_debug.png next to each cloud. Tune DetectorParams here, then copy the values
into config/params.yaml.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'cup_perception'))
from cup_perception.cup_detector import DetectorParams, detect_cups, draw_debug  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--table-z', type=float, default=-0.16)
    ap.add_argument('--x', type=float, nargs=2, default=(-0.20, 0.48))   # workspace + stack zone
    ap.add_argument('--y', type=float, nargs=2, default=(0.56, 0.85))
    a = ap.parse_args()
    params = DetectorParams(table_z_prior=a.table_z, x_range=tuple(a.x), y_range=tuple(a.y))
    for fn in a.files:
        pts = np.load(fn)
        cups, tz, hm = detect_cups(pts, params)
        print(f'{os.path.basename(fn)}: table z {tz:.4f}, {len(cups)} cups')
        for i, c in enumerate(cups):
            f = c.features
            print(f'  {i}: {c.state:8s} conf {c.confidence:.2f} rim {np.round(c.rim_center, 3)} '
                  f'R {c.rim_radius * 1000:.0f} mm  fill {f["fill"]:.2f} aspect {f["aspect"]:.2f}'
                  + f' height {f["h_top"] * 1000:.0f} mm (upright if >= {f.get("upright_min", 0) * 1000:.0f})'
                  + (' CUT OFF by view edge' if f.get('cut_off') else ''))
        out = os.path.splitext(fn)[0] + '_debug.png'
        cv2.imwrite(out, cv2.resize(draw_debug(hm, cups), None, fx=3, fy=3,
                                    interpolation=cv2.INTER_NEAREST))


if __name__ == '__main__':
    main()
