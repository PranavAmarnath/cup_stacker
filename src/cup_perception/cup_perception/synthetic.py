"""Synthetic point clouds of cups on a table, as an overhead camera would see them.

Used by the tests and tools/synth_demo.py so perception can be developed without the robot.
Visibility is approximated with a top-down z-buffer: for each small xy cell only the highest
point survives (what a camera straight above would see).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from .cup_detector import CupSpec, SOLO_16OZ


def cup_surface(spec: CupSpec, spacing: float = 0.0015) -> np.ndarray:
    """Points on a cup in its own frame: base center at origin, axis +z, open at the top."""
    pts = []
    n_z = int(spec.height / spacing) + 1
    for z in np.linspace(0, spec.height, n_z):
        rho = spec.base_radius + (spec.rim_radius - spec.base_radius) * z / spec.height
        for r in (rho, rho - 0.0008):                    # outer and inner wall
            n_t = max(int(2 * np.pi * r / spacing), 12)
            th = np.linspace(0, 2 * np.pi, n_t, endpoint=False)
            pts.append(np.column_stack([r * np.cos(th), r * np.sin(th), np.full(n_t, z)]))
    # bottom: outer face at z=0 and inside floor at z=4 mm
    for z in (0.0, 0.004):
        for r in np.arange(0, spec.base_radius, spacing):
            n_t = max(int(2 * np.pi * r / spacing), 1)
            th = np.linspace(0, 2 * np.pi, n_t, endpoint=False)
            pts.append(np.column_stack([r * np.cos(th), r * np.sin(th), np.full(n_t, z)]))
    return np.vstack(pts)


def place_cup(spec: CupSpec, state: str, xy, yaw: float, table_z: float) -> np.ndarray:
    """Cup points in the world. yaw = direction the opening faces (toppled only)."""
    p = cup_surface(spec)
    if state == "upright":
        rot = R.identity()
    elif state == "toppled":
        beta = spec.half_angle
        rot = R.from_euler("z", yaw) * R.from_euler("y", np.pi / 2 - beta)
    else:
        raise ValueError(state)
    p = rot.apply(p)
    p[:, 2] -= p[:, 2].min()
    # center the footprint on xy (toppled: center of the silhouette)
    p[:, :2] -= 0.5 * (p[:, :2].min(axis=0) + p[:, :2].max(axis=0))
    p[:, 0] += xy[0]
    p[:, 1] += xy[1]
    p[:, 2] += table_z
    return p


def true_pose(spec: CupSpec, state: str, xy, yaw: float, table_z: float):
    """Ground-truth rim center and axis for a cup made by place_cup."""
    base = np.zeros(3)
    rim = np.array([0, 0, spec.height])
    # Same transform as place_cup, applied to the base and rim centers.
    if state == "upright":
        rot = R.identity()
    else:
        rot = R.from_euler("z", yaw) * R.from_euler("y", np.pi / 2 - spec.half_angle)
    raw = rot.apply(cup_surface(spec))
    shift = np.array([*(-0.5 * (raw[:, :2].min(0) + raw[:, :2].max(0))), -raw[:, 2].min()])
    shift += np.array([xy[0], xy[1], table_z])
    rim_w = rot.apply(rim) + shift
    base_w = rot.apply(base) + shift
    axis = (rim_w - base_w) / np.linalg.norm(rim_w - base_w)
    return rim_w, axis


def table_points(x_range, y_range, table_z, spacing=0.004):
    xs = np.arange(*x_range, spacing)
    ys = np.arange(*y_range, spacing)
    X, Y = np.meshgrid(xs, ys)
    return np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, table_z)])


def top_down_visible(points: np.ndarray, cell: float = 0.0015) -> np.ndarray:
    """Keep the highest point in each xy cell (overhead camera z-buffer)."""
    key = np.floor(points[:, :2] / cell).astype(np.int64)
    order = np.lexsort((-points[:, 2], key[:, 1], key[:, 0]))
    k = key[order]
    first = np.ones(len(k), bool)
    first[1:] = np.any(k[1:] != k[:-1], axis=1)
    return points[order[first]]


def make_scene(cups, table_z=-0.16, x_range=(-0.30, 0.30), y_range=(0.35, 0.85),
               noise=0.0015, seed=0, spec: CupSpec = SOLO_16OZ, pitch: float = 0.0065):
    """cups: list of (state, (x, y), yaw), or ('stack', (x, y), n) for n nested upright cups.
    Returns an (N, 3) point cloud in base_link."""
    rng = np.random.default_rng(seed)
    parts = [table_points((x_range[0] - 0.05, x_range[1] + 0.05),
                          (y_range[0] - 0.05, y_range[1] + 0.05), table_z)]
    for state, xy, yaw in cups:
        if state == 'stack':
            for k in range(int(yaw)):              # nested cups, each one pitch higher
                parts.append(place_cup(spec, 'upright', xy, 0.0, table_z + k * pitch))
        else:
            parts.append(place_cup(spec, state, xy, yaw, table_z))
    pts = top_down_visible(np.vstack(parts))
    pts = pts + rng.normal(0, noise, pts.shape)
    # a bit of clutter below/above the table band (cables, floor reflections)
    junk = rng.uniform([x_range[0], y_range[0], table_z - 0.3],
                       [x_range[1], y_range[1], table_z - 0.05], (300, 3))
    return np.vstack([pts, junk]).astype(np.float32)


def add_edge_artifacts(points, table_z, camera=(0.15, 0.74, 0.43), frac=0.05, n_per=6, seed=0):
    """RealSense 'flying pixels': stray points on the camera ray between a cup's top edge and
    the table behind it. They stretch an upright cup's footprint away from the camera."""
    rng = np.random.default_rng(seed)
    cam = np.asarray(camera, float)
    top = points[points[:, 2] > table_z + 0.10]
    top = top[rng.random(len(top)) < frac]
    out = []
    for p in top:
        d = (p - cam) / np.linalg.norm(p - cam)
        s = (table_z - p[2]) / d[2]
        out.extend(p + t * d for t in rng.uniform(0, s, n_per))
    return np.vstack([points, np.array(out).reshape(-1, 3)]).astype(np.float32)
