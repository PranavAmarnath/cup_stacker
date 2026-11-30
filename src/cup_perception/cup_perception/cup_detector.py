"""Cup detection from a point cloud in base_link. Pure NumPy + OpenCV, no ROS.

Pipeline
--------
1. estimate_table_z: densest height near the TABLE_Z prior (TABLE_Z differs per arm).
2. make_height_map: top-down image, each pixel = max height above the table.
3. Threshold + contours: one blob per cup (OpenCV).
4. Classify each blob, by height first (robust), then shape:
     upright  -> tall: top near the cup height (~120 mm). Shape is not trusted for this:
                 depth-camera edge artifacts and the view edge distort the round footprint.
     toppled  -> low (at most ~ the rim diameter, ~97 mm) and elongated; the wider and taller
                 end is the opening
     unknown  -> anything else (touching cups, cut off by the edge of the view); never picked
5. Pose: rim center, opening axis (base -> rim), rim radius.

Scope: cups are upright or on their side, and not touching each other.

Everything is in meters, in the robot base frame (base_link).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

UPRIGHT = "upright"
TOPPLED = "toppled"
UNKNOWN = "unknown"


@dataclass
class CupSpec:
    """Measured dimensions of one cup type. MEASURE YOUR CUPS."""
    name: str
    rim_radius: float   # outer radius at the rim
    base_radius: float  # outer radius at the bottom
    height: float       # base to rim, along the axis

    @property
    def half_angle(self) -> float:
        """Cone half-angle. A toppled cup's axis is tilted up by this much."""
        return float(np.arctan2(self.rim_radius - self.base_radius, self.height))


# Measured: 97.5 mm across the rim lip, 63.3 mm base, 120 mm tall.
SOLO_16OZ = CupSpec("solo16", rim_radius=0.04875, base_radius=0.03165, height=0.120)


@dataclass
class DetectorParams:
    table_z_prior: float = -0.16          # TABLE_Z for this arm (base_link z of the table)
    table_search: float = 0.04            # look for the table within +/- this of the prior
    x_range: tuple = (-0.30, 0.30)        # workspace (where cups are scattered), base_link
    y_range: tuple = (0.35, 0.85)
    resolution: float = 0.003             # height-map pixel size (m)
    min_object_height: float = 0.012      # above table to count as "object"
    min_area: float = 0.0015              # m^2, smaller blobs are noise
    max_area: float = 0.020               # m^2, bigger blobs are merged cups / junk
    round_fill: float = 0.70              # blob area / enclosing-circle area above this = round
    round_aspect: float = 1.15            # minAreaRect long/short below this = round
    length_tol: float = 0.30              # toppled blob length must be within 30% of a cup height
    edge_margin: int = 2                  # px: blobs touching the view edge are cut off -> unknown
    view_pad: float = 0.07                # look this far past x_range/y_range, so a cup centered
                                          # inside the workspace is seen whole (> rim radius)
    cup_specs: list = field(default_factory=lambda: [SOLO_16OZ])


@dataclass
class CupDetection:
    state: str
    rim_center: np.ndarray        # (3,) base_link
    axis: np.ndarray              # (3,) unit, base -> rim (the way the opening faces)
    rim_radius: float
    length: float                 # base to rim
    cup_type: str
    confidence: float
    footprint_xy: np.ndarray      # (2,) blob center, for pick ordering / obstacles
    footprint_radius: float       # enclosing circle radius, for obstacles
    contour_px: np.ndarray = None  # for debug drawing
    features: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------
# Table and height map
# ----------------------------------------------------------------------------
def estimate_table_z(points: np.ndarray, prior: float, window: float = 0.04,
                     bin_size: float = 0.002, min_points: int = 500):
    """Densest z within prior +/- window. Returns None if the table isn't visible."""
    z = points[:, 2]
    z = z[np.abs(z - prior) < window]
    if z.size < min_points:
        return None
    edges = np.arange(prior - window, prior + window + bin_size, bin_size)
    hist, edges = np.histogram(z, bins=edges)
    k = int(np.argmax(hist))
    center = 0.5 * (edges[k] + edges[k + 1])
    near = z[np.abs(z - center) < 1.5 * bin_size]
    return float(np.median(near))


@dataclass
class HeightMap:
    h: np.ndarray        # (ny, nx) height above table, 0 where empty
    x0: float
    y0: float
    res: float

    def px_to_xy(self, cols, rows):
        cols = np.asarray(cols, dtype=float)
        rows = np.asarray(rows, dtype=float)
        return np.stack([self.x0 + (cols + 0.5) * self.res,
                         self.y0 + (rows + 0.5) * self.res], axis=-1)


def make_height_map(points: np.ndarray, table_z: float, x_range, y_range,
                    res: float) -> HeightMap:
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    keep = ((x >= x_range[0]) & (x < x_range[1]) &
            (y >= y_range[0]) & (y < y_range[1]) & (z > table_z - 0.01))
    x, y, h = x[keep], y[keep], z[keep] - table_z
    nx = int(np.ceil((x_range[1] - x_range[0]) / res))
    ny = int(np.ceil((y_range[1] - y_range[0]) / res))
    cols = np.clip(((x - x_range[0]) / res).astype(int), 0, nx - 1)
    rows = np.clip(((y - y_range[0]) / res).astype(int), 0, ny - 1)
    hm = np.zeros((ny, nx), dtype=np.float32)
    np.maximum.at(hm, (rows, cols), np.clip(h, 0, None).astype(np.float32))
    return HeightMap(hm, x_range[0], y_range[0], res)


# ----------------------------------------------------------------------------
# Small geometry helpers
# ----------------------------------------------------------------------------
def fit_circle(xy: np.ndarray):
    """Algebraic (Kasa) least-squares circle fit. Returns (center (2,), radius)."""
    x, y = xy[:, 0], xy[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    (a, c, d), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = a / 2, c / 2
    return np.array([cx, cy]), float(np.sqrt(max(d + cx ** 2 + cy ** 2, 0.0)))


def _nearest_spec(specs, rim_radius=None, length=None):
    best, best_err = specs[0], np.inf
    for s in specs:
        err = 0.0
        if rim_radius is not None:
            err += ((rim_radius - s.rim_radius) / s.rim_radius) ** 2
        if length is not None:
            err += ((length - s.height) / s.height) ** 2
        if err < best_err:
            best, best_err = s, err
    return best


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
def detect_cups(points: np.ndarray, params: DetectorParams):
    """points: (N, 3) in base_link. Returns (list[CupDetection], table_z, HeightMap)."""
    table_z = estimate_table_z(points, params.table_z_prior, params.table_search)
    if table_z is None:
        table_z = params.table_z_prior

    pad = params.view_pad
    hm = make_height_map(points, table_z,
                         (params.x_range[0] - pad, params.x_range[1] + pad),
                         (params.y_range[0] - pad, params.y_range[1] + pad), params.resolution)
    mask = (hm.h > params.min_object_height).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)  # fill depth dropouts
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)   # remove specks
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    px_area = params.resolution ** 2
    cups = []
    for cnt in contours:
        area = cv2.contourArea(cnt) * px_area
        if not (params.min_area <= area <= params.max_area):
            continue
        det = _classify_blob(cnt, hm, table_z, params)
        if det is not None:
            cups.append(det)
    return cups, table_z, hm


def _classify_blob(cnt, hm: HeightMap, table_z: float, p: DetectorParams):
    res = hm.res
    region = np.zeros(hm.h.shape, np.uint8)
    cv2.drawContours(region, [cnt], -1, 1, thickness=-1)
    rows, cols = np.nonzero(region)
    xy = hm.px_to_xy(cols, rows)
    h = hm.h[rows, cols]

    area = len(rows) * res ** 2
    (ccx, ccy), r_px = cv2.minEnclosingCircle(cnt)
    r_enc = (r_px + 0.5) * res
    fill = area / (np.pi * r_enc ** 2)
    (_, _), (w_px, l_px), _ = cv2.minAreaRect(cnt)
    long_, short_ = max(w_px, l_px), max(min(w_px, l_px), 1e-6)
    aspect = long_ / short_
    h_top = float(np.percentile(h, 95))
    enc_xy = hm.px_to_xy(ccx, ccy)

    feats = dict(area=area, fill=fill, aspect=aspect, h_top=h_top, r_enc=r_enc)

    # Cut off by the edge of the view: shape and size are unreliable, never pick it.
    ny, nx = hm.h.shape
    x, y, w, hgt = cv2.boundingRect(cnt)
    m = p.edge_margin
    if x <= m or y <= m or x + w >= nx - m or y + hgt >= ny - m:
        feats["cut_off"] = 1.0
        return CupDetection(UNKNOWN, np.array([*enc_xy, table_z + h_top]), np.zeros(3), r_enc,
                            h_top, "", 0.0, enc_xy, r_enc, cnt, feats)

    # Upright vs toppled by height: an upright cup stands ~cup height tall, a toppled one is
    # at most ~its rim diameter. Split halfway between the two.
    spec_h = max(p.cup_specs, key=lambda s: s.height)
    upright_min = 0.5 * (spec_h.height + 2 * spec_h.rim_radius)
    feats["upright_min"] = upright_min

    if h_top >= upright_min:
        # Upright. Fit the rim circle to the tallest pixels (the rim ring) only: edge artifacts
        # (stray points between the rim and the table) are lower and get left out.
        ring = h > 0.85 * h_top
        if ring.sum() < 10:
            ring = np.ones(len(h), bool)
        c_xy, r_fit = fit_circle(xy[ring])
        for _ in range(3):                         # drop outliers, refit
            res_ = np.abs(np.linalg.norm(xy[ring] - c_xy, axis=1) - r_fit)
            keep = res_ < max(3 * res, 2.5 * np.median(res_))
            if keep.sum() < 10:
                break
            idx = np.flatnonzero(ring)[keep]
            ring = np.zeros(len(h), bool)
            ring[idx] = True
            c_xy, r_fit = fit_circle(xy[ring])
        d = np.linalg.norm(xy - c_xy, axis=1)
        # One cup only: rim-height pixels well outside this rim belong to another cup (touching
        # cups merged into one blob). Edge artifacts reach rim height only right next to the rim.
        stray = (h > 0.85 * h_top) & (d > r_fit + 0.02)
        feats["stray_frac"] = float(stray.sum()) / max(int(ring.sum()), 1)
        spec = _nearest_spec(p.cup_specs, rim_radius=r_fit)
        feats["rim_r"] = r_fit
        if (feats["stray_frac"] > 0.2
                or abs(r_fit - spec.rim_radius) > 0.25 * spec.rim_radius):   # not one cup's rim
            return CupDetection(UNKNOWN, np.array([*enc_xy, table_z + h_top]), np.zeros(3),
                                r_enc, h_top, "", 0.0, enc_xy, r_enc, cnt, feats)
        # Confidence: an open cup seen from above has a low center (you see into it).
        center = d < 0.4 * r_fit
        center_ratio = float(np.median(h[center])) / max(h_top, 1e-6) if center.any() else 1.0
        feats["center_ratio"] = center_ratio
        rim_z = table_z + float(np.percentile(h[ring], 90))
        conf = float(np.clip(1.0 - center_ratio, 0, 1))
        return CupDetection(UPRIGHT, np.array([c_xy[0], c_xy[1], rim_z]),
                            np.array([0.0, 0.0, 1.0]), r_fit, h_top, spec.name, conf,
                            c_xy, r_enc, cnt, feats)

    if aspect >= 1.05:
        det = _toppled_pose(xy, h, table_z, p, cnt, enc_xy, r_enc, feats)
        if det is not None:
            spec = next(s for s in p.cup_specs if s.name == det.cup_type)
            if abs(det.length - spec.height) <= p.length_tol * spec.height:
                return det

    return CupDetection(UNKNOWN, np.array([*enc_xy, table_z + h_top]), np.zeros(3), r_enc,
                        h_top, "", 0.0, enc_xy, r_enc, cnt, feats)


def _toppled_pose(xy, h, table_z, p, cnt, enc_xy, r_enc, feats, n_bins=12):
    """Cup on its side. PCA gives the long axis; the rim end is wider and taller."""
    mean = xy.mean(axis=0)
    cov = np.cov((xy - mean).T)
    evals, evecs = np.linalg.eigh(cov)
    e1 = evecs[:, np.argmax(evals)]
    e2 = np.array([-e1[1], e1[0]])
    s = (xy - mean) @ e1
    t = (xy - mean) @ e2

    lo, hi = np.percentile(s, 1), np.percentile(s, 99)
    edges = np.linspace(lo, hi, n_bins + 1)
    centers, widths, heights, t_mid = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (s >= a) & (s < b)
        if m.sum() < 5:
            continue
        centers.append(0.5 * (a + b))
        widths.append(np.percentile(t[m], 97) - np.percentile(t[m], 3))
        heights.append(np.percentile(h[m], 95))
        t_mid.append(0.5 * (np.percentile(t[m], 97) + np.percentile(t[m], 3)))
    centers, widths, heights, t_mid = map(np.asarray, (centers, widths, heights, t_mid))
    if len(centers) < 4:
        return None

    # Ignore the very ends (rounded off by noise / rim lip) when fitting the taper.
    core = slice(1, -1)
    slope_w = np.polyfit(centers[core], widths[core], 1)[0]
    slope_h = np.polyfit(centers[core], heights[core], 1)[0]
    score = slope_w + slope_h            # > 0 means rim is at +s
    sign = 1.0 if score > 0 else -1.0
    u_xy = sign * e1

    # Rim end: average the last two bins on the rim side.
    idx = np.argsort(sign * centers)[-2:]
    rim_ext = hi if sign > 0 else -lo      # coordinate along u of the rim end
    base_ext = lo if sign > 0 else -hi     # coordinate along u of the base end
    length = float(rim_ext - base_ext)
    rim_r = float(0.25 * (np.mean(widths[idx]) + np.mean(heights[idx])))
    spec = _nearest_spec(p.cup_specs, rim_radius=rim_r, length=length)

    # Axis tilts up toward the rim by the cone half-angle (bottom generatrix lies on the table).
    beta = spec.half_angle
    axis = np.array([u_xy[0] * np.cos(beta), u_xy[1] * np.cos(beta), np.sin(beta)])
    rim_xy = mean + u_xy * rim_ext + e2 * float(np.mean(t_mid[idx]))
    # Step back from the outermost points by the rim's tilt so we land on the rim plane center.
    rim_xy = rim_xy - u_xy * rim_r * np.sin(beta)
    rim_z = table_z + rim_r * np.cos(beta)

    # Confidence: how clearly one end is bigger, relative to the expected taper.
    expected = 2 * (spec.rim_radius - spec.base_radius) / spec.height
    conf = float(np.clip(abs(score) / (2 * expected + 1e-9), 0, 1))
    feats.update(slope_w=slope_w, slope_h=slope_h, length=length, rim_r=rim_r)
    return CupDetection(TOPPLED, np.array([rim_xy[0], rim_xy[1], rim_z]), axis, rim_r,
                        length, spec.name, conf, mean, r_enc, cnt, feats)


# ----------------------------------------------------------------------------
# Debug drawing
# ----------------------------------------------------------------------------
def draw_debug(hm: HeightMap, cups, max_h: float = 0.13) -> np.ndarray:
    """Color top-down view (BGR) with detections drawn. +x right, +y down the image."""
    img = np.clip(hm.h / max_h * 255, 0, 255).astype(np.uint8)
    img = cv2.applyColorMap(img, cv2.COLORMAP_VIRIDIS)
    img[hm.h <= 0] = (30, 30, 30)
    colors = {UPRIGHT: (0, 255, 0), TOPPLED: (0, 165, 255), UNKNOWN: (128, 128, 128)}

    def to_px(xy):
        return (int((xy[0] - hm.x0) / hm.res), int((xy[1] - hm.y0) / hm.res))

    for i, c in enumerate(cups):
        col = colors.get(c.state, (255, 255, 255))
        if c.contour_px is not None:
            cv2.drawContours(img, [c.contour_px], -1, col, 1)
        rc = to_px(c.rim_center[:2])
        cv2.circle(img, rc, 3, (0, 0, 255), -1)
        if c.state == TOPPLED:
            tip = to_px(c.rim_center[:2] + 0.04 * c.axis[:2] / (np.linalg.norm(c.axis[:2]) + 1e-9))
            cv2.arrowedLine(img, rc, tip, (0, 0, 255), 1, tipLength=0.3)
        cv2.putText(img, f"{i}:{c.state[0].upper()} {c.confidence:.2f}",
                    (rc[0] + 5, rc[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
    return img
