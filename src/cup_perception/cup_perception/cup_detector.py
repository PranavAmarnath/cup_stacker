"""Cup detection from a point cloud in base_link. Pure NumPy + OpenCV, no ROS.

Pipeline
--------
1. estimate_table_z: densest height near the TABLE_Z prior (TABLE_Z differs per arm).
2. make_height_map: top-down image, each pixel = max height above the table.
3. Threshold + contours: one blob per cup (OpenCV).
4. Classify each blob from its shape and height profile:
     upright  -> round footprint
     toppled  -> trapezoid footprint; the wider and taller end is the rim
     unknown  -> anything else (e.g. touching cups merged into one blob); never picked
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
    y_range: tuple = (0.56, 0.85)
    resolution: float = 0.003             # height-map pixel size (m)
    min_object_height: float = 0.03       # above table to count as "object" (3 cm: below the
                                          # lowest part of a lying cup, above low clutter/smear)
    min_area: float = 0.0015              # m^2, smaller blobs are noise
    max_area: float = 0.020               # m^2, bigger blobs are merged cups / junk
    round_fill: float = 0.70              # blob area / enclosing-circle area above this = round
    round_aspect: float = 1.15            # minAreaRect long/short below this = round
    length_tol: float = 0.30              # toppled blob length must be within 30% of a cup height
    toppled_min_confidence: float = 0.85  # "toppled" with less taper confidence = upright (Baymax)
    unknown_as_upright: bool = True       # report blobs that fit neither as upright (conf 0.5)
    view_pad: float = 0.06                # look this far past x_range/y_range (edge padding)
    split_prominence: float = 0.02        # a cup top rises this far above the valley to the next
    split_min_seed: float = 0.0004        # m^2: smaller high patches are noise, not a cup top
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


def upright_min_height(specs) -> float:
    """Blobs at least this tall are upright: halfway between a cup lying on its side
    (2 R cos(beta), measured at the rim end) and standing up (its height)."""
    return min(0.5 * (s.height + 2 * s.rim_radius * np.cos(s.half_angle)) for s in specs)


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
    """points: (N, 3) in base_link. Returns (list[CupDetection], table_z, HeightMap).

    Edge padding: the height map covers x_range/y_range plus view_pad on every side, so a cup
    centered inside the area but overhanging its edge is seen whole. Only cups whose center is
    inside x_range/y_range are reported; blobs cut off by the padded map's edge are dropped.
    Touching cups: blobs are split at their rims (see _split_blob) before classification.
    """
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
    ny, nx = hm.h.shape
    cups = []
    for blob in contours:
        if cv2.contourArea(blob) * px_area < params.min_area:
            continue
        x, y, w, h = cv2.boundingRect(blob)
        if x <= 1 or y <= 1 or x + w >= nx - 1 or y + h >= ny - 1:
            continue                       # cut off by the edge of the padded view: never pick
        for cnt in _split_blob(blob, hm, params):
            area = cv2.contourArea(cnt) * px_area
            if not (params.min_area <= area <= params.max_area):
                continue
            det = _classify_blob(cnt, hm, table_z, params)
            if det is None:
                continue
            cx, cy = det.footprint_xy
            if not (params.x_range[0] <= cx <= params.x_range[1]
                    and params.y_range[0] <= cy <= params.y_range[1]):
                continue                   # center in the padding, outside the area
            cups.append(det)
    return cups, table_z, hm


def _split_blob(blob, hm: HeightMap, p: DetectorParams):
    """Split a blob of touching cups at their rims. Returns a list of contours (one per cup).

    Each cup's top is its own high dome (an upright cup's rim ring at ~12 cm, a lying cup's top
    ridge at ~10 cm). The depth camera's edge smear that bridges two cups slopes down from the
    rims to the table, so there is always a valley between the tops. Seeds = domes at least
    split_prominence above their valley; seeds whose pixels fit one cup's rim circle are joined
    (a rim seen as broken arcs). With two or more seeds the blob is divided by a watershed on the
    height map, which cuts along the valleys. One seed (the usual case): blob unchanged.
    """
    region = np.zeros(hm.h.shape, np.uint8)
    cv2.drawContours(region, [blob], -1, 1, thickness=-1)
    h = np.where(region > 0, hm.h, 0.0).astype(np.float32)
    peak = float(np.percentile(h[region > 0], 98))
    if peak <= p.min_object_height:
        return [blob]
    # Seeds = every dome that rises at least split_prominence above the valley separating it
    # from the next dome (h-maxima: grayscale reconstruction of h - d under h). A cup's top
    # stands clear of the edge smear between cups; noise bumps don't.
    pr = p.split_prominence
    d = 2.0 * pr
    rec = np.clip(h - d, 0, None)
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(1000):
        nxt = np.minimum(cv2.dilate(rec, k3), h)
        if np.array_equal(nxt, rec):
            break
        rec = nxt
    # h - rec at a dome's top = min(its prominence over the valley, d): keep the band within pr
    # of each top whose prominence exceeds pr.
    top = (((h - rec) > pr) & (region > 0)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(top, connectivity=8)
    min_px = p.split_min_seed / (p.resolution ** 2)
    seeds = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_px]
    if len(seeds) < 2:
        return [blob]

    # Join seeds that are arcs of one rim: their pixels together fit one cup's rim circle.
    r_cup = max(s.rim_radius for s in p.cup_specs)
    groups = [[i] for i in seeds]
    merged = True
    while merged and len(groups) > 1:
        merged = False
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                rows, cols = np.nonzero(np.isin(labels, groups[a] + groups[b]))
                xy = hm.px_to_xy(cols, rows)
                c, r = fit_circle(xy)
                resid = float(np.mean(np.abs(np.linalg.norm(xy - c, axis=1) - r)))
                if abs(r - r_cup) < 0.2 * r_cup and resid < 0.006:
                    groups[a] += groups.pop(b)
                    merged = True
                    break
            if merged:
                break
    if len(groups) < 2:
        return [blob]

    # Watershed on inverted height: floods from each top, boundaries form in the low valleys.
    markers = np.zeros(hm.h.shape, np.int32)
    markers[region == 0] = len(groups) + 1                               # outside the blob
    for k, g in enumerate(groups, start=1):
        markers[np.isin(labels, g)] = k
    img = np.clip(255.0 * (1.0 - h / max(peak, 1e-6)), 0, 255).astype(np.uint8)
    cv2.watershed(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), markers)
    out = []
    for k in range(1, len(groups) + 1):
        part = ((markers == k) & (region > 0)).astype(np.uint8)
        cs, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cs:
            out.append(max(cs, key=cv2.contourArea))
    return out or [blob]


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
    round_ = fill > p.round_fill and aspect < p.round_aspect
    # Height decides when the outline can't: a cup on its side is at most 2R cos(beta) tall
    # (~97 mm), an upright cup is its full height (120 mm). Real clouds smear the rim edge
    # along the camera's line of sight ("flying pixels"), which stretches an upright cup's
    # outline so it no longer looks round; the smear never makes it taller.
    tall = h_top >= upright_min_height(p.cup_specs)
    feats.update(round=round_, tall=tall)

    if round_ or tall:
        return _upright_pose(cnt, hm, xy, h, h_top, table_z, p, enc_xy, r_enc, feats,
                             from_outline=round_, conf=1.0)

    if aspect >= 1.05:
        det = _toppled_pose(xy, h, table_z, p, cnt, enc_xy, r_enc, feats)
        if det is not None:
            if det.confidence < p.toppled_min_confidence:
                # Simple check: no clear taper means upright. A cup lying down always has one
                # end wider and taller (confidence near 1); on Baymax every "toppled" blob under
                # 0.6 was an upright cup with a stretched outline.
                feats["toppled_conf"] = det.confidence
                return _upright_pose(cnt, hm, xy, h, h_top, table_z, p, enc_xy, r_enc, feats,
                                     from_outline=False, conf=det.confidence)
            spec = next(s for s in p.cup_specs if s.name == det.cup_type)
            if abs(det.length - spec.height) <= p.length_tol * spec.height:
                return det

    return _unknown(p, xy, h, h_top, table_z, enc_xy, r_enc, cnt, feats)


def _unknown(p, xy, h, h_top, table_z, enc_xy, r_enc, cnt, feats):
    """A blob that is neither a clear upright nor a clear toppled cup. With
    unknown_as_upright (default) it is reported as an upright cup with confidence 0.5: center
    from the tallest pixels (the rim) if they form one cup's rim, else the blob's center."""
    if not p.unknown_as_upright:
        return CupDetection(UNKNOWN, np.array([*enc_xy, table_z + h_top]), np.zeros(3), r_enc,
                            h_top, "", 0.0, enc_xy, r_enc, cnt, feats)
    spec = p.cup_specs[0]
    c_xy = np.asarray(enc_xy, float)
    top = h > 0.85 * h_top
    if top.sum() >= 10:
        c, r = fit_circle(xy[top])
        if r <= 1.3 * spec.rim_radius:
            c_xy = c
    feats["from_unknown"] = 1.0
    return CupDetection(UPRIGHT, np.array([c_xy[0], c_xy[1], table_z + h_top]),
                        np.array([0.0, 0.0, 1.0]), spec.rim_radius, h_top, spec.name, 0.5,
                        c_xy, r_enc, cnt, feats)


def _upright_pose(cnt, hm, xy, h, h_top, table_z, p, enc_xy, r_enc, feats, from_outline,
                  conf=1.0):
    """Upright cup: fit the rim circle. From the outline if it is round; otherwise from the
    tallest pixels (the rim), which edge smear doesn't reach. Then refine on the rim ring
    (tallest pixels near the edge); the outline is widened by depth noise and the morphology."""
    top = h > 0.85 * h_top
    if from_outline or top.sum() < 10:
        c_xy, r_fit = fit_circle(hm.px_to_xy(cnt[:, 0, 0], cnt[:, 0, 1]))
    else:
        c_xy, r_fit = fit_circle(xy[top])
        feats["upright_rim_r"] = r_fit
        # Only clearly wider than one cup (two touching cups merged into one blob) is unknown.
        if r_fit > 1.3 * max(s.rim_radius for s in p.cup_specs):   # 2 cups fit ~69 mm
            return _unknown(p, xy, h, h_top, table_z, enc_xy, r_enc, cnt, feats)
    d = np.linalg.norm(xy - c_xy, axis=1)
    ring = (h > 0.85 * h_top) & (d > 0.6 * r_fit)
    if ring.sum() > 30:
        c_xy, r_fit = fit_circle(xy[ring])
        d = np.linalg.norm(xy - c_xy, axis=1)
    # (How much of the inside is visible; info only: the Baymax camera doesn't see into cups.)
    center = d < 0.4 * r_fit
    feats["center_ratio"] = (float(np.median(h[center])) / max(h_top, 1e-6)
                             if center.any() else 1.0)
    spec = _nearest_spec(p.cup_specs, rim_radius=r_fit)
    if abs(r_fit - spec.rim_radius) > 0.25 * spec.rim_radius:
        r_fit = spec.rim_radius                    # fit looks off: use the measured cup
    rim_z = table_z + float(np.percentile(h[d > 0.7 * r_fit], 90))
    return CupDetection(UPRIGHT, np.array([c_xy[0], c_xy[1], rim_z]),
                        np.array([0.0, 0.0, 1.0]), r_fit, h_top, spec.name,
                        float(np.clip(conf, 0, 1)), c_xy, r_enc, cnt, feats)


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
    # The rim leans by beta, so its outermost point is its lowest; only the part above
    # min_object_height is in the blob (w_min: lowest visible point, -1 = rim bottom).
    w_min = float(np.clip(p.min_object_height / (rim_r * np.cos(beta)) - 1.0, -1.0, 1.0))
    rim_xy = rim_xy + u_xy * rim_r * np.sin(beta) * w_min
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
