"""Length measurement from an instance mask on a calibrated plane.

Pipeline for one fish:

1. Trace the mask contours (outer boundaries and holes) in image pixels.
2. Map every contour point to the measuring plane (cm) with the :class:`Calibration`
   (undistortion + homography). This is exact for any point mapping, so perspective and lens
   distortion are removed before any geometry is computed.
3. Re-rasterise the plane polygons at ``res`` px/cm (default 20, i.e. 0.5 mm).
4. Compute several length estimators on the metric mask:

   * ``midline``: longest path through the skeleton, smoothed and extended to the snout and the
     tail tip along the end tangents. Follows bent fish.
   * ``feret``: maximum calliper distance (straight-line snout to tail). Under-estimates bent fish.
   * ``minrect``: long side of the minimum-area rotated rectangle.
   * ``pca``: extent along the principal axis.

``LengthResult`` keeps all of them plus shape descriptors, which the learned length corrector
(``length_model.py``) uses as features.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from .calibration import Calibration

METHODS = ("midline", "feret", "minrect", "pca")


@dataclass
class LengthResult:
    length_cm: float
    method: str
    midline_cm: float
    feret_cm: float
    minrect_cm: float
    pca_cm: float
    max_width_cm: float
    area_cm2: float
    straightness: float  # feret / midline; 1.0 = straight fish
    n_components: int
    fragmented: bool
    midline_path_cm: np.ndarray | None = None  # (N, 2) plane coordinates of the measured midline

    def as_dict(self, include_path: bool = False) -> dict:
        d = asdict(self)
        if not include_path:
            d.pop("midline_path_cm", None)
        elif self.midline_path_cm is not None:
            d["midline_path_cm"] = np.asarray(self.midline_path_cm).round(3).tolist()
        return d

    def features(self) -> dict[str, float]:
        """Numeric shape descriptors for the learned corrector."""
        return {
            "length_raw_cm": self.length_cm, "midline_cm": self.midline_cm, "feret_cm": self.feret_cm, "minrect_cm": self.minrect_cm,
            "pca_cm": self.pca_cm, "max_width_cm": self.max_width_cm, "area_cm2": self.area_cm2,
            "straightness": self.straightness, "n_components": float(self.n_components),
            "fragmented": float(self.fragmented),
            "width_ratio": self.max_width_cm / self.midline_cm if self.midline_cm > 0 else np.nan,
            "fill_ratio": self.area_cm2 / (self.midline_cm * self.max_width_cm)
            if self.midline_cm > 0 and self.max_width_cm > 0 else np.nan,
        }


# --------------------------------------------------------------------------------------------
# Contours <-> plane polygons
# --------------------------------------------------------------------------------------------


def mask_contours(mask: np.ndarray) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Outer contours with their holes, as float pixel coordinates."""
    m = np.ascontiguousarray(mask.astype(np.uint8))
    contours, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]
    out: dict[int, tuple[np.ndarray, list[np.ndarray]]] = {}
    for i, c in enumerate(contours):
        if hierarchy[i][3] == -1:
            out[i] = (c.reshape(-1, 2).astype(np.float64), [])
    for i, c in enumerate(contours):
        parent = hierarchy[i][3]
        if parent != -1 and parent in out:
            out[parent][1].append(c.reshape(-1, 2).astype(np.float64))
    return list(out.values())


def polygons_to_plane(polys: list[tuple[np.ndarray, list[np.ndarray]]], calib: Calibration,
                      offset: tuple[float, float] = (0.0, 0.0)) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    off = np.asarray(offset, dtype=np.float64)
    return [(calib.to_plane(o + off), [calib.to_plane(h + off) for h in holes]) for o, holes in polys]


def rasterize_plane(polys_cm: list[tuple[np.ndarray, list[np.ndarray]]], res: float, pad_cm: float = 1.0,
                    max_side_px: int = 8000) -> tuple[np.ndarray, np.ndarray]:
    """Rasterise plane polygons at ``res`` px/cm. Returns (mask, origin_cm)."""
    allpts = np.concatenate([o for o, _ in polys_cm])
    lo = allpts.min(axis=0) - pad_cm
    hi = allpts.max(axis=0) + pad_cm
    size = np.ceil((hi - lo) * res).astype(int) + 1
    if size.max() > max_side_px:
        raise ValueError(f"Metric raster too large ({size}); check the calibration (cm vs mm?)")
    canvas = np.zeros((int(size[1]), int(size[0])), dtype=np.uint8)
    shift = 4
    k = float(1 << shift)

    def to_px(p):
        return np.round((p - lo) * res * k).astype(np.int32).reshape(-1, 1, 2)

    for outer, _holes in polys_cm:
        if len(outer) >= 3:
            cv2.fillPoly(canvas, [to_px(outer)], 1, lineType=cv2.LINE_8, shift=shift)
    for _outer, holes in polys_cm:
        for h in holes:
            if len(h) >= 3:
                cv2.fillPoly(canvas, [to_px(h)], 0, lineType=cv2.LINE_8, shift=shift)
    return canvas.astype(bool), lo


# --------------------------------------------------------------------------------------------
# Skeleton midline
# --------------------------------------------------------------------------------------------

_NEIGHBOURS = ((0, 1), (1, -1), (1, 0), (1, 1))


def skeleton_longest_path(mask: np.ndarray) -> np.ndarray | None:
    """Ordered (x, y) pixel coordinates of the longest geodesic path through the skeleton."""
    sk = skeletonize(mask.astype(bool))
    ys, xs = np.nonzero(sk)
    n = len(xs)
    if n < 2:
        return None
    idx = -np.ones(mask.shape, dtype=np.int64)
    idx[ys, xs] = np.arange(n)
    rows, cols, wts = [], [], []
    H, W = mask.shape
    for dy, dx in _NEIGHBOURS:
        ny, nx = ys + dy, xs + dx
        ok = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
        a = np.nonzero(ok)[0]
        b = idx[ny[a], nx[a]]
        keep = b >= 0
        rows.append(a[keep])
        cols.append(b[keep])
        wts.append(np.full(keep.sum(), np.hypot(dy, dx)))
    graph = csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    d0 = dijkstra(graph, directed=False, indices=0)
    d0[~np.isfinite(d0)] = -1
    a = int(np.argmax(d0))
    da, pred = dijkstra(graph, directed=False, indices=a, return_predecessors=True)
    da[~np.isfinite(da)] = -1
    b = int(np.argmax(da))
    path = [b]
    while path[-1] != a:
        p = pred[path[-1]]
        if p < 0:
            break
        path.append(int(p))
    path = np.array(path[::-1])
    return np.stack([xs[path], ys[path]], axis=1).astype(np.float64)


def smooth_path(path: np.ndarray, window: int) -> np.ndarray:
    """Moving-average smoothing that keeps the end points fixed."""
    if window < 3 or len(path) < window:
        return path
    k = np.ones(window) / window
    pad = window // 2
    out = np.empty_like(path)
    for j in range(2):
        padded = np.pad(path[:, j], pad, mode="edge")
        out[:, j] = np.convolve(padded, k, mode="valid")[: len(path)]
    out[0], out[-1] = path[0], path[-1]
    return out


def resample_path(path: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    if s[-1] <= step:
        return path
    t = np.r_[np.arange(0, s[-1], step), s[-1]]
    return np.stack([np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])], axis=1)


def _march(mask: np.ndarray, p: np.ndarray, d: np.ndarray, step: float = 0.25) -> float:
    H, W = mask.shape
    t = 0.0
    limit = float(H + W)
    while t < limit:
        q = p + (t + step) * d
        xi, yi = int(round(q[0])), int(round(q[1]))
        if xi < 0 or yi < 0 or xi >= W or yi >= H or not mask[yi, xi]:
            break
        t += step
    return t + 0.5  # reach the outer edge of the last foreground pixel


def extend_to_boundary(mask: np.ndarray, path: np.ndarray, tangent_px: int) -> np.ndarray:
    """Extend both path ends along their tangent until leaving the mask."""
    if len(path) < 2:
        return path
    k = int(np.clip(tangent_px, 1, len(path) - 1))
    out = [path]
    head_dir = path[0] - path[k]
    tail_dir = path[-1] - path[-1 - k]
    pieces = []
    for p, d in ((path[0], head_dir), (path[-1], tail_dir)):
        n = np.linalg.norm(d)
        if n == 0:
            pieces.append(p)
            continue
        d = d / n
        pieces.append(p + _march(mask, p, d) * d)
    out = np.vstack([pieces[0], path, pieces[1]])
    return out


def polyline_length(path: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))) if len(path) > 1 else 0.0


def _cumlen(path: np.ndarray) -> np.ndarray:
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def midline_length_px(mask: np.ndarray, res: float, smooth_cm: float = 0.6, tangent_cm: float = 1.0,
                      trim_frac: float = 0.15) -> tuple[float, np.ndarray | None]:
    """Total length along the body midline, in raster pixels.

    The skeleton follows the body well but wanders into one caudal lobe at the tail and stops
    short of the snout. So the central ``1 - 2 * trim_frac`` of the skeleton path is kept (this
    is where bending happens). At each end, the boundary points belonging to that end are split
    into the two sides of the body axis; the furthest point on each side is found (the two
    caudal-lobe tips at the tail, two points of the snout at the head) and the end point is
    their midpoint. This matches the total-length convention (lobes squeezed together onto the
    body axis) for straight fish and does not over-count lobes that splay sideways when a fish
    is bent. On synthetic fish the bias is +0.1% (straight) to -0.8% (110 degree bend).
    """
    path = skeleton_longest_path(mask)
    if path is None or len(path) < 3:
        return float("nan"), None
    window = max(3, int(round(smooth_cm * res)) | 1)
    path = smooth_path(path, window)
    step = max(1.0, 0.25 * res)
    path = resample_path(path, step=step)
    if len(path) < 6:
        path = extend_to_boundary(mask, path, tangent_px=1)
        return polyline_length(path), path
    s = _cumlen(path)
    total = s[-1]
    i0 = int(np.searchsorted(s, trim_frac * total))
    i1 = int(np.searchsorted(s, (1 - trim_frac) * total)) - 1
    i1 = max(i1, i0 + 2)
    core = path[i0:i1 + 1]
    k = int(np.clip(round(tangent_cm * res / step), 1, max(1, len(core) - 1)))
    d_head = core[0] - core[min(k, len(core) - 1)]
    d_tail = core[-1] - core[max(-1 - k, -len(core))]
    # boundary pixels of the mask, assigned to the nearest point on the full path
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return float("nan"), None
    B = np.concatenate([c.reshape(-1, 2) for c in contours]).astype(np.float64)
    from scipy.spatial import cKDTree

    _, nearest = cKDTree(path).query(B)
    ends = []
    for anchor, d, sel in ((core[0], d_head, nearest <= i0), (core[-1], d_tail, nearest >= i1)):
        n = np.linalg.norm(d)
        if n == 0 or not sel.any():
            ends.append(anchor)
            continue
        d = d / n
        normal = np.array([-d[1], d[0]])
        Bs = B[sel]
        lat = (Bs - anchor) @ normal
        tips = []
        for side in (Bs[lat >= 0], Bs[lat < 0]):
            if len(side):
                tips.append(side[np.argmax((side - anchor) @ d)])
        tip = np.mean(tips, axis=0)
        v = tip - anchor
        nv = np.linalg.norm(v)
        if nv == 0 or v @ d <= 0:
            ends.append(anchor)
            continue
        ends.append(tip + 0.5 * v / nv)  # +0.5 px: outer edge of the boundary pixel
    full = np.vstack([ends[0], core, ends[1]])
    return polyline_length(full), full


# --------------------------------------------------------------------------------------------
# Straight-line estimators
# --------------------------------------------------------------------------------------------


def feret_diameter(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    if len(hull) < 2:
        return 0.0
    d = hull[:, None, :] - hull[None, :, :]
    return float(np.sqrt((d ** 2).sum(-1)).max())


def minrect_length(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    (_, _), (w, h), _ = cv2.minAreaRect(pts.astype(np.float32))
    return float(max(w, h))


def pca_length(mask: np.ndarray, pts: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return 0.0
    c = np.array([xs.mean(), ys.mean()])
    cov = np.cov(np.stack([xs - c[0], ys - c[1]]))
    w, v = np.linalg.eigh(cov)
    axis = v[:, np.argmax(w)]
    proj = (pts - c) @ axis
    return float(proj.max() - proj.min())


# --------------------------------------------------------------------------------------------
# Main entry points
# --------------------------------------------------------------------------------------------


def measure_plane_polygons(polys_cm: list[tuple[np.ndarray, list[np.ndarray]]], method: str = "midline",
                           res: float = 20.0) -> LengthResult:
    """Measure polygons already expressed in plane cm."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if not polys_cm:
        return _empty(method)
    metric, origin = rasterize_plane(polys_cm, res)
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(metric.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n_lab > 1 else np.array([])
    if areas.size == 0:
        return _empty(method)
    main = int(np.argmax(areas)) + 1
    total = float(areas.sum())
    fragmented = bool(areas.max() / total < 0.9)
    main_mask = labels == main

    # contour points of the metric raster (pixel units) for the hull-based estimators
    outer_pts = np.concatenate([(o - origin) * res for o, _ in polys_cm])
    mid_px, path_px = midline_length_px(main_mask, res)
    fer_px = feret_diameter(outer_pts)
    rect_px = minrect_length(outer_pts)
    pca_px = pca_length(metric, outer_pts)
    dt = cv2.distanceTransform(main_mask.astype(np.uint8), cv2.DIST_L2, 5)
    width_px = 2.0 * float(dt.max())

    mid = mid_px / res if np.isfinite(mid_px) else float("nan")
    fer, rect, pca = fer_px / res, rect_px / res, pca_px / res
    values = {"midline": mid, "feret": fer, "minrect": rect, "pca": pca}
    chosen = values[method]
    used = method
    if method == "midline" and (fragmented or not np.isfinite(mid)):
        # occlusion split the fish: the straight span over all visible parts is more faithful
        chosen, used = fer, "feret_fallback"
    path_cm = None if path_px is None else path_px / res + origin
    return LengthResult(
        length_cm=float(chosen), method=used, midline_cm=float(mid), feret_cm=float(fer), minrect_cm=float(rect),
        pca_cm=float(pca), max_width_cm=width_px / res, area_cm2=float(metric.sum()) / res ** 2,
        straightness=float(fer / mid) if np.isfinite(mid) and mid > 0 else float("nan"),
        n_components=int(len(areas)), fragmented=fragmented, midline_path_cm=path_cm,
    )


def measure_mask(mask: np.ndarray, calib: Calibration, method: str = "midline", res: float = 20.0,
                 offset: tuple[float, float] = (0.0, 0.0)) -> LengthResult:
    """Measure a boolean mask (full image, or a crop whose top-left is at ``offset``)."""
    polys = mask_contours(mask)
    if not polys:
        return _empty(method)
    return measure_plane_polygons(polygons_to_plane(polys, calib, offset), method=method, res=res)


def measure_polygons(parts_px: list[np.ndarray], calib: Calibration, method: str = "midline", res: float = 20.0) -> LengthResult:
    """Measure polygon parts given in image pixels (no holes)."""
    polys_cm = [(calib.to_plane(p), []) for p in parts_px if len(p) >= 3]
    return measure_plane_polygons(polys_cm, method=method, res=res)


def _empty(method: str) -> LengthResult:
    nan = float("nan")
    return LengthResult(nan, method, nan, nan, nan, nan, nan, 0.0, nan, 0, False, None)
