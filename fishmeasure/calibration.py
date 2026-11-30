"""Mapping image pixels onto the physical plane the fish lie on.

Every length in FishMeasure is computed on that plane, in centimetres. A :class:`Calibration`
holds a homography ``H`` from (undistorted) image pixels to plane coordinates in cm, plus an
optional camera matrix and distortion coefficients. A plain pixels-per-cm scale is just a
special homography, so every downstream function handles all calibration types the same way.

Supported sources:

* ArUco measuring boards (several markers at known positions): full perspective correction.
* A single ArUco marker of known size: perspective from one marker, less accurate far away.
* Checkerboard images (e.g. the AutoFish ``camera_calibration`` folder): lens distortion plus
  plane homography.
* A fixed scale fitted on training data (fixed overhead cameras).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

# --------------------------------------------------------------------------------------------
# ArUco helpers (OpenCV >= 4.7 has ArucoDetector; older versions use free functions)
# --------------------------------------------------------------------------------------------

ARUCO_DICTS = {n: getattr(cv2.aruco, n) for n in dir(cv2.aruco) if n.startswith("DICT_")}


def get_dictionary(name: str):
    if name not in ARUCO_DICTS:
        raise ValueError(f"Unknown ArUco dictionary {name!r}. Options: {sorted(ARUCO_DICTS)[:8]}...")
    return cv2.aruco.getPredefinedDictionary(ARUCO_DICTS[name])


def generate_marker(dictionary: str, marker_id: int, side_px: int) -> np.ndarray:
    """Return a ``side_px`` x ``side_px`` uint8 marker image (black square incl. border bits)."""
    d = get_dictionary(dictionary)
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(d, int(marker_id), int(side_px))
    return cv2.aruco.drawMarker(d, int(marker_id), int(side_px))  # pragma: no cover (old OpenCV)


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def detect_markers(image: np.ndarray, dictionary: str = "DICT_4X4_50", refine: bool = True) -> dict[int, np.ndarray]:
    """Detect ArUco markers. Returns ``{id: corners (4, 2)}`` with corners ordered TL, TR, BR, BL."""
    gray = to_gray(image)
    d = get_dictionary(dictionary)
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        if refine:
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = cv2.aruco.ArucoDetector(d, params).detectMarkers(gray)
    else:  # pragma: no cover (old OpenCV)
        params = cv2.aruco.DetectorParameters_create()
        if refine:
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = cv2.aruco.detectMarkers(gray, d, parameters=params)
    if ids is None:
        return {}
    return {int(i): np.asarray(c, dtype=np.float64).reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


# --------------------------------------------------------------------------------------------
# Measuring board definition
# --------------------------------------------------------------------------------------------


@dataclass
class MarkerBoard:
    """A printable measuring board: ArUco markers at known positions on a flat sheet.

    ``markers`` maps marker id -> (x, y) of the marker's top-left corner in cm, with x to the
    right and y down the sheet.
    """

    name: str = "board"
    dictionary: str = "DICT_4X4_50"
    marker_size_cm: float = 5.0
    width_cm: float = 42.0
    height_cm: float = 29.7
    markers: dict[int, tuple[float, float]] = field(default_factory=dict)

    def marker_object_corners(self, marker_id: int) -> np.ndarray:
        x, y = self.markers[marker_id]
        s = self.marker_size_cm
        return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], dtype=np.float64)

    # -- presets -------------------------------------------------------------------------
    @classmethod
    def perimeter(cls, name: str, width_cm: float, height_cm: float, marker_size_cm: float = 5.0,
                  nx: int = 3, ny: int = 2, margin_cm: float = 1.5, dictionary: str = "DICT_4X4_50") -> MarkerBoard:
        """Markers spread along the long edges (``nx`` per edge) and at the corners.

        The fish lies in the middle; markers never sit under it, and the homography is fitted
        from points surrounding the fish, which keeps extrapolation small.
        """
        s, m = marker_size_cm, margin_cm
        xs = np.linspace(m, width_cm - m - s, nx) if nx > 1 else np.array([m])
        ys = np.linspace(m, height_cm - m - s, ny) if ny > 1 else np.array([m])
        pos: list[tuple[float, float]] = []
        for x in xs:  # top and bottom rows
            pos.append((float(x), float(ys[0])))
            pos.append((float(x), float(ys[-1])))
        for y in ys[1:-1]:  # extra markers on the short edges
            pos.append((float(xs[0]), float(y)))
            pos.append((float(xs[-1]), float(y)))
        pos = sorted(set(pos), key=lambda p: (p[1], p[0]))
        return cls(name=name, dictionary=dictionary, marker_size_cm=s, width_cm=width_cm,
                   height_cm=height_cm, markers={i: p for i, p in enumerate(pos)})

    @classmethod
    def preset(cls, key: str) -> MarkerBoard:
        key = key.lower()
        if key == "a4":
            return cls.perimeter("A4 landscape", 29.7, 21.0, marker_size_cm=4.0, nx=2, ny=2, margin_cm=1.2)
        if key == "a3":
            return cls.perimeter("A3 landscape", 42.0, 29.7, marker_size_cm=5.0, nx=3, ny=2)
        if key in {"large", "60x40"}:
            return cls.perimeter("60 x 40 cm", 60.0, 40.0, marker_size_cm=6.0, nx=4, ny=2)
        if key in {"xl", "100x50"}:
            return cls.perimeter("100 x 50 cm", 100.0, 50.0, marker_size_cm=8.0, nx=5, ny=2)
        raise ValueError(f"Unknown board preset {key!r} (use a4, a3, large, xl)")

    # -- (de)serialisation ---------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "name": self.name, "dictionary": self.dictionary, "marker_size_cm": self.marker_size_cm,
            "width_cm": self.width_cm, "height_cm": self.height_cm,
            "markers": {int(k): [float(v[0]), float(v[1])] for k, v in self.markers.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> MarkerBoard:
        return cls(name=d.get("name", "board"), dictionary=d.get("dictionary", "DICT_4X4_50"),
                   marker_size_cm=float(d["marker_size_cm"]), width_cm=float(d["width_cm"]),
                   height_cm=float(d["height_cm"]),
                   markers={int(k): (float(v[0]), float(v[1])) for k, v in d["markers"].items()})

    def save_yaml(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    @classmethod
    def load(cls, spec: str | Path) -> MarkerBoard:
        """Load from a YAML path or a preset name (``a4``, ``a3``, ``large``, ``xl``)."""
        p = Path(spec)
        if p.suffix.lower() in {".yaml", ".yml", ".json"} and p.exists():
            return cls.from_dict(yaml.safe_load(p.read_text()))
        return cls.preset(str(spec))


# --------------------------------------------------------------------------------------------
# Calibration object
# --------------------------------------------------------------------------------------------


def _as_points(pts) -> np.ndarray:
    a = np.asarray(pts, dtype=np.float64)
    return a.reshape(-1, 2)


@dataclass
class Calibration:
    """Image (px) -> plane (cm) mapping.

    ``H`` maps *undistorted* pixel coordinates to plane coordinates in cm. If ``K``/``dist``
    are set, points are undistorted first.
    """

    H: np.ndarray
    kind: str = "homography"
    K: np.ndarray | None = None
    dist: np.ndarray | None = None
    rms_cm: float | None = None
    n_points: int = 0
    source: str = ""

    def __post_init__(self):
        self.H = np.asarray(self.H, dtype=np.float64).reshape(3, 3)
        self.H = self.H / self.H[2, 2]
        if self.K is not None:
            self.K = np.asarray(self.K, dtype=np.float64).reshape(3, 3)
            self.dist = np.zeros(5) if self.dist is None else np.asarray(self.dist, dtype=np.float64).ravel()

    # -- constructors --------------------------------------------------------------------
    @classmethod
    def from_scale(cls, px_per_cm: float, source: str = "") -> Calibration:
        if px_per_cm <= 0:
            raise ValueError("px_per_cm must be positive")
        s = 1.0 / float(px_per_cm)
        return cls(np.diag([s, s, 1.0]), kind="scale", source=source or f"{px_per_cm:.4f} px/cm")

    @classmethod
    def identity(cls) -> Calibration:
        """Measure in pixels (useful for fitting a scale)."""
        return cls(np.eye(3), kind="identity", source="pixels")

    # -- mapping -------------------------------------------------------------------------
    def undistort(self, pts) -> np.ndarray:
        p = _as_points(pts)
        if self.K is None or p.size == 0:
            return p
        u = cv2.undistortPoints(p.reshape(-1, 1, 2), self.K, self.dist, P=self.K)
        return u.reshape(-1, 2)

    def to_plane(self, pts) -> np.ndarray:
        p = self.undistort(pts)
        if p.size == 0:
            return p
        return cv2.perspectiveTransform(p.reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def to_image(self, pts_cm) -> np.ndarray:
        p = _as_points(pts_cm)
        if p.size == 0:
            return p
        und = cv2.perspectiveTransform(p.reshape(-1, 1, 2), np.linalg.inv(self.H)).reshape(-1, 2)
        if self.K is None:
            return und
        # re-apply distortion: undistorted pixel -> normalised ray -> projectPoints
        rays = np.c_[und, np.ones(len(und))] @ np.linalg.inv(self.K).T
        img, _ = cv2.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)
        return img.reshape(-1, 2)

    def local_px_per_cm(self, pt_img=None) -> float:
        """Pixels per cm around ``pt_img`` (default: principal point / image origin of H)."""
        if pt_img is None:
            pt_img = (0.0, 0.0) if self.K is None else (self.K[0, 2], self.K[1, 2])
        x, y = float(pt_img[0]), float(pt_img[1])
        q = self.to_plane([[x, y], [x + 1, y], [x, y + 1]])
        d = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[0]))
        return float(1.0 / d) if d > 0 else float("nan")

    # -- image edits ---------------------------------------------------------------------
    def for_resized_image(self, factor: float) -> Calibration:
        """Calibration for the same image resized by ``factor`` (new = factor * old pixels)."""
        S_inv = np.diag([1.0 / factor, 1.0 / factor, 1.0])
        K = None if self.K is None else np.diag([factor, factor, 1.0]) @ self.K
        return Calibration(self.H @ S_inv, self.kind, K, self.dist, self.rms_cm, self.n_points, self.source + f" x{factor:g}")

    def for_warped_image(self, G: np.ndarray) -> Calibration:
        """Calibration after warping the image with homography ``G`` (new_px = G @ old_px)."""
        if self.K is not None:
            raise ValueError("for_warped_image assumes an undistorted (K-free) calibration")
        return Calibration(self.H @ np.linalg.inv(G), self.kind, None, None, self.rms_cm, self.n_points, self.source + " (warped)")

    # -- (de)serialisation ---------------------------------------------------------------
    def to_dict(self) -> dict:
        d = {"H": self.H.tolist(), "kind": self.kind, "rms_cm": self.rms_cm, "n_points": self.n_points,
             "source": self.source}
        if self.K is not None:
            d["K"] = self.K.tolist()
            d["dist"] = self.dist.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Calibration:
        if "H" not in d and "px_per_cm" in d:
            return cls.from_scale(float(d["px_per_cm"]), source=d.get("source", ""))
        return cls(np.array(d["H"]), d.get("kind", "homography"), d.get("K"), d.get("dist"),
                   d.get("rms_cm"), int(d.get("n_points", 0)), d.get("source", ""))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> Calibration:
        return cls.from_dict(json.loads(Path(path).read_text()))


def _rms_cm(H: np.ndarray, img_pts: np.ndarray, obj_pts: np.ndarray) -> float:
    proj = cv2.perspectiveTransform(img_pts.reshape(-1, 1, 2), H).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((proj - obj_pts) ** 2, axis=1))))


# --------------------------------------------------------------------------------------------
# Calibration from markers
# --------------------------------------------------------------------------------------------


def calibrate_from_board(image: np.ndarray, board: MarkerBoard, min_markers: int = 1,
                         ransac_cm: float = 0.3) -> Calibration | None:
    """Fit the image->board homography from every detected marker corner of ``board``."""
    found = detect_markers(image, board.dictionary)
    ids = sorted(i for i in found if i in board.markers)
    if len(ids) < max(1, min_markers):
        return None
    img = np.concatenate([found[i] for i in ids]).astype(np.float64)
    obj = np.concatenate([board.marker_object_corners(i) for i in ids]).astype(np.float64)
    if len(ids) == 1:
        H = cv2.getPerspectiveTransform(img.astype(np.float32), obj.astype(np.float32)).astype(np.float64)
        kind = "single_marker"
    else:
        method = cv2.RANSAC if len(ids) >= 3 else 0
        H, _ = cv2.findHomography(img, obj, method, ransac_cm)
        if H is None:
            return None
        kind = "board"
    return Calibration(H, kind=kind, rms_cm=_rms_cm(H, img, obj), n_points=len(img),
                       source=f"{len(ids)} marker(s) of {board.name}")


def calibrate_single_marker(image: np.ndarray, marker_size_cm: float, dictionary: str = "DICT_4X4_50",
                            marker_id: int | None = None) -> Calibration | None:
    """Homography from one free-standing marker of known size (picks the largest if id is None)."""
    found = detect_markers(image, dictionary)
    if not found:
        return None
    if marker_id is None:
        marker_id = max(found, key=lambda i: cv2.contourArea(found[i].astype(np.float32)))
    if marker_id not in found:
        return None
    s = marker_size_cm
    obj = np.array([[0, 0], [s, 0], [s, s], [0, s]], dtype=np.float64)
    img = found[marker_id]
    H = cv2.getPerspectiveTransform(img.astype(np.float32), obj.astype(np.float32)).astype(np.float64)
    return Calibration(H, kind="single_marker", rms_cm=0.0, n_points=4, source=f"marker {marker_id}")


def scale_from_marker(image: np.ndarray, marker_size_cm: float, dictionary: str = "DICT_4X4_50") -> Calibration | None:
    """Naive scale-only calibration: mean marker side length in px / marker size (ignores perspective)."""
    found = detect_markers(image, dictionary)
    if not found:
        return None
    sides = []
    for c in found.values():
        sides.extend(np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1))
    return Calibration.from_scale(float(np.mean(sides)) / marker_size_cm, source="marker side (scale only)")


# --------------------------------------------------------------------------------------------
# Checkerboard calibration (lens distortion + plane homography)
# --------------------------------------------------------------------------------------------

CHECKERBOARD_CANDIDATES = [(9, 6), (8, 6), (7, 5), (10, 7), (11, 8), (9, 7), (8, 5), (7, 6), (6, 4),
                           (12, 9), (13, 9), (11, 7), (10, 6), (14, 10), (6, 5), (5, 4)]


def find_checkerboard(gray: np.ndarray, pattern: tuple[int, int]) -> np.ndarray | None:
    """Return refined inner corners (N, 2) for ``pattern`` = (cols, rows) of inner corners."""
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, corners = cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            return corners.reshape(-1, 2).astype(np.float64)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if not ok:
        return None
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3))
    return corners.reshape(-1, 2).astype(np.float64)


def detect_checkerboard_pattern(gray: np.ndarray, candidates: Sequence[tuple[int, int]] = CHECKERBOARD_CANDIDATES,
                                max_side: int = 1600) -> tuple[int, int] | None:
    """Guess the inner-corner pattern size by trying common sizes on a downscaled copy."""
    f = min(1.0, max_side / max(gray.shape))
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
    for pat in candidates:
        if find_checkerboard(small, pat) is not None:
            return pat
    return None


def checkerboard_object_points(pattern: tuple[int, int], square_cm: float) -> np.ndarray:
    cols, rows = pattern
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float64)  # row-major, x fastest
    return grid * square_cm


def calibrate_camera_checkerboard(images: Iterable[np.ndarray], pattern: tuple[int, int] | None, square_cm: float,
                                  plane_image_index: int | None = None) -> tuple[Calibration, dict]:
    """Calibrate intrinsics from checkerboard views and the plane homography from one view.

    The checkerboard is assumed to lie on the measuring plane in at least one image (the
    flattest/largest view is used unless ``plane_image_index`` is given).
    """
    obj_list, img_list, shapes, grays = [], [], [], []
    for im in images:
        g = to_gray(im)
        pat = pattern or detect_checkerboard_pattern(g)
        if pat is None:
            continue
        pattern = pat
        c = find_checkerboard(g, pat)
        if c is None:
            continue
        obj3 = np.c_[checkerboard_object_points(pat, square_cm), np.zeros(len(c))].astype(np.float32)
        obj_list.append(obj3)
        img_list.append(c.astype(np.float32))
        shapes.append(g.shape[::-1])
        grays.append(g)
    if not img_list:
        raise RuntimeError("No checkerboard found in the calibration images")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_list, img_list, shapes[0], None, None)
    # choose the view used for the plane: largest board area by default
    if plane_image_index is None:
        areas = [cv2.contourArea(cv2.convexHull(p)) for p in img_list]
        plane_image_index = int(np.argmax(areas))
    img = img_list[plane_image_index].astype(np.float64)
    und = cv2.undistortPoints(img.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    obj = obj_list[plane_image_index][:, :2].astype(np.float64)
    H, _ = cv2.findHomography(und, obj, 0)
    calib = Calibration(H, kind="checkerboard", K=K, dist=dist, rms_cm=_rms_cm(H, und, obj), n_points=len(obj),
                        source=f"{len(img_list)} checkerboard views, pattern {pattern}, square {square_cm} cm")
    info = {"reprojection_rms_px": float(rms), "n_views": len(img_list), "pattern": list(pattern),
            "plane_view": plane_image_index}
    return calib, info


def fit_scale(pixel_lengths: Sequence[float], true_lengths_cm: Sequence[float]) -> tuple[float, dict]:
    """Least-squares px-per-cm through the origin: pixel_length ~= s * true_length.

    Use on *training* data only (fixed-camera datasets). Returns (s, diagnostics).
    """
    p = np.asarray(pixel_lengths, dtype=np.float64)
    t = np.asarray(true_lengths_cm, dtype=np.float64)
    ok = np.isfinite(p) & np.isfinite(t) & (t > 0) & (p > 0)
    p, t = p[ok], t[ok]
    if len(p) < 3:
        raise ValueError("Need at least 3 valid (pixel, true) length pairs to fit a scale")
    s = float(np.sum(p * t) / np.sum(t * t))
    pred = p / s
    resid = pred - t
    return s, {"n": int(len(p)), "px_per_cm": s, "mae_cm": float(np.mean(np.abs(resid))),
               "bias_cm": float(np.mean(resid)), "mape_pct": float(100 * np.mean(np.abs(resid) / t))}


# --------------------------------------------------------------------------------------------
# Rendering boards (synthetic scenes and printable PDFs)
# --------------------------------------------------------------------------------------------


def render_board(board: MarkerBoard, px_per_cm: float = 20.0, paper: int = 255) -> np.ndarray:
    """Grayscale raster of the board at ``px_per_cm``."""
    W = int(round(board.width_cm * px_per_cm))
    H = int(round(board.height_cm * px_per_cm))
    canvas = np.full((H, W), paper, dtype=np.uint8)
    side = int(round(board.marker_size_cm * px_per_cm))
    for mid, (x, y) in board.markers.items():
        m = generate_marker(board.dictionary, mid, side)
        x0, y0 = int(round(x * px_per_cm)), int(round(y * px_per_cm))
        canvas[y0:y0 + side, x0:x0 + side] = m[: max(0, min(side, H - y0)), : max(0, min(side, W - x0))]
    return canvas


def make_board_pdf(board: MarkerBoard, path: str | Path) -> Path:
    """Write a print-ready PDF at true physical size (print at 100%, no 'fit to page')."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    path = Path(path)
    W, H = board.width_cm, board.height_cm
    fig = plt.figure(figsize=(W / 2.54, H / 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    s = board.marker_size_cm
    for mid, (x, y) in board.markers.items():
        m = generate_marker(board.dictionary, mid, 600)
        ax.imshow(m, cmap="gray", vmin=0, vmax=255, extent=(x, x + s, y + s, y), interpolation="nearest")
        ax.text(x + s / 2, y + s + 0.45, f"id {mid}", ha="center", va="center", fontsize=6, color="0.4")
    # 10 cm check bar with 1 cm ticks, in the gap right of the bottom-left marker
    bottom = [p for p in board.markers.values() if p[1] == max(q[1] for q in board.markers.values())]
    x0 = min(p[0] for p in bottom) + s + 1.0
    y_bar = H - 0.9
    ax.plot([x0, x0 + 10], [y_bar, y_bar], color="black", lw=1.2)
    for k in range(11):
        h = 0.35 if k % 5 == 0 else 0.2
        ax.plot([x0 + k, x0 + k], [y_bar, y_bar - h], color="black", lw=0.8)
    ax.text(x0 + 5, y_bar - 0.75, "10 cm check bar - measure it after printing", ha="center", fontsize=7)
    ax.text(W / 2, H / 2, f"FishMeasure board: {board.name}\nmarkers {board.dictionary}, {s:g} cm\n"
            "Lay the fish flat in the middle. Keep all markers visible.", ha="center", va="center",
            fontsize=9, color="0.75")
    fig.savefig(path, format="pdf")
    plt.close(fig)
    return path
