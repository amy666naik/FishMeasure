"""Synthetic catch photos with exactly known fish lengths and camera geometry.

Used to validate the measurement chain without any learned model: fish-shaped polygons of a
known total length (straight or bent) are laid on a measuring board, photographed by a virtual
pinhole camera at a chosen tilt, and returned together with ground-truth masks and the true
image->plane homography. Nothing here is used to train models.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import MarkerBoard, render_board


@dataclass
class FishShape:
    length_cm: float
    depth_ratio: float = 0.24  # max body depth / total length
    curvature: float = 0.0  # 1/cm along the body; 0 = straight
    tail_fork: float = 0.08  # notch depth as a fraction of length (0 = truncate tail)
    peduncle: float = 0.18  # caudal peduncle depth relative to max depth
    species: str = "synthetic_a"


def _centerline(L: float, k: float, u: np.ndarray):
    s = u * L
    if abs(k) < 1e-9:
        pts = np.stack([s, np.zeros_like(s)], 1)
        theta = np.zeros_like(s)
    else:
        theta = k * s
        pts = np.stack([np.sin(theta) / k, (1 - np.cos(theta)) / k], 1)
    normals = np.stack([-np.sin(theta), np.cos(theta)], 1)
    return pts, normals


def fish_outline(shape: FishShape, n: int = 160) -> np.ndarray:
    """Closed polygon (N, 2) in cm: snout at the origin, body along +x (bending if curved).

    The total length (snout to the tail tips, measured along the body axis) equals
    ``shape.length_cm``.
    """
    L, Hd = shape.length_cm, 0.5 * shape.depth_ratio * shape.length_cm
    u_peak, u_ped = 0.32, 0.82
    u_body = np.linspace(0.0, u_ped, n)
    g = np.empty_like(u_body)
    nose = u_body <= u_peak
    g[nose] = np.sqrt(np.clip(1 - ((u_peak - u_body[nose]) / u_peak) ** 2, 0, 1))
    t = (u_body[~nose] - u_peak) / (u_ped - u_peak)
    g[~nose] = shape.peduncle + (1 - shape.peduncle) * 0.5 * (1 + np.cos(np.pi * t))
    c, nrm = _centerline(L, shape.curvature, u_body)
    upper = c + (Hd * g)[:, None] * nrm
    lower = c - (Hd * g)[:, None] * nrm
    # caudal fin: lobes at u = 1, notch at 1 - fork
    u_tail = np.array([1.0, max(u_ped + 0.02, 1.0 - shape.tail_fork), 1.0])
    ct, nt = _centerline(L, shape.curvature, u_tail)
    lobe = 0.62 * Hd
    tail = np.array([ct[0] + lobe * nt[0], ct[1], ct[2] - lobe * nt[2]])
    poly = np.vstack([upper, tail, lower[::-1]])
    return poly


def place(poly: np.ndarray, x: float, y: float, angle_deg: float) -> np.ndarray:
    a = np.deg2rad(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    centre = poly.mean(axis=0)
    return (poly - centre) @ R.T + np.array([x, y])


def camera_homography(plane_center: tuple[float, float], plane_extent: tuple[float, float], image_size: tuple[int, int],
                      tilt_deg: float = 0.0, azimuth_deg: float = 0.0, roll_deg: float = 0.0,
                      distance_cm: float = 120.0, fill: float = 0.9) -> np.ndarray:
    """Plane (cm) -> image (px) homography of a pinhole camera looking at ``plane_center``.

    ``tilt_deg`` is the angle between the optical axis and the plane normal (0 = straight down).
    Focal length and principal point are chosen so the plane extent fills ``fill`` of the image.
    """
    P0 = np.array([plane_center[0], plane_center[1], 0.0])
    th, ph = np.deg2rad(tilt_deg), np.deg2rad(azimuth_deg)
    C = P0 + distance_cm * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)])
    z = (P0 - C) / np.linalg.norm(P0 - C)
    down = np.array([0.0, 1.0, 0.0])
    y = down - down.dot(z) * z
    if np.linalg.norm(y) < 1e-9:
        y = np.array([1.0, 0.0, 0.0]) - z[0] * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    r = np.deg2rad(roll_deg)
    xr = np.cos(r) * x + np.sin(r) * y
    yr = -np.sin(r) * x + np.cos(r) * y
    R = np.stack([xr, yr, z])
    t = -R @ C
    H0 = np.column_stack([R[:, 0], R[:, 1], t])  # K = identity for now
    w, h = plane_extent
    corners = np.array([[plane_center[0] - w / 2, plane_center[1] - h / 2], [plane_center[0] + w / 2, plane_center[1] - h / 2],
                        [plane_center[0] + w / 2, plane_center[1] + h / 2], [plane_center[0] - w / 2, plane_center[1] + h / 2]])
    proj = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H0).reshape(-1, 2)
    W, Hh = image_size
    span = proj.max(0) - proj.min(0)
    f = fill * min(W / span[0], Hh / span[1])
    mid = 0.5 * (proj.max(0) + proj.min(0))
    K = np.array([[f, 0, W / 2 - f * mid[0]], [0, f, Hh / 2 - f * mid[1]], [0, 0, 1.0]])
    Hc = K @ H0
    return Hc / Hc[2, 2]


@dataclass
class SyntheticScene:
    image: np.ndarray  # BGR uint8
    polygons_px: list[np.ndarray]  # one polygon per fish, image pixels
    lengths_cm: list[float]
    species: list[str]
    shapes: list[FishShape]
    H_img_to_plane: np.ndarray  # true calibration
    board: MarkerBoard
    meta: dict = field(default_factory=dict)


_SPECIES_STYLES = {
    "synthetic_a": dict(depth_ratio=0.22, tail_fork=0.08, color=(150, 150, 140)),
    "synthetic_b": dict(depth_ratio=0.32, tail_fork=0.03, color=(70, 110, 160)),
    "synthetic_c": dict(depth_ratio=0.15, tail_fork=0.12, color=(120, 160, 110)),
}


def _paint_fish(canvas: np.ndarray, poly_px: np.ndarray, color: tuple[int, int, int], rng: np.random.Generator) -> None:
    pts = np.round(poly_px * 16).astype(np.int32).reshape(-1, 1, 2)
    mask = np.zeros(canvas.shape[:2], np.uint8)
    cv2.fillPoly(mask, [pts], 255, lineType=cv2.LINE_AA, shift=4)
    x0, y0, w, h = cv2.boundingRect((poly_px).astype(np.float32))
    yy = np.linspace(0, 1, canvas.shape[0])[:, None]
    shade = (0.75 + 0.35 * np.clip(yy, 0, 1))  # darker dorsal side
    noise = rng.normal(0, 8, canvas.shape[:2])
    layer = np.empty_like(canvas, dtype=np.float32)
    for ch in range(3):
        layer[..., ch] = np.clip(color[ch] * shade + noise, 0, 255)
    a = (mask.astype(np.float32) / 255.0)[..., None]
    canvas[:] = (canvas.astype(np.float32) * (1 - a) + layer * a).astype(np.uint8)
    cv2.polylines(canvas, [pts], True, tuple(int(c * 0.5) for c in color), 1, cv2.LINE_AA, shift=4)
    # eye near the snout
    snout = poly_px[0]
    centre = poly_px.mean(axis=0)
    d = centre - snout
    d /= max(np.linalg.norm(d), 1e-6)
    eye = snout + d * 0.06 * np.linalg.norm(poly_px.max(0) - poly_px.min(0))
    cv2.circle(canvas, tuple(int(v) for v in eye), max(2, int(0.006 * max(w, h))), (25, 25, 25), -1, cv2.LINE_AA)


def write_synthetic_dataset(out_dir, n_images: int = 24, seed: int = 0, tilt_range: tuple[float, float] = (0, 35),
                            bend_deg_range: tuple[float, float] = (0, 90), board_preset: str = "large"):
    """Write a small synthetic dataset (photos + FishMeasure manifest) for smoke tests and demos.

    Photos contain the measuring board, so calibration comes from marker detection; manifests
    carry true lengths and species. Splits are by photo (each fish appears once).
    """
    from pathlib import Path

    from .data.manifest import ManifestBuilder

    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    board = MarkerBoard.preset(board_preset)
    b = ManifestBuilder("synthetic", out_dir, "Synthetic catch photos with known lengths")
    for i in range(n_images):
        tilt = float(rng.uniform(*tilt_range))
        sc = generate_scene(rng, board, n_fish=int(rng.integers(2, 5)), bend_deg_range=bend_deg_range, tilt_deg=tilt)
        fn = out_dir / "images" / f"synth_{i:04d}.jpg"
        cv2.imwrite(str(fn), sc.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        split = "test" if i % 5 == 0 else ("val" if i % 5 == 1 else "train")
        iid = b.add_image(fn, sc.image.shape[1], sc.image.shape[0], group=f"photo_{i:04d}", split=split,
                          conditions={"tilt_deg": round(tilt, 1)})
        for k, (poly, L, sp) in enumerate(zip(sc.polygons_px, sc.lengths_cm, sc.species)):
            b.add_instance(iid, [poly], species=sp, length_cm=L, fish_id=f"p{i}_f{k}")
    board.save_yaml(out_dir / "board.yaml")
    return b.save(out_dir / "manifest.json")


def generate_scene(rng: np.random.Generator, board: MarkerBoard | None = None, n_fish: int = 3,
                   length_range: tuple[float, float] = (15.0, 45.0), bend_deg_range: tuple[float, float] = (0.0, 0.0),
                   tilt_deg: float = 0.0, azimuth_deg: float | None = None, roll_deg: float | None = None,
                   image_size: tuple[int, int] = (1600, 1200), render_px_per_cm: float = 16.0,
                   species: list[str] | None = None, max_tries: int = 400) -> SyntheticScene:
    """Lay ``n_fish`` non-overlapping fish on the board and photograph the board.

    ``bend_deg_range`` is the total change of body direction from snout to tail (0 = straight).
    """
    board = board or MarkerBoard.preset("large")
    W, H = board.width_cm, board.height_cm
    s, m = board.marker_size_cm, 1.5
    # free area between the marker rows
    ys = [p[1] for p in board.markers.values()]
    y_lo, y_hi = min(ys) + s + 0.5, max(ys) - 0.5
    x_lo, x_hi = m, W - m
    occupied = np.zeros((int(H * 2), int(W * 2)), np.uint8)  # 0.5 cm occupancy grid
    polys_cm, shapes = [], []
    names = species or list(_SPECIES_STYLES)
    for _ in range(n_fish):
        for _try in range(max_tries):
            name = names[rng.integers(len(names))]
            style = _SPECIES_STYLES.get(name, _SPECIES_STYLES["synthetic_a"])
            L = float(rng.uniform(*length_range))
            bend = np.deg2rad(float(rng.uniform(*bend_deg_range)))  # total bend from snout to tail
            k = bend / L * (1 if rng.random() < 0.5 else -1)
            shape = FishShape(L, depth_ratio=style["depth_ratio"], curvature=k, tail_fork=style["tail_fork"], species=name)
            poly = fish_outline(shape)
            ang = float(rng.uniform(-25, 25) + (180 if rng.random() < 0.5 else 0))
            cx, cy = rng.uniform(x_lo, x_hi), rng.uniform(y_lo, y_hi)
            p = place(poly, cx, cy, ang)
            if p[:, 0].min() < x_lo or p[:, 0].max() > x_hi or p[:, 1].min() < y_lo or p[:, 1].max() > y_hi:
                continue
            test = np.zeros_like(occupied)
            cv2.fillPoly(test, [np.round(p * 2).astype(np.int32).reshape(-1, 1, 2)], 1)
            test = cv2.dilate(test, np.ones((3, 3), np.uint8))
            if (test & occupied).any():
                continue
            occupied |= test
            polys_cm.append(p)
            shapes.append(shape)
            break
    # render the plane
    ppc = render_px_per_cm
    plane = cv2.cvtColor(render_board(board, ppc, paper=238), cv2.COLOR_GRAY2BGR)
    plane = np.clip(plane.astype(np.int16) + rng.normal(0, 3, plane.shape).astype(np.int16), 0, 255).astype(np.uint8)
    for p, sh in zip(polys_cm, shapes):
        color = _SPECIES_STYLES.get(sh.species, _SPECIES_STYLES["synthetic_a"])["color"]
        jitter = rng.integers(-15, 16, 3)
        _paint_fish(plane, p * ppc, tuple(int(np.clip(c + j, 0, 255)) for c, j in zip(color, jitter)), rng)
    az = float(rng.uniform(0, 360)) if azimuth_deg is None else azimuth_deg
    roll = float(rng.uniform(-8, 8)) if roll_deg is None else roll_deg
    Hc = camera_homography((W / 2, H / 2), (W, H), image_size, tilt_deg=tilt_deg, azimuth_deg=az, roll_deg=roll)
    S_inv = np.diag([1.0 / ppc, 1.0 / ppc, 1.0])  # render px -> cm
    img = cv2.warpPerspective(plane, Hc @ S_inv, image_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(60, 66, 70))
    img = np.clip(img.astype(np.int16) + rng.normal(0, 2, img.shape).astype(np.int16), 0, 255).astype(np.uint8)
    polys_px = [cv2.perspectiveTransform(p.reshape(-1, 1, 2), Hc).reshape(-1, 2) for p in polys_cm]
    Hinv = np.linalg.inv(Hc)
    return SyntheticScene(img, polys_px, [sh.length_cm for sh in shapes], [sh.species for sh in shapes], shapes,
                          Hinv / Hinv[2, 2], board, meta={"tilt_deg": tilt_deg, "azimuth_deg": az, "roll_deg": roll})
