"""Controlled image-condition perturbations for the image-settings experiment.

Each perturbation has five severity levels (0 = untouched). Photometric ones change pixels only.
Geometric ones (tilt, rotation, downscale) also return the pixel transform ``G`` (new = G @ old)
so ground-truth polygons and the plane calibration can be transformed exactly. Occlusion returns
occluder boxes; the true fish length is unchanged, only the visible part shrinks.

Severity scales are expressed relative to a 1,000 px wide image so that blur or noise of a given
level means the same thing on a phone photo and on a conveyor-belt camera.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

LEVELS = (0, 1, 2, 3, 4)


@dataclass
class Perturbed:
    image: np.ndarray
    G: np.ndarray = field(default_factory=lambda: np.eye(3))  # pixel transform new <- old
    occluders: list[tuple[float, float, float, float]] = field(default_factory=list)
    param: float = 0.0
    note: str = ""


def _scale(img: np.ndarray) -> float:
    return img.shape[1] / 1000.0


def _u8(x) -> np.ndarray:
    return np.clip(x, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------- photometric ----


def gaussian_blur(img, level, rng):
    sigma = [0, 1.0, 2.0, 4.0, 8.0][level] * _scale(img)
    out = img if sigma == 0 else cv2.GaussianBlur(img, (0, 0), sigma)
    return Perturbed(out, param=sigma, note="sigma px")


def motion_blur(img, level, rng):
    n = int(round([0, 5, 11, 21, 41][level] * _scale(img)))
    if n < 2:
        return Perturbed(img, param=0, note="kernel px")
    k = np.zeros((n, n), np.float32)
    k[n // 2, :] = 1.0 / n
    angle = float(rng.uniform(0, 180))
    R = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, R, (n, n))
    k /= max(k.sum(), 1e-6)
    return Perturbed(cv2.filter2D(img, -1, k), param=n, note="kernel px")


def _gamma_space(img):
    return (img.astype(np.float32) / 255.0) ** 2.2


def _from_gamma(lin):
    return _u8(255.0 * np.clip(lin, 0, 1) ** (1 / 2.2))


def _exposure(img, g):
    # gain 1 returns the photo untouched (the gamma round trip alone would change some pixels by 1)
    out = img if g == 1.0 else _from_gamma(_gamma_space(img) * g)
    return Perturbed(out, param=g, note="exposure gain")


def underexpose(img, level, rng):
    return _exposure(img, [1.0, 0.6, 0.35, 0.2, 0.1][level])


def overexpose(img, level, rng):
    return _exposure(img, [1.0, 1.6, 2.4, 3.5, 5.0][level])


def low_contrast(img, level, rng):
    c = [1.0, 0.75, 0.55, 0.4, 0.25][level]
    mean = img.reshape(-1, img.shape[-1]).mean(0)
    return Perturbed(_u8(mean + (img.astype(np.float32) - mean) * c), param=c, note="contrast factor")


def sensor_noise(img, level, rng):
    s = [0, 6, 12, 22, 35][level]
    if s == 0:
        return Perturbed(img, param=0, note="noise sd")
    noisy = img.astype(np.float32) + rng.normal(0, s, img.shape)
    return Perturbed(_u8(noisy), param=s, note="noise sd (8-bit)")


def jpeg(img, level, rng):
    q = [100, 40, 20, 10, 5][level]
    if q == 100:
        return Perturbed(img, param=q, note="JPEG quality")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return Perturbed(cv2.imdecode(buf, cv2.IMREAD_COLOR), param=q, note="JPEG quality")


def color_cast(img, level, rng):
    t = [0.0, 0.12, 0.25, 0.4, 0.6][level]  # shade (blue) cast, as under an awning or overcast sky
    gains = np.array([1 + t, 1.0, 1 - 0.6 * t], np.float32)  # BGR
    return Perturbed(_u8(img.astype(np.float32) * gains), param=t, note="blue cast")


def glare(img, level, rng):
    n = [0, 1, 2, 4, 6][level]
    out = img.astype(np.float32)
    H, W = img.shape[:2]
    for _ in range(n):
        cx, cy = rng.uniform(0.15, 0.85) * W, rng.uniform(0.15, 0.85) * H
        ax, ay = rng.uniform(0.03, 0.08) * W, rng.uniform(0.01, 0.03) * W
        yy, xx = np.ogrid[:H, :W]
        ang = rng.uniform(0, np.pi)
        xr = (xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)
        yr = -(xx - cx) * np.sin(ang) + (yy - cy) * np.cos(ang)
        blob = np.exp(-0.5 * ((xr / ax) ** 2 + (yr / ay) ** 2))
        out = out + 255.0 * blob[..., None] * 0.9
    return Perturbed(_u8(out), param=n, note="specular spots")


# --------------------------------------------------------------------------- geometric ----


def _warp(img, G, size=None, border=(0, 0, 0)):
    H, W = img.shape[:2]
    size = size or (W, H)
    return cv2.warpPerspective(img, G, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def tilt_homography(shape, angle_deg: float, axis: str = "x", f_scale: float = 1.2) -> np.ndarray:
    """Homography of a camera rotated by ``angle_deg`` about its own x (or y) axis.

    For a pure camera rotation the image transform is ``K R K^-1``; a translation keeps the
    image centred. The output is roughly what a hand-held photo taken at that extra angle looks
    like.
    """
    H, W = shape[:2]
    f = f_scale * max(W, H)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    a = np.deg2rad(angle_deg)
    if axis == "x":
        R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    else:
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    G = K @ R @ np.linalg.inv(K)
    c = cv2.perspectiveTransform(np.array([[[W / 2, H / 2]]], float), G).ravel()
    T = np.array([[1, 0, W / 2 - c[0]], [0, 1, H / 2 - c[1]], [0, 0, 1.0]])
    # shrink so the warped image stays inside the frame
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], float).reshape(-1, 1, 2)
    wc = cv2.perspectiveTransform(corners, T @ G).reshape(-1, 2)
    span = wc.max(0) - wc.min(0)
    s = min(1.0, 0.98 * min(W / span[0], H / span[1]))
    S = np.array([[s, 0, (1 - s) * W / 2], [0, s, (1 - s) * H / 2], [0, 0, 1.0]])
    G = S @ T @ G
    return G / G[2, 2]


def camera_tilt(img, level, rng):
    a = [0, 10, 20, 30, 40][level] * (1 if rng.random() < 0.5 else -1)
    if a == 0:
        return Perturbed(img, param=0, note="extra tilt deg")
    G = tilt_homography(img.shape, a, axis="x" if rng.random() < 0.5 else "y")
    return Perturbed(_warp(img, G), G=G, param=abs(a), note="extra tilt deg")


def rotation(img, level, rng):
    a = [0, 15, 45, 90, 135][level]
    if a == 0:
        return Perturbed(img, param=0, note="in-plane rotation deg")
    H, W = img.shape[:2]
    R = cv2.getRotationMatrix2D((W / 2, H / 2), a, 1.0)
    corners = np.array([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1]], float)
    rc = corners @ R.T
    span = rc.max(0) - rc.min(0)
    s = min(W / span[0], H / span[1])
    R = cv2.getRotationMatrix2D((W / 2, H / 2), a, s)
    G = np.vstack([R, [0, 0, 1]])
    return Perturbed(_warp(img, G), G=G, param=a, note="in-plane rotation deg")


def downscale(img, level, rng):
    f = [1.0, 0.7, 0.5, 0.33, 0.2][level]
    if f == 1.0:
        return Perturbed(img, param=1.0, note="resolution factor")
    H, W = img.shape[:2]
    small = cv2.resize(img, (max(1, int(W * f)), max(1, int(H * f))), interpolation=cv2.INTER_AREA)
    G = np.diag([small.shape[1] / W, small.shape[0] / H, 1.0])
    return Perturbed(small, G=G, param=f, note="resolution factor (distance)")


# --------------------------------------------------------------------------- occlusion ----


def occlusion(img, level, rng, boxes: list[tuple[float, float, float, float]] | None = None):
    """Grey 'glove' rectangles over one end of each fish, covering ``frac`` of its length."""
    frac = [0.0, 0.05, 0.10, 0.20, 0.30][level]
    if frac == 0 or not boxes:
        return Perturbed(img, param=frac, note="fraction of fish length covered")
    out = img.copy()
    occ = []
    for (x0, y0, x1, y1) in boxes:
        w, h = x1 - x0, y1 - y0
        if w >= h:  # cover one horizontal end
            cw = frac * w
            ox0 = x0 - 0.05 * w if rng.random() < 0.5 else x1 - cw
            r = (ox0, y0 - 0.1 * h, ox0 + cw + 0.05 * w, y1 + 0.1 * h)
        else:
            ch = frac * h
            oy0 = y0 - 0.05 * h if rng.random() < 0.5 else y1 - ch
            r = (x0 - 0.1 * w, oy0, x1 + 0.1 * w, oy0 + ch + 0.05 * h)
        occ.append(r)
        cv2.rectangle(out, (int(r[0]), int(r[1])), (int(r[2]), int(r[3])), (90, 120, 200), -1)
    return Perturbed(out, occluders=occ, param=frac, note="fraction of fish length covered")


PERTURBATIONS: dict[str, Callable] = {
    "gaussian_blur": gaussian_blur,
    "motion_blur": motion_blur,
    "underexpose": underexpose,
    "overexpose": overexpose,
    "low_contrast": low_contrast,
    "sensor_noise": sensor_noise,
    "jpeg": jpeg,
    "color_cast": color_cast,
    "glare": glare,
    "camera_tilt": camera_tilt,
    "rotation": rotation,
    "downscale": downscale,
    "occlusion": occlusion,
}

GEOMETRIC = {"camera_tilt", "rotation", "downscale"}


def apply(name: str, img: np.ndarray, level: int, rng: np.random.Generator, boxes=None) -> Perturbed:
    if name not in PERTURBATIONS:
        raise KeyError(f"Unknown perturbation {name!r}; choose from {list(PERTURBATIONS)}")
    if level not in LEVELS:
        raise ValueError(f"level must be in {LEVELS}")
    fn = PERTURBATIONS[name]
    if name == "occlusion":
        return fn(img, level, rng, boxes=boxes)
    return fn(img, level, rng)


def transform_parts(parts: list[np.ndarray], G: np.ndarray) -> list[np.ndarray]:
    if np.allclose(G, np.eye(3)):
        return parts
    return [cv2.perspectiveTransform(np.asarray(p, float).reshape(-1, 1, 2), G).reshape(-1, 2) for p in parts]
