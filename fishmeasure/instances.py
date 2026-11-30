"""Instance masks stored as bounding-box crops, polygon helpers and COCO RLE decoding."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class InstanceMask:
    """Boolean mask kept as a crop plus its offset, so a 2,464 x 2,056 photo with 20 fish stays cheap."""

    crop: np.ndarray  # bool (h, w)
    x0: int
    y0: int
    shape: tuple[int, int]  # full image (H, W)

    # -- constructors --------------------------------------------------------------------
    @classmethod
    def from_full(cls, mask: np.ndarray) -> InstanceMask:
        m = mask.astype(bool)
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            return cls(np.zeros((0, 0), bool), 0, 0, m.shape[:2])
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        return cls(m[y0:y1, x0:x1].copy(), int(x0), int(y0), m.shape[:2])

    @classmethod
    def from_polygons(cls, parts: list[np.ndarray], shape: tuple[int, int]) -> InstanceMask:
        parts = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in parts if len(p) >= 3]
        H, W = shape[:2]
        if not parts:
            return cls(np.zeros((0, 0), bool), 0, 0, (H, W))
        allp = np.concatenate(parts)
        x0 = int(np.clip(np.floor(allp[:, 0].min()), 0, W - 1))
        y0 = int(np.clip(np.floor(allp[:, 1].min()), 0, H - 1))
        x1 = int(np.clip(np.ceil(allp[:, 0].max()) + 1, 1, W))
        y1 = int(np.clip(np.ceil(allp[:, 1].max()) + 1, 1, H))
        if x1 <= x0 or y1 <= y0:
            return cls(np.zeros((0, 0), bool), 0, 0, (H, W))
        crop = np.zeros((y1 - y0, x1 - x0), np.uint8)
        shift = 4
        pts = [np.round((p - [x0, y0]) * (1 << shift)).astype(np.int32).reshape(-1, 1, 2) for p in parts]
        cv2.fillPoly(crop, pts, 1, lineType=cv2.LINE_8, shift=shift)
        return cls(crop.astype(bool), x0, y0, (H, W))

    @classmethod
    def from_box(cls, box: tuple[float, float, float, float], shape: tuple[int, int]) -> InstanceMask:
        x0, y0, x1, y1 = box
        return cls.from_polygons([np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)], shape)

    # -- properties ----------------------------------------------------------------------
    @property
    def empty(self) -> bool:
        return self.crop.size == 0 or not self.crop.any()

    @property
    def area(self) -> int:
        return int(self.crop.sum())

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        h, w = self.crop.shape
        return self.x0, self.y0, self.x0 + w, self.y0 + h

    def to_full(self) -> np.ndarray:
        out = np.zeros(self.shape, bool)
        h, w = self.crop.shape
        out[self.y0:self.y0 + h, self.x0:self.x0 + w] = self.crop
        return out

    def tight(self) -> InstanceMask:
        if self.empty:
            return self
        ys, xs = np.nonzero(self.crop)
        return InstanceMask(self.crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy(),
                            self.x0 + int(xs.min()), self.y0 + int(ys.min()), self.shape)

    # -- geometry ------------------------------------------------------------------------
    def intersection(self, other: InstanceMask) -> int:
        ax0, ay0, ax1, ay1 = self.bbox
        bx0, by0, bx1, by1 = other.bbox
        x0, y0, x1, y1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
        if x1 <= x0 or y1 <= y0:
            return 0
        a = self.crop[y0 - ay0:y1 - ay0, x0 - ax0:x1 - ax0]
        b = other.crop[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]
        return int(np.logical_and(a, b).sum())

    def iou(self, other: InstanceMask) -> float:
        inter = self.intersection(other)
        if inter == 0:
            return 0.0
        return inter / float(self.area + other.area - inter)

    def box_iou(self, other: InstanceMask) -> float:
        ax0, ay0, ax1, ay1 = self.bbox
        bx0, by0, bx1, by1 = other.bbox
        iw = max(0, min(ax1, bx1) - max(ax0, bx0))
        ih = max(0, min(ay1, by1) - max(ay0, by0))
        inter = iw * ih
        union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
        return inter / union if union > 0 else 0.0

    def subtract_boxes(self, boxes: list[tuple[float, float, float, float]]) -> InstanceMask:
        """Remove occluder rectangles (x0, y0, x1, y1) in full-image pixels."""
        if not boxes or self.empty:
            return self
        crop = self.crop.copy()
        h, w = crop.shape
        for bx0, by0, bx1, by1 in boxes:
            x0 = int(np.clip(np.floor(bx0) - self.x0, 0, w))
            x1 = int(np.clip(np.ceil(bx1) - self.x0, 0, w))
            y0 = int(np.clip(np.floor(by0) - self.y0, 0, h))
            y1 = int(np.clip(np.ceil(by1) - self.y0, 0, h))
            crop[y0:y1, x0:x1] = False
        return InstanceMask(crop, self.x0, self.y0, self.shape)

    def resized(self, factor: float) -> InstanceMask:
        H, W = self.shape
        full = self.to_full().astype(np.uint8)
        new = cv2.resize(full, (max(1, int(round(W * factor))), max(1, int(round(H * factor)))), interpolation=cv2.INTER_NEAREST)
        return InstanceMask.from_full(new.astype(bool))

    def polygons(self, min_area: float = 4.0) -> list[np.ndarray]:
        """Outer contours in full-image pixels (holes dropped)."""
        if self.empty:
            return []
        cs, _ = cv2.findContours(self.crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cs:
            if cv2.contourArea(c) >= min_area:
                out.append(c.reshape(-1, 2).astype(np.float64) + [self.x0, self.y0])
        return out


# --------------------------------------------------------------------------------------------
# Polygon helpers
# --------------------------------------------------------------------------------------------


def coco_segmentation_to_parts(seg, height: int, width: int) -> list[np.ndarray]:
    """COCO ``segmentation`` (polygon list or RLE) -> list of (N, 2) polygons in pixels."""
    if isinstance(seg, list):
        parts = []
        for flat in seg:
            a = np.asarray(flat, dtype=np.float64)
            if a.size >= 6:
                parts.append(a.reshape(-1, 2))
        return parts
    if isinstance(seg, dict) and "counts" in seg:
        mask = rle_decode(seg)
        return InstanceMask.from_full(mask).polygons()
    return []


def _decode_compressed_counts(s: str) -> list[int]:
    """Decode the LEB128-like string used by COCO compressed RLE (port of pycocotools rleFrString)."""
    counts, p = [], 0
    data = s.encode() if isinstance(s, str) else s
    while p < len(data):
        x, k, more = 0, 0, 1
        while more:
            c = data[p] - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def rle_decode(rle: dict) -> np.ndarray:
    """Decode COCO RLE (compressed string or uncompressed list) into a bool (H, W) mask."""
    h, w = rle["size"]
    counts = rle["counts"]
    if isinstance(counts, (str, bytes)):
        counts = _decode_compressed_counts(counts)
    flat = np.zeros(h * w, dtype=bool)
    pos, val = 0, False
    for c in counts:
        if val:
            flat[pos:pos + c] = True
        pos += c
        val = not val
    return flat.reshape((w, h)).T  # COCO RLE is column-major


def rle_encode_uncompressed(mask: np.ndarray) -> dict:
    flat = mask.astype(bool).T.ravel()
    counts, val, run = [], False, 0
    for v in flat:
        if v == val:
            run += 1
        else:
            counts.append(run)
            run, val = 1, v
    counts.append(run)
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def merge_multi_segment(parts: list[np.ndarray]) -> np.ndarray:
    """Join several polygon parts into one polygon by bridging nearest vertices.

    YOLO segmentation labels hold one polygon per object, but an occluded fish can be split in
    two. Like the Ultralytics COCO converter, parts are connected with zero-width bridges.
    """
    parts = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in parts if len(p) >= 3]
    if len(parts) <= 1:
        return parts[0] if parts else np.zeros((0, 2))
    # order parts greedily by proximity, starting from the largest
    remaining = list(range(len(parts)))
    start = max(remaining, key=lambda i: abs(cv2.contourArea(parts[i].astype(np.float32))))
    order = [start]
    remaining.remove(start)
    while remaining:
        last = parts[order[-1]]
        nxt = min(remaining, key=lambda i: np.min(np.linalg.norm(last[:, None] - parts[i][None], axis=-1)))
        order.append(nxt)
        remaining.remove(nxt)
    merged = parts[order[0]]
    for i in order[1:]:
        q = parts[i]
        d = np.linalg.norm(merged[:, None] - q[None], axis=-1)
        a, b = np.unravel_index(np.argmin(d), d.shape)
        q_rot = np.roll(q, -b, axis=0)
        merged = np.vstack([merged[: a + 1], q_rot, q_rot[:1], merged[a:]])
    return merged


def polygon_area(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
