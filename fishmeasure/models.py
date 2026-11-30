"""Segmenters and species classifiers behind one small interface.

* :class:`YoloSegmenter` / :class:`YoloClassifier` wrap Ultralytics models (imported lazily, so
  the geometry, statistics and tests run without PyTorch).
* :class:`OracleSegmenter` / :class:`OracleClassifier` return ground truth. They isolate the
  measurement geometry from segmentation errors ("how good would length be with perfect masks?").

The design is two-stage on purpose: the public datasets label different species, so one
class-agnostic segmenter is trained on every mask dataset, and species are assigned by a crop
classifier trained on the merged taxonomy. Adding Red Sea species later means retraining only
the classifier.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np

from .instances import InstanceMask


@dataclass
class Detection:
    mask: InstanceMask
    score: float = 1.0
    label: str | None = None  # segmenter label (usually "fish")
    extra: dict = field(default_factory=dict)


class Segmenter(Protocol):
    def predict(self, image: np.ndarray, context: dict | None = None) -> list[Detection]: ...


class Classifier(Protocol):
    def predict(self, crops: Sequence[np.ndarray], context: dict | None = None) -> list[tuple[str, float]]: ...


# --------------------------------------------------------------------------------------------
# Crops for the species classifier
# --------------------------------------------------------------------------------------------


def canonical_crop(image: np.ndarray, mask: InstanceMask, margin: float = 0.08, align: bool = True,
                   background: int = 114, out_size: int | None = None) -> np.ndarray:
    """Fish crop with the background greyed out and the body axis turned horizontal.

    The same function is used to export training crops (from ground-truth masks) and at inference
    (from predicted masks), so the classifier always sees the same kind of input.
    """
    if mask.empty:
        return np.full((32, 32, 3), background, np.uint8)
    x0, y0, x1, y1 = mask.bbox
    H, W = image.shape[:2]
    pad = int(round(margin * max(x1 - x0, y1 - y0)))
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    crop = image[Y0:Y1, X0:X1].copy()
    m = np.zeros(crop.shape[:2], np.uint8)
    m[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = mask.crop.astype(np.uint8)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    crop[m == 0] = background
    if align:
        ys, xs = np.nonzero(m)
        if len(xs) > 10:
            cov = np.cov(np.stack([xs, ys]).astype(np.float64))
            w, v = np.linalg.eigh(cov)
            ax = v[:, np.argmax(w)]
            angle = np.degrees(np.arctan2(ax[1], ax[0]))
            h, w_ = crop.shape[:2]
            R = cv2.getRotationMatrix2D((w_ / 2, h / 2), angle, 1.0)
            cos, sin = abs(R[0, 0]), abs(R[0, 1])
            nw, nh = int(h * sin + w_ * cos), int(h * cos + w_ * sin)
            R[0, 2] += nw / 2 - w_ / 2
            R[1, 2] += nh / 2 - h / 2
            crop = cv2.warpAffine(crop, R, (nw, nh), borderValue=(background,) * 3)
            mr = cv2.warpAffine(m, R, (nw, nh))
            ys, xs = np.nonzero(mr)
            if len(xs):
                crop = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if out_size:
        h, w_ = crop.shape[:2]
        s = out_size / max(h, w_)
        crop = cv2.resize(crop, (max(1, int(w_ * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        canvas = np.full((out_size, out_size, 3), background, np.uint8)
        oy, ox = (out_size - crop.shape[0]) // 2, (out_size - crop.shape[1]) // 2
        canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
        crop = canvas
    return crop


# --------------------------------------------------------------------------------------------
# Ultralytics wrappers
# --------------------------------------------------------------------------------------------


def _require_ultralytics():
    try:
        from ultralytics import YOLO  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError("Install the training extras first: pip install -e '.[train]'") from e
    from ultralytics import YOLO

    return YOLO


class YoloSegmenter:
    def __init__(self, weights: str, conf: float = 0.25, iou: float = 0.6, imgsz: int = 1024,
                 device: str | None = None, max_det: int = 100):
        YOLO = _require_ultralytics()
        self.model = YOLO(weights)
        self.kw = dict(conf=conf, iou=iou, imgsz=imgsz, retina_masks=True, max_det=max_det, verbose=False)
        if device is not None:
            self.kw["device"] = device

    def predict(self, image: np.ndarray, context: dict | None = None) -> list[Detection]:
        res = self.model.predict(image, **self.kw)[0]
        if res.masks is None or len(res.masks) == 0:
            return []
        H, W = image.shape[:2]
        data = res.masks.data  # (N, h, w) tensor; native resolution because retina_masks=True
        scores = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        boxes = res.boxes.xyxy.cpu().numpy()
        native = tuple(data.shape[1:]) == (H, W)
        dets = []
        for i in range(len(scores)):
            if native:  # copy only the box region to the CPU (a 5 MP mask per fish is slow)
                bx0, by0, bx1, by1 = boxes[i]
                x0, y0 = max(0, int(np.floor(bx0)) - 2), max(0, int(np.floor(by0)) - 2)
                x1, y1 = min(W, int(np.ceil(bx1)) + 2), min(H, int(np.ceil(by1)) + 2)
                crop = (data[i, y0:y1, x0:x1] > 0.5).cpu().numpy()
                im = InstanceMask(crop, x0, y0, (H, W)).tight()
            else:  # fall back to polygons if masks are not at native resolution
                im = InstanceMask.from_polygons([res.masks.xy[i]], (H, W))
            if not im.empty:
                dets.append(Detection(im, float(scores[i]), res.names.get(int(cls[i]), str(cls[i]))))
        return dets


def species_key(name: str | None) -> str:
    """Normalise species names so 'Gadus morhua', 'Gadus_morhua' and 'gadus-morhua' compare equal."""
    import re

    return "" if name is None else re.sub(r"[^a-z0-9]+", "", str(name).lower())


class YoloClassifier:
    def __init__(self, weights: str, imgsz: int = 224, device: str | None = None, batch: int = 32,
                 species_names: Sequence[str] | None = None):
        YOLO = _require_ultralytics()
        self.model = YOLO(weights)
        self.kw = dict(imgsz=imgsz, verbose=False)
        if device is not None:
            self.kw["device"] = device
        self.batch = batch
        # crop folders use filesystem-safe names; map them back to the taxonomy names
        self.name_map = {species_key(n): n for n in (species_names or [])}

    def _name(self, raw: str) -> str:
        return self.name_map.get(species_key(raw), raw.replace("_", " "))

    def predict(self, crops: Sequence[np.ndarray], context: dict | None = None) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        for i in range(0, len(crops), self.batch):
            for r in self.model.predict(list(crops[i:i + self.batch]), **self.kw):
                k = int(r.probs.top1)
                out.append((self._name(r.names[k]), float(r.probs.top1conf)))
        return out


# --------------------------------------------------------------------------------------------
# Oracles (ground truth) for ablations and tests
# --------------------------------------------------------------------------------------------


class OracleSegmenter:
    """Returns the ground-truth masks passed in ``context['gt_masks']``."""

    def predict(self, image: np.ndarray, context: dict | None = None) -> list[Detection]:
        ctx = context or {}
        return [Detection(m, 1.0, "fish", {"gt_index": i}) for i, m in enumerate(ctx.get("gt_masks", [])) if not m.empty]


class OracleClassifier:
    """Gives each detection the species of the ground-truth fish it overlaps most."""

    def predict(self, crops: Sequence[np.ndarray], context: dict | None = None) -> list[tuple[str, float]]:
        ctx = context or {}
        dets: list[Detection] = ctx.get("detections", [])
        gt_masks: list[InstanceMask] = ctx.get("gt_masks", [])
        gt_species: list[str | None] = ctx.get("gt_species", [])
        out = []
        for d in dets:
            if "gt_index" in d.extra and d.extra["gt_index"] < len(gt_species):
                s = gt_species[d.extra["gt_index"]]
            else:
                ious = [d.mask.iou(g) for g in gt_masks]
                s = gt_species[int(np.argmax(ious))] if ious and max(ious) > 0 else None
            out.append((s if s is not None else "unknown", 1.0))
        return out
