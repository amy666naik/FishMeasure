"""Export manifests to Ultralytics training formats.

* ``export_yolo_seg``: one YOLO segmentation dataset from several manifests. Class-agnostic by
  default (single class ``fish``); ``species=True`` writes one class per species for the
  single-stage ablation. Box-only datasets (Fishnet) are skipped.
* ``export_crops``: species crops for the classifier (``split/species/*.jpg``), cut with the same
  :func:`canonical_crop` used at inference.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from ..instances import InstanceMask, coco_segmentation_to_parts, merge_multi_segment
from ..models import canonical_crop
from .manifest import Manifest


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")


def export_yolo_seg(manifests: list[Manifest], out: str | Path, species: bool = False, max_side: int | None = 1600,
                    splits: tuple[str, ...] = ("train", "val", "test"), min_instance_area: float = 100.0,
                    datasets_for_split: dict[str, list[str]] | None = None, jpeg_quality: int = 95) -> Path:
    """Write ``images/{split}`` + ``labels/{split}`` and ``data.yaml``.

    ``datasets_for_split`` can restrict e.g. validation to AutoFish only:
    ``{"val": ["autofish"], "test": ["autofish"]}``.
    """
    out = Path(out)
    names: list[str] = ["fish"]
    if species:
        sp = Counter(a.get("species") for m in manifests for a in m.data["annotations"]
                     if a.get("species") and not a.get("box_only"))
        names = sorted(sp)
    cls_of = {n: i for i, n in enumerate(names)}
    counts: Counter = Counter()
    for split in splits:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for m in manifests:
        for im in m.images():
            if im.split not in splits:
                continue
            if datasets_for_split and im.split in datasets_for_split and im.dataset not in datasets_for_split[im.split]:
                continue
            anns = [a for a in im.annotations if not a.get("box_only")]
            if not anns:
                continue
            img = im.load()
            H, W = img.shape[:2]
            f = 1.0
            if max_side and max(H, W) > max_side:
                f = max_side / max(H, W)
                img = cv2.resize(img, (int(round(W * f)), int(round(H * f))), interpolation=cv2.INTER_AREA)
            stem = f"{_safe(im.dataset)}_{im.id:06d}"
            cv2.imwrite(str(out / "images" / im.split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            lines = []
            for a in anns:
                parts = coco_segmentation_to_parts(a["segmentation"], H, W)
                parts = [p for p in parts if abs(cv2.contourArea(p.astype(np.float32))) >= min_instance_area]
                if not parts:
                    continue
                poly = merge_multi_segment(parts) if len(parts) > 1 else parts[0]
                if species:
                    if a.get("species") not in cls_of:
                        continue
                    c = cls_of[a["species"]]
                else:
                    c = 0
                xy = np.clip(poly / [W, H], 0, 1)
                lines.append(f"{c} " + " ".join(f"{v:.6f}" for v in xy.ravel()))
                counts[(im.split, im.dataset)] += 1
            (out / "labels" / im.split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    data = {"path": str(out.resolve()), "train": "images/train", "val": "images/val", "test": "images/test",
            "names": {i: n for i, n in enumerate(names)}}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    (out / "export_counts.yaml").write_text(yaml.safe_dump({f"{k[0]}/{k[1]}": v for k, v in sorted(counts.items())}))
    return out / "data.yaml"


def export_crops(manifests: list[Manifest], out: str | Path, splits: tuple[str, ...] = ("train", "val", "test"),
                 min_count: int = 10, max_per_species_split: int | None = 3000, min_side_px: int = 24,
                 out_size: int | None = 320, seed: int = 42) -> dict:
    """Write species crops; species with fewer than ``min_count`` training crops are dropped."""
    out = Path(out)
    train_counts = Counter(a.get("species") for m in manifests for im in m.images("train") for a in im.annotations
                           if a.get("species") and not a.get("box_only"))
    keep = {s for s, c in train_counts.items() if c >= min_count and s not in {"other", "unknown", "None"}}
    written: Counter = Counter()
    for m in manifests:
        for im in m.images():
            if im.split not in splits:
                continue
            anns = [a for a in im.annotations if a.get("species") in keep and not a.get("box_only")]
            if not anns:
                continue
            if max_per_species_split and all(written[(im.split, a["species"])] >= max_per_species_split for a in anns):
                continue
            img = im.load()
            H, W = img.shape[:2]
            for a in anns:
                if max_per_species_split and written[(im.split, a["species"])] >= max_per_species_split:
                    continue
                mask = InstanceMask.from_polygons(coco_segmentation_to_parts(a["segmentation"], H, W), (H, W))
                if mask.empty or min(mask.crop.shape) < min_side_px:
                    continue
                crop = canonical_crop(img, mask, out_size=out_size)
                d = out / im.split / _safe(a["species"])
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{_safe(im.dataset)}_{im.id:06d}_{a['id']:07d}.jpg"), crop,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                written[(im.split, a["species"])] += 1
    summary = {"species": sorted(keep), "counts": {f"{k[0]}/{k[1]}": v for k, v in sorted(written.items())}}
    (out).mkdir(parents=True, exist_ok=True)
    (out / "crops_summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    return summary
