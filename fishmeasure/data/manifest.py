"""A single on-disk format for every dataset: COCO JSON with a few extra fields.

* One category, ``fish``. The species is stored per annotation in ``species`` so the segmenter
  stays class-agnostic and species maps can change without touching the masks.
* Per annotation: ``length_cm`` (true total length, if known), ``fish_id`` (same physical fish
  across photos), ``box_only`` (Fishnet has boxes but no masks), plus free-form ``attrs``.
* Per image: ``dataset``, ``group`` (the unit that must never be split across train/val/test),
  ``split``, optional ``calibration`` (``{"H": ...}`` or ``{"px_per_cm": ...}``) and
  ``conditions`` (photo settings for the field experiment).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..calibration import Calibration
from ..evaluation import GTInstance
from ..instances import InstanceMask, coco_segmentation_to_parts, polygon_area


@dataclass
class ManifestImage:
    id: int
    file_name: str
    width: int
    height: int
    dataset: str
    group: str
    split: str | None
    calibration: dict | None
    conditions: dict
    annotations: list[dict]
    root: Path

    @property
    def path(self) -> Path:
        p = Path(self.file_name)
        return p if p.is_absolute() else self.root / p

    def load(self) -> np.ndarray:
        img = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.path)
        return img

    def calib(self) -> Calibration | None:
        return Calibration.from_dict(self.calibration) if self.calibration else None

    def gt_instances(self) -> list[GTInstance]:
        out = []
        for a in self.annotations:
            if a.get("box_only"):
                x, y, w, h = a["bbox"]
                m = InstanceMask.from_box((x, y, x + w, y + h), (self.height, self.width))
            else:
                parts = coco_segmentation_to_parts(a["segmentation"], self.height, self.width)
                m = InstanceMask.from_polygons(parts, (self.height, self.width))
            out.append(GTInstance(m, a.get("species"), a.get("length_cm"), a.get("fish_id"), bool(a.get("box_only", False)),
                                  dict(a.get("attrs", {}))))
        return out


class Manifest:
    def __init__(self, data: dict, root: str | Path):
        self.data = data
        self.root = Path(root)
        self._by_image: dict[int, list[dict]] = {}
        for a in data.get("annotations", []):
            self._by_image.setdefault(a["image_id"], []).append(a)

    # -- io ----------------------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> Manifest:
        path = Path(path)
        data = json.loads(path.read_text())
        root = Path(data.get("info", {}).get("root", path.parent))
        return cls(data, root)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.data.setdefault("info", {})["root"] = str(self.root)
        path.write_text(json.dumps(self.data))
        return path

    # -- access --------------------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.data.get("info", {}).get("dataset", "dataset")

    def images(self, split: str | None = None, groups: set[str] | None = None) -> Iterator[ManifestImage]:
        for im in self.data["images"]:
            if split is not None and im.get("split") != split:
                continue
            if groups is not None and str(im.get("group")) not in groups:
                continue
            yield ManifestImage(im["id"], im["file_name"], im["width"], im["height"], im.get("dataset", self.name),
                                str(im.get("group", im["id"])), im.get("split"), im.get("calibration"),
                                im.get("conditions", {}), self._by_image.get(im["id"], []), self.root)

    def species_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for a in self.data.get("annotations", []):
            out[str(a.get("species"))] = out.get(str(a.get("species")), 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def summary(self) -> dict:
        splits: dict[str, int] = {}
        for im in self.data["images"]:
            splits[str(im.get("split"))] = splits.get(str(im.get("split")), 0) + 1
        anns = self.data.get("annotations", [])
        return {"dataset": self.name, "images": len(self.data["images"]), "annotations": len(anns),
                "with_length": sum(a.get("length_cm") is not None for a in anns),
                "box_only": sum(bool(a.get("box_only")) for a in anns), "splits": splits,
                "groups": len({str(im.get("group")) for im in self.data["images"]}),
                "species": len(self.species_counts())}


class ManifestBuilder:
    def __init__(self, dataset: str, root: str | Path, description: str = ""):
        self.dataset = dataset
        self.root = Path(root)
        self.images: list[dict] = []
        self.annotations: list[dict] = []
        self.description = description

    def add_image(self, file_name: str | Path, width: int, height: int, group: str | None = None, split: str | None = None,
                  calibration: dict | None = None, conditions: dict | None = None, **extra) -> int:
        iid = len(self.images) + 1
        fn = Path(file_name)
        try:
            fn = fn.relative_to(self.root)
        except ValueError:
            pass
        rec = {"id": iid, "file_name": str(fn), "width": int(width), "height": int(height), "dataset": self.dataset,
               "group": str(group if group is not None else iid), "split": split}
        if calibration:
            rec["calibration"] = calibration
        if conditions:
            rec["conditions"] = conditions
        rec.update(extra)
        self.images.append(rec)
        return iid

    def add_instance(self, image_id: int, parts: list[np.ndarray] | None = None, species: str | None = None,
                     length_cm: float | None = None, fish_id: str | None = None, box: tuple[float, float, float, float] | None = None,
                     attrs: dict | None = None) -> int:
        aid = len(self.annotations) + 1
        rec: dict = {"id": aid, "image_id": image_id, "category_id": 1, "iscrowd": 0, "species": species,
                     "length_cm": None if length_cm is None or not np.isfinite(length_cm) else float(length_cm),
                     "fish_id": None if fish_id is None else str(fish_id)}
        if parts:
            parts = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in parts if len(p) >= 3]
            rec["segmentation"] = [np.round(p, 2).ravel().tolist() for p in parts]
            allp = np.concatenate(parts)
            x0, y0 = allp.min(0)
            x1, y1 = allp.max(0)
            rec["bbox"] = [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]
            rec["area"] = float(sum(polygon_area(p) for p in parts))
        elif box is not None:
            x0, y0, x1, y1 = box
            rec["bbox"] = [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]
            rec["area"] = float((x1 - x0) * (y1 - y0))
            rec["segmentation"] = [[x0, y0, x1, y0, x1, y1, x0, y1]]
            rec["box_only"] = True
        if attrs:
            rec["attrs"] = attrs
        self.annotations.append(rec)
        return aid

    def build(self) -> Manifest:
        data = {"info": {"dataset": self.dataset, "root": str(self.root), "description": self.description,
                         "format": "FishMeasure COCO v1"},
                "categories": [{"id": 1, "name": "fish"}], "images": self.images, "annotations": self.annotations}
        return Manifest(data, self.root)

    def save(self, path: str | Path) -> Path:
        return self.build().save(path)


def merge_manifests(manifests: list[Manifest]) -> list[tuple[Manifest, ManifestImage]]:
    """Flat list of (manifest, image) across datasets, for exporting a joint training set."""
    return [(m, im) for m in manifests for im in m.images()]
