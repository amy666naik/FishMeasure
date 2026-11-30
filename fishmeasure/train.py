"""Thin, reproducible wrappers around Ultralytics training and validation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .models import _require_ultralytics

SEG_DEFAULTS = dict(epochs=100, imgsz=1024, batch=8, patience=25, seed=42, deterministic=True, cos_lr=True,
                    close_mosaic=10, degrees=15.0, fliplr=0.5, flipud=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
                    scale=0.4, translate=0.1, mosaic=1.0, overlap_mask=True, exist_ok=True, plots=True)
CLS_DEFAULTS = dict(epochs=60, imgsz=224, batch=64, patience=15, seed=42, deterministic=True, cos_lr=True,
                    fliplr=0.5, flipud=0.5, hsv_h=0.015, hsv_s=0.4, hsv_v=0.4, degrees=10.0, exist_ok=True,
                    dropout=0.1, plots=True)


def _copy_best(trainer_dir: Path, dest: str | Path | None) -> Path:
    best = trainer_dir / "weights" / "best.pt"
    if dest:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, dest)
        return dest
    return best


def train_segmenter(data_yaml: str | Path, model: str = "yolo11s-seg.pt", project: str = "runs/seg", name: str = "fish_seg",
                    save_to: str | Path | None = "models/fish_seg.pt", device: str | None = None, **overrides) -> Path:
    YOLO = _require_ultralytics()
    args = {**SEG_DEFAULTS, **{k: v for k, v in overrides.items() if v is not None}}
    if device is not None:
        args["device"] = device
    m = YOLO(model)
    m.train(data=str(data_yaml), project=project, name=name, **args)
    return _copy_best(Path(m.trainer.save_dir), save_to)


def train_classifier(data_dir: str | Path, model: str = "yolo11s-cls.pt", project: str = "runs/cls", name: str = "species_cls",
                     save_to: str | Path | None = "models/species_cls.pt", device: str | None = None, **overrides) -> Path:
    YOLO = _require_ultralytics()
    args = {**CLS_DEFAULTS, **{k: v for k, v in overrides.items() if v is not None}}
    if device is not None:
        args["device"] = device
    m = YOLO(model)
    m.train(data=str(data_dir), project=project, name=name, **args)
    return _copy_best(Path(m.trainer.save_dir), save_to)


def validate_segmenter(weights: str | Path, data_yaml: str | Path, split: str = "test", imgsz: int = 1024,
                       out_json: str | Path | None = None, device: str | None = None) -> dict:
    YOLO = _require_ultralytics()
    kw = dict(data=str(data_yaml), split=split, imgsz=imgsz, plots=True)
    if device is not None:
        kw["device"] = device
    r = YOLO(str(weights)).val(**kw)
    res = {"split": split, "mask_mAP50_95": float(r.seg.map), "mask_mAP50": float(r.seg.map50),
           "box_mAP50_95": float(r.box.map), "box_mAP50": float(r.box.map50)}
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(res, indent=2))
    return res


def validate_classifier(weights: str | Path, data_dir: str | Path, split: str = "test", imgsz: int = 224,
                        out_json: str | Path | None = None, device: str | None = None) -> dict:
    YOLO = _require_ultralytics()
    kw = dict(data=str(data_dir), split=split, imgsz=imgsz, plots=True)
    if device is not None:
        kw["device"] = device
    r = YOLO(str(weights)).val(**kw)
    res = {"split": split, "top1": float(r.top1), "top5": float(r.top5)}
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(res, indent=2))
    return res
