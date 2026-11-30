"""End-to-end inference: photo -> fish masks -> species -> calibrated length -> weight."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .calibration import Calibration, MarkerBoard, calibrate_from_board
from .fisheries import SpeciesParams
from .instances import InstanceMask
from .length_model import LengthCorrector
from .measure import LengthResult, measure_mask
from .models import Classifier, Segmenter, canonical_crop


@dataclass
class FishResult:
    index: int
    mask: InstanceMask
    score: float
    species: str | None
    species_conf: float | None
    length_cm: float
    length_raw_cm: float
    length_method: str
    weight_g: float
    geometry: LengthResult
    flags: list[str] = field(default_factory=list)

    def row(self) -> dict:
        x0, y0, x1, y1 = self.mask.bbox
        d = {"index": self.index, "score": self.score, "species": self.species, "species_conf": self.species_conf,
             "length_cm": self.length_cm, "length_raw_cm": self.length_raw_cm, "length_method": self.length_method,
             "weight_g": self.weight_g, "bbox_x0": x0, "bbox_y0": y0, "bbox_x1": x1, "bbox_y1": y1,
             "flags": ";".join(self.flags)}
        d.update({k: v for k, v in self.geometry.as_dict().items() if k not in {"length_cm", "method"}})
        feats = self.geometry.features()
        d["width_ratio"], d["fill_ratio"] = feats["width_ratio"], feats["fill_ratio"]
        return d


# --------------------------------------------------------------------------------------------
# Calibration providers
# --------------------------------------------------------------------------------------------

CalibrationProvider = Callable[[np.ndarray, dict], "Calibration | None"]


def board_provider(board: MarkerBoard, min_markers: int = 2) -> CalibrationProvider:
    def _f(image: np.ndarray, context: dict) -> Calibration | None:
        return calibrate_from_board(image, board, min_markers=min_markers)

    return _f


def fixed_provider(calib: Calibration) -> CalibrationProvider:
    def _f(image: np.ndarray, context: dict) -> Calibration | None:
        return calib

    return _f


def chain_providers(*providers: CalibrationProvider) -> CalibrationProvider:
    def _f(image: np.ndarray, context: dict) -> Calibration | None:
        for p in providers:
            c = p(image, context)
            if c is not None:
                return c
        return None

    return _f


# --------------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------------


class FishMeasurePipeline:
    def __init__(self, segmenter: Segmenter, classifier: Classifier | None = None,
                 calibration: CalibrationProvider | None = None, method: str = "midline", res: float = 20.0,
                 corrector: LengthCorrector | None = None, species_params: dict[str, SpeciesParams] | None = None,
                 min_score: float = 0.25, min_area_px: int = 200, border_px: int = 3, crop_size: int = 320):
        self.segmenter = segmenter
        self.classifier = classifier
        self.calibration = calibration
        self.method = method
        self.res = res
        self.corrector = corrector
        self.species_params = species_params or {}
        self.min_score = min_score
        self.min_area_px = min_area_px
        self.border_px = border_px
        self.crop_size = crop_size  # must match export_crops(out_size=...) used for training

    def run(self, image: np.ndarray, calibration: Calibration | None = None, context: dict | None = None) -> tuple[list[FishResult], Calibration | None]:
        context = dict(context or {})
        if calibration is None and self.calibration is not None:
            calibration = self.calibration(image, context)
        dets = [d for d in self.segmenter.predict(image, context)
                if d.score >= self.min_score and d.mask.area >= self.min_area_px]
        species: list[tuple[str | None, float | None]] = [(None, None)] * len(dets)
        if self.classifier is not None and dets:
            crops = [canonical_crop(image, d.mask, out_size=self.crop_size) for d in dets]
            species = self.classifier.predict(crops, {**context, "detections": dets})
        H, W = image.shape[:2]
        results = []
        for i, (d, (sp, conf)) in enumerate(zip(dets, species)):
            flags = []
            x0, y0, x1, y1 = d.mask.bbox
            b = self.border_px
            if x0 <= b or y0 <= b or x1 >= W - b or y1 >= H - b:
                flags.append("touches_border")
            if calibration is None:
                geo = measure_mask(d.mask.crop, Calibration.identity(), self.method, res=1.0, offset=(d.mask.x0, d.mask.y0))
                flags.append("uncalibrated_px")
                raw = final = geo.length_cm
            else:
                geo = measure_mask(d.mask.crop, calibration, self.method, res=self.res, offset=(d.mask.x0, d.mask.y0))
                raw = geo.length_cm
                final = raw
                if self.corrector is not None and np.isfinite(raw):
                    final = self.corrector.predict_one(geo.features(), score=d.score)
            if geo.fragmented:
                flags.append("fragmented")
            p = self.species_params.get(sp) if sp else None
            w = float(p.weight_g(final)) if (p is not None and calibration is not None and np.isfinite(final)) else float("nan")
            results.append(FishResult(i, d.mask, d.score, sp, conf, float(final), float(raw),
                                      geo.method + ("+corrected" if self.corrector is not None and calibration is not None else ""),
                                      w, geo, flags))
        return results, calibration
