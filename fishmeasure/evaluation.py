"""Matching predictions to ground truth and turning them into tidy per-fish rows."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .calibration import Calibration
from .instances import InstanceMask
from .measure import measure_mask
from .pipeline import FishMeasurePipeline, FishResult


@dataclass
class GTInstance:
    mask: InstanceMask
    species: str | None = None
    length_cm: float | None = None
    fish_id: str | None = None
    box_only: bool = False
    extra: dict = field(default_factory=dict)


def greedy_match(pred: list[InstanceMask], gt: list[InstanceMask], thr: float = 0.5,
                 use_box: list[bool] | None = None) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Greedy one-to-one matching by IoU (mask IoU, or box IoU for box-only ground truth)."""
    use_box = use_box or [False] * len(gt)
    cand = []
    for i, p in enumerate(pred):
        px0, py0, px1, py1 = p.bbox
        for j, g in enumerate(gt):
            gx0, gy0, gx1, gy1 = g.bbox
            if px1 <= gx0 or gx1 <= px0 or py1 <= gy0 or gy1 <= py0:
                continue
            iou = p.box_iou(g) if use_box[j] else p.iou(g)
            if iou >= thr:
                cand.append((iou, i, j))
    cand.sort(reverse=True)
    used_p, used_g, pairs = set(), set(), []
    for iou, i, j in cand:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        pairs.append((i, j, iou))
    return pairs, [i for i in range(len(pred)) if i not in used_p], [j for j in range(len(gt)) if j not in used_g]


def evaluate_image(pipeline: FishMeasurePipeline, image: np.ndarray, gt: list[GTInstance], calibration: Calibration | None,
                   image_meta: dict | None = None, iou_thr: float = 0.5, extra_calibrations: dict[str, Calibration] | None = None,
                   occluders=None) -> list[dict]:
    """Run the pipeline on one image and return one row per ground-truth fish and per false positive.

    ``extra_calibrations`` re-measures every matched predicted mask with alternative calibrations
    (e.g. a naive fixed scale next to the true one after a simulated camera tilt).
    """
    meta = dict(image_meta or {})
    gt_masks = [g.mask.subtract_boxes(occluders) if occluders else g.mask for g in gt]
    context = {"gt_masks": gt_masks, "gt_species": [g.species for g in gt]}
    results, calib_used = pipeline.run(image, calibration, context)
    pairs, fp, fn = greedy_match([r.mask for r in results], gt_masks, iou_thr, [g.box_only for g in gt])
    rows = []
    for i, j, iou in pairs:
        r, g = results[i], gt[j]
        row = {**meta, **_gt_fields(g, j), **_pred_fields(r), "matched": True, "iou": iou}
        if extra_calibrations:
            for name, cal in extra_calibrations.items():
                alt = measure_mask(r.mask.crop, cal, pipeline.method, res=pipeline.res, offset=(r.mask.x0, r.mask.y0))
                row[f"length_cm__{name}"] = alt.length_cm
        rows.append(row)
    for j in fn:
        rows.append({**meta, **_gt_fields(gt[j], j), "matched": False, "iou": 0.0})
    for i in fp:
        rows.append({**meta, **_pred_fields(results[i]), "matched": False, "iou": 0.0, "false_positive": True})
    return rows


def _gt_fields(g: GTInstance, j: int) -> dict:
    return {"gt_index": j, "true_species": g.species, "true_length_cm": g.length_cm, "fish_id": g.fish_id,
            "box_only": g.box_only, **{f"gt_{k}": v for k, v in g.extra.items()}}


def _pred_fields(r: FishResult) -> dict:
    d = r.row()
    d["pred_index"] = d.pop("index")
    d["pred_species"] = d.pop("species")
    return d


def summarise(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Detection, species and length metrics, optionally per group."""
    from .stats import length_errors

    def one(g: pd.DataFrame) -> pd.Series:
        gt_rows = g[g.get("gt_index").notna()] if "gt_index" in g else g.iloc[0:0]
        matched = gt_rows[gt_rows["matched"] == True]  # noqa: E712
        fp = int(g.get("false_positive", pd.Series(dtype=bool)).fillna(False).sum()) if "false_positive" in g else 0
        n_gt, n_tp = len(gt_rows), len(matched)
        out = {"n_gt": n_gt, "n_tp": n_tp, "n_fp": fp,
               "recall": n_tp / n_gt if n_gt else np.nan,
               "precision": n_tp / (n_tp + fp) if (n_tp + fp) else np.nan}
        if "true_species" in matched and matched["true_species"].notna().any():
            sp = matched.dropna(subset=["true_species"])
            from .models import species_key

            same = [species_key(a) == species_key(b) for a, b in zip(sp["pred_species"], sp["true_species"])]
            out["species_acc"] = float(np.mean(same)) if len(sp) else np.nan
        if "true_length_cm" in matched:
            out.update(length_errors(matched["length_cm"], matched["true_length_cm"]))
        return pd.Series(out)

    if not by:
        return one(df).to_frame().T
    keys = [f"__by_{i}" for i in range(len(by))]
    d = df.assign(**{k: df[b] for k, b in zip(keys, by)})
    out = d.groupby(keys, dropna=False).apply(one, include_groups=False).reset_index()
    return out.rename(columns=dict(zip(keys, by)))
