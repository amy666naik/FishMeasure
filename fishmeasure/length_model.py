"""Learned length correction on top of the geometric estimate.

The geometric midline is unbiased for a perfect mask, but predicted masks have systematic
errors: fins get cut off, occluded fish lose a tail, touching fish merge. A small gradient-
boosted model learns the ratio ``true / midline`` from shape descriptors of the predicted mask
(straightness, width ratio, fragmentation, fill ratio, ...). It is fitted on training groups,
selected on validation groups, and only ever applied to test groups. Predicting a *ratio* keeps
the model scale-free, so it transfers across cameras.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["feret_over_base", "minrect_over_base", "pca_over_base", "midline_over_base", "straightness",
            "n_components", "fragmented", "width_ratio", "fill_ratio", "score"]


def _ratio_frame(df: pd.DataFrame, base: np.ndarray) -> pd.DataFrame:
    """Scale-free shape descriptors (ratios to the geometric length), so the model transfers across cameras."""
    X = pd.DataFrame(index=df.index)
    b = pd.Series(base, index=df.index).where(lambda v: v > 0)
    X["feret_over_base"] = df["feret_cm"] / b
    X["minrect_over_base"] = df["minrect_cm"] / b
    X["pca_over_base"] = df["pca_cm"] / b
    X["midline_over_base"] = df["midline_cm"] / b
    for c in ("straightness", "n_components", "fragmented", "width_ratio", "fill_ratio"):
        X[c] = df[c] if c in df else np.nan
    X["score"] = df["score"] if "score" in df else 1.0
    return X.astype(float)


@dataclass
class LengthCorrector:
    model: object = None
    base: str = "length_raw_cm"
    report: dict = field(default_factory=dict)

    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None, target: str = "true_length_cm",
            seed: int = 42) -> LengthCorrector:
        from sklearn.ensemble import HistGradientBoostingRegressor

        tr = train.dropna(subset=[target]).copy()
        base_tr = self._base(tr)
        ok = np.isfinite(base_tr) & (base_tr > 0)
        tr, base_tr = tr[ok], base_tr[ok]
        y = np.log(tr[target].to_numpy() / base_tr)
        self.model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                   min_samples_leaf=20, l2_regularization=1.0, random_state=seed)
        self.model.fit(_ratio_frame(tr, base_tr), y)
        self.report = {"n_train": int(len(tr))}
        if val is not None and len(val):
            va = val.dropna(subset=[target])
            raw = self._base(va)
            cor = self.predict(va, force=True)
            t = va[target].to_numpy()
            self.report.update({
                "n_val": int(len(va)),
                "val_mae_raw_cm": float(np.nanmean(np.abs(raw - t))),
                "val_mae_corrected_cm": float(np.nanmean(np.abs(cor - t))),
                "val_mape_raw_pct": float(100 * np.nanmean(np.abs(raw - t) / t)),
                "val_mape_corrected_pct": float(100 * np.nanmean(np.abs(cor - t) / t)),
            })
            self.report["use_corrector"] = self.report["val_mae_corrected_cm"] < self.report["val_mae_raw_cm"]
        return self

    def _base(self, df: pd.DataFrame) -> np.ndarray:
        b = df[self.base].to_numpy(dtype=float)
        if "feret_cm" in df:
            b = np.where(np.isfinite(b) & (b > 0), b, df["feret_cm"].to_numpy(dtype=float))
        return b

    def predict(self, df: pd.DataFrame, force: bool = False) -> np.ndarray:
        """Corrected lengths. Bypassed (returns the geometric length) if validation showed no gain."""
        base = self._base(df)
        if self.model is None or (not force and self.report.get("use_corrector") is False):
            return base
        r = self.model.predict(_ratio_frame(df, base))
        return base * np.exp(r)

    def predict_one(self, features: dict, score: float = 1.0) -> float:
        row = dict(features)
        row["score"] = score
        return float(self.predict(pd.DataFrame([row]))[0])

    def save(self, path: str | Path) -> None:
        import joblib

        joblib.dump({"model": self.model, "base": self.base, "report": self.report}, path)

    @classmethod
    def load(cls, path: str | Path) -> LengthCorrector:
        import joblib

        d = joblib.load(path)
        return cls(d["model"], d["base"], d["report"])
