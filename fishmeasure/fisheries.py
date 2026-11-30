"""From lengths to fisheries quantities: weight, length-frequency and Froese indicators.

* Weight from the length-weight relationship ``W = a * L**b`` (W in g, L = total length in cm),
  with FishBase Bayesian parameters (Froese, Thorson & Reyes 2014).
* Froese (2004) "keep it simple" indicators from catch length composition:
  ``Pmat`` (% of fish at or above length at first maturity, target 100%),
  ``Popt`` (% within +-10% of optimum length Lopt, target 100%),
  ``Pmega`` (% above 1.1 * Lopt, "mega-spawners"; 30-40% is reasonable if no upper size limit).
* Life-history lengths when only the maximum length is known use Froese & Binohlan (2000):
  ``log10 Linf = 0.044 + 0.9841 log10 Lmax``, ``log10 Lm = 0.8979 log10 Linf - 0.0782``,
  ``log10 Lopt = 1.0421 log10 Linf - 0.2742``.

``indicator_sensitivity`` shows how a systematic length bias from the camera (e.g. +3%) shifts
these indicators, which turns "MAPE" into a management-relevant accuracy requirement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


@dataclass
class SpeciesParams:
    species: str
    common_name: str = ""
    lmax_cm: float | None = None
    lm_cm: float | None = None  # length at first maturity (FishBase), overrides the empirical value
    lwr_a: float | None = None
    lwr_b: float | None = None
    source: str = ""

    @property
    def linf_cm(self) -> float | None:
        if self.lmax_cm is None:
            return None
        return 10 ** (0.044 + 0.9841 * math.log10(self.lmax_cm))

    @property
    def lmat_cm(self) -> float | None:
        if self.lm_cm is not None:
            return float(self.lm_cm)
        linf = self.linf_cm
        return None if linf is None else 10 ** (0.8979 * math.log10(linf) - 0.0782)

    @property
    def lopt_cm(self) -> float | None:
        linf = self.linf_cm
        return None if linf is None else 10 ** (1.0421 * math.log10(linf) - 0.2742)

    def weight_g(self, length_cm):
        if self.lwr_a is None or self.lwr_b is None:
            return np.full(np.shape(length_cm), np.nan) if np.ndim(length_cm) else float("nan")
        return self.lwr_a * np.power(length_cm, self.lwr_b)


def load_species_params(path: str | Path) -> dict[str, SpeciesParams]:
    cfg = yaml.safe_load(Path(path).read_text())
    out = {}
    for name, d in (cfg.get("fisheries") or {}).items():
        out[name] = SpeciesParams(species=name, common_name=d.get("common", ""), lmax_cm=d.get("lmax_cm"),
                                  lm_cm=d.get("lm_cm"), lwr_a=d.get("lwr_a"), lwr_b=d.get("lwr_b"),
                                  source=d.get("source", ""))
    return out


def froese_indicators(lengths_cm, params: SpeciesParams) -> dict[str, float]:
    L = np.asarray(lengths_cm, dtype=np.float64)
    L = L[np.isfinite(L)]
    n = len(L)
    res = {"n": n, "lmat_cm": params.lmat_cm, "lopt_cm": params.lopt_cm}
    if n == 0 or params.lopt_cm is None or params.lmat_cm is None:
        res.update({"p_mat": np.nan, "p_opt": np.nan, "p_mega": np.nan, "p_obj": np.nan})
        return res
    lopt = params.lopt_cm
    p_mat = 100.0 * np.mean(L >= params.lmat_cm)
    p_opt = 100.0 * np.mean((L >= 0.9 * lopt) & (L <= 1.1 * lopt))
    p_mega = 100.0 * np.mean(L > 1.1 * lopt)
    res.update({"p_mat": p_mat, "p_opt": p_opt, "p_mega": p_mega, "p_obj": p_mat + p_opt + p_mega})
    return res


def length_frequency(lengths_cm, bin_cm: float = 1.0, lo: float | None = None, hi: float | None = None) -> pd.DataFrame:
    L = np.asarray(lengths_cm, dtype=np.float64)
    L = L[np.isfinite(L)]
    if len(L) == 0:
        return pd.DataFrame(columns=["bin_lo_cm", "bin_hi_cm", "count"])
    lo = math.floor((L.min() if lo is None else lo) / bin_cm) * bin_cm
    hi = math.ceil((L.max() if hi is None else hi) / bin_cm) * bin_cm + bin_cm
    edges = np.arange(lo, hi + 1e-9, bin_cm)
    counts, _ = np.histogram(L, edges)
    return pd.DataFrame({"bin_lo_cm": edges[:-1], "bin_hi_cm": edges[1:], "count": counts})


def indicator_sensitivity(lengths_cm, params: SpeciesParams, biases=np.linspace(-0.10, 0.10, 21)) -> pd.DataFrame:
    """Indicators recomputed after multiplying every length by (1 + bias)."""
    L = np.asarray(lengths_cm, dtype=np.float64)
    base = froese_indicators(L, params)
    rows = []
    for b in biases:
        ind = froese_indicators(L * (1 + b), params)
        rows.append({"bias_pct": 100 * b, **{k: ind[k] for k in ("p_mat", "p_opt", "p_mega")},
                     **{f"d_{k}": ind[k] - base[k] for k in ("p_mat", "p_opt", "p_mega")}})
    return pd.DataFrame(rows)


def catch_summary(df: pd.DataFrame, params: dict[str, SpeciesParams], length_col: str = "length_cm",
                  species_col: str = "species") -> pd.DataFrame:
    """Per-species count, mean length, total estimated weight and Froese indicators."""
    rows = []
    for sp, g in df.groupby(species_col):
        p = params.get(sp)
        L = g[length_col].to_numpy(dtype=float)
        row = {"species": sp, "n": int(np.isfinite(L).sum()), "mean_length_cm": float(np.nanmean(L)) if len(L) else np.nan}
        if p is not None:
            w = p.weight_g(L)
            row["total_weight_kg"] = float(np.nansum(w) / 1000.0) if np.isfinite(w).any() else np.nan
            row.update({k: v for k, v in froese_indicators(L, p).items() if k != "n"})
        rows.append(row)
    return pd.DataFrame(rows)
