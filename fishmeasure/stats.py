"""Statistics for measurement studies.

* Cluster bootstrap confidence intervals: photos of the same fish (or fish in the same photo) are
  not independent, so whole clusters are resampled.
* Bland-Altman agreement between predicted and true lengths, with a test for proportional bias.
* Paired method comparison (Wilcoxon signed-rank on per-fish absolute errors).
* Effects of photo conditions: a linear mixed model with a random intercept per fish (statsmodels),
  and a dependency-free fallback using OLS with cluster-robust (CR1) standard errors.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats as st


def length_errors(pred, true) -> dict[str, float]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(true, dtype=np.float64)
    ok = np.isfinite(p) & np.isfinite(t) & (t > 0)
    p, t = p[ok], t[ok]
    if len(p) == 0:
        return {"n": 0, "mae_cm": np.nan, "rmse_cm": np.nan, "bias_cm": np.nan, "mape_pct": np.nan,
                "median_ae_cm": np.nan, "within_1cm_pct": np.nan, "within_5pct_pct": np.nan}
    e = p - t
    return {"n": int(len(p)), "mae_cm": float(np.mean(np.abs(e))), "rmse_cm": float(np.sqrt(np.mean(e ** 2))),
            "bias_cm": float(np.mean(e)), "mape_pct": float(100 * np.mean(np.abs(e) / t)),
            "median_ae_cm": float(np.median(np.abs(e))), "within_1cm_pct": float(100 * np.mean(np.abs(e) <= 1.0)),
            "within_5pct_pct": float(100 * np.mean(np.abs(e) / t <= 0.05))}


def bootstrap_ci(df: pd.DataFrame, stat: Callable[[pd.DataFrame], float], cluster: str | None = None,
                 n_boot: int = 2000, ci: float = 0.95, seed: int = 42) -> tuple[float, float, float]:
    """(estimate, low, high) with a percentile cluster bootstrap."""
    rng = np.random.default_rng(seed)
    est = float(stat(df))
    if len(df) < 2:
        return est, np.nan, np.nan
    if cluster is None:
        boots = [stat(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(n_boot)]
    else:
        groups = {k: v.index.to_numpy() for k, v in df.groupby(cluster)}
        keys = list(groups)
        if len(keys) < 2:
            return est, np.nan, np.nan
        boots = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(keys), len(keys))
            rows = np.concatenate([groups[keys[i]] for i in pick])
            boots.append(stat(df.loc[rows]))
    boots = np.asarray(boots, dtype=np.float64)
    boots = boots[np.isfinite(boots)]
    if len(boots) == 0:
        return est, np.nan, np.nan
    a = (1 - ci) / 2
    return est, float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def bland_altman(pred, true) -> dict[str, float]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(true, dtype=np.float64)
    ok = np.isfinite(p) & np.isfinite(t)
    p, t = p[ok], t[ok]
    diff = p - t
    mean = (p + t) / 2
    md, sd = float(diff.mean()), float(diff.std(ddof=1)) if len(diff) > 1 else np.nan
    out = {"n": int(len(diff)), "mean_diff_cm": md, "sd_diff_cm": sd, "loa_low_cm": md - 1.96 * sd,
           "loa_high_cm": md + 1.96 * sd}
    if len(diff) > 2 and np.ptp(mean) > 0:
        lr = st.linregress(mean, diff)
        out.update({"prop_bias_slope": float(lr.slope), "prop_bias_p": float(lr.pvalue)})
    return out


def paired_comparison(a, b) -> dict[str, float]:
    """Wilcoxon signed-rank test on paired absolute errors (e.g. midline vs feret on the same fish)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5 or np.allclose(a, b):
        return {"n": int(len(a)), "median_diff": float(np.median(a - b)) if len(a) else np.nan, "p_value": np.nan}
    r = st.wilcoxon(a, b)
    return {"n": int(len(a)), "median_diff": float(np.median(a - b)), "statistic": float(r.statistic),
            "p_value": float(r.pvalue)}


def design_matrix(df: pd.DataFrame, factors: Sequence[str], numeric: Sequence[str] = (),
                  reference: dict[str, str] | None = None) -> pd.DataFrame:
    reference = reference or {}
    X = pd.DataFrame({"Intercept": np.ones(len(df))}, index=df.index)
    for f in factors:
        cats = pd.Categorical(df[f].astype(str))
        levels = list(cats.categories)
        ref = str(reference.get(f, levels[0]))
        for lv in levels:
            if lv != ref:
                X[f"{f}[{lv}]"] = (df[f].astype(str) == lv).astype(float)
    for c in numeric:
        X[c] = df[c].astype(float)
    return X


def cluster_robust_ols(df: pd.DataFrame, y: str, factors: Sequence[str], cluster: str, numeric: Sequence[str] = (),
                       reference: dict[str, str] | None = None) -> pd.DataFrame:
    """OLS with CR1 cluster-robust standard errors. Returns a coefficient table."""
    d = df.dropna(subset=[y, cluster, *factors, *numeric])
    X = design_matrix(d, factors, numeric, reference)
    Y = d[y].to_numpy(dtype=float)
    Xm = X.to_numpy(dtype=float)
    XtX_inv = np.linalg.pinv(Xm.T @ Xm)
    beta = XtX_inv @ Xm.T @ Y
    resid = Y - Xm @ beta
    meat = np.zeros((Xm.shape[1], Xm.shape[1]))
    clusters = d[cluster].to_numpy()
    uniq = pd.unique(clusters)
    for g in uniq:
        sel = clusters == g
        s = Xm[sel].T @ resid[sel]
        meat += np.outer(s, s)
    G, n, k = len(uniq), len(Y), Xm.shape[1]
    corr = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    V = corr * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    tval = beta / np.where(se > 0, se, np.nan)
    dfree = max(G - 1, 1)
    p = 2 * st.t.sf(np.abs(tval), dfree)
    q = st.t.ppf(0.975, dfree)
    return pd.DataFrame({"term": X.columns, "estimate": beta, "std_error": se, "ci_low": beta - q * se,
                         "ci_high": beta + q * se, "p_value": p, "method": "OLS, CR1 cluster-robust SE"})


def mixed_model(df: pd.DataFrame, y: str, factors: Sequence[str], group: str, numeric: Sequence[str] = (),
                reference: dict[str, str] | None = None) -> pd.DataFrame:
    """Random-intercept model ``y ~ factors + (1 | group)``; falls back to cluster-robust OLS."""
    try:
        import statsmodels.api as sm  # noqa: F401
        from statsmodels.regression.mixed_linear_model import MixedLM
    except ImportError:
        return cluster_robust_ols(df, y, factors, group, numeric, reference)
    d = df.dropna(subset=[y, group, *factors, *numeric])
    X = design_matrix(d, factors, numeric, reference)
    model = MixedLM(d[y].to_numpy(float), X.to_numpy(float), groups=d[group].to_numpy())
    try:
        fit = model.fit(reml=True, method="lbfgs")
    except Exception:  # pragma: no cover - numerical trouble on tiny pilots
        return cluster_robust_ols(df, y, factors, group, numeric, reference)
    k = X.shape[1]
    beta = np.asarray(fit.fe_params)[:k]
    se = np.asarray(fit.bse_fe)[:k]
    z = beta / se
    return pd.DataFrame({"term": X.columns, "estimate": beta, "std_error": se, "ci_low": beta - 1.96 * se,
                         "ci_high": beta + 1.96 * se, "p_value": 2 * st.norm.sf(np.abs(z)),
                         "method": f"MixedLM (random intercept per {group})"})
