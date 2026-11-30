"""Figures and overlays. Matplotlib only, colour-blind-safe palette, no seaborn dependency."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]


def _plt():
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 160, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
    return plt


def _hex_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def draw_results(image: np.ndarray, results, calibration=None, alpha: float = 0.45) -> np.ndarray:
    """Overlay masks, midlines and labels (species, length) on a copy of ``image``."""
    out = image.copy()
    overlay = image.copy()
    scale = max(image.shape[:2]) / 1500.0
    for i, r in enumerate(results):
        col = _hex_bgr(PALETTE[i % (len(PALETTE) - 1)])
        full = r.mask.to_full()
        overlay[full] = col
    out = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)
    for i, r in enumerate(results):
        col = _hex_bgr(PALETTE[i % (len(PALETTE) - 1)])
        for poly in r.mask.polygons():
            cv2.polylines(out, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], True, col, max(1, int(2 * scale)), cv2.LINE_AA)
        path = r.geometry.midline_path_cm
        if calibration is not None and path is not None and len(path) > 1:
            pts = calibration.to_image(path)
            cv2.polylines(out, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], False, (255, 255, 255),
                          max(1, int(3 * scale)), cv2.LINE_AA)
            cv2.polylines(out, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], False, (0, 0, 0),
                          max(1, int(1 * scale)), cv2.LINE_AA)
        x0, y0, _, _ = r.mask.bbox
        unit = "cm" if calibration is not None else "px"
        label = f"{r.species or 'fish'} {r.length_cm:.1f} {unit}"
        fs = 0.6 * scale + 0.3
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        y = max(th + 4, y0 - 6)
        cv2.rectangle(out, (x0, y - th - 4), (x0 + tw + 6, y + 4), (255, 255, 255), -1)
        cv2.putText(out, label, (x0 + 3, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), max(1, int(scale)), cv2.LINE_AA)
    return out


def scatter_pred_true(df: pd.DataFrame, path: str | Path, pred: str = "length_cm", true: str = "true_length_cm",
                      hue: str | None = "true_species", title: str = "") -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    d = df.dropna(subset=[pred, true])
    groups = d.groupby(hue) if hue and hue in d else [("all", d)]
    for k, (name, g) in enumerate(groups):
        ax.scatter(g[true], g[pred], s=10, alpha=0.7, color=PALETTE[k % len(PALETTE)], label=str(name), linewidths=0)
    lo, hi = float(min(d[true].min(), d[pred].min())), float(max(d[true].max(), d[pred].max()))
    ax.plot([lo, hi], [lo, hi], color="0.3", lw=1, ls="--")
    ax.set_xlabel("True total length (cm)")
    ax.set_ylabel("Predicted length (cm)")
    ax.set_title(title or "Predicted vs true length")
    if hue and hue in d and d[hue].nunique() <= 10:
        ax.legend(frameon=False, fontsize=7, markerscale=1.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def bland_altman_plot(df: pd.DataFrame, path: str | Path, pred: str = "length_cm", true: str = "true_length_cm", title: str = "") -> Path:
    from .stats import bland_altman

    plt = _plt()
    d = df.dropna(subset=[pred, true])
    mean = (d[pred] + d[true]) / 2
    diff = d[pred] - d[true]
    ba = bland_altman(d[pred], d[true])
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.scatter(mean, diff, s=10, alpha=0.6, color=PALETTE[0], linewidths=0)
    for y, ls, lab in ((ba["mean_diff_cm"], "-", f"bias {ba['mean_diff_cm']:+.2f} cm"),
                       (ba["loa_low_cm"], "--", f"-1.96 SD {ba['loa_low_cm']:+.2f}"),
                       (ba["loa_high_cm"], "--", f"+1.96 SD {ba['loa_high_cm']:+.2f}")):
        ax.axhline(y, color="0.25", ls=ls, lw=1)
        ax.text(ax.get_xlim()[1], y, " " + lab, va="center", fontsize=7)
    ax.set_xlabel("Mean of predicted and true length (cm)")
    ax.set_ylabel("Predicted - true (cm)")
    ax.set_title(title or "Bland-Altman agreement")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


def severity_panels(summary: pd.DataFrame, path: str | Path, metric: str = "mape_pct", ci: tuple[str, str] | None = None,
                    ylabel: str = "MAPE (%)", series: str | None = None, ncols: int = 4, title: str = "") -> Path:
    """Small multiples: one panel per perturbation, x = severity level."""
    plt = _plt()
    perts = list(dict.fromkeys(summary["perturbation"]))
    nrows = int(np.ceil(len(perts) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.1 * nrows), sharey=True, squeeze=False)
    for ax, p in zip(axes.ravel(), perts):
        d = summary[summary["perturbation"] == p]
        groups = d.groupby(series) if series else [(None, d)]
        for k, (name, g) in enumerate(groups):
            g = g.sort_values("level")
            ax.plot(g["level"], g[metric], marker="o", ms=3, color=PALETTE[k % len(PALETTE)], label=name)
            if ci and ci[0] in g:
                ax.fill_between(g["level"], g[ci[0]], g[ci[1]], color=PALETTE[k % len(PALETTE)], alpha=0.15, lw=0)
        ax.set_title(p.replace("_", " "), fontsize=8)
        ax.set_xticks(range(5))
    for ax in axes.ravel()[len(perts):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes[-1, :]:
        ax.set_xlabel("severity level")
    if series:
        axes.ravel()[0].legend(frameon=False, fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def length_frequency_plot(true_lengths, pred_lengths, path: str | Path, lmat: float | None = None,
                          lopt: float | None = None, bin_cm: float = 1.0, title: str = "") -> Path:
    plt = _plt()
    t = np.asarray(true_lengths, float)
    p = np.asarray(pred_lengths, float)
    allv = np.r_[t[np.isfinite(t)], p[np.isfinite(p)]]
    edges = np.arange(np.floor(allv.min()), np.ceil(allv.max()) + bin_cm, bin_cm)
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.hist(t, edges, color=PALETTE[0], alpha=0.55, label="measured by hand")
    ax.hist(p, edges, histtype="step", color=PALETTE[5], lw=1.5, label="FishMeasure")
    for v, lab in ((lmat, "Lm"), (lopt, "Lopt")):
        if v:
            ax.axvline(v, color="0.2", ls="--", lw=1)
            ax.text(v, ax.get_ylim()[1] * 0.95, f" {lab}", fontsize=7, va="top")
    ax.set_xlabel("Total length (cm)")
    ax.set_ylabel("Number of fish")
    ax.set_title(title or "Length-frequency")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def sensitivity_plot(tables: dict[str, pd.DataFrame], path: str | Path, title: str = "") -> Path:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.8), sharex=True)
    for k, (sp, t) in enumerate(tables.items()):
        for ax, col, lab in zip(axes, ("d_p_mat", "d_p_opt", "d_p_mega"), ("Pmat", "Popt", "Pmega")):
            ax.plot(t["bias_pct"], t[col], color=PALETTE[k % len(PALETTE)], label=sp)
            ax.set_title(f"Change in {lab} (points)", fontsize=8)
            ax.axhline(0, color="0.5", lw=0.8)
            ax.set_xlabel("Systematic length bias (%)")
    axes[0].legend(frameon=False, fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def effects_plot(coefs: pd.DataFrame, path: str | Path, title: str = "", xlabel: str = "Effect on error (percentage points)") -> Path:
    plt = _plt()
    d = coefs[coefs["term"] != "Intercept"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.0, 0.35 * len(d) + 1.0))
    y = np.arange(len(d))
    ax.errorbar(d["estimate"], y, xerr=[d["estimate"] - d["ci_low"], d["ci_high"] - d["estimate"]], fmt="o",
                color=PALETTE[0], ms=4, capsize=2)
    ax.axvline(0, color="0.4", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(d["term"])
    ax.set_xlabel(xlabel)
    ax.set_title(title or "Effect of photo conditions (95% CI)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def grouped_bars(df: pd.DataFrame, x: str, y: str, hue: str, path: str | Path, ylabel: str = "", title: str = "",
                 err_low: str | None = None, err_high: str | None = None) -> Path:
    plt = _plt()
    xs = list(dict.fromkeys(df[x]))
    hs = list(dict.fromkeys(df[hue]))
    width = 0.8 / max(len(hs), 1)
    fig, ax = plt.subplots(figsize=(max(4.0, 0.9 * len(xs) * max(1, len(hs)) * 0.6), 3.0))
    for k, h in enumerate(hs):
        d = df[df[hue] == h].set_index(x).reindex(xs)
        pos = np.arange(len(xs)) + (k - (len(hs) - 1) / 2) * width
        yerr = None
        if err_low and err_high:
            yerr = [d[y] - d[err_low], d[err_high] - d[y]]
        ax.bar(pos, d[y], width, color=PALETTE[k % len(PALETTE)], label=str(h), yerr=yerr, capsize=2,
               error_kw={"lw": 0.8})
    ax.set_xticks(np.arange(len(xs)))
    ax.set_xticklabels([str(v) for v in xs])
    ax.set_ylabel(ylabel or y)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)
