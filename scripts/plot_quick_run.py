"""Figures for the README from the saved quick-run numbers in reports/autofish_quick_run/.

    python scripts/plot_quick_run.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

D = Path(__file__).resolve().parents[1] / "reports" / "autofish_quick_run"
BLUE, ORANGE = "#0072B2", "#E69F00"  # the project palette (fishmeasure.viz.PALETTE), colour-blind safe
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 160, "font.size": 9, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "text.color": INK})

PANELS = [  # (condition, title, what level 4 means)
    ("motion_blur", "Motion blur", "streak up to 41 px / 1000 px"),
    ("gaussian_blur", "Out of focus", "blur sigma up to 8 px / 1000 px"),
    ("sensor_noise", "Sensor noise", "noise sd up to 35 grey levels"),
    ("occlusion", "Hand over one end", "up to 30% of the fish hidden"),
    ("camera_tilt", "Camera tilt (perspective-corrected)", "up to 40 degrees"),
    ("glare", "Glare", "up to 6 specular spots"),
    ("underexpose", "Underexposed", "down to 0.1x the light"),
    ("overexpose", "Overexposed", "up to 5x the light"),
    ("downscale", "Lower resolution", "down to 0.2x width and height"),
]


def conditions_figure(r: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(7.6, 6.4), sharex=True, sharey=True)
    base = r[r["level"] == 0]["mape_pct"].median()
    for ax, (name, title, note) in zip(axes.ravel(), PANELS):
        d = r[r["perturbation"] == name].sort_values("level")
        ax.axhline(base, color="#999999", lw=1, ls=(0, (3, 3)), zorder=1)
        ax.plot(d["level"], d["mape_pct"], color=BLUE, lw=2, marker="o", ms=4.5, zorder=3,
                markeredgecolor="white", markeredgewidth=0.8)
        for _, row in d[d["recall_pct"] < 95].iterrows():
            ax.annotate(f"{row['recall_pct']:g}% found", (row["level"], row["mape_pct"]), xytext=(-4, 7),
                        textcoords="offset points", ha="right", fontsize=7.5, color=INK2)
        ax.set_title(f"{title}\n", fontsize=9, color=INK, loc="left", pad=2)
        ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
        ax.set_xticks(range(5))
        ax.set_ylim(0, 27)
    axes[0, 0].annotate("original photo", (0.1, base), xytext=(0, -11), textcoords="offset points", fontsize=7.5,
                        color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("length error (MAPE %)")
    for ax in axes[-1, :]:
        ax.set_xlabel("severity level")
    fig.suptitle("Real AutoFish photos, degraded on purpose: length error by severity", fontsize=10, x=0.02, ha="left")
    fig.text(0.02, 0.005, "120 fish in 10 held-out photos, full pipeline with learned correction. "
             "Grey labels: share of fish still found, where below 95%.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def tilt_figure(r: pd.DataFrame, out: Path) -> None:
    d = r[r["perturbation"] == "camera_tilt"].sort_values("param")
    naive = d["mape_naive_pct"].fillna(d["mape_pct"])  # at 0 degrees both calibrations are the same
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.plot(d["param"], naive, color=ORANGE, lw=2, ls=(0, (5, 2)), marker="s", ms=4.5, markeredgecolor="white",
            markeredgewidth=0.8, label="fixed px/cm scale (no correction)")
    ax.plot(d["param"], d["mape_pct"], color=BLUE, lw=2, marker="o", ms=4.5, markeredgecolor="white",
            markeredgewidth=0.8, label="perspective-corrected, as a measuring board allows")
    x_end = d["param"].iloc[-1]
    ax.annotate(f"fixed scale: {naive.iloc[-1]:.1f}%", (x_end, naive.iloc[-1]), xytext=(-6, 0),
                textcoords="offset points", ha="right", va="center", fontsize=8, color=INK)
    ax.annotate(f"corrected: {d['mape_pct'].iloc[-1]:.1f}%", (x_end, d["mape_pct"].iloc[-1]), xytext=(0, 9),
                textcoords="offset points", ha="right", fontsize=8, color=INK)
    ax.set_xticks(d["param"])
    ax.set_xticklabels([f"{v:g}°" for v in d["param"]])
    ax.set_xlabel("camera tilt from vertical")
    ax.set_ylabel("length error (MAPE %)")
    ax.set_ylim(0, 30)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.set_title("Camera tilt on real AutoFish photos (120 fish)", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    r = pd.read_csv(D / "robustness_summary.csv")
    conditions_figure(r, D / "fig_real_conditions.png")
    tilt_figure(r, D / "fig_real_tilt.png")
    print("wrote", D / "fig_real_conditions.png", "and", D / "fig_real_tilt.png")
