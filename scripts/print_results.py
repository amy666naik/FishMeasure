"""Print the headline numbers of a run as compact markdown (used at the end of quick_run.sh)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

R = Path("reports")


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return f"{v[0]:.{nd}f}-{v[1]:.{nd}f}"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def by_subset(run: str) -> dict:
    p = R / run / "instances.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    df = df[(df["matched"] == True) & df["true_length_cm"].notna()]  # noqa: E712
    out = {}
    for name, g in [("separated (Set1/Set2)", df[df["subset"].isin(["Set1", "Set2"])]), ("touching (All)", df[df["subset"] == "All"])]:
        if len(g):
            e = (g["length_cm"] - g["true_length_cm"]).abs()
            out[name] = (e.mean(), 100 * (e / g["true_length_cm"]).mean(), len(g))
    return out


print("\n## Segmentation (AutoFish test groups 10, 14, 20, 21, 22)")
seg = load(R / "autofish_seg_test.json")
if seg:
    print(f"mask mAP50-95 {100 * seg['mask_mAP50_95']:.1f} | mask mAP50 {100 * seg['mask_mAP50']:.1f} | "
          f"box mAP50-95 {100 * seg['box_mAP50_95']:.1f}")
cls = load(R / "autofish_cls_test.json")
if cls:
    print(f"species classifier on test crops: top-1 {100 * cls['top1']:.1f}%")

print("\n## Length (MAE cm / MAPE %, n fish)")
print("| run | all: MAE (95% CI) | all: MAPE | separated | touching | recall | species acc |")
print("|---|---|---|---|---|---|---|")
for run, label in (("autofish_test_oracle", "ground-truth masks (geometry only)"), ("autofish_test_v2", "predicted masks"),
                   ("autofish_test_corrected_v2", "predicted masks + learned correction")):
    s = load(R / run / "summary.json")
    if not s:
        continue
    sub = by_subset(run)
    cells = [f"{sub[k][0]:.2f} / {sub[k][1]:.2f}% (n={sub[k][2]})" if k in sub else "-"
             for k in ("separated (Set1/Set2)", "touching (All)")]
    print(f"| {label} | {fmt(s.get('mae_cm'))} ({fmt(s.get('mae_cm_ci'))}) | {fmt(s.get('mape_pct'))} | {cells[0]} | {cells[1]} | "
          f"{fmt(s.get('recall'))} | {fmt(s.get('species_acc'))} |")
corr = load(Path("models/length_corrector.json"))
if corr:
    print(f"\nlearned correction (validation groups): MAE {fmt(corr.get('val_mae_raw_cm'))} -> {fmt(corr.get('val_mae_corrected_cm'))} cm, "
          f"used: {corr.get('use_corrector')}")

rob = R / "robustness_v2" / "robustness_summary.csv"
if rob.exists():
    df = pd.read_csv(rob)
    print("\n## Image-settings experiment: length MAPE % by severity level (0 = original photo)")
    print(df.pivot_table(index="perturbation", columns="level", values="mape_pct").round(2).to_string())
    print("\n## Fish found (recall %) by severity level")
    print(df.pivot_table(index="perturbation", columns="level", values="recall_pct").round(1).to_string())
    if "mape_naive_pct" in df:
        t = df[df["perturbation"] == "camera_tilt"][["level", "param", "mape_pct", "mape_naive_pct"]].round(2)
        print("\n## Camera tilt: with vs without perspective correction (MAPE %)")
        print(t.to_string(index=False))

ind = R / "indicators_v2" / "INDICATORS.md"
if ind.exists():
    print("\n" + ind.read_text())
