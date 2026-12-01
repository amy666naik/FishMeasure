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
for run in ("autofish_test_v2", "autofish_test_corrected_v2", "autofish_test_oracle"):
    s = load(R / run / "summary.json")
    if s:
        keep = ("n_gt", "n_tp", "n_fp", "recall", "precision", "species_acc", "mae_cm", "mae_cm_ci", "mape_pct", "mape_pct_ci",
                "bias_cm", "median_ae_cm", "within_1cm_pct", "within_5pct_pct")
        print(f"{run}: " + json.dumps({k: s[k] for k in keep if k in s}, default=float))

p = R / "autofish_test_corrected_v2" / "instances.csv"
if p.exists():
    from fishmeasure.models import species_key

    df = pd.read_csv(p)
    df = df[(df["matched"] == True) & df["true_length_cm"].notna() & df["true_species"].notna()].copy()  # noqa: E712
    df["err"] = df["length_cm"] - df["true_length_cm"]
    df["ok"] = [species_key(a) == species_key(b) for a, b in zip(df["pred_species"], df["true_species"])]
    t = df.groupby("true_species").agg(n=("err", "size"), true_mean_cm=("true_length_cm", "mean"), mae_cm=("err", lambda e: e.abs().mean()),
                                       bias_cm=("err", "mean"), species_acc_pct=("ok", lambda x: 100 * x.mean()))
    t["mape_pct"] = df.assign(ape=100 * df["err"].abs() / df["true_length_cm"]).groupby("true_species")["ape"].mean()
    print("\n## Per species (predicted masks + learned correction)")
    print(t.round(2).to_csv())

rob = R / "robustness_v2" / "robustness_summary.csv"
if rob.exists():
    df = pd.read_csv(rob)
    print("\n## Image-settings experiment: length MAPE % by severity level (0 = original photo)")
    print(df.pivot_table(index="perturbation", columns="level", values="mape_pct").round(2).to_string())
    print("\n## Fish found (recall %) by severity level")
    print(df.pivot_table(index="perturbation", columns="level", values="recall_pct").round(1).to_string())
    if "species_acc_pct" in df:
        print("\n## Species accuracy % by severity level")
        print(df.pivot_table(index="perturbation", columns="level", values="species_acc_pct").round(1).to_string())
    if "mape_naive_pct" in df:
        t = df[df["perturbation"] == "camera_tilt"][["level", "param", "mape_pct", "mape_naive_pct"]].round(2)
        print("\n## Camera tilt: with vs without perspective correction (MAPE %)")
        print(t.to_string(index=False))
    print("\n## robustness_summary.csv")
    print(df.round(3).to_csv(index=False))

ind = R / "indicators_v2" / "INDICATORS.md"
if ind.exists():
    print("\n" + ind.read_text())
sens = R / "indicators_v2" / "indicator_sensitivity.csv"
if sens.exists():
    s = pd.read_csv(sens)
    s = s[s["bias_pct"].round(1).isin([-10.0, -5.0, -2.0, 0.0, 2.0, 5.0, 10.0])]
    print("## Indicator sensitivity to a length bias (true lengths x (1 + bias))")
    print(s[["species", "bias_pct", "p_mat", "p_opt", "p_mega"]].round(3).to_csv(index=False))
