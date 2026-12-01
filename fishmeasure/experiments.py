"""Experiments: synthetic geometry benchmark, image-condition robustness, field pilot analysis."""

from __future__ import annotations

import itertools
import time
import zlib
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import perturb as P
from .calibration import Calibration, MarkerBoard, calibrate_from_board, calibrate_single_marker, scale_from_marker
from .evaluation import GTInstance, evaluate_image
from .instances import InstanceMask
from .measure import measure_mask
from .stats import bootstrap_ci, length_errors, mixed_model


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _ci_str(est, lo, hi, fmt="{:.2f}") -> str:
    if not np.isfinite(lo):
        return fmt.format(est)
    return f"{fmt.format(est)} ({fmt.format(lo)}-{fmt.format(hi)})"


# ============================================================================================
# 1. Synthetic geometry benchmark (no learned models; runs on a laptop CPU)
# ============================================================================================


def run_synthetic_benchmark(out: str | Path, scenes_per_cell: int = 12, fish_per_scene: int = 3, seed: int = 7,
                            tilts: Sequence[float] = (0, 10, 20, 30, 40), board_preset: str = "large",
                            boundary_shifts: Sequence[int] = (-3, -2, -1, 0, 1, 2, 3),
                            perturb_levels: Sequence[int] = (0, 2, 4), quick: bool = False) -> dict:
    """Validate calibration + length geometry against exactly known lengths.

    A. length error by camera tilt x calibration type x length method, straight and bent fish
    B. sensitivity of length to mask boundary errors (dilate/erode ground-truth masks)
    C. marker detection and board-calibration error under degraded image conditions
    """
    from . import viz
    from .synthetic import generate_scene

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    board = MarkerBoard.preset(board_preset)
    t0 = time.time()
    shapes = {"straight": (0.0, 0.0), "bent": (45.0, 110.0)}  # total bend, degrees
    rows, brows, crows = [], [], []
    scene_id = 0
    for tilt, (shape_name, curv) in itertools.product(tilts, shapes.items()):
        for _ in range(scenes_per_cell):
            sc = generate_scene(rng, board, n_fish=fish_per_scene, bend_deg_range=curv, tilt_deg=tilt)
            scene_id += 1
            cal = {
                "true homography": Calibration(sc.H_img_to_plane, kind="true"),
                "marker board (homography)": calibrate_from_board(sc.image, board),
                "single marker (homography)": calibrate_single_marker(sc.image, board.marker_size_cm, board.dictionary),
                "marker scale only (no perspective)": scale_from_marker(sc.image, board.marker_size_cm, board.dictionary),
            }
            H, W = sc.image.shape[:2]
            for k, (poly, L, sh) in enumerate(zip(sc.polygons_px, sc.lengths_cm, sc.shapes)):
                m = InstanceMask.from_polygons([poly], (H, W))
                for cname, c in cal.items():
                    if c is None:
                        rows.append({"scene": scene_id, "fish": k, "tilt_deg": tilt, "shape": shape_name, "calibration": cname,
                                     "true_cm": L, "detected": False})
                        continue
                    r = measure_mask(m.crop, c, "midline", offset=(m.x0, m.y0))
                    rows.append({"scene": scene_id, "fish": k, "tilt_deg": tilt, "shape": shape_name, "calibration": cname,
                                 "true_cm": L, "detected": True, "curvature": abs(sh.curvature), "midline": r.midline_cm,
                                 "feret": r.feret_cm, "minrect": r.minrect_cm, "pca": r.pca_cm, "chosen": r.length_cm})
                # B: boundary errors (board calibration, moderate tilts only)
                if tilt <= 20 and cal["marker board (homography)"] is not None:
                    full = m.to_full().astype(np.uint8)
                    for s in boundary_shifts:
                        if s == 0:
                            mm = full
                        else:
                            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(s) + 1, 2 * abs(s) + 1))
                            mm = cv2.dilate(full, ker) if s > 0 else cv2.erode(full, ker)
                        im2 = InstanceMask.from_full(mm.astype(bool))
                        r = measure_mask(im2.crop, cal["marker board (homography)"], "midline", offset=(im2.x0, im2.y0))
                        px_cm = cal["true homography"].local_px_per_cm(poly.mean(0))
                        brows.append({"scene": scene_id, "fish": k, "shape": shape_name, "shift_px": s, "true_cm": L,
                                      "pred_cm": r.length_cm, "px_per_cm": px_cm})
            # C: degraded photos -> marker detection and calibration error
            if tilt in (0, 30) and shape_name == "straight":
                for pert in ("gaussian_blur", "motion_blur", "underexpose", "overexpose", "sensor_noise", "jpeg",
                             "glare", "downscale"):
                    for lv in perturb_levels:
                        pr = P.apply(pert, sc.image, lv, rng)
                        c = calibrate_from_board(pr.image, board, min_markers=2)  # same rule as the pipeline
                        err = np.nan
                        if c is not None:
                            true_c = Calibration(sc.H_img_to_plane).for_warped_image(pr.G)
                            errs = []
                            for poly in sc.polygons_px:
                                pp = P.transform_parts([poly], pr.G)[0]
                                mm = InstanceMask.from_polygons([pp], pr.image.shape[:2])
                                a = measure_mask(mm.crop, c, offset=(mm.x0, mm.y0)).length_cm
                                b = measure_mask(mm.crop, true_c, offset=(mm.x0, mm.y0)).length_cm
                                errs.append(100 * abs(a - b) / b)
                            err = float(np.mean(errs))
                        n_found = 0 if c is None else c.n_points // 4
                        crows.append({"scene": scene_id, "tilt_deg": tilt, "perturbation": pert, "level": lv,
                                      "detected": c is not None, "markers_found": n_found,
                                      "markers_total": len(board.markers), "calib_length_err_pct": err})
        if quick and scene_id >= 4:
            break
    A = pd.DataFrame(rows)
    B = pd.DataFrame(brows)
    C = pd.DataFrame(crows)
    A.to_csv(out / "geometry_by_fish.csv", index=False)
    B.to_csv(out / "boundary_error.csv", index=False)
    C.to_csv(out / "calibration_under_degradation.csv", index=False)

    # ---------------- summaries -----------------
    Ad = A[A["detected"]].copy()
    for mth in ("midline", "feret", "minrect", "pca"):
        Ad[f"ape_{mth}"] = 100 * (Ad[mth] - Ad["true_cm"]).abs() / Ad["true_cm"]
        Ad[f"pe_{mth}"] = 100 * (Ad[mth] - Ad["true_cm"]) / Ad["true_cm"]
    Ad["cluster"] = Ad["scene"]
    tilt_rows = []
    for (cname, tilt), g in Ad[Ad["shape"] == "straight"].groupby(["calibration", "tilt_deg"]):
        est, lo, hi = bootstrap_ci(g, lambda d: d["ape_midline"].mean(), cluster="cluster", n_boot=1000)
        tilt_rows.append({"calibration": cname, "tilt_deg": tilt, "n_fish": len(g), "mape_pct": est, "ci_low": lo,
                          "ci_high": hi, "bias_pct": g["pe_midline"].mean(), "max_ape_pct": g["ape_midline"].max()})
    T = pd.DataFrame(tilt_rows)
    meth_rows = []
    board_only = Ad[Ad["calibration"] == "marker board (homography)"]
    for shape_name, g in board_only.groupby("shape"):
        for mth in ("midline", "feret", "minrect", "pca"):
            est, lo, hi = bootstrap_ci(g, lambda d, m=mth: d[f"ape_{m}"].mean(), cluster="cluster", n_boot=1000)
            meth_rows.append({"shape": shape_name, "method": mth, "n_fish": len(g), "mape_pct": est, "ci_low": lo,
                              "ci_high": hi, "bias_pct": g[f"pe_{mth}"].mean()})
    M = pd.DataFrame(meth_rows)
    det = A.groupby(["calibration"])["detected"].mean().reset_index()

    Bs = pd.DataFrame()
    if len(B):
        B["err_cm"] = B["pred_cm"] - B["true_cm"]
        B["shift_mm"] = 10 * B["shift_px"] / B["px_per_cm"]
        Bs = B.groupby("shift_px").agg(mean_shift_mm=("shift_mm", "mean"), mean_err_cm=("err_cm", "mean"),
                                       mean_err_pct=("err_cm", lambda e: float(100 * np.mean(e / B.loc[e.index, "true_cm"])))).reset_index()
    Cs = pd.DataFrame()
    if len(C):
        Cs = C.groupby(["perturbation", "level"]).agg(detect_rate_pct=("detected", lambda x: 100 * x.mean()),
                                                      mean_markers_found=("markers_found", "mean"),
                                                      calib_err_pct=("calib_length_err_pct", "mean")).reset_index()
    T.to_csv(out / "summary_tilt.csv", index=False)
    M.to_csv(out / "summary_methods.csv", index=False)
    Bs.to_csv(out / "summary_boundary.csv", index=False)
    Cs.to_csv(out / "summary_degradation.csv", index=False)

    # ---------------- figures -----------------
    plt = viz._plt()
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    order = ["marker scale only (no perspective)", "single marker (homography)", "marker board (homography)", "true homography"]
    colors = [viz.PALETTE[5], viz.PALETTE[1], viz.PALETTE[0], "0.45"]
    for cname, col in zip(order, colors):
        g = T[T["calibration"] == cname].sort_values("tilt_deg")
        if not len(g):
            continue
        ls = "--" if cname == "true homography" else "-"
        ax.plot(g["tilt_deg"], g["mape_pct"], marker="o" if ls == "-" else None, ms=3, color=col, ls=ls,
                label=cname if cname != "true homography" else "true geometry (reference)")
        ax.fill_between(g["tilt_deg"], g["ci_low"], g["ci_high"], color=col, alpha=0.15, lw=0)
    ax.set_xlabel("Camera tilt from vertical (degrees)")
    ax.set_ylabel("Length error, MAPE (%)")
    ax.set_title("Perspective correction matters once the phone is tilted")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_tilt_calibration.png")
    plt.close(fig)
    if len(M):
        viz.grouped_bars(M, "method", "mape_pct", "shape", out / "fig_length_methods.png", ylabel="MAPE (%)",
                         title="Length estimators: straight vs bent fish",
                         err_low="ci_low", err_high="ci_high")
    if len(Bs):
        fig, ax = plt.subplots(figsize=(4.4, 3.0))
        ax.plot(Bs["mean_shift_mm"], Bs["mean_err_cm"], marker="o", color=viz.PALETTE[0])
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xlabel("Mask boundary shift (mm, + = mask too large)")
        ax.set_ylabel("Mean length error (cm)")
        ax.set_title("Segmentation boundary error -> length error")
        fig.tight_layout()
        fig.savefig(out / "fig_boundary_error.png")
        plt.close(fig)
    if len(Cs):
        viz.severity_panels(Cs, out / "fig_marker_detection.png", metric="detect_rate_pct", ylabel="board detected (%)",
                            title="Measuring-board detection in degraded photos")

    # ---------------- report -----------------
    elapsed = time.time() - t0
    straight = T.copy()
    straight["MAPE % (95% CI)"] = [_ci_str(a, b, c) for a, b, c in zip(straight["mape_pct"], straight["ci_low"], straight["ci_high"])]
    piv = straight.pivot(index="calibration", columns="tilt_deg", values="MAPE % (95% CI)")
    piv.columns = [f"tilt {c} deg" for c in piv.columns]
    piv = piv.reset_index()
    Mt = M.copy()
    Mt["MAPE % (95% CI)"] = [_ci_str(a, b, c) for a, b, c in zip(Mt["mape_pct"], Mt["ci_low"], Mt["ci_high"])]
    Mt = Mt[["shape", "method", "n_fish", "MAPE % (95% CI)", "bias_pct"]].rename(columns={"bias_pct": "mean bias %"})
    report = [
        "# Synthetic geometry benchmark",
        "",
        "Generated by `fishmeasure synthetic-benchmark`. Fish-shaped polygons of exactly known total length are laid on",
        f"the `{board.name}` measuring board ({len(board.markers)} ArUco markers) and photographed by a virtual pinhole",
        "camera. Ground-truth masks are used, so these numbers isolate the calibration and length geometry from",
        "segmentation errors. Intervals are 95% cluster-bootstrap CIs (photos as clusters).",
        "",
        f"Fish measured: {Ad[['scene', 'fish']].drop_duplicates().shape[0]} across {A['scene'].nunique()} photos; "
        f"runtime {elapsed / 60:.1f} min on CPU.",
        "",
        "## A. Calibration type vs camera tilt (straight fish, midline length)",
        "",
        _md_table(piv),
        "",
        "## B. Length estimators (board calibration, all tilts)",
        "",
        _md_table(Mt),
        "",
    ]
    if len(Bs):
        report += ["## C. Mask boundary error -> length error (board calibration, tilt <= 20 deg)", "",
                   _md_table(Bs.rename(columns={"shift_px": "boundary shift (px)"})), ""]
    if len(Cs):
        report += ["## D. Board detection under degraded photos (tilt 0 and 30 deg)", "",
                   _md_table(Cs), ""]
    (out / "RESULTS.md").write_text("\n".join(report))
    return {"n_fish": int(Ad[["scene", "fish"]].drop_duplicates().shape[0]), "minutes": elapsed / 60,
            "tilt": T, "methods": M, "boundary": Bs, "degradation": Cs, "detection": det}


# ============================================================================================
# 2. Image-condition robustness on a real test split (needs trained models)
# ============================================================================================


def _transform_gt(gt: list[GTInstance], G: np.ndarray, shape: tuple[int, int]) -> list[GTInstance]:
    if np.allclose(G, np.eye(3)):
        return gt
    out = []
    for g in gt:
        parts = P.transform_parts(g.mask.polygons(min_area=1.0), G)
        m = InstanceMask.from_polygons(parts, shape)
        if g.box_only and not m.empty:
            m = InstanceMask.from_box(m.bbox, shape)
        out.append(GTInstance(m, g.species, g.length_cm, g.fish_id, g.box_only, g.extra))
    return out


def run_robustness(images: Iterable, pipeline, calibration_for: Callable, out: str | Path,
                   perturbations: Sequence[str] = tuple(P.PERTURBATIONS), levels: Sequence[int] = P.LEVELS,
                   seed: int = 42, iou_thr: float = 0.5, max_images: int | None = 60) -> pd.DataFrame:
    """Re-run the full pipeline on perturbed copies of each test photo.

    ``images`` yields :class:`ManifestImage`; ``calibration_for(image_record)`` returns the true
    calibration of the unperturbed photo. For geometric perturbations the calibration is
    transformed exactly (as if a measuring board were in the photo), and every matched fish is
    also re-measured with the *untransformed* calibration (``length_cm__naive``) to show what
    happens without perspective correction.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    images = list(images)
    total = min(len(images), max_images) if max_images else len(images)
    t0 = time.time()
    for n, rec in enumerate(images):
        if max_images and n >= max_images:
            break
        img = rec.load()
        gt = rec.gt_instances()
        calib = calibration_for(rec)
        base_cal = calib if (calib is None or calib.K is None) else Calibration(calib.H, calib.kind)
        original = None  # level 0 is the untouched photo: run it once and reuse it for every condition
        for pert in perturbations:
            for lv in levels:
                if lv == 0:
                    if original is None:
                        meta0 = {"image_id": rec.id, "dataset": rec.dataset, "group": rec.group}
                        original = evaluate_image(pipeline, img, gt, calib, meta0, iou_thr)
                    param0 = P.apply(pert, img[:2, :2], 0, np.random.default_rng(0)).param
                    rows.extend({**r, "perturbation": pert, "level": 0, "param": param0} for r in original)
                    continue
                rng = np.random.default_rng([seed, n, lv, zlib.crc32(pert.encode())])
                boxes = [g.mask.bbox for g in gt] if pert == "occlusion" else None
                pr = P.apply(pert, img, lv, rng, boxes=boxes)
                shape = pr.image.shape[:2]
                gtt = _transform_gt(gt, pr.G, shape)
                if pert in P.GEOMETRIC and lv > 0 and base_cal is not None:
                    cal = base_cal.for_warped_image(pr.G)
                    extra = {"naive": base_cal} if pert == "camera_tilt" else None
                else:
                    cal, extra = calib, None
                meta = {"image_id": rec.id, "dataset": rec.dataset, "group": rec.group, "perturbation": pert,
                        "level": lv, "param": pr.param}
                rows.extend(evaluate_image(pipeline, pr.image, gtt, cal, meta, iou_thr, extra, occluders=pr.occluders))
        print(f"robustness: photo {n + 1}/{total} done ({time.time() - t0:.0f} s)", flush=True)
        if (n + 1) % 10 == 0:
            pd.DataFrame(rows).to_csv(out / "robustness_rows.partial.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / "robustness_rows.csv", index=False)
    summarise_robustness(df, out)
    return df


def summarise_robustness(df: pd.DataFrame, out: str | Path, n_boot: int = 500) -> pd.DataFrame:
    from . import viz
    from .models import species_key

    out = Path(out)
    gt_rows = df[df["gt_index"].notna()].copy()
    gt_rows["tp"] = gt_rows["matched"].astype(bool)
    recs = []
    for (pert, lv), g in gt_rows.groupby(["perturbation", "level"]):
        m = g[g["tp"] & g["true_length_cm"].notna()].copy()
        m["ape"] = 100 * (m["length_cm"] - m["true_length_cm"]).abs() / m["true_length_cm"]
        rec = {"perturbation": pert, "level": lv, "param": g["param"].iloc[0], "n_gt": len(g),
               "recall_pct": 100 * g["tp"].mean()}
        if len(m):
            est, lo, hi = bootstrap_ci(m, lambda d: d["ape"].mean(), cluster="image_id", n_boot=n_boot)
            rec.update({"mape_pct": est, "mape_ci_low": lo, "mape_ci_high": hi,
                        "bias_pct": float(100 * np.mean((m["length_cm"] - m["true_length_cm"]) / m["true_length_cm"]))})
            if "length_cm__naive" in m and m["length_cm__naive"].notna().any():
                rec["mape_naive_pct"] = float(100 * np.mean(np.abs(m["length_cm__naive"] - m["true_length_cm"]) / m["true_length_cm"]))
        s = g[g["tp"] & g["true_species"].notna()]
        if len(s):
            rec["species_acc_pct"] = 100 * float(np.mean([species_key(a) == species_key(b)
                                                          for a, b in zip(s["pred_species"], s["true_species"])]))
        recs.append(rec)
    S = pd.DataFrame(recs)
    S.to_csv(out / "robustness_summary.csv", index=False)
    if "mape_pct" in S:
        viz.severity_panels(S, out / "fig_robustness_length.png", metric="mape_pct", ci=("mape_ci_low", "mape_ci_high"),
                            ylabel="length MAPE (%)", title="Length error vs photo condition")
    viz.severity_panels(S, out / "fig_robustness_recall.png", metric="recall_pct", ylabel="fish found (%)",
                        title="Detection recall vs photo condition")
    if "species_acc_pct" in S:
        viz.severity_panels(S, out / "fig_robustness_species.png", metric="species_acc_pct", ylabel="species accuracy (%)",
                            title="Species accuracy vs photo condition")
    return S


# ============================================================================================
# 3. Field pilot: design sheet and analysis
# ============================================================================================

DEFAULT_FIELD_FACTORS = {
    "angle_deg": [0, 20, 40],
    "height_cm": [50, 100],
    "lighting": ["shade", "direct_sun"],
    "background": ["board", "deck"],
}


def make_field_design(n_fish: int, factors: dict[str, list] | None = None, replicates: int = 1, seed: int = 42,
                      fraction: float = 1.0) -> pd.DataFrame:
    """Randomised photo schedule: every fish photographed under each factor combination.

    ``fraction`` < 1 keeps a random balanced subset of combinations per fish (a cheaper pilot).
    The board/marker is always in frame; the ``marker`` column lets you also record photos
    without it.
    """
    factors = factors or DEFAULT_FIELD_FACTORS
    names = list(factors)
    combos = list(itertools.product(*factors.values()))
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(1, n_fish + 1):
        sel = combos
        if fraction < 1.0:
            k = max(1, int(round(fraction * len(combos))))
            sel = [combos[i] for i in rng.choice(len(combos), k, replace=False)]
        for rep in range(replicates):
            for c in sel:
                rows.append({"fish_id": f"F{f:03d}", **dict(zip(names, c)), "replicate": rep + 1})
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "shot", np.arange(1, len(df) + 1))
    for col in ("image", "species", "true_tl_cm", "marker", "device", "notes"):
        df[col] = ""
    df["marker"] = "yes"
    return df


def analyze_field(measurements: pd.DataFrame, sheet: pd.DataFrame, out: str | Path,
                  factors: Sequence[str] = ("angle_deg", "height_cm", "lighting", "background", "marker"),
                  reference: dict[str, str] | None = None) -> dict:
    """Join predictions (one fish per photo) to the field sheet and model the effect of conditions."""
    from . import viz

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m = measurements.copy()
    m["image"] = m["image"].map(lambda s: Path(str(s)).name)
    s = sheet.copy()
    s["image"] = s["image"].map(lambda v: Path(str(v)).name)
    # the largest confident fish in each photo is the measured fish
    if "area_cm2" in m:
        m = m.sort_values(["image", "area_cm2"], ascending=[True, False]).drop_duplicates("image")
    d = s.merge(m, on="image", how="left", suffixes=("", "_pred"))
    d["found"] = d["length_cm"].notna()
    d["err_cm"] = d["length_cm"] - d["true_tl_cm"]
    d["ape_pct"] = 100 * d["err_cm"].abs() / d["true_tl_cm"]
    d["pe_pct"] = 100 * d["err_cm"] / d["true_tl_cm"]
    d.to_csv(out / "field_joined.csv", index=False)
    present = [f for f in factors if f in d and d[f].nunique(dropna=True) > 1]
    ok = d[d["found"] & d["true_tl_cm"].notna()]
    coefs = pd.DataFrame()
    if len(ok) >= 10 and present:
        coefs = mixed_model(ok, "ape_pct", present, "fish_id", reference=reference)
        coefs.to_csv(out / "condition_effects.csv", index=False)
        viz.effects_plot(coefs, out / "fig_condition_effects.png", title="Effect of photo conditions on length error")
    per_level = []
    for f in present:
        for lv, g in ok.groupby(f):
            est, lo, hi = bootstrap_ci(g, lambda x: x["ape_pct"].mean(), cluster="fish_id", n_boot=1000)
            per_level.append({"factor": f, "level": lv, "n_photos": len(g), "mape_pct": est, "ci_low": lo, "ci_high": hi,
                              "bias_pct": g["pe_pct"].mean()})
    L = pd.DataFrame(per_level)
    L.to_csv(out / "error_by_condition.csv", index=False)
    overall = length_errors(ok["length_cm"], ok["true_tl_cm"])
    if len(ok) > 2:
        viz.bland_altman_plot(ok.rename(columns={"true_tl_cm": "true_length_cm"}), out / "fig_field_bland_altman.png",
                              title="Field pilot: agreement with hand measurements")
    report = ["# Field pilot analysis", "", f"Photos: {len(d)}; fish found in {int(d['found'].sum())}; fish: {d['fish_id'].nunique()}", "",
              "## Overall", "", _md_table(pd.DataFrame([overall])), ""]
    if len(L):
        report += ["## Error by condition (95% CI, fish as clusters)", "", _md_table(L), ""]
    if len(coefs):
        report += [f"## Condition effects ({coefs['method'].iloc[0]})", "",
                   "Outcome: absolute percentage error of length. Estimates are differences from the reference level.", "",
                   _md_table(coefs.drop(columns=["method"])), ""]
    (out / "FIELD_RESULTS.md").write_text("\n".join(report))
    return {"overall": overall, "by_condition": L, "effects": coefs}
