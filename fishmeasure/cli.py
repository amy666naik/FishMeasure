"""Command-line interface: ``fishmeasure --help``."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import click
import numpy as np
import pandas as pd
import yaml


def _echo_json(d) -> None:
    click.echo(json.dumps(d, indent=2, default=str))


@click.group()
@click.version_option(package_name="fishmeasure")
def main():
    """FishMeasure: species ID and length measurement of fish from catch photos."""


# =============================================================================== data ======


@main.command()
@click.argument("path", type=click.Path(exists=True))
def inspect(path):
    """Print the schema of an annotation JSON/CSV (run this before converting a dataset)."""
    from .data.converters import inspect_file

    click.echo(inspect_file(path))


@main.group()
def convert():
    """Convert a dataset to the FishMeasure manifest (COCO + lengths, species, groups, splits)."""


@convert.command("autofish")
@click.option("--root", required=True, type=click.Path(exists=True), help="Folder with annotations.json and group_XX/")
@click.option("--out", required=True, type=click.Path())
@click.option("--species", "species_yaml", default="configs/species.yaml", show_default=True)
@click.option("--length-key", default=None, help="Force the annotation field holding the length")
@click.option("--fish-id-key", default=None)
@click.option("--calib", "calibration_json", default=None, help="JSON {group_XX: calibration} from `fishmeasure calibrate`")
def convert_autofish_cmd(root, out, species_yaml, length_key, fish_id_key, calibration_json):
    from .data.converters import convert_autofish

    _echo_json(convert_autofish(root, out, species_yaml=species_yaml if Path(species_yaml).exists() else None,
                                length_key=length_key, fish_id_key=fish_id_key, calibration_json=calibration_json))


@convert.command("deepfish")
@click.option("--root", required=True, type=click.Path(exists=True))
@click.option("--out", required=True, type=click.Path())
@click.option("--coco", default="coco_format_fish_data.json", show_default=True)
@click.option("--size-csv", default="size_estimation_homography_DeepFish.csv", show_default=True)
@click.option("--species", "species_yaml", default="configs/species.yaml", show_default=True)
@click.option("--size-image-col", default=None)
@click.option("--size-id-col", default=None)
@click.option("--size-value-col", default=None)
def convert_deepfish_cmd(root, out, coco, size_csv, species_yaml, size_image_col, size_id_col, size_value_col):
    from .data.converters import convert_deepfish

    _echo_json(convert_deepfish(root, out, coco, size_csv, species_yaml if Path(species_yaml).exists() else None,
                                size_image_col=size_image_col, size_id_col=size_id_col, size_value_col=size_value_col))


@convert.command("largescale")
@click.option("--root", required=True, type=click.Path(exists=True))
@click.option("--out", required=True, type=click.Path())
@click.option("--species", "species_yaml", default="configs/species.yaml", show_default=True)
@click.option("--per-class-limit", type=int, default=None, help="Subsample each class (balances the joint training set)")
def convert_largescale_cmd(root, out, species_yaml, per_class_limit):
    from .data.converters import convert_largescale

    _echo_json(convert_largescale(root, out, species_yaml if Path(species_yaml).exists() else None,
                                  per_class_limit=per_class_limit))


@convert.command("fishnet")
@click.option("--root", required=True, type=click.Path(exists=True))
@click.option("--out", required=True, type=click.Path())
@click.option("--labels-csv", required=True, help="CSV inside the labels zip, relative to --root")
@click.option("--images-dir", default=".", show_default=True)
@click.option("--max-images", type=int, default=2000, show_default=True)
@click.option("--image-col", default=None)
@click.option("--label-col", default=None)
def convert_fishnet_cmd(root, out, labels_csv, images_dir, max_images, image_col, label_col):
    from .data.converters import convert_fishnet

    _echo_json(convert_fishnet(root, out, labels_csv, images_dir, image_col=image_col, label_col=label_col,
                               max_images=max_images))


@convert.command("field")
@click.option("--images", "images_dir", required=True, type=click.Path(exists=True))
@click.option("--sheet", required=True, type=click.Path(exists=True))
@click.option("--out", required=True, type=click.Path())
def convert_field_cmd(images_dir, sheet, out):
    from .data.converters import convert_field

    _echo_json(convert_field(images_dir, sheet, out))


@main.command()
@click.argument("manifests", nargs=-1, type=click.Path(exists=True))
def summary(manifests):
    """Counts per split, groups and species for one or more manifests."""
    from .data.manifest import Manifest

    for p in manifests:
        m = Manifest.load(p)
        s = m.summary()
        s["top_species"] = dict(list(m.species_counts().items())[:15])
        _echo_json(s)


@main.command("export-yolo")
@click.option("--manifest", "manifests", multiple=True, required=True, type=click.Path(exists=True))
@click.option("--out", required=True, type=click.Path())
@click.option("--species/--agnostic", default=False, show_default=True, help="One class per species (ablation) or class-agnostic")
@click.option("--max-side", type=int, default=1600, show_default=True)
@click.option("--eval-dataset", default=None, help="Keep only this dataset in val/test (e.g. autofish)")
def export_yolo(manifests, out, species, max_side, eval_dataset):
    """Write an Ultralytics segmentation dataset (images, labels, data.yaml)."""
    from .data.export import export_yolo_seg
    from .data.manifest import Manifest

    restrict = {"val": [eval_dataset], "test": [eval_dataset]} if eval_dataset else None
    p = export_yolo_seg([Manifest.load(m) for m in manifests], out, species=species, max_side=max_side,
                        datasets_for_split=restrict)
    click.echo(f"wrote {p}")


@main.command("export-crops")
@click.option("--manifest", "manifests", multiple=True, required=True, type=click.Path(exists=True))
@click.option("--out", required=True, type=click.Path())
@click.option("--min-count", type=int, default=20, show_default=True)
@click.option("--max-per-species", type=int, default=3000, show_default=True)
def export_crops_cmd(manifests, out, min_count, max_per_species):
    """Write species crops (split/species/*.jpg) for the classifier."""
    from .data.export import export_crops
    from .data.manifest import Manifest

    s = export_crops([Manifest.load(m) for m in manifests], out, min_count=min_count, max_per_species_split=max_per_species)
    click.echo(f"{len(s['species'])} species written to {out}")


# ======================================================================== calibration ======


@main.command()
@click.option("--images", required=True, help="Glob of checkerboard photos, e.g. 'camera_calibration/group_01/*.png'")
@click.option("--square-cm", type=float, required=True)
@click.option("--pattern", default="auto", show_default=True, help="Inner corners 'cols,rows' or 'auto'")
@click.option("--out", required=True, type=click.Path())
def calibrate(images, square_cm, pattern, out):
    """Camera intrinsics + plane homography from checkerboard photos."""
    import cv2

    from .calibration import calibrate_camera_checkerboard

    files = sorted(glob.glob(images, recursive=True))
    if not files:
        raise click.ClickException(f"No files match {images}")
    pat = None if pattern == "auto" else tuple(int(v) for v in pattern.split(","))
    calib, info = calibrate_camera_checkerboard((cv2.imread(f) for f in files), pat, square_cm)
    calib.save(out)
    _echo_json({**info, "rms_cm": calib.rms_cm, "px_per_cm_center": calib.local_px_per_cm()})


@main.command("fit-scale")
@click.option("--manifest", required=True, type=click.Path(exists=True))
@click.option("--split", default="train", show_default=True)
@click.option("--subset", default="Set1,Set2", show_default=True, help="AutoFish subsets without overlap; '' for all")
@click.option("--out", required=True, type=click.Path())
@click.option("--limit", type=int, default=None)
def fit_scale_cmd(manifest, split, subset, out, limit):
    """Fit a fixed px-per-cm for a fixed-camera dataset from TRAINING lengths only."""
    from .calibration import Calibration, fit_scale
    from .data.manifest import Manifest
    from .measure import measure_mask

    m = Manifest.load(manifest)
    subsets = {s for s in subset.split(",") if s}
    recs = list(m.images(split))[:limit]
    if subsets and not any(r.conditions.get("subset") in subsets for r in recs):
        click.echo(f"no images labelled {sorted(subsets)}; using all {split} images", err=True)
        subsets = set()
    px, cm = [], []
    for im in recs:
        if subsets and im.conditions.get("subset") not in subsets:
            continue
        for g in im.gt_instances():
            if g.length_cm is None or g.mask.empty:
                continue
            r = measure_mask(g.mask.crop, Calibration.identity(), "midline", res=1.0, offset=(g.mask.x0, g.mask.y0))
            if r.fragmented:
                continue
            px.append(r.length_cm)
            cm.append(g.length_cm)
    s, info = fit_scale(px, cm)
    Calibration.from_scale(s, source=f"fit on {info['n']} {m.name} {split} fish").save(out)
    _echo_json(info)


@main.command("make-board")
@click.option("--preset", default="a3", show_default=True, type=click.Choice(["a4", "a3", "large", "xl"]))
@click.option("--out", default="board.pdf", show_default=True)
def make_board(preset, out):
    """Printable ArUco measuring board (PDF at true size) plus its YAML definition."""
    from .calibration import MarkerBoard, make_board_pdf

    b = MarkerBoard.preset(preset)
    make_board_pdf(b, out)
    b.save_yaml(Path(out).with_suffix(".yaml"))
    click.echo(f"wrote {out} and {Path(out).with_suffix('.yaml')} - print at 100% scale and check the 10 cm bar")


# =========================================================================== training ======


@main.command("train-seg")
@click.option("--data", required=True, type=click.Path(exists=True))
@click.option("--model", default="yolo11s-seg.pt", show_default=True)
@click.option("--epochs", type=int, default=None)
@click.option("--imgsz", type=int, default=None)
@click.option("--batch", type=int, default=None)
@click.option("--device", default=None)
@click.option("--save-to", default="models/fish_seg.pt", show_default=True)
def train_seg(data, model, epochs, imgsz, batch, device, save_to):
    """Train the class-agnostic fish segmenter."""
    from .train import train_segmenter

    click.echo(train_segmenter(data, model, save_to=save_to, device=device, epochs=epochs, imgsz=imgsz, batch=batch))


@main.command("train-cls")
@click.option("--data", required=True, type=click.Path(exists=True), help="Crops folder from export-crops")
@click.option("--model", default="yolo11s-cls.pt", show_default=True)
@click.option("--epochs", type=int, default=None)
@click.option("--imgsz", type=int, default=None)
@click.option("--batch", type=int, default=None)
@click.option("--device", default=None)
@click.option("--save-to", default="models/species_cls.pt", show_default=True)
def train_cls(data, model, epochs, imgsz, batch, device, save_to):
    """Train the species classifier on canonical crops."""
    from .train import train_classifier

    click.echo(train_classifier(data, model, save_to=save_to, device=device, epochs=epochs, imgsz=imgsz, batch=batch))


@main.command("val-seg")
@click.option("--weights", required=True)
@click.option("--data", required=True)
@click.option("--split", default="test", show_default=True)
@click.option("--imgsz", type=int, default=1024, show_default=True)
@click.option("--out", default=None)
def val_seg(weights, data, split, imgsz, out):
    """Mask and box mAP on a split (Ultralytics metrics)."""
    from .train import validate_segmenter

    _echo_json(validate_segmenter(weights, data, split, imgsz, out))


@main.command("val-cls")
@click.option("--weights", required=True)
@click.option("--data", required=True, help="Crops folder from export-crops")
@click.option("--split", default="test", show_default=True)
@click.option("--imgsz", type=int, default=224, show_default=True)
@click.option("--out", default=None)
def val_cls(weights, data, split, imgsz, out):
    """Top-1 / top-5 species accuracy of the classifier on crops of a split."""
    from .train import validate_classifier

    _echo_json(validate_classifier(weights, data, split, imgsz, out))


# ========================================================================= evaluation ======


def _build_pipeline(seg, cls, cls_names, oracle_masks, oracle_species, corrector, species_config, imgsz, conf, method="midline"):
    from .fisheries import load_species_params
    from .length_model import LengthCorrector
    from .models import OracleClassifier, OracleSegmenter, YoloClassifier, YoloSegmenter
    from .pipeline import FishMeasurePipeline

    segmenter = OracleSegmenter() if oracle_masks else YoloSegmenter(seg, imgsz=imgsz, conf=conf)
    names = None
    if cls_names and Path(cls_names).exists():
        names = yaml.safe_load(Path(cls_names).read_text()).get("species")
    classifier = OracleClassifier() if oracle_species else (YoloClassifier(cls, species_names=names) if cls else None)
    corr = LengthCorrector.load(corrector) if corrector else None
    params = load_species_params(species_config) if species_config and Path(species_config).exists() else {}
    return FishMeasurePipeline(segmenter, classifier, method=method, corrector=corr, species_params=params)


def spread_sample(recs: list, k: int, seed: int = 0) -> list:
    """Pick ``k`` photos round-robin across groups (shuffled within each group).

    The manifest lists photos group by group, so "the first k" would all come from one group;
    this keeps a small sample representative of every held-out group.
    """
    rng = np.random.default_rng(seed)
    groups: dict[str, list] = {}
    for r in recs:
        groups.setdefault(str(r.group), []).append(r)
    queues = [[g[i] for i in rng.permutation(len(g))] for _, g in sorted(groups.items())]
    picked: list = []
    while len(picked) < k and any(queues):
        for q in queues:
            if q and len(picked) < k:
                picked.append(q.pop(0))
    return picked


def _calibration_resolver(calib_path, board_spec):
    from .calibration import Calibration, MarkerBoard, calibrate_from_board

    by_group, fixed = {}, None
    if calib_path:
        d = json.loads(Path(calib_path).read_text())
        if "H" in d or "px_per_cm" in d:
            fixed = Calibration.from_dict(d)
        else:
            by_group = {k: Calibration.from_dict(v) for k, v in d.items()}
    board = MarkerBoard.load(board_spec) if board_spec else None

    def resolve(rec, image=None):
        if rec.calibration:
            return Calibration.from_dict(rec.calibration)
        if rec.group in by_group:
            return by_group[rec.group]
        if fixed is not None:
            return fixed
        if board is not None:
            return calibrate_from_board(image if image is not None else rec.load(), board)
        return None

    return resolve


_model_opts = [
    click.option("--seg", default="models/fish_seg.pt", show_default=True, help="Segmenter weights"),
    click.option("--cls", default="models/species_cls.pt", show_default=True, help="Classifier weights ('' to skip)"),
    click.option("--cls-names", default="data/crops/crops_summary.yaml", show_default=True),
    click.option("--oracle-masks", is_flag=True, help="Use ground-truth masks (isolates the geometry)"),
    click.option("--oracle-species", is_flag=True, help="Use ground-truth species"),
    click.option("--corrector", default=None, help="Length corrector from fit-corrector"),
    click.option("--species-config", default="configs/species.yaml", show_default=True),
    click.option("--calib", default=None, help="Calibration JSON (fixed or per group)"),
    click.option("--board", default=None, help="Board YAML/preset to detect in each photo"),
    click.option("--imgsz", type=int, default=1024, show_default=True),
    click.option("--conf", type=float, default=0.25, show_default=True),
]


def model_options(f):
    for opt in reversed(_model_opts):
        f = opt(f)
    return f


@main.command()
@click.option("--manifest", required=True, type=click.Path(exists=True))
@click.option("--split", default="test", show_default=True)
@click.option("--out", required=True, type=click.Path())
@click.option("--limit", type=int, default=None)
@click.option("--subset", default=None, help="AutoFish: restrict to Set1/Set2/All (comma list)")
@model_options
def evaluate(manifest, split, out, limit, subset, seg, cls, cls_names, oracle_masks, oracle_species, corrector,
             species_config, calib, board, imgsz, conf):
    """Detection, species and length metrics on a split, with bootstrap CIs and figures."""
    from . import viz
    from .data.manifest import Manifest
    from .evaluation import evaluate_image, summarise
    from .experiments import _md_table
    from .stats import bland_altman, bootstrap_ci

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m = Manifest.load(manifest)
    pipe = _build_pipeline(seg, cls or None, cls_names, oracle_masks, oracle_species, corrector, species_config, imgsz, conf)
    resolve = _calibration_resolver(calib, board)
    subsets = set(subset.split(",")) if subset else None
    rows = []
    with click.progressbar(list(m.images(split))[:limit], label=f"Evaluating {m.name}/{split}") as bar:
        for rec in bar:
            if subsets and rec.conditions.get("subset") not in subsets:
                continue
            img = rec.load()
            meta = {"image_id": rec.id, "file": str(rec.file_name), "group": rec.group,
                    "subset": rec.conditions.get("subset")}
            rows.extend(evaluate_image(pipe, img, rec.gt_instances(), resolve(rec, img), meta))
    df = pd.DataFrame(rows)
    df.to_csv(out / "instances.csv", index=False)
    overall = summarise(df).iloc[0].to_dict()
    tp = df[(df["matched"] == True) & df["true_length_cm"].notna()].copy()  # noqa: E712
    if len(tp):
        tp["ape"] = 100 * (tp["length_cm"] - tp["true_length_cm"]).abs() / tp["true_length_cm"]
        tp["ae"] = (tp["length_cm"] - tp["true_length_cm"]).abs()
        for col, key in (("ae", "mae_cm"), ("ape", "mape_pct")):
            est, lo, hi = bootstrap_ci(tp, lambda d, c=col: d[c].mean(), cluster="image_id", n_boot=1000)
            overall[f"{key}_ci"] = [lo, hi]
        overall["bland_altman"] = bland_altman(tp["length_cm"], tp["true_length_cm"])
        viz.scatter_pred_true(tp, out / "fig_pred_vs_true.png", title=f"{m.name} {split}")
        viz.bland_altman_plot(tp, out / "fig_bland_altman.png", title=f"{m.name} {split}")
    by_species = summarise(df[df["true_species"].notna()], ["true_species"]) if "true_species" in df else pd.DataFrame()
    by_subset = summarise(df[df["subset"].notna()], ["subset"]) if "subset" in df and df["subset"].notna().any() else pd.DataFrame()
    by_species.to_csv(out / "by_species.csv", index=False)
    (out / "summary.json").write_text(json.dumps(overall, indent=2, default=float))
    cfg = {"manifest": manifest, "split": split, "seg": "oracle" if oracle_masks else seg,
           "cls": "oracle" if oracle_species else cls, "corrector": corrector, "calib": calib, "board": board}
    md = [f"# Evaluation: {m.name} / {split}", "", "```", yaml.safe_dump(cfg, sort_keys=False).strip(), "```", "",
          "## Overall", "", _md_table(pd.DataFrame([{k: v for k, v in overall.items() if not isinstance(v, (list, dict))}])), ""]
    if len(by_subset):
        md += ["## By subset (AutoFish: Set1/Set2 separated, All = touching/overlapping)", "", _md_table(by_subset), ""]
    if len(by_species):
        md += ["## By species", "", _md_table(by_species), ""]
    (out / "RESULTS.md").write_text("\n".join(md))
    _echo_json({k: v for k, v in overall.items() if k != "bland_altman"})


@main.command("fit-corrector")
@click.option("--manifest", required=True, type=click.Path(exists=True))
@click.option("--out", default="models/length_corrector.joblib", show_default=True)
@click.option("--limit", type=int, default=None, help="Max images per split")
@model_options
def fit_corrector(manifest, out, limit, seg, cls, cls_names, oracle_masks, oracle_species, corrector, species_config,
                  calib, board, imgsz, conf):
    """Learn a length correction on TRAIN images, select on VAL (never touches test)."""
    from .data.manifest import Manifest
    from .evaluation import evaluate_image
    from .length_model import LengthCorrector

    m = Manifest.load(manifest)
    pipe = _build_pipeline(seg, None, None, oracle_masks, True, None, None, imgsz, conf)
    resolve = _calibration_resolver(calib, board)
    frames = {}
    for split in ("train", "val"):
        rows = []
        recs = list(m.images(split))[:limit]
        with click.progressbar(recs, label=f"Collecting {split}") as bar:
            for rec in bar:
                img = rec.load()
                rows.extend(evaluate_image(pipe, img, rec.gt_instances(), resolve(rec, img), {"image_id": rec.id}))
        df = pd.DataFrame(rows)
        frames[split] = df[(df["matched"] == True) & df["true_length_cm"].notna()]  # noqa: E712
    corr = LengthCorrector().fit(frames["train"], frames["val"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    corr.save(out)
    Path(out).with_suffix(".json").write_text(json.dumps(corr.report, indent=2))
    _echo_json(corr.report)


@main.command()
@click.option("--manifest", required=True, type=click.Path(exists=True))
@click.option("--split", default="test", show_default=True)
@click.option("--out", required=True, type=click.Path())
@click.option("--perturbations", default="all", show_default=True, help="Comma list or 'all'")
@click.option("--max-images", type=int, default=40, show_default=True)
@click.option("--subset", default="Set1,Set2", show_default=True)
@click.option("--sample", type=click.Choice(["spread", "first"]), default="spread", show_default=True,
              help="spread: take photos round-robin across groups (shuffled with --seed); first: manifest order")
@click.option("--seed", type=int, default=0, show_default=True)
@model_options
def robustness(manifest, split, out, perturbations, max_images, subset, sample, seed, seg, cls, cls_names, oracle_masks,
               oracle_species, corrector, species_config, calib, board, imgsz, conf):
    """The image-settings experiment: re-run the pipeline on degraded copies of test photos."""
    from . import perturb as P
    from .data.manifest import Manifest
    from .experiments import run_robustness

    m = Manifest.load(manifest)
    pipe = _build_pipeline(seg, cls or None, cls_names, oracle_masks, oracle_species, corrector, species_config, imgsz, conf)
    resolve = _calibration_resolver(calib, board)
    subsets = set(subset.split(",")) if subset else None
    recs = [r for r in m.images(split) if not subsets or r.conditions.get("subset") in subsets]
    if sample == "spread" and max_images and len(recs) > max_images:
        recs = spread_sample(recs, max_images, seed)
    click.echo(f"{len(recs[:max_images] if max_images else recs)} photos from groups "
               f"{sorted({str(r.group) for r in (recs[:max_images] if max_images else recs)})}")
    names = list(P.PERTURBATIONS) if perturbations == "all" else perturbations.split(",")
    df = run_robustness(recs, pipe, lambda r: resolve(r), out, perturbations=names, max_images=max_images)
    click.echo(f"{len(df)} rows -> {out}/robustness_summary.csv")


@main.command()
@click.option("--instances", required=True, type=click.Path(exists=True), help="instances.csv from evaluate")
@click.option("--species-config", default="configs/species.yaml", show_default=True)
@click.option("--out", required=True, type=click.Path())
def indicators(instances, species_config, out):
    """Froese length indicators from measured vs true lengths, plus bias sensitivity."""
    from . import viz
    from .experiments import _md_table
    from .fisheries import froese_indicators, indicator_sensitivity, load_species_params

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(instances)
    df = df[(df["matched"] == True) & df["true_length_cm"].notna()]  # noqa: E712
    params = load_species_params(species_config)
    rows, sens = [], {}
    for sp, g in df.groupby("true_species"):
        if sp not in params:
            continue
        p = params[sp]
        t, pr = froese_indicators(g["true_length_cm"], p), froese_indicators(g["length_cm"], p)
        rows.append({"species": sp, "n": len(g), "Lm_cm": p.lmat_cm, "Lopt_cm": p.lopt_cm,
                     "Pmat_true": t["p_mat"], "Pmat_pred": pr["p_mat"], "Popt_true": t["p_opt"], "Popt_pred": pr["p_opt"],
                     "Pmega_true": t["p_mega"], "Pmega_pred": pr["p_mega"],
                     "biomass_true_kg": float(np.nansum(p.weight_g(g["true_length_cm"].to_numpy())) / 1000),
                     "biomass_pred_kg": float(np.nansum(p.weight_g(g["length_cm"].to_numpy())) / 1000)})
        sens[sp] = indicator_sensitivity(g["true_length_cm"].to_numpy(), p)
        viz.length_frequency_plot(g["true_length_cm"], g["length_cm"], out / f"lf_{sp.replace(' ', '_')}.png",
                                  p.lmat_cm, p.lopt_cm, title=sp)
    R = pd.DataFrame(rows)
    R.to_csv(out / "indicators.csv", index=False)
    if sens:
        viz.sensitivity_plot(sens, out / "fig_indicator_sensitivity.png", title="How a length bias shifts Froese indicators")
        pd.concat([t.assign(species=k) for k, t in sens.items()]).to_csv(out / "indicator_sensitivity.csv", index=False)
    (out / "INDICATORS.md").write_text("# Fisheries indicators: measured vs true lengths\n\n" + (_md_table(R) if len(R) else "No species with parameters.") + "\n")
    click.echo(R.to_string(index=False) if len(R) else "no species with fisheries parameters")


# ============================================================================ measuring ======


@main.command()
@click.argument("images", nargs=-1, type=click.Path(exists=True))
@click.option("--out", default="results", show_default=True)
@click.option("--px-per-cm", type=float, default=None, help="Fixed scale instead of a board")
@model_options
def measure(images, out, px_per_cm, seg, cls, cls_names, oracle_masks, oracle_species, corrector, species_config,
            calib, board, imgsz, conf):
    """Measure every fish in IMAGES; writes overlays and measurements.csv."""
    import cv2

    from .calibration import Calibration
    from .pipeline import board_provider, chain_providers, fixed_provider
    from .viz import draw_results

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pipe = _build_pipeline(seg, cls or None, cls_names, False, False, corrector, species_config, imgsz, conf)
    from .calibration import MarkerBoard

    providers = []
    if board:
        providers.append(board_provider(MarkerBoard.load(board)))
    if calib:
        providers.append(fixed_provider(Calibration.load(calib)))
    if px_per_cm:
        providers.append(fixed_provider(Calibration.from_scale(px_per_cm)))
    pipe.calibration = chain_providers(*providers) if providers else None
    files = [f for p in images for f in (sorted(Path(p).glob("*")) if Path(p).is_dir() else [Path(p)])
             if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}]
    rows = []
    with click.progressbar(files, label="Measuring") as bar:
        for f in bar:
            img = cv2.imread(str(f))
            if img is None:
                continue
            results, cal = pipe.run(img)
            cv2.imwrite(str(out / f"{f.stem}_measured.jpg"), draw_results(img, results, cal))
            for r in results:
                rows.append({"image": f.name, "calibration": None if cal is None else cal.kind, **r.row()})
    pd.DataFrame(rows).to_csv(out / "measurements.csv", index=False)
    click.echo(f"{len(rows)} fish in {len(files)} photos -> {out}/measurements.csv")


# ============================================================================== field ======


@main.command("field-design")
@click.option("--n-fish", type=int, default=30, show_default=True)
@click.option("--config", default=None, help="YAML with factors: {angle_deg: [0, 20, 40], ...}")
@click.option("--fraction", type=float, default=1.0, show_default=True)
@click.option("--out", default="field_sheet.csv", show_default=True)
def field_design(n_fish, config, fraction, out):
    """Randomised photo schedule + data sheet for the field pilot."""
    from .experiments import make_field_design

    factors = yaml.safe_load(Path(config).read_text())["factors"] if config else None
    df = make_field_design(n_fish, factors, fraction=fraction)
    df.to_csv(out, index=False)
    click.echo(f"{len(df)} photos scheduled for {n_fish} fish -> {out}")


@main.command("field-analysis")
@click.option("--measurements", required=True, type=click.Path(exists=True))
@click.option("--sheet", required=True, type=click.Path(exists=True))
@click.option("--out", default="reports/field", show_default=True)
def field_analysis(measurements, sheet, out):
    """Effects of photo conditions on length error (mixed model, fish as random effect)."""
    from .experiments import analyze_field

    r = analyze_field(pd.read_csv(measurements), pd.read_csv(sheet), out)
    _echo_json(r["overall"])


# ========================================================================== synthetic ======


@main.command("make-synthetic")
@click.option("--out", default="data/synthetic", show_default=True)
@click.option("--n-images", type=int, default=24, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
def make_synthetic(out, n_images, seed):
    """Write a small synthetic dataset (photos with a measuring board + manifest) for smoke tests."""
    from .synthetic import write_synthetic_dataset

    p = write_synthetic_dataset(out, n_images, seed)
    click.echo(f"wrote {p} (board definition: {Path(out) / 'board.yaml'})")


@main.command("synthetic-benchmark")
@click.option("--out", default="reports/synthetic_benchmark", show_default=True)
@click.option("--scenes-per-cell", type=int, default=12, show_default=True)
@click.option("--seed", type=int, default=7, show_default=True)
def synthetic_benchmark(out, scenes_per_cell, seed):
    """Validate calibration + length geometry on synthetic photos with known lengths (CPU only)."""
    from .experiments import run_synthetic_benchmark

    r = run_synthetic_benchmark(out, scenes_per_cell=scenes_per_cell, seed=seed)
    click.echo(f"{r['n_fish']} fish in {r['minutes']:.1f} min -> {out}/RESULTS.md")


if __name__ == "__main__":
    main()
