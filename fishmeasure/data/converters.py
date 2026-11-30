"""Converters from each public dataset (and your own field photos) to the FishMeasure manifest.

The converters were written from the datasets' published descriptions. Field names inside the
annotation files are detected from a list of likely names; if detection fails the converter
stops and prints the keys it found, and every key can be forced from the command line
(``--length-key`` etc.). Run ``fishmeasure inspect <file>`` first to see a file's schema.

Datasets
--------
AutoFish (Bengtson et al., WACVW 2025), CC BY 4.0
    1,500 conveyor-belt images, 454 fish in 25 groups, instance masks, fish IDs and manual
    lengths (nearest 5 mm). https://huggingface.co/datasets/vapaau/autofish
DeepFish (Garcia-d'Urso et al., Sci. Data 2022), CC BY 4.0
    1,291 annotated fish-market tray photos, 7,339 fish, 59 species, instance masks; sizes are
    homography-based estimates from a known tray size. https://doi.org/10.5281/zenodo.6475675
Large-Scale Fish Dataset (Ulucan et al., ASYU 2020)
    9 seafood types from a supermarket, one fish per image with a ground-truth mask; augmented
    copies, so splits must group near-duplicates. Kaggle: crowww/a-large-scale-fish-dataset
Fishnet Open Images (The Nature Conservancy, 2022), CC BY-SA 4.0
    Electronic-monitoring photos from fishing vessels with bounding boxes (no masks). Used as an
    out-of-domain detection test in harsh deck conditions. https://www.fishnet.ai/download
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from ..instances import coco_segmentation_to_parts
from .manifest import ManifestBuilder
from .split import assign_group_splits, autofish_split, invariant_dhash, near_duplicate_groups

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def find_key(available: Counter | set | list, candidates: list[str]) -> str | None:
    lower = {str(k).lower(): k for k in available}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return None


def index_images(root: Path) -> dict[str, list[Path]]:
    idx: dict[str, list[Path]] = defaultdict(list)
    for p in root.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS:
            idx[p.name].append(p)
            idx[p.stem].append(p)
    return idx


def resolve_image(root: Path, file_name: str, idx: dict[str, list[Path]] | None, hint: str | None = None) -> Path | None:
    p = root / file_name
    if p.exists():
        return p
    if idx is None:
        return None
    cands = idx.get(Path(file_name).name) or idx.get(Path(file_name).stem) or []
    if hint:
        hinted = [c for c in cands if hint in str(c)]
        cands = hinted or cands
    return cands[0] if cands else None


def image_size(path: Path) -> tuple[int, int]:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return img.shape[1], img.shape[0]


def load_label_map(species_yaml: str | Path | None, dataset: str) -> dict[str, str | None]:
    if species_yaml is None:
        return {}
    cfg = yaml.safe_load(Path(species_yaml).read_text())
    return dict((cfg.get("label_maps") or {}).get(dataset) or {})


def map_label(label: str | None, label_map: dict[str, str | None]) -> str | None:
    if label is None:
        return None
    for k in (label, label.lower(), label.replace(" ", "_").lower(), label.replace("_", " ")):
        if k in label_map:
            return label_map[k]
    return label


def _ann_value(a: dict, key: str | None):
    if key is None:
        return None
    if key in a:
        return a[key]
    for nest in ("attributes", "attrs", "extra"):
        if isinstance(a.get(nest), dict) and key in a[nest]:
            return a[nest][key]
    return None


def _all_keys(anns: list[dict]) -> Counter:
    c = Counter()
    for a in anns:
        c.update(a.keys())
        for nest in ("attributes", "attrs", "extra"):
            if isinstance(a.get(nest), dict):
                c.update(a[nest].keys())
    return c


LENGTH_KEYS = ["length_cm", "length", "total_length", "total_length_cm", "fish_length", "tl", "tl_cm", "length_mm", "len"]
FISH_ID_KEYS = ["fish_id", "fishid", "fish", "unique_id", "track_id", "instance_id", "object_id", "id_fish", "fish_ID"]
SIDE_KEYS = ["side_up", "side", "sideup", "side_up_id", "flipped", "orientation"]


# --------------------------------------------------------------------------------------------
# AutoFish
# --------------------------------------------------------------------------------------------


def convert_autofish(root: str | Path, out: str | Path, annotations: str = "annotations.json",
                     species_yaml: str | Path | None = None, length_key: str | None = None,
                     fish_id_key: str | None = None, side_key: str | None = None,
                     calibration_json: str | Path | None = None, max_images: int | None = None) -> dict:
    root = Path(root)
    coco = json.loads((root / annotations).read_text())
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    keys = _all_keys(coco["annotations"])
    length_key = length_key or find_key(keys, LENGTH_KEYS)
    fish_id_key = fish_id_key or find_key(keys, FISH_ID_KEYS)
    side_key = side_key or find_key(keys, SIDE_KEYS)
    if length_key is None:
        raise KeyError(f"No length field found in AutoFish annotations. Keys seen: {sorted(keys)}. Use --length-key.")
    lengths = [v for a in coco["annotations"] if (v := _ann_value(a, length_key)) is not None]
    lengths = np.asarray([float(v) for v in lengths if _is_number(v)])
    to_cm = 0.1 if (len(lengths) and np.median(lengths) > 100) else 1.0  # mm -> cm if needed
    label_map = load_label_map(species_yaml, "autofish")
    calib_by_group = json.loads(Path(calibration_json).read_text()) if calibration_json else {}

    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    inferred_subset = _autofish_subsets(coco["images"], anns_by_img, fish_id_key)
    idx = None
    b = ManifestBuilder("autofish", root, "AutoFish (Bengtson et al. 2025); splits follow the paper")
    n_img = 0
    for im in coco["images"]:
        if max_images and n_img >= max_images:
            break
        fn = im["file_name"]
        path = root / fn
        if not path.exists():
            idx = idx or index_images(root)
            cands = idx.get(Path(fn).name) or []
            if len(cands) > 1:
                raise ValueError(f"Image name {fn!r} matches {len(cands)} files (e.g. {cands[:2]}); "
                                 "annotations must give the group/set path. Check `fishmeasure inspect`.")
            path = cands[0] if cands else None
        if path is None:
            continue
        if "group" in im and _is_number(im["group"]):
            group_no = int(im["group"])
        else:
            g = re.search(r"group[_-]?(\d+)", str(path), re.I) or re.search(r"group[_-]?(\d+)", fn, re.I)
            group_no = int(g.group(1)) if g else -1
        set_m = re.search(r"(?<![a-z])(set\s*1|set\s*2|all)(?![a-z])", str(path.relative_to(root)), re.I)
        subset = set_m.group(1).replace(" ", "").capitalize() if set_m else inferred_subset.get(im["id"], "")
        calib = calib_by_group.get(f"group_{group_no:02d}") or calib_by_group.get(str(group_no)) or calib_by_group.get("all")
        w, h = (im["width"], im["height"]) if im.get("width") and im.get("height") else image_size(path)
        iid = b.add_image(path, w, h,
                          group=f"group_{group_no:02d}", split=autofish_split(group_no), calibration=calib,
                          conditions={"subset": subset})
        n_img += 1
        # merge annotation parts that belong to the same fish (occlusion splits one fish into parts)
        merged: dict[str, dict] = {}
        for a in anns_by_img.get(im["id"], []):
            fid = _ann_value(a, fish_id_key)
            key = f"fid:{fid}" if fid is not None else f"ann:{a['id']}"
            parts = coco_segmentation_to_parts(a.get("segmentation", []), im.get("height", 0), im.get("width", 0))
            L = _ann_value(a, length_key)
            rec = merged.setdefault(key, {"parts": [], "label": cats.get(a.get("category_id")), "length": None,
                                          "fid": fid, "side": _ann_value(a, side_key)})
            rec["parts"].extend(parts)
            if L is not None and _is_number(L):
                rec["length"] = float(L) * to_cm
        for rec in merged.values():
            if not rec["parts"]:
                continue
            fish_id = f"g{group_no:02d}:{rec['fid']}" if rec["fid"] is not None else None
            b.add_instance(iid, rec["parts"], species=map_label(rec["label"], label_map), length_cm=rec["length"],
                           fish_id=fish_id, attrs={"label": rec["label"], "side": rec["side"]})
    m = b.build()
    m.data["info"].update({"length_key": length_key, "fish_id_key": fish_id_key, "length_unit_factor_to_cm": to_cm})
    m.save(out)
    return m.summary()


def _autofish_subsets(images: list[dict], anns_by_img: dict[int, list[dict]], fish_id_key: str | None) -> dict[int, str]:
    """Recover AutoFish's Set1 / Set2 / All from the fish IDs in each photo.

    Set1 and Set2 each hold half of a group's fish (separated); All holds every fish (touching,
    overlapping). File names do not encode the subset, but the fish IDs do.
    """
    if fish_id_key is None:
        return {}
    ids = {im["id"]: {_ann_value(a, fish_id_key) for a in anns_by_img.get(im["id"], [])} - {None} for im in images}
    by_group: dict = defaultdict(list)
    for im in images:
        by_group[im.get("group", re.search(r"group[_-]?(\d+)", im["file_name"]) and
                     re.search(r"group[_-]?(\d+)", im["file_name"]).group(1))].append(im["id"])
    out: dict[int, str] = {}
    for _, img_ids in by_group.items():
        total = set().union(*(ids[i] for i in img_ids)) if img_ids else set()
        if not total:
            continue
        separated = [i for i in sorted(img_ids) if len(ids[i]) < 0.75 * len(total)]
        seed = ids[separated[0]] if separated else set()
        for i in img_ids:
            if i not in separated:
                out[i] = "All"
            else:
                out[i] = "Set1" if len(ids[i] & seed) >= 0.5 * max(1, len(ids[i])) else "Set2"
    return out


def _is_number(v) -> bool:
    try:
        return np.isfinite(float(v))
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------------------------
# DeepFish (Scientific Data 2022, fish-market trays)
# --------------------------------------------------------------------------------------------

NON_FISH_WORDS = ("tray", "size", "total", "eye", "diameter", "waist", "standard", "measure", "length", "ruler")


def convert_deepfish(root: str | Path, out: str | Path, coco_json: str = "coco_format_fish_data.json",
                     size_csv: str | None = None, species_yaml: str | Path | None = None, seed: int = 42,
                     val_frac: float = 0.15, test_frac: float = 0.15, size_image_col: str | None = None,
                     size_id_col: str | None = None, size_value_col: str | None = None) -> dict:
    root = Path(root)
    coco = json.loads((root / coco_json).read_text())
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    fish_cats = {cid for cid, n in cats.items() if not any(w in n.lower() for w in NON_FISH_WORDS)}
    label_map = load_label_map(species_yaml, "deepfish")
    sizes = _deepfish_sizes(root, size_csv, size_image_col, size_id_col, size_value_col)

    def date_of(name: str) -> str:
        m = re.search(r"(\d{1,2})_(\d{1,2})_(\d{2})", name)
        return f"20{m.group(3)}-{int(m.group(2)):02d}-{int(m.group(1)):02d}" if m else "unknown"

    groups = {im["id"]: date_of(Path(im["file_name"]).name) for im in coco["images"]}
    weights = Counter(groups.values())
    split_of = assign_group_splits(weights.keys(), val_frac, test_frac, seed, dict(weights))
    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    idx = index_images(root)
    b = ManifestBuilder("deepfish", root, "DeepFish (Garcia-d'Urso et al. 2022); split by capture date")
    for im in coco["images"]:
        path = resolve_image(root, im["file_name"], idx)
        if path is None:
            continue
        w, h = im.get("width") or image_size(path)[0], im.get("height") or image_size(path)[1]
        grp = groups[im["id"]]
        iid = b.add_image(path, w, h, group=grp, split=split_of[grp])
        for a in anns_by_img.get(im["id"], []):
            if a.get("category_id") not in fish_cats:
                continue
            parts = coco_segmentation_to_parts(a.get("segmentation", []), h, w)
            if not parts:
                continue
            L = None
            for key in ((Path(im["file_name"]).name, a.get("id")), (None, a.get("id")),
                        (Path(im["file_name"]).name, _ann_value(a, "object_id"))):
                if key in sizes:
                    L = sizes[key]
                    break
            label = cats.get(a["category_id"])
            # Symphodus tinca is labelled by sex in DeepFish; the species is what we classify
            clean = re.sub(r"[\s_-]*(male|female|macho|hembra|\(m\)|\(f\))$", "", str(label), flags=re.I)
            b.add_instance(iid, parts, species=map_label(clean, label_map), length_cm=L,
                           attrs={"label": label, "length_source": "homography estimate (tray size)" if L else None})
    m = b.build()
    m.save(out)
    return m.summary()


def _deepfish_sizes(root: Path, size_csv: str | None, img_col, id_col, val_col) -> dict:
    if not size_csv:
        return {}
    p = Path(size_csv)
    p = p if p.is_absolute() else root / p
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    cols = {c.lower(): c for c in df.columns}
    img_col = img_col or next((cols[c] for c in cols if any(w in c for w in ("image", "file", "img", "name"))), None)
    id_col = id_col or next((cols[c] for c in cols if "object" in c or c in {"id", "fish_id", "annotation_id"}), None)
    val_col = val_col or next((cols[c] for c in cols if "total" in c), None)
    if val_col is None or id_col is None:
        raise KeyError(f"Could not identify size columns in {p.name}: {list(df.columns)}. "
                       "Pass --size-id-col/--size-value-col/--size-image-col.")
    vals = df[val_col].astype(float)
    if vals.median() > 100:  # mm
        vals = vals / 10.0
    out = {}
    for i, v in zip(df.index, vals):
        oid = df.at[i, id_col]
        img = Path(str(df.at[i, img_col])).name if img_col else None
        out[(img, oid)] = float(v)
        out[(None, oid)] = float(v)
    return out


# --------------------------------------------------------------------------------------------
# Large-Scale Fish Dataset (Kaggle)
# --------------------------------------------------------------------------------------------


def convert_largescale(root: str | Path, out: str | Path, species_yaml: str | Path | None = None,
                       exclude: tuple[str, ...] = ("Shrimp",), per_class_limit: int | None = None,
                       seed: int = 42, val_frac: float = 0.15, test_frac: float = 0.15, hash_distance: int = 6) -> dict:
    root = Path(root)
    label_map = load_label_map(species_yaml, "largescale")
    pairs = []  # (image_path, mask_path, label)
    for gt_dir in sorted(p for p in root.rglob("*") if p.is_dir() and p.name.endswith(" GT")):
        label = gt_dir.name[:-3].strip()
        if label in exclude:
            continue
        img_dir = gt_dir.parent / label
        if not img_dir.is_dir():
            continue
        masks = {p.stem: p for p in gt_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS and p.stem in masks)
        if per_class_limit:
            rng = np.random.default_rng(seed)
            imgs = list(rng.permutation(imgs)[:per_class_limit])
        pairs.extend((p, masks[p.stem], label) for p in imgs)
    if not pairs:
        raise FileNotFoundError(f"No '<class> GT' folders found under {root}")
    hashes, sizes = [], []
    for img_path, _, _ in pairs:
        im = cv2.imread(str(img_path))
        hashes.append(invariant_dhash(im))
        sizes.append((im.shape[1], im.shape[0]))
    comp = near_duplicate_groups(hashes, max_distance=hash_distance)
    groups = [f"{lab}:{c}" for (_, _, lab), c in zip(pairs, comp)]
    weights = Counter(groups)
    split_of = assign_group_splits(weights.keys(), val_frac, test_frac, seed, dict(weights))
    b = ManifestBuilder("largescale", root, "Large-Scale Fish Dataset (Ulucan et al. 2020); near-duplicate grouped split")
    for (img_path, mask_path, label), (w, h), grp in zip(pairs, sizes, groups):
        m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        parts = [c.reshape(-1, 2).astype(float) for c in cs if cv2.contourArea(c) > 0.01 * w * h]
        if not parts:
            continue
        iid = b.add_image(img_path, w, h, group=grp, split=split_of[grp])
        b.add_instance(iid, parts, species=map_label(label, label_map), attrs={"label": label})
    m = b.build()
    m.data["info"]["near_duplicate_groups"] = len(weights)
    m.save(out)
    return m.summary()


# --------------------------------------------------------------------------------------------
# Fishnet Open Images (boxes only)
# --------------------------------------------------------------------------------------------


def convert_fishnet(root: str | Path, out: str | Path, labels_csv: str, images_dir: str = ".", image_col: str | None = None,
                    box_cols: tuple[str, str, str, str] | None = None, label_col: str | None = None,
                    split_col: str | None = None, max_images: int | None = None, seed: int = 42,
                    exclude_labels: tuple[str, ...] = ("human", "Human", "HUMAN", "NoF")) -> dict:
    root = Path(root)
    df = pd.read_csv(root / labels_csv)
    cols = {c.lower(): c for c in df.columns}
    image_col = image_col or cols.get("img_id") or cols.get("image_id") or cols.get("image") or cols.get("filename")
    if box_cols is None:
        need = ("x_min", "y_min", "x_max", "y_max")
        if all(n in cols for n in need):
            box_cols = tuple(cols[n] for n in need)  # type: ignore[assignment]
    label_col = label_col or cols.get("label_l1") or cols.get("label") or cols.get("class")
    split_col = split_col or cols.get("split") or cols.get("set")
    if image_col is None or box_cols is None:
        raise KeyError(f"Could not identify Fishnet columns: {list(df.columns)}. Pass --image-col/--box-cols.")
    idx = index_images(root / images_dir)
    imgs = list(df[image_col].astype(str).unique())
    if max_images:
        imgs = list(np.random.default_rng(seed).permutation(imgs)[:max_images])
    keep = set(imgs)
    b = ManifestBuilder("fishnet", root, "Fishnet Open Images (TNC 2022); boxes only, detection test")
    for img_id, g in df[df[image_col].astype(str).isin(keep)].groupby(image_col):
        path = resolve_image(root / images_dir, str(img_id), idx)
        if path is None:
            continue
        w, h = image_size(path)
        split = str(g[split_col].iloc[0]).lower() if split_col else "test"
        split = {"validation": "val", "valid": "val"}.get(split, split)
        iid = b.add_image(path, w, h, group=str(img_id), split=split)
        for _, r in g.iterrows():
            label = str(r[label_col]) if label_col else "fish"
            if label in exclude_labels:
                continue
            x0, y0, x1, y1 = (float(r[c]) for c in box_cols)
            if max(x0, y0, x1, y1) <= 1.0:  # normalised coordinates
                x0, x1, y0, y1 = x0 * w, x1 * w, y0 * h, y1 * h
            b.add_instance(iid, box=(x0, y0, x1, y1), species=label, attrs={"label": label})
    m = b.build()
    m.save(out)
    return m.summary()


# --------------------------------------------------------------------------------------------
# Field pilot (your own photos + data sheet)
# --------------------------------------------------------------------------------------------

FIELD_COLUMNS = ["image", "fish_id", "species", "true_tl_cm", "angle_deg", "height_cm", "lighting", "background",
                 "marker", "device", "notes"]


def convert_field(images_dir: str | Path, sheet_csv: str | Path, out: str | Path, board_yaml: str | None = None) -> dict:
    """Field photos have no masks: each row is one photo of one fish with its measured length."""
    images_dir = Path(images_dir)
    df = pd.read_csv(sheet_csv)
    missing = [c for c in ("image", "fish_id", "true_tl_cm") if c not in df.columns]
    if missing:
        raise KeyError(f"Field sheet is missing columns {missing}; expected {FIELD_COLUMNS}")
    idx = index_images(images_dir)
    b = ManifestBuilder("field", images_dir, "Field pilot: one fish per photo, measured by hand")
    for _, r in df.iterrows():
        path = resolve_image(images_dir, str(r["image"]), idx)
        if path is None:
            continue
        w, h = image_size(path)
        cond = {c: (None if pd.isna(r[c]) else r[c]) for c in FIELD_COLUMNS if c in df.columns and c not in {"image"}}
        b.add_image(path, w, h, group=str(r["fish_id"]), split="test", conditions=cond,
                    true_length_cm=float(r["true_tl_cm"]) if pd.notna(r["true_tl_cm"]) else None,
                    true_species=None if pd.isna(r.get("species")) else str(r.get("species")))
    m = b.build()
    m.save(out)
    return m.summary()


# --------------------------------------------------------------------------------------------
# Schema inspection
# --------------------------------------------------------------------------------------------


def inspect_file(path: str | Path, n_examples: int = 2) -> str:
    path = Path(path)
    lines = [f"# {path}"]
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, nrows=2000)
        lines.append(f"columns ({len(df.columns)}): {list(df.columns)}")
        lines.append(df.head(n_examples).to_string())
        return "\n".join(lines)
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        lines.append(f"top-level keys: {list(data)}")
        for k in ("images", "annotations", "categories"):
            if isinstance(data.get(k), list) and data[k]:
                lines.append(f"{k}: {len(data[k])} entries; keys: {sorted(_all_keys(data[k]))}")
                for ex in data[k][:n_examples]:
                    ex = {kk: (vv if not isinstance(vv, list) or len(str(vv)) < 200 else f"<list len {len(vv)}>")
                          for kk, vv in ex.items()}
                    lines.append(f"  e.g. {json.dumps(ex)[:600]}")
        if isinstance(data.get("categories"), list):
            lines.append(f"category names: {[c.get('name') for c in data['categories']][:80]}")
    else:
        lines.append(f"JSON list of {len(data)} items; first: {json.dumps(data[0])[:600] if data else ''}")
    return "\n".join(lines)
