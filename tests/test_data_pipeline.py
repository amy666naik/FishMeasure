import json

import cv2
import numpy as np
import pandas as pd
import pytest

from fishmeasure.calibration import MarkerBoard
from fishmeasure.data.converters import convert_autofish, convert_field, convert_largescale, inspect_file
from fishmeasure.data.export import export_crops, export_yolo_seg
from fishmeasure.data.manifest import Manifest
from fishmeasure.data.split import assign_group_splits, autofish_split, invariant_dhash, near_duplicate_groups
from fishmeasure.evaluation import GTInstance, evaluate_image, greedy_match, summarise
from fishmeasure.instances import (
    InstanceMask,
    _decode_compressed_counts,
    merge_multi_segment,
    rle_decode,
    rle_encode_uncompressed,
)
from fishmeasure.models import OracleClassifier, OracleSegmenter, canonical_crop
from fishmeasure.perturb import LEVELS, PERTURBATIONS, apply, transform_parts
from fishmeasure.pipeline import FishMeasurePipeline, board_provider
from fishmeasure.synthetic import generate_scene

# ------------------------------------------------------------------ RLE ----------------------


def _rle_to_string(counts):
    """Port of pycocotools rleToString, to test the decoder."""
    s = []
    for i, x in enumerate(counts):
        if i > 2:
            x -= counts[i - 2]
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            s.append(chr(c + 48))
    return "".join(s)


def test_rle_roundtrip_compressed_and_uncompressed():
    rng = np.random.default_rng(0)
    m = np.zeros((37, 53), bool)
    m[5:20, 7:40] = True
    m[25:30, 10:12] = rng.random((5, 2)) > 0.5
    rle = rle_encode_uncompressed(m)
    assert (rle_decode(rle) == m).all()
    comp = {"size": rle["size"], "counts": _rle_to_string(rle["counts"])}
    assert _decode_compressed_counts(comp["counts"]) == rle["counts"]
    assert (rle_decode(comp) == m).all()


def test_instance_mask_iou_and_merge():
    a = InstanceMask.from_box((10, 10, 30, 30), (100, 100))
    b = InstanceMask.from_box((20, 20, 40, 40), (100, 100))
    assert 0.1 < a.iou(b) < 0.2
    assert a.iou(a) == pytest.approx(1.0)
    p1 = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    p2 = p1 + [30, 0]
    merged = merge_multi_segment([p1, p2])
    assert len(merged) == len(p1) + len(p2) + 2


# ------------------------------------------------------------------ splits -------------------


def test_group_splits_are_deterministic_and_disjoint():
    groups = [f"g{i}" for i in range(40)]
    a = assign_group_splits(groups, seed=1)
    b = assign_group_splits(list(reversed(groups)), seed=1)
    assert a == b
    assert set(a.values()) == {"train", "val", "test"}
    assert autofish_split(10) == "test" and autofish_split(1) == "val" and autofish_split(2) == "train"


def test_near_duplicates_grouped_under_flip_and_rotation():
    rng = np.random.default_rng(0)
    base = (rng.random((60, 80)) * 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 3)
    other = cv2.GaussianBlur((rng.random((60, 80)) * 255).astype(np.uint8), (0, 0), 3)
    hashes = [invariant_dhash(base), invariant_dhash(base[:, ::-1]), invariant_dhash(np.rot90(base).copy()),
              invariant_dhash(other)]
    comp = near_duplicate_groups(hashes, max_distance=4)
    assert comp[0] == comp[1] == comp[2] != comp[3]


# ------------------------------------------------------------------ perturbations ------------


@pytest.mark.parametrize("name", sorted(PERTURBATIONS))
def test_perturbations_run_and_level0_is_identity(name):
    rng = np.random.default_rng(0)
    img = (rng.random((120, 160, 3)) * 255).astype(np.uint8)
    p0 = apply(name, img, 0, rng, boxes=[(20, 20, 80, 60)])
    assert np.allclose(p0.G, np.eye(3))
    assert p0.image.shape == img.shape
    for lv in LEVELS[1:]:
        p = apply(name, img, lv, rng, boxes=[(20, 20, 80, 60)])
        assert p.image.dtype == np.uint8


def test_geometric_perturbations_transform_polygons_consistently():
    rng = np.random.default_rng(1)
    img = np.zeros((300, 400, 3), np.uint8)
    poly = np.array([[100, 100], [250, 120], [240, 180], [110, 170]], float)
    cv2.fillPoly(img, [poly.astype(np.int32)], (255, 255, 255))
    for name in ("camera_tilt", "rotation", "downscale"):
        p = apply(name, img, 3, rng)
        tp = transform_parts([poly], p.G)[0]
        warped_mask = p.image[..., 0] > 127
        m = InstanceMask.from_polygons([tp], p.image.shape[:2])
        assert m.iou(InstanceMask.from_full(warped_mask)) > 0.9


# ------------------------------------------------------------------ converters ---------------


def _fake_autofish(root):
    root.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    aid = 1
    for g in (1, 2, 10):
        d = root / f"group_{g:02d}" / "Set1"
        d.mkdir(parents=True)
        img = np.full((200, 300, 3), 230, np.uint8)
        fn = d / "00001.png"
        cv2.imwrite(str(fn), img)
        iid = len(images) + 1
        images.append({"id": iid, "file_name": f"group_{g:02d}/Set1/00001.png", "width": 300, "height": 200})
        for k in range(2):
            x0 = 20 + 120 * k
            seg = [x0, 50, x0 + 100, 60, x0 + 95, 90, x0, 80]
            anns.append({"id": aid, "image_id": iid, "category_id": 1 + k, "segmentation": [seg],
                         "bbox": [x0, 50, 100, 40], "iscrowd": 0, "length": 250 + 10 * k, "fish_id": 100 * g + k})
            aid += 1
        # an occlusion split: two parts with the same fish id
        anns.append({"id": aid, "image_id": iid, "category_id": 1, "segmentation": [[20, 150, 60, 150, 60, 170, 20, 170]],
                     "iscrowd": 0, "length": 300, "fish_id": 100 * g + 9})
        anns.append({"id": aid + 1, "image_id": iid, "category_id": 1, "segmentation": [[90, 150, 130, 150, 130, 170, 90, 170]],
                     "iscrowd": 0, "length": 300, "fish_id": 100 * g + 9})
        aid += 2
    cats = [{"id": 1, "name": "cod"}, {"id": 2, "name": "whiting"}]
    (root / "annotations.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))


def test_convert_autofish_and_export(tmp_path):
    root = tmp_path / "autofish"
    _fake_autofish(root)
    species_yaml = tmp_path / "species.yaml"
    species_yaml.write_text("label_maps:\n  autofish:\n    cod: Gadus morhua\n    whiting: Merlangius merlangus\n")
    summ = convert_autofish(root, tmp_path / "af.json", species_yaml=species_yaml)
    assert summ["images"] == 3
    assert summ["annotations"] == 9  # 2 fish + 1 merged two-part fish per image
    m = Manifest.load(tmp_path / "af.json")
    splits = {im.group: im.split for im in m.images()}
    assert splits == {"group_01": "val", "group_02": "train", "group_10": "test"}
    a = m.data["annotations"][0]
    assert a["length_cm"] == pytest.approx(25.0)  # mm -> cm
    assert a["species"] == "Gadus morhua"
    merged = [x for x in m.data["annotations"] if x["fish_id"] and x["fish_id"].endswith(":109")]
    assert len(merged) == 1 and len(merged[0]["segmentation"]) == 2
    data_yaml = export_yolo_seg([m], tmp_path / "yolo")
    assert data_yaml.exists()
    labels = list((tmp_path / "yolo" / "labels" / "train").glob("*.txt"))
    assert labels and all(line.split()[0] == "0" for line in labels[0].read_text().splitlines())
    summary = export_crops([m], tmp_path / "crops", min_count=1)
    assert "Gadus morhua" in summary["species"]
    assert "length" in inspect_file(root / "annotations.json")


def test_convert_largescale(tmp_path):
    root = tmp_path / "lsf" / "Fish_Dataset"
    rng = np.random.default_rng(0)
    for cls in ("Sea Bass", "Trout", "Shrimp"):
        (root / cls / cls).mkdir(parents=True)
        (root / cls / f"{cls} GT").mkdir(parents=True)
        for i in range(6):
            img = cv2.GaussianBlur((rng.random((90, 120, 3)) * 255).astype(np.uint8), (0, 0), 2)
            mask = np.zeros((90, 120), np.uint8)
            cv2.ellipse(mask, (60, 45), (40, 15), 0, 0, 360, 255, -1)
            cv2.imwrite(str(root / cls / cls / f"{i:05d}.png"), img)
            cv2.imwrite(str(root / cls / f"{cls} GT" / f"{i:05d}.png"), mask)
    summ = convert_largescale(tmp_path / "lsf", tmp_path / "lsf.json")
    assert summ["images"] == 12  # shrimp excluded
    assert summ["species"] == 2


def test_convert_field(tmp_path):
    d = tmp_path / "field"
    d.mkdir()
    cv2.imwrite(str(d / "IMG_1.jpg"), np.zeros((50, 60, 3), np.uint8))
    sheet = pd.DataFrame([{"image": "IMG_1.jpg", "fish_id": "F001", "species": "Lethrinus", "true_tl_cm": 31.5,
                           "angle_deg": 20, "lighting": "shade"}])
    sheet.to_csv(tmp_path / "sheet.csv", index=False)
    summ = convert_field(d, tmp_path / "sheet.csv", tmp_path / "field.json")
    assert summ["images"] == 1


# ------------------------------------------------------------------ pipeline + evaluation ----


def test_end_to_end_with_oracle_models_on_synthetic_photo():
    board = MarkerBoard.preset("large")
    sc = generate_scene(np.random.default_rng(4), board, n_fish=3, tilt_deg=25)
    H, W = sc.image.shape[:2]
    gt = [GTInstance(InstanceMask.from_polygons([p], (H, W)), s, L, f"f{i}")
          for i, (p, s, L) in enumerate(zip(sc.polygons_px, sc.species, sc.lengths_cm))]
    pipe = FishMeasurePipeline(OracleSegmenter(), OracleClassifier(), calibration=board_provider(board))
    rows = evaluate_image(pipe, sc.image, gt, None, {"image_id": 1})
    df = pd.DataFrame(rows)
    assert df["matched"].all() and len(df) == 3
    assert (df["pred_species"] == df["true_species"]).all()
    s = summarise(df).iloc[0]
    assert s["recall"] == 1.0 and s["species_acc"] == 1.0
    assert s["mape_pct"] < 2.0


def test_greedy_match_one_to_one():
    a = InstanceMask.from_box((0, 0, 10, 10), (50, 50))
    b = InstanceMask.from_box((1, 1, 11, 11), (50, 50))
    c = InstanceMask.from_box((30, 30, 40, 40), (50, 50))
    pairs, fp, fn = greedy_match([a, b], [a, c])
    assert pairs[0][:2] == (0, 0) and fp == [1] and fn == [1]


def test_canonical_crop_is_horizontal():
    img = np.full((200, 200, 3), 200, np.uint8)
    poly = np.array([[40, 160], [160, 40], [170, 50], [50, 170]], float)
    m = InstanceMask.from_polygons([poly], (200, 200))
    crop = canonical_crop(img, m)
    assert crop.shape[1] > 2 * crop.shape[0]


def test_checkerboard_calibration_recovers_scale():
    from fishmeasure.calibration import calibrate_camera_checkerboard
    from fishmeasure.synthetic import camera_homography

    sq, cols, rows = 2.0, 9, 6  # inner corners
    ppc = 30
    W, H = (cols + 3) * sq, (rows + 3) * sq
    plane = np.full((int(H * ppc), int(W * ppc)), 255, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                x0, y0 = int((sq + c * sq) * ppc), int((sq + r * sq) * ppc)
                plane[y0:y0 + int(sq * ppc), x0:x0 + int(sq * ppc)] = 0
    views = []
    for tilt, az in ((0, 0), (20, 30), (25, 120), (30, 220), (15, 300)):
        Hc = camera_homography((W / 2, H / 2), (W, H), (1280, 960), tilt_deg=tilt, azimuth_deg=az, roll_deg=5, fill=0.8)
        img = cv2.warpPerspective(plane, Hc @ np.diag([1 / ppc, 1 / ppc, 1]), (1280, 960), borderValue=255)
        views.append(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    calib, info = calibrate_camera_checkerboard(views, (cols, rows), sq)
    assert info["n_views"] >= 4 and calib.rms_cm < 0.05
    # a 10 cm segment on the plane (in the plane view) measures 10 cm
    pv = info["plane_view"]
    tilt, az = ((0, 0), (20, 30), (25, 120), (30, 220), (15, 300))[pv]
    Hc = camera_homography((W / 2, H / 2), (W, H), (1280, 960), tilt_deg=tilt, azimuth_deg=az, roll_deg=5, fill=0.8)
    a, b = cv2.perspectiveTransform(np.array([[[4.0, 5.0]], [[14.0, 5.0]]]), Hc).reshape(-1, 2)
    pa, pb = calib.to_plane([a, b])
    assert np.linalg.norm(pb - pa) == pytest.approx(10.0, rel=0.01)


def test_convert_deepfish_and_fishnet(tmp_path):
    from fishmeasure.data.converters import convert_deepfish, convert_fishnet

    root = tmp_path / "deepfish"
    (root / "images").mkdir(parents=True)
    cv2.imwrite(str(root / "images" / "7_06_21-B7.jpg"), np.zeros((100, 120, 3), np.uint8))
    coco = {"images": [{"id": 1, "file_name": "7_06_21-B7.jpg", "width": 120, "height": 100}],
            "categories": [{"id": 1, "name": "Mullus surmuletus"}, {"id": 2, "name": "tray"},
                           {"id": 3, "name": "Symphodus tinca female"}],
            "annotations": [
                {"id": 11, "image_id": 1, "category_id": 1, "segmentation": [[10, 10, 50, 12, 48, 30, 12, 28]]},
                {"id": 12, "image_id": 1, "category_id": 2, "segmentation": [[0, 0, 119, 0, 119, 99, 0, 99]]},
                {"id": 13, "image_id": 1, "category_id": 3, "segmentation": [[60, 60, 100, 62, 98, 80, 62, 78]]}]}
    (root / "coco_format_fish_data.json").write_text(json.dumps(coco))
    pd.DataFrame({"image_name": ["7_06_21-B7.jpg"], "object_id": [11], "total_size_cm": [18.5]}).to_csv(
        root / "sizes.csv", index=False)
    s = convert_deepfish(root, tmp_path / "df.json", size_csv="sizes.csv")
    assert s["annotations"] == 2 and s["with_length"] == 1
    m = Manifest.load(tmp_path / "df.json")
    assert {a["species"] for a in m.data["annotations"]} == {"Mullus surmuletus", "Symphodus tinca"}
    assert list(m.images())[0].group == "2021-06-07"

    fr = tmp_path / "fishnet"
    (fr / "images").mkdir(parents=True)
    cv2.imwrite(str(fr / "images" / "abc123.jpg"), np.zeros((80, 100, 3), np.uint8))
    pd.DataFrame({"img_id": ["abc123", "abc123"], "x_min": [10, 0], "x_max": [40, 30], "y_min": [10, 5],
                  "y_max": [30, 20], "label_l1": ["YFT", "HUMAN"]}).to_csv(fr / "labels.csv", index=False)
    s = convert_fishnet(fr, tmp_path / "fn.json", "labels.csv", images_dir="images")
    assert s["annotations"] == 1 and s["box_only"] == 1


def test_autofish_subsets_recovered_from_fish_ids():
    from fishmeasure.data.converters import _autofish_subsets

    images, anns, iid = [], {}, 0
    for g in (1, 2):
        for ids in [[1, 2, 3]] * 2 + [[4, 5, 6]] * 2 + [[1, 2, 3, 4, 5, 6]] * 2:
            iid += 1
            images.append({"id": iid, "file_name": f"group_{g:02d}/{iid:05d}.png", "group": g})
            anns[iid] = [{"fish_id": 100 * g + f} for f in ids]
    r = _autofish_subsets(images, anns, "fish_id")
    assert [r[i] for i in range(1, 7)] == ["Set1", "Set1", "Set2", "Set2", "All", "All"]


def test_classifier_receives_square_crops_like_training():
    """Training crops are 320 px letterboxed squares; inference crops must be the same."""
    seen = []

    class Spy:
        def predict(self, crops, context=None):
            seen.extend(c.shape for c in crops)
            return [("x", 1.0)] * len(crops)

    board = MarkerBoard.preset("large")
    sc = generate_scene(np.random.default_rng(9), board, n_fish=2)
    H, W = sc.image.shape[:2]
    gt = [InstanceMask.from_polygons([p], (H, W)) for p in sc.polygons_px]
    pipe = FishMeasurePipeline(OracleSegmenter(), Spy(), calibration=board_provider(board))
    pipe.run(sc.image, context={"gt_masks": gt})
    assert seen and all(s[:2] == (320, 320) for s in seen)
