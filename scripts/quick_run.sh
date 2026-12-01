#!/usr/bin/env bash
# Short end-to-end run on AutoFish only (about 1.5 hours on a Colab T4).
# The Colab quick notebook starts it in the background, so a dropped browser connection does not stop it.
# v2 output folders: species crops at inference now match the training crops (320 px squares).
# Every step is skipped if its output already exists, so after a fix or a disconnect you can
# simply run the script again and it resumes where it stopped.
#   EPOCHS_SEG=25 EPOCHS_CLS=15 ROBUST_IMAGES=25 bash scripts/quick_run.sh
set -euo pipefail
EPOCHS_SEG=${EPOCHS_SEG:-25}
EPOCHS_CLS=${EPOCHS_CLS:-15}
ROBUST_IMAGES=${ROBUST_IMAGES:-25}
CORRECTOR_IMAGES=${CORRECTOR_IMAGES:-150}
RAW=data/raw/autofish
M=data/processed/autofish_v2.json   # v2: subsets inferred from fish IDs
CAL=data/processed/autofish_scale.json
mkdir -p data/processed reports models
step() { echo; echo "=== $(date +%H:%M:%S) $* ==="; save; }
# Optional: PERSIST=/content/drive/MyDrive/FishMeasure keeps models, reports and the manifest on
# Google Drive, so a Colab disconnect does not lose finished steps.
save() { if [ -n "${PERSIST:-}" ]; then mkdir -p "$PERSIST"; cp -ru models reports data/processed "$PERSIST"/ 2>/dev/null || true; fi; }
if [ -n "${PERSIST:-}" ] && [ -d "$PERSIST" ]; then cp -rn "$PERSIST"/models "$PERSIST"/reports . 2>/dev/null || true;
  mkdir -p data && cp -rn "$PERSIST"/processed data/ 2>/dev/null || true; fi

step "1/9 download AutoFish (annotations + 25 labelled groups)"
if [ ! -f "$RAW/annotations.json" ]; then
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("vapaau/autofish", repo_type="dataset", local_dir="data/raw/autofish",
                  allow_patterns=["annotations.json", "metadata.csv", "README.md", "group_*/**"], max_workers=16)
PY
fi

step "2/9 convert to the FishMeasure manifest"
if [ ! -f "$M" ]; then
  fishmeasure inspect "$RAW/annotations.json"
  fishmeasure convert autofish --root "$RAW" --out "$M"
fi
fishmeasure summary "$M"

step "3/9 pixels-per-cm from TRAINING groups only"
[ -f "$CAL" ] || fishmeasure fit-scale --manifest "$M" --split train --out "$CAL"

step "4/9 export YOLO segmentation data and species crops"
# (skipped when the trained model and its test metrics already exist, e.g. restored from Drive)
if [ ! -f data/yolo_seg/data.yaml ] && { [ ! -f models/fish_seg.pt ] || [ ! -f reports/autofish_seg_test.json ]; }; then
  fishmeasure export-yolo --manifest "$M" --out data/yolo_seg --max-side 1280; fi
if [ ! -f data/crops/crops_summary.yaml ] && { [ ! -f models/species_cls.pt ] || [ ! -f reports/autofish_cls_test.json ]; }; then
  fishmeasure export-crops --manifest "$M" --out data/crops --min-count 20; fi

step "5/9 train the class-agnostic segmenter (${EPOCHS_SEG} epochs)"
[ -f models/fish_seg.pt ] || fishmeasure train-seg --data data/yolo_seg/data.yaml --model yolo11s-seg.pt \
    --epochs "$EPOCHS_SEG" --imgsz 1024 --batch 8
[ -f reports/autofish_seg_test.json ] || fishmeasure val-seg --weights models/fish_seg.pt --data data/yolo_seg/data.yaml \
    --split test --imgsz 1024 --out reports/autofish_seg_test.json

step "6/9 train the species classifier (${EPOCHS_CLS} epochs)"
[ -f models/species_cls.pt ] || fishmeasure train-cls --data data/crops --model yolo11n-cls.pt \
    --epochs "$EPOCHS_CLS" --imgsz 224 --batch 64
[ -f reports/autofish_cls_test.json ] || fishmeasure val-cls --weights models/species_cls.pt --data data/crops \
    --split test --out reports/autofish_cls_test.json

step "7/9 length on the held-out groups: geometry only, full pipeline, learned correction"
[ -f reports/autofish_test_oracle/summary.json ] || fishmeasure evaluate --manifest "$M" --split test \
    --oracle-masks --oracle-species --calib "$CAL" --out reports/autofish_test_oracle
[ -f reports/autofish_test_v2/summary.json ] || fishmeasure evaluate --manifest "$M" --split test \
    --calib "$CAL" --out reports/autofish_test_v2
[ -f models/length_corrector.joblib ] || fishmeasure fit-corrector --manifest "$M" --calib "$CAL" --limit "$CORRECTOR_IMAGES"
[ -f reports/autofish_test_corrected_v2/summary.json ] || fishmeasure evaluate --manifest "$M" --split test \
    --calib "$CAL" --corrector models/length_corrector.joblib --out reports/autofish_test_corrected_v2

step "8/9 image-settings experiment (${ROBUST_IMAGES} test photos spread over the 5 test groups, 13 conditions x 4 levels)"
[ -f reports/robustness_v2/robustness_summary.csv ] || fishmeasure robustness --manifest "$M" --split test \
    --calib "$CAL" --corrector models/length_corrector.joblib --max-images "$ROBUST_IMAGES" \
    --perturbations all --sample spread \
    --out reports/robustness_v2

step "9/9 fisheries indicators"
[ -f reports/indicators_v2/indicators.csv ] || fishmeasure indicators --instances reports/autofish_test_corrected_v2/instances.csv \
    --out reports/indicators_v2

python scripts/print_results.py
save
echo "=== $(date +%H:%M:%S) done ==="
