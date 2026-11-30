#!/usr/bin/env bash
# Short end-to-end run on AutoFish only (about 1.5 hours on a Colab T4).
# v2 output folders: species crops at inference now match the training crops (320 px squares).
# Every step is skipped if its output already exists, so after a fix or a disconnect you can
# simply run the script again and it resumes where it stopped.
#   EPOCHS_SEG=25 EPOCHS_CLS=15 ROBUST_IMAGES=10 bash scripts/quick_run.sh
set -euo pipefail
EPOCHS_SEG=${EPOCHS_SEG:-25}
EPOCHS_CLS=${EPOCHS_CLS:-15}
ROBUST_IMAGES=${ROBUST_IMAGES:-10}
CORRECTOR_IMAGES=${CORRECTOR_IMAGES:-150}
RAW=data/raw/autofish
M=data/processed/autofish_v2.json   # v2: subsets inferred from fish IDs
CAL=data/processed/autofish_scale.json
mkdir -p data/processed reports models
step() { echo; echo "=== $(date +%H:%M:%S) $* ==="; }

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
[ -f data/yolo_seg/data.yaml ] || fishmeasure export-yolo --manifest "$M" --out data/yolo_seg --max-side 1280
[ -f data/crops/crops_summary.yaml ] || fishmeasure export-crops --manifest "$M" --out data/crops --min-count 20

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

step "8/9 image-settings experiment (${ROBUST_IMAGES} test photos)"
[ -f reports/robustness_v2/robustness_summary.csv ] || fishmeasure robustness --manifest "$M" --split test \
    --calib "$CAL" --corrector models/length_corrector.joblib --max-images "$ROBUST_IMAGES" \
    --perturbations gaussian_blur,motion_blur,underexpose,overexpose,glare,sensor_noise,camera_tilt,downscale,occlusion \
    --out reports/robustness_v2

step "9/9 fisheries indicators"
[ -f reports/indicators_v2/indicators.csv ] || fishmeasure indicators --instances reports/autofish_test_corrected_v2/instances.csv \
    --out reports/indicators_v2

python scripts/print_results.py
echo "=== $(date +%H:%M:%S) done ==="
