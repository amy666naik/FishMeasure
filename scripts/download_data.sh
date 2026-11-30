#!/usr/bin/env bash
# Download the public datasets into data/raw/.  Usage:
#   bash scripts/download_data.sh autofish deepfish largescale fishnet-labels
# AutoFish needs `pip install huggingface_hub`; the Large-Scale Fish Dataset needs a Kaggle API
# token in ~/.kaggle/kaggle.json (https://www.kaggle.com/settings -> Create New Token).
set -euo pipefail
RAW=${RAW:-data/raw}
mkdir -p "$RAW"

get_autofish() {
  # 15.9 GB, CC BY 4.0 - https://huggingface.co/datasets/vapaau/autofish
  python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("vapaau/autofish", repo_type="dataset", local_dir="data/raw/autofish")
PY
}

get_deepfish() {
  # 3.4 GB, CC BY 4.0 - https://doi.org/10.5281/zenodo.6475675
  local d="$RAW/deepfish"; mkdir -p "$d"
  local base="https://zenodo.org/records/6475675/files"
  for f in coco_format_fish_data.json size_estimation_homography_DeepFish.csv fish_tray_json_labels.zip \
           fish_tray_images_2021_04_01.zip fish_tray_images_2021_04_20.zip fish_tray_images_2021_05_01.zip \
           fish_tray_images_2021_05_17.zip fish_tray_images_2021_06-09.zip; do
    [ -f "$d/$f" ] || wget -q --show-progress -O "$d/$f" "$base/$f?download=1"
  done
  for z in "$d"/fish_tray_images_*.zip; do unzip -q -n "$z" -d "$d/images"; done
}

get_largescale() {
  # Ulucan et al. 2020 - https://www.kaggle.com/datasets/crowww/a-large-scale-fish-dataset
  mkdir -p "$RAW/largescale"
  kaggle datasets download -d crowww/a-large-scale-fish-dataset -p "$RAW/largescale" --unzip
}

get_fishnet_labels() {
  # CC BY-SA 4.0 - https://www.fishnet.ai/download (images are 36 GB; labels 10 MB)
  local d="$RAW/fishnet"; mkdir -p "$d"
  wget -q --show-progress -O "$d/foid_labels_v100.zip" https://fishnet-data.s3-us-west-1.amazonaws.com/foid_labels_v100.zip
  unzip -q -o "$d/foid_labels_v100.zip" -d "$d"
  echo "Fishnet labels in $d. For images run: wget https://fishnet-data.s3-us-west-1.amazonaws.com/foid_images_v100.zip"
}

for ds in "$@"; do
  case "$ds" in
    autofish) get_autofish ;;
    deepfish) get_deepfish ;;
    largescale) get_largescale ;;
    fishnet-labels) get_fishnet_labels ;;
    *) echo "unknown dataset: $ds" >&2; exit 1 ;;
  esac
done
