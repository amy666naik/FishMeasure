# FishMeasure

**Species identification and calibrated length measurement of fish from catch photos, with a built-in experiment on how photo conditions affect accuracy.**

[![tests](https://github.com/amy666naik/FishMeasure/actions/workflows/ci.yml/badge.svg)](https://github.com/amy666naik/FishMeasure/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amy666naik/FishMeasure/blob/main/notebooks/FishMeasure_Colab.ipynb)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Small-scale and reef fisheries are hard to monitor: catches are landed at many sites, and measuring
every fish by hand is slow. A phone photo of the catch on a printed board can give the species and
total length of every fish, and from those, biomass and simple sustainability indicators. FishMeasure
is an open, tested pipeline for that, built around three questions:

1. **Which fish, and how long?** Class-agnostic instance segmentation, a species classifier, and length
   measured on the physical plane after removing perspective and lens distortion.
2. **How much do photo conditions matter?** A controlled image-settings experiment (tilt, distance, blur,
   exposure, glare, occlusion, ...) on held-out photos, and a field protocol to test the same thing
   with real photos and a mixed-effects analysis.
3. **Does the error matter for management?** Lengths become weights (FishBase length-weight relations)
   and Froese (2004) indicators, and a sensitivity analysis shows how a measurement bias shifts them.

![FishMeasure on a synthetic test photo](docs/img/demo_synthetic.jpg)
<sub>Synthetic test photo taken at a 30 degree tilt, measured from the printed ArUco board. Masks here are ground truth (geometry demo); white lines are the measured midlines.</sub>

## How it works

```mermaid
flowchart LR
    A[Catch photo<br/>with printed board] --> B[ArUco markers<br/>-> plane homography]
    A --> C[Instance segmentation<br/>class-agnostic YOLO11-seg]
    C --> D[Canonical crop<br/>-> species classifier]
    C --> E[Mask contours -> plane cm<br/>midline total length]
    B --> E
    E --> F[Learned correction<br/>fitted on training groups]
    D --> G[Per-fish table<br/>species, length, weight]
    F --> G
    G --> H[Catch summary<br/>biomass, Pmat, Popt, Pmega]
```

* **Two-stage recognition.** Public datasets label different species, so one segmenter learns "where is a
  fish" from every mask dataset, and a crop classifier learns "which species" on a merged taxonomy.
  Adding Red Sea species means retraining only the classifier.
* **Measurement on the plane.** Mask contours are mapped point by point to the board plane (cm), then
  re-rasterised at 0.5 mm. The midline follows bent fish: the central 70% of the skeleton's longest
  path, closed at each end at the midpoint of the furthest points on either side of the body axis
  (the two tail-lobe tips), which matches the total-length convention. Details: [docs/method.md](docs/method.md).
* **Leakage-safe evaluation.** AutoFish is split by group (each fish appears 40 times), using the paper's
  held-out groups; augmented Large-Scale Fish images are grouped by a flip/rotation-invariant hash
  before splitting; DeepFish by capture date.
* **Statistics.** Cluster-bootstrap CIs, Bland-Altman agreement, paired method tests, and a mixed model
  (random intercept per fish) for the field pilot.

## Results so far: measurement geometry (synthetic benchmark)

These come from `fishmeasure synthetic-benchmark` (2.4 minutes on a laptop CPU): 357 fish-shaped
objects of exactly known length on a 60 x 40 cm board, photographed by a virtual camera at 0-40 degree
tilt, measured with **ground-truth masks**. They test the calibration and length code, not the neural
networks. Full tables: [reports/synthetic_benchmark/RESULTS.md](reports/synthetic_benchmark/RESULTS.md).

| Finding | Number (MAPE, 95% CI) |
|---|---|
| Board homography keeps length error flat across tilt | 0.21% (0.16-0.26) at 0 deg, 0.19% (0.14-0.24) at 40 deg |
| A marker used only as a scale bar breaks down with tilt | 0.32% at 0 deg, **9.18% (7.34-10.92) at 40 deg** |
| On bent fish (45-110 degree bend) the midline follows the body | midline 0.55% (0.49-0.61) vs straight calliper (Feret) 2.79% (2.49-3.09) |
| Masks that are too tight cost more than masks that are too loose | 0.44 mm erosion: -1.4%; 1.3 mm erosion: -4.5%; 1.3 mm dilation: +1.2% |
| Board detection survives exposure, noise, JPEG, glare and 5x downscaling; fails under heavy blur | detected in 0% of photos at the strongest Gaussian and motion blur levels |

<p>
<img src="reports/synthetic_benchmark/fig_tilt_calibration.png" width="49%">
<img src="reports/synthetic_benchmark/fig_length_methods.png" width="49%">
</p>

The erosion result matters for model training: under-segmented fin tips shorten the measured fish
much faster than the boundary error itself suggests, which is one reason for the learned correction.

## Results on real data (quick run)

First real-data results, from the [quick Colab run](https://colab.research.google.com/github/amy666naik/FishMeasure/blob/main/notebooks/FishMeasure_Colab_quick.ipynb)
on a free T4 GPU (`scripts/quick_run.sh`): AutoFish only, YOLO11s-seg for 25 epochs and YOLO11n-cls
for 15 epochs, trained on the 15 training groups and evaluated on the 5 held-out test groups
(10, 14, 20, 21, 22): 300 photos, 3,759 fish.

| AutoFish test groups | Result |
|---|---|
| Fish found (recall / precision, mask IoU >= 0.5) | 99.3% / 97.9% |
| Mask mAP50-95 / mAP50 (Ultralytics metric) | 93.6 / 98.9 |
| Species accuracy in the full pipeline (6 classes) | 99.6% |
| Length, predicted masks | MAE 1.36 cm (95% CI 1.21-1.52), MAPE 4.1%, median error 0.58 cm |
| Length, predicted masks + learned correction | **MAE 1.11 cm (95% CI 1.03-1.20), MAPE 3.6% (3.3-3.8)**, bias +0.18 cm |
| Learned correction on validation groups | MAE 1.18 -> 0.76 cm |

Scale: 24.8 px/cm, fitted on 5,374 separated fish from the training groups only. Confidence intervals
are cluster-bootstrap intervals with photos as clusters.

For context, the AutoFish paper (Bengtson et al., 2025) reports, on the same test groups with predicted
masks, a length MAE of 0.99 cm (3.10%) for its best model (MobileNetV2 regression) and 1.51 cm
(4.59%) for its skeleton baseline, and a best mask mAP of 89.15 (Swin-B). The mAP values come from
different evaluation code, so they are not directly comparable.

Still to run on real photos: the image-settings experiment and the fisheries indicators (the Colab
runtime disconnected during that step), the separated-vs-touching breakdown, and the full notebook
with DeepFish and the Large-Scale Fish Dataset.

## Quick start

```bash
git clone https://github.com/amy666naik/FishMeasure.git && cd FishMeasure
pip install -e ".[train,stats]"        # core only: pip install -e .
pytest                                 # 60+ tests, no GPU or downloads needed

# geometry check and a tiny synthetic dataset, no models needed
fishmeasure synthetic-benchmark --out reports/synthetic_benchmark
fishmeasure make-synthetic --out data/synthetic
fishmeasure evaluate --manifest data/synthetic/manifest.json --split test \
    --oracle-masks --oracle-species --board data/synthetic/board.yaml --cls "" --out reports/synthetic_eval

# print a measuring board (check the 10 cm bar after printing)
fishmeasure make-board --preset a3 --out board_a3.pdf

# measure your own photos once models are trained
fishmeasure measure photos/ --board a3 --out results/
streamlit run app/streamlit_app.py      # interactive demo (pip install -e ".[app]")
```

## Reproducing the study

```bash
bash scripts/download_data.sh autofish deepfish largescale
fishmeasure convert autofish   --root data/raw/autofish   --out data/processed/autofish.json
fishmeasure convert deepfish   --root data/raw/deepfish   --out data/processed/deepfish.json
fishmeasure convert largescale --root data/raw/largescale --out data/processed/largescale.json --per-class-limit 300
fishmeasure fit-scale --manifest data/processed/autofish.json --split train --out data/processed/autofish_scale.json

fishmeasure export-yolo  --manifest data/processed/autofish.json --manifest data/processed/deepfish.json \
    --manifest data/processed/largescale.json --out data/yolo_seg --eval-dataset autofish
fishmeasure export-crops --manifest data/processed/autofish.json --manifest data/processed/deepfish.json \
    --manifest data/processed/largescale.json --out data/crops
fishmeasure train-seg --data data/yolo_seg/data.yaml
fishmeasure train-cls --data data/crops

fishmeasure fit-corrector --manifest data/processed/autofish.json --calib data/processed/autofish_scale.json
fishmeasure evaluate   --manifest data/processed/autofish.json --split test --corrector models/length_corrector.joblib \
    --calib data/processed/autofish_scale.json --out reports/autofish_test
fishmeasure robustness --manifest data/processed/autofish.json --split test --corrector models/length_corrector.joblib \
    --calib data/processed/autofish_scale.json --out reports/robustness
fishmeasure indicators --instances reports/autofish_test/instances.csv --out reports/indicators
```

## Datasets

| Dataset | Role | Length labels | Licence |
|---|---|---|---|
| [AutoFish](https://huggingface.co/datasets/vapaau/autofish) | main benchmark, 454 fish, 25 groups | hand-measured total length | CC BY 4.0 |
| [DeepFish (Sci. Data 2022)](https://doi.org/10.5281/zenodo.6475675) | phone photos of market trays, 59 species | tray-homography estimates | CC BY 4.0 |
| [Large-Scale Fish Dataset](https://www.kaggle.com/datasets/crowww/a-large-scale-fish-dataset) | extra species and backgrounds | none | see Kaggle |
| [Fishnet Open Images](https://www.fishnet.ai/download) | detection in harsh deck conditions | none (boxes only) | CC BY-SA 4.0 |

Splits, caveats and conversion details: [docs/datasets.md](docs/datasets.md). No data is stored in this repository.

## The image-settings experiment

**Controlled perturbations** (`fishmeasure robustness`): every held-out photo is re-processed at five
severity levels of 13 conditions: Gaussian and motion blur, under- and over-exposure, low contrast,
sensor noise, JPEG compression, colour cast, specular glare, camera tilt, in-plane rotation,
resolution (distance) and occlusion. Geometric changes transform the ground truth and the calibration
exactly; for camera tilt every fish is also measured *without* perspective correction. Outputs are
recall, species accuracy and length MAPE with cluster-bootstrap CIs per condition and level.

**Field pilot** ([docs/field_protocol.md](docs/field_protocol.md)): a randomised photo schedule
(`fishmeasure field-design`) crossing phone angle, height, lighting and background for each
hand-measured fish, analysed with a mixed model (`fishmeasure field-analysis`). The output is a photo
guideline backed by effect sizes.

## From lengths to sustainability indicators

`fishmeasure indicators` compares, per species, what a monitoring programme would conclude from
hand-measured and from FishMeasure lengths: biomass, % mature (Pmat), % at optimum length (Popt) and
% mega-spawners (Pmega), using FishBase parameters in [configs/species.yaml](configs/species.yaml). It
also plots how each indicator moves under a systematic length bias of -10% to +10%, which turns
"MAPE" into an accuracy requirement for a specific management question.

## Adapting to Red Sea species

None of the public datasets contains Red Sea reef fish. The plan this code supports:

1. Photograph landed fish on the printed board following the field protocol.
2. Label masks with SAM-assisted tools (e.g. CVAT or Label Studio) and export COCO; add species names
   and FishBase parameters to `configs/species.yaml`.
3. Convert, then retrain the **classifier** (the class-agnostic segmenter usually transfers; fine-tune it
   if masks look poor) and re-run `evaluate`, `robustness` and `indicators`.

## Repository layout

```
fishmeasure/            calibration.py, measure.py      plane calibration and length geometry
                        models.py, pipeline.py          segmenter / classifier wrappers, inference
                        evaluation.py, stats.py         matching, metrics, bootstrap, mixed models
                        perturb.py, experiments.py      image-settings experiment, synthetic benchmark, field analysis
                        fisheries.py, length_model.py   indicators, weights, learned length correction
                        data/                           dataset converters, leakage-safe splits, YOLO export
configs/                species taxonomy + FishBase parameters, field design
docs/                   method, datasets, field protocol
notebooks/              end-to-end Colab notebook
app/                    Streamlit demo
reports/                generated results (synthetic benchmark included)
tests/                  pytest suite (runs in CI without PyTorch)
```

## Limitations

* The geometry is validated on synthetic photos; real-data accuracy depends on the trained models and
  must be read from `reports/` after training.
* The plane assumption holds for fish lying flat on the board; deep-bodied or curled fish, and fish
  off the board, add error that the field pilot is designed to measure.
* DeepFish sizes are image-based estimates, not physical measurements.
* FishBase parameters are species-level defaults; stock-specific values should replace them for real
  management advice.

## Acknowledgements and citation

Built on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), OpenCV, scikit-image and
scikit-learn. Dataset credits: Bengtson et al. (AutoFish, 2025), Garcia-d'Urso et al. (DeepFish, 2022),
Ulucan et al. (Large-Scale Fish Dataset, 2020), The Nature Conservancy (Fishnet, 2022). Fisheries
methods: Froese (2004), Froese & Binohlan (2000), Froese, Thorson & Reyes (2014). Full references in
[docs/method.md](docs/method.md).

```bibtex
@software{naik2026fishmeasure,
  author = {Naik, Ameena},
  title  = {FishMeasure: species identification and calibrated length measurement of fish from catch photos},
  year   = {2026},
  url    = {https://github.com/amy666naik/FishMeasure}
}
```

MIT licence. Datasets keep their own licences.
