# Method

## 1. Two-stage recognition

The public datasets label different species and use different cameras, so one model is not asked to
do everything:

1. **Class-agnostic instance segmentation** (Ultralytics YOLO11-seg) finds every fish and outlines it.
   It is trained on all mask datasets together (AutoFish, DeepFish, Large-Scale Fish), so it sees
   conveyor belts, market trays and supermarket counters.
2. **Species classification** on a canonical crop of each fish: the mask's bounding box plus a margin,
   background greyed out, body axis rotated to horizontal (`models.canonical_crop`). The classifier
   (YOLO11-cls) is trained on the merged taxonomy (`configs/species.yaml` maps dataset labels to
   species; horse mackerel from AutoFish and from the Large-Scale dataset become one class).

Adding Red Sea species later only needs the classifier retrained. A single-stage, one-class-per-
species segmenter can be exported with `export-yolo --species` as an ablation.

## 2. Calibration: pixels to centimetres on the fish's plane

`Calibration` stores a homography `H` from undistorted image pixels to plane coordinates in cm, and
optionally camera intrinsics `K` and distortion. Sources:

* **Measuring board**: several ArUco markers at known positions. All detected corners (4 per marker)
  give an over-determined homography (RANSAC when 3 or more markers are found). This removes
  perspective from a tilted phone.
* **Single marker**: homography from one marker's 4 corners; accurate near the marker, worse far away.
* **Checkerboard** (AutoFish provides calibration images): intrinsics, lens distortion and the plane
  homography.
* **Fixed scale fitted on training data** (`fit-scale`): least-squares pixels-per-cm through the origin
  from training fish only, for fixed overhead cameras.

## 3. Length from a mask

The mask's contours (outer boundaries and holes) are mapped point by point to the plane, then
re-rasterised at 20 px/cm (0.5 mm). Every estimator below therefore works on a perspective-free,
undistorted, metric mask.

* **Midline (default)**: longest geodesic path through the morphological skeleton (Dijkstra on the
  8-connected skeleton graph), smoothed and resampled. The skeleton wanders into one tail lobe and
  stops short of the snout, so only its central 70% is kept. At each end, the boundary points that
  belong to that end are split by side of the body axis; the furthest point on each side is found
  (the two lobe tips at the tail) and the end point is their midpoint. This reproduces the total-
  length convention (lobes squeezed onto the axis) and follows bent fish.
* **Feret**: maximum calliper distance. **Minimum rectangle**: long side of the minimum-area rotated
  rectangle. **PCA**: extent along the principal axis. These under-read bent fish.
* **Occlusion**: if the mask splits into parts (largest part under 90% of the area), the length falls
  back to the Feret span over all visible parts and the fish is flagged `fragmented`.

## 4. Learned correction (optional)

Predicted masks have systematic errors (fins cut off, tails hidden by other fish). A gradient-boosted
regressor predicts `log(true / geometric length)` from scale-free shape ratios of the predicted mask
(Feret/midline, width/length, fill ratio, fragmentation, detector score). It is fitted on training
groups, kept only if it lowers validation MAE, and applied to test groups only.

## 5. Statistics

* Cluster bootstrap CIs (photos or fish resampled as wholes, 1,000 resamples).
* Bland-Altman limits of agreement with a regression test for proportional bias.
* Mixed model of absolute percentage error with a random intercept per fish for the field pilot.

## 6. Fisheries indicators

`W = a * L^b` with FishBase Bayesian length-weight parameters gives biomass. Froese (2004) indicators
use length at maturity `Lm` (FishBase) and `Lopt` from `Linf` (Froese & Binohlan 2000:
`log Linf = 0.044 + 0.9841 log Lmax`, `log Lopt = 1.0421 log Linf - 0.2742`). `indicator_sensitivity`
re-computes Pmat, Popt and Pmega after a systematic length bias, which turns a measurement error into
its consequence for a management indicator.

## References

* Bengtson S.H. et al. (2025) AutoFish: Dataset and Benchmark for Fine-grained Analysis of Fish. WACV Workshops.
* Garcia-d'Urso N. et al. (2022) The DeepFish computer vision dataset for fish instance segmentation, classification, and size estimation. Scientific Data 9 (2022).
* Ulucan O., Karakaya D., Turkan M. (2020) A Large-Scale Dataset for Fish Segmentation and Classification. ASYU.
* Kay J., Merrifield M. (2021) The Fishnet Open Images Database. CVPR Workshops (FGVC8).
* Froese R. (2004) Keep it simple: three indicators to deal with overfishing. Fish and Fisheries 5:86-91.
* Froese R., Binohlan C. (2000) Empirical relationships to estimate asymptotic length, length at first maturity and length at maximum yield per recruit in fishes. Journal of Fish Biology 56:758-773.
* Froese R., Thorson J.T., Reyes R.B. (2014) A Bayesian approach for estimating length-weight relationships in fishes. Journal of Applied Ichthyology 30:78-85.
