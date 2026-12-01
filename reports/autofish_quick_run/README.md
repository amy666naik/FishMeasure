# AutoFish quick run: saved numbers

Results of `scripts/quick_run.sh` on a free Colab T4 (Ultralytics 8.4): YOLO11s-seg trained for
25 epochs and YOLO11n-cls for 15 epochs on the 15 AutoFish training groups, evaluated on the five
held-out test groups (10, 14, 20, 21, 22; 300 photos, 3,759 fish).

The per-fish files (`instances.csv`, `robustness_rows.csv`) and the trained weights stayed on the
Colab machine. The numbers here were copied from the run's printed output (`scripts/print_results.py`)
and are rounded as printed. `python scripts/plot_quick_run.py` redraws the figures from them.

| File | Contents |
|---|---|
| `length_by_subset.csv` | Length error with ground-truth masks, predicted masks, and predicted masks + learned correction; all fish, separated (Set1/Set2) and touching (All) |
| `robustness_summary.csv` | Image-settings experiment: length MAPE and share of fish found for 9 conditions x 5 severity levels; for camera tilt also the error without perspective correction |
| `indicators.csv` | Froese (2004) indicators and summed weight from measured vs true lengths, per species |
| `fig_real_conditions.png`, `fig_real_tilt.png` | Figures used in the main README |

Settings of this run's image-settings experiment: the first 10 separated-fish photos of the test split
(120 fish), conditions `gaussian_blur, motion_blur, underexpose, overexpose, glare, sensor_noise,
camera_tilt, downscale, occlusion`, levels 0-4, full pipeline with the learned correction. To repeat it
exactly: `ROBUST_IMAGES=10` and `fishmeasure robustness ... --sample first --perturbations <that list>`.
The current default of `scripts/quick_run.sh` is broader: 25 photos spread over all five test groups,
all 13 conditions.

In this run the two exposure conditions at level 0 differ from the original photo by rounding
(4.44% instead of 4.43%); level 0 now returns the photo unchanged. Cod has no weight because its
length-weight parameters were added to `configs/species.yaml` after the run.
