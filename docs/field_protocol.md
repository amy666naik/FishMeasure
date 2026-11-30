# Field pilot protocol: how do photo settings change measurement error?

This protocol tests the question in the project brief directly: how do image settings (camera angle,
distance, light, background) change the accuracy of species ID and length from catch photos? It is
designed for one person with a phone, a printed measuring board and a measuring tape, at a landing
site or fish market, in two or three mornings.

## Materials

* Measuring board: `fishmeasure make-board --preset a3 --out board_a3.pdf` (fish up to about 38 cm)
  or `--preset large` (60 x 40 cm, print at a copy shop or tile it). Print at 100% scale and check
  the 10 cm bar with a ruler. Laminate it or put it in a clear sleeve; flatten it on a rigid sheet.
* A fish measuring board or tape for the hand-measured total length (snout to tip of the tail, lobes
  squeezed together, to the nearest 0.5 cm).
* A phone. Record the model in the sheet. Turn off "scene optimisation" and portrait/bokeh modes.
* The randomised data sheet: `fishmeasure field-design --n-fish 30 --config configs/field_design.yaml --out field_sheet.csv`.
* Permission from the market or the fishers, and agreement on how photos will be used.

## Design

Each fish is photographed under every combination of the factors in `configs/field_design.yaml`:

| Factor | Levels | Why |
|---|---|---|
| Camera angle (from vertical) | 0, 20, 40 degrees | Phones are rarely held flat; tests perspective correction |
| Lens height | 50, 100 cm | Distance changes resolution (pixels per cm) |
| Lighting | shade, direct sun | Glare and hard shadows hurt segmentation |
| Background | on the board, on the deck/tray beside it | Clutter, and the fish leaving the calibrated plane |

With 3 x 2 x 2 x 2 = 24 photos per fish, 30 fish give 720 photos. If time is short, use
`--fraction 0.5` (a random half of the combinations per fish, still balanced on average). The fish is
the random effect in the analysis, so **more fish beats more photos of the same fish**: 30 fish across
at least 4 species and a wide size range is a reasonable pilot.

The photo order is randomised in the sheet so light changes during the morning do not line up
with one condition.

## Procedure for one fish

1. Give the fish its ID (F001...) and write the species and the hand-measured total length in the sheet.
2. Lay it flat on its side; straighten it gently; keep fins natural.
3. For each row of that fish in the sheet, set up the condition, take one photo, and write the file
   name in the `image` column. Keep all markers in the frame.
4. Put it back in the catch as agreed with the owner.

## Analysis

```bash
fishmeasure measure field_photos/ --board a3 --out results/field
fishmeasure field-analysis --measurements results/field/measurements.csv --sheet field_sheet.csv --out reports/field
```

`field-analysis` joins predictions to the sheet (largest fish per photo), computes length error per
photo and fits a linear mixed model of absolute percentage error with a random intercept per fish
(`statsmodels`; without it, OLS with fish-clustered standard errors). It writes:

* `error_by_condition.csv`: MAPE and bias with 95% cluster-bootstrap intervals for each level,
* `condition_effects.csv` and `fig_condition_effects.png`: the effect of each factor relative to its
  reference level,
* `fig_field_bland_altman.png` and `FIELD_RESULTS.md`.

The practical output is a short photo guideline ("keep the phone within 20 degrees of vertical,
avoid direct sun or use a shade cloth, keep the fish on the board") backed by effect sizes with
confidence intervals.

## Notes for a Red Sea landing site

* Midday sun on wet fish produces specular glare. Shade or an overcast-style diffuser helps; the
  `glare` perturbation in the robustness experiment estimates how much it matters.
* Many reef fish (groupers, emperors, parrotfish) are deep-bodied; record whether the tail is spread.
* Keep the board clean and dry so markers stay detectable; carry a spare print.
