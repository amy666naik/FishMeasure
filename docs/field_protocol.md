# Field pilot protocol: how do photo settings change measurement error?

This protocol answers one question with real fish: how do image settings (camera angle, distance,
light, background) change the accuracy of species ID and length from catch photos? It is
designed for one person with a phone, a printed measuring board and a measuring tape, at a landing
site or fish market, in two or three mornings.

## Materials

* Measuring board: [A3](boards/board_a3.pdf) (fish up to about 38 cm), [A4](boards/board_a4.pdf) (up to about 25 cm)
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

## What the AutoFish photos already suggest

The image-settings experiment on real AutoFish photos (README, "Image-settings experiment on real
photos") gives starting hypotheses for the pilot:

* Without perspective correction, length error grows from 4.4% to 12.7% at 20 degrees of tilt and
  27.5% at 40 degrees; with it, it stays at 4.4-5.5%. Keep the markers in every photo.
* Motion blur is the largest photo effect: a streak of about 2% of the frame width loses a quarter of
  the fish. Hold the phone still and avoid dim light that forces long exposures.
* Exposure, glare spots and lower resolution barely changed the error on those indoor photos. The
  lighting factor tests whether that holds in direct sun.
* Touching fish are measured nearly four times worse than separated ones (6.6% vs 1.7%), so lay the
  fish apart on the board.

## Notes for a Red Sea landing site

* Midday sun on wet fish produces specular glare. Shade or an overcast-style diffuser helps. Simulated
  glare spots barely mattered on the AutoFish photos (4.4% to 4.8% error), but real sun glare on wet
  fish is stronger and covers more of the body, so the pilot measures it directly.
* Many reef fish (groupers, emperors, parrotfish) are deep-bodied; record whether the tail is spread.
* Keep the board clean and dry so markers stay detectable; carry a spare print.
