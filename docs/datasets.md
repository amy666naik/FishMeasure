# Datasets

FishMeasure combines four public datasets. Each one answers a different question, and each needs a
different leakage-safe split. Nothing is redistributed in this repository: download the data with
`scripts/download_data.sh` and respect each licence.

| Dataset | What it is | Used for | Labels used | Split unit | Licence |
|---|---|---|---|---|---|
| [AutoFish](https://huggingface.co/datasets/vapaau/autofish) (Bengtson et al., WACVW 2025) | 1,500 conveyor-belt photos of 454 North Sea fish in 25 groups; Set1/Set2 (separated) and All (touching, overlapping) | Main benchmark: segmentation, species, **length against hand measurements** | instance masks, species, fish ID, total length (measured by a biologist, nearest 5 mm) | group; test groups 10, 14, 20, 21, 22 and validation groups 1, 6, 11, 17, 25 as in the paper | CC BY 4.0 |
| [DeepFish](https://doi.org/10.5281/zenodo.6475675) (Garcia-d'Urso et al., Sci. Data 2022) | 1,291 annotated phone photos of fish-market trays, 7,339 fish, 59 Mediterranean species | Segmenter training on phone photos; species classifier; length check against the dataset's tray-homography sizes | instance masks, species, estimated sizes | capture date | CC BY 4.0 |
| [Large-Scale Fish Dataset](https://www.kaggle.com/datasets/crowww/a-large-scale-fish-dataset) (Ulucan et al., ASYU 2020) | Supermarket photos of 9 seafood types, one fish per image, ground-truth masks; augmented copies | Extra segmentation and species variety | masks, species (shrimp dropped) | near-duplicate group (flip/rotation-invariant hash) | see Kaggle page |
| [Fishnet Open Images](https://www.fishnet.ai/download) (The Nature Conservancy, 2022) | Electronic-monitoring photos from longline vessels; crowded decks, rain, glare | Out-of-domain **detection** test under harsh real conditions | boxes only | as released | CC BY-SA 4.0 |

Your own field pilot (see `docs/field_protocol.md`) becomes a fifth dataset with `fishmeasure convert field`.

## Why these splits

* **AutoFish** shows every fish 40 times (20 per side) inside its group, so a random split would put
  the same fish in training and test. The paper's held-out groups are used, which also makes results
  comparable with the published baselines.
* **Large-Scale Fish Dataset** images are augmented (flipped, rotated) copies of fewer originals. A
  rotation/flip-invariant difference hash groups near-duplicates with union-find before splitting.
* **DeepFish** trays from the same day are kept together.

## Converting

Always look at the annotation schema first; the converters detect field names from a list of likely
candidates and stop with a clear message if they cannot.

```bash
fishmeasure inspect data/raw/autofish/annotations.json
fishmeasure convert autofish   --root data/raw/autofish   --out data/processed/autofish.json
fishmeasure convert deepfish   --root data/raw/deepfish   --out data/processed/deepfish.json
fishmeasure convert largescale --root data/raw/largescale --out data/processed/largescale.json --per-class-limit 300
fishmeasure convert fishnet    --root data/raw/fishnet --labels-csv <labels>.csv --images-dir images --out data/processed/fishnet.json
fishmeasure summary data/processed/*.json
```

Overrides when detection fails: `--length-key`, `--fish-id-key` (AutoFish); `--size-id-col`,
`--size-value-col`, `--size-image-col` (DeepFish size CSV); `--image-col`, `--label-col` (Fishnet).

## Caveats worth stating in any write-up

* AutoFish lengths are physical measurements, rounded to the nearest 5 mm, so errors below about
  0.15 cm cannot be resolved.
* DeepFish sizes are **estimates** from a tray homography (validated on three specimens in the paper,
  2.7% mean error), not physical measurements. They test agreement with another image method, not
  accuracy.
* None of these datasets contains Red Sea reef fish. The segmenter is class-agnostic and should
  transfer; the species classifier needs labelled local photos (see the README).
* Fishnet's lengths are unknown, so it only measures whether fish are found in harsh conditions.
