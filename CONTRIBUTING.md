# Help make FishMeasure better

You can help without writing code, and without knowing much about fish.

## Photos

So far FishMeasure has only seen indoor photos of North Sea fish. If you can photograph fish that someone also measures by hand, anywhere in the world, [tell me](https://github.com/amy666naik/FishMeasure/issues/new?template=photos.yml). The boards are ready to print: [A4](docs/boards/board_a4.pdf) for fish up to about 25 cm, [A3](docs/boards/board_a3.pdf) up to about 38 cm. The [field protocol](docs/field_protocol.md) shows how to do it properly, but ten good photos are a start.

## Species

[`configs/species.yaml`](configs/species.yaml) holds a few numbers for each species, so that a length can become a weight. Adding one takes a few minutes on [FishBase](https://www.fishbase.se) and no Python. A test checks that the numbers make sense.

## Code

You need Python 3.10 or newer. The tests need no graphics card, no trained model and no downloads.

```bash
git clone https://github.com/amy666naik/FishMeasure
cd FishMeasure
pip install -e ".[dev,stats]"
pytest
ruff check fishmeasure tests
```

The [open issues](https://github.com/amy666naik/FishMeasure/issues) say what is wanted and which files to look in. Leave a comment before you start a big one, so that two people don't do the same work.

Two rules keep the results honest:

1. **The test fish stay unseen.** Fit on the training groups, choose on the validation groups, and report on the test groups once.
2. **Every number says where it came from**: which photos, how many, and with which masks.

If this is your first pull request, open it early, even half done, and say where you are stuck. I'm a student, so a reply can take a few days, but I read everything.
