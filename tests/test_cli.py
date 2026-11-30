import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from fishmeasure.cli import main
from fishmeasure.length_model import LengthCorrector


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    r = CliRunner().invoke(main, ["make-synthetic", "--out", str(d), "--n-images", "10", "--seed", "3"])
    assert r.exit_code == 0, r.output
    return d


def test_evaluate_with_oracle_masks(synth, tmp_path):
    out = tmp_path / "eval"
    r = CliRunner().invoke(main, ["evaluate", "--manifest", str(synth / "manifest.json"), "--split", "test",
                                  "--oracle-masks", "--oracle-species", "--board", str(synth / "board.yaml"),
                                  "--cls", "", "--out", str(out)])
    assert r.exit_code == 0, r.output
    s = json.loads((out / "summary.json").read_text())
    assert s["recall"] == 1.0
    assert s["mape_pct"] < 2.0
    assert (out / "RESULTS.md").exists() and (out / "fig_bland_altman.png").exists()


def test_robustness_and_indicators(synth, tmp_path):
    out = tmp_path / "rob"
    r = CliRunner().invoke(main, ["robustness", "--manifest", str(synth / "manifest.json"), "--split", "test",
                                  "--oracle-masks", "--oracle-species", "--board", str(synth / "board.yaml"),
                                  "--cls", "", "--subset", "", "--max-images", "1",
                                  "--perturbations", "camera_tilt,occlusion", "--out", str(out)])
    assert r.exit_code == 0, r.output
    s = pd.read_csv(out / "robustness_summary.csv")
    tilt = s[(s["perturbation"] == "camera_tilt") & (s["level"] == 4)].iloc[0]
    assert tilt["mape_pct"] < tilt["mape_naive_pct"]  # perspective correction helps
    occ = s[s["perturbation"] == "occlusion"].sort_values("level")
    assert occ["bias_pct"].iloc[-1] < occ["bias_pct"].iloc[0]  # hidden tails shorten fish


def test_board_design_and_field_analysis(tmp_path):
    runner = CliRunner()
    r = runner.invoke(main, ["make-board", "--preset", "a4", "--out", str(tmp_path / "b.pdf")])
    assert r.exit_code == 0 and (tmp_path / "b.pdf").exists() and (tmp_path / "b.yaml").exists()
    r = runner.invoke(main, ["field-design", "--n-fish", "6", "--out", str(tmp_path / "sheet.csv")])
    assert r.exit_code == 0
    sheet = pd.read_csv(tmp_path / "sheet.csv")
    assert len(sheet) == 6 * 24 and sheet["shot"].is_unique
    # simulate a pilot: error grows with angle and in direct sun
    rng = np.random.default_rng(0)
    sheet["image"] = [f"IMG_{i}.jpg" for i in range(len(sheet))]
    tl = {f: rng.uniform(15, 50) for f in sheet["fish_id"].unique()}
    sheet["true_tl_cm"] = sheet["fish_id"].map(tl)
    err = 0.0005 * sheet["angle_deg"] ** 2 + np.where(sheet["lighting"] == "direct_sun", 0.02, 0.0)
    meas = pd.DataFrame({"image": sheet["image"], "length_cm": sheet["true_tl_cm"] * (1 + err + rng.normal(0, 0.005, len(sheet))),
                         "area_cm2": 100.0})
    sheet.to_csv(tmp_path / "sheet.csv", index=False)
    meas.to_csv(tmp_path / "meas.csv", index=False)
    r = runner.invoke(main, ["field-analysis", "--measurements", str(tmp_path / "meas.csv"), "--sheet",
                             str(tmp_path / "sheet.csv"), "--out", str(tmp_path / "field")])
    assert r.exit_code == 0, r.output
    eff = pd.read_csv(tmp_path / "field" / "condition_effects.csv").set_index("term")
    assert eff.loc["angle_deg[40]", "estimate"] > eff.loc["angle_deg[20]", "estimate"] > 0
    assert eff.loc["lighting[shade]", "estimate"] < 0  # reference level is direct_sun (alphabetical)


def test_length_corrector_learns_a_systematic_bias():
    rng = np.random.default_rng(1)
    n = 600
    true = rng.uniform(15, 50, n)
    frag = rng.random(n) < 0.3
    raw = np.where(frag, true * 0.85, true * 1.0) * (1 + rng.normal(0, 0.01, n))
    df = pd.DataFrame({"true_length_cm": true, "length_raw_cm": raw, "midline_cm": raw, "feret_cm": raw * 0.99,
                       "minrect_cm": raw * 0.98, "pca_cm": raw * 0.98, "straightness": 0.99,
                       "n_components": np.where(frag, 2, 1), "fragmented": frag.astype(float),
                       "width_ratio": 0.2, "fill_ratio": 0.7, "score": 0.9})
    tr, va = df.iloc[:400], df.iloc[400:]
    c = LengthCorrector().fit(tr, va)
    assert c.report["use_corrector"]
    assert c.report["val_mae_corrected_cm"] < 0.5 * c.report["val_mae_raw_cm"]
