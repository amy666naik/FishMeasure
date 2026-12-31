from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fishmeasure.fisheries import (
    SpeciesParams,
    catch_summary,
    froese_indicators,
    indicator_sensitivity,
    length_frequency,
    load_species_params,
)
from fishmeasure.stats import bland_altman, bootstrap_ci, cluster_robust_ols, length_errors, mixed_model, paired_comparison


def test_length_errors():
    e = length_errors([11, 19, 31], [10, 20, 30])
    assert e["n"] == 3
    assert e["mae_cm"] == pytest.approx(1.0)
    assert e["bias_cm"] == pytest.approx(1 / 3)
    assert e["within_1cm_pct"] == pytest.approx(100.0)


def test_bootstrap_ci_contains_mean_and_is_reproducible():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(5, 1, 200), "g": np.repeat(np.arange(40), 5)})
    a = bootstrap_ci(df, lambda d: d["x"].mean(), cluster="g", n_boot=300, seed=1)
    b = bootstrap_ci(df, lambda d: d["x"].mean(), cluster="g", n_boot=300, seed=1)
    assert a == b
    assert a[1] < a[0] < a[2]


def test_bland_altman_detects_bias():
    t = np.linspace(10, 50, 50)
    p = t * 1.05
    ba = bland_altman(p, t)
    assert ba["mean_diff_cm"] > 0
    assert ba["prop_bias_slope"] > 0 and ba["prop_bias_p"] < 1e-6


def test_paired_comparison():
    rng = np.random.default_rng(1)
    a = np.abs(rng.normal(0, 1, 60))
    r = paired_comparison(a, a + 0.5)
    assert r["median_diff"] < 0 and r["p_value"] < 1e-6


def test_condition_effects_recovered():
    rng = np.random.default_rng(2)
    rows = []
    for f in range(30):
        fish_eff = rng.normal(0, 0.5)
        for angle in (0, 20, 40):
            for light in ("shade", "sun"):
                y = 1.0 + 0.08 * angle + (0.7 if light == "sun" else 0) + fish_eff + rng.normal(0, 0.3)
                rows.append({"fish_id": f, "angle_deg": angle, "lighting": light, "ape": y})
    df = pd.DataFrame(rows)
    for fn in (cluster_robust_ols, mixed_model):
        c = fn(df, "ape", ["angle_deg", "lighting"], "fish_id").set_index("term")
        assert c.loc["angle_deg[40]", "estimate"] == pytest.approx(3.2, abs=0.35)
        assert c.loc["lighting[sun]", "estimate"] == pytest.approx(0.7, abs=0.25)
        assert c.loc["angle_deg[40]", "ci_low"] > 0


def test_froese_indicators_by_hand():
    p = SpeciesParams("X", lmax_cm=None, lm_cm=20.0)
    # supply lopt directly through lmax: choose lmax so that lopt is known
    p = SpeciesParams("X", lmax_cm=60.0, lm_cm=20.0)
    lopt = p.lopt_cm
    L = np.array([10, 19.9, 20, 25, 0.95 * lopt, 1.05 * lopt, 1.2 * lopt, 1.3 * lopt])
    r = froese_indicators(L, p)
    assert r["p_mat"] == pytest.approx(100 * 6 / 8)
    assert r["p_opt"] == pytest.approx(100 * 2 / 8)
    assert r["p_mega"] == pytest.approx(100 * 2 / 8)


def test_froese_binohlan_equations():
    p = SpeciesParams("cod", lmax_cm=200.0)
    linf = 10 ** (0.044 + 0.9841 * np.log10(200))
    assert p.linf_cm == pytest.approx(linf)
    assert p.lopt_cm == pytest.approx(10 ** (1.0421 * np.log10(linf) - 0.2742))
    assert p.lmat_cm == pytest.approx(10 ** (0.8979 * np.log10(linf) - 0.0782))


def test_weight_and_summary():
    p = SpeciesParams("H", lmax_cm=112, lm_cm=34.9, lwr_a=0.00661, lwr_b=3.08)
    assert p.weight_g(30.0) == pytest.approx(0.00661 * 30 ** 3.08)
    df = pd.DataFrame({"species": ["H", "H", "Y"], "length_cm": [30.0, 40.0, 12.0]})
    s = catch_summary(df, {"H": p}).set_index("species")
    assert s.loc["H", "n"] == 2
    assert s.loc["H", "total_weight_kg"] > 0
    assert np.isnan(s.loc["Y"].get("total_weight_kg", np.nan))


def test_sensitivity_zero_bias_is_zero_change():
    p = SpeciesParams("H", lmax_cm=112, lm_cm=34.9)
    L = np.random.default_rng(3).uniform(20, 60, 300)
    t = indicator_sensitivity(L, p)
    row = t.loc[t["bias_pct"].abs().idxmin()]
    assert row["d_p_mat"] == pytest.approx(0.0)
    assert t["d_p_mat"].iloc[-1] >= 0  # over-measuring can only raise % mature


def test_length_frequency_counts():
    lf = length_frequency([10.2, 10.7, 11.5, 13.0], bin_cm=1.0)
    assert lf["count"].sum() == 4


SPECIES = load_species_params(Path(__file__).parent.parent / "configs" / "species.yaml")


@pytest.mark.parametrize("name", SPECIES)
def test_the_numbers_of_a_species_make_sense(name):
    """Catches a swapped column or a slipped decimal when somebody adds a species."""
    p = SPECIES[name]
    assert p.common_name and p.source, "say what the fish is called and where the numbers are from"
    assert 0 < p.lm_cm < p.lmax_cm < 2000
    assert 2.5 < p.lwr_b < 3.5
    heavy = p.weight_g(p.lmax_cm) / p.lmax_cm ** 3  # 0.01 is an ordinary fish, an eel is near 0.001 and a pufferfish near 0.03
    assert 0.0005 < heavy < 0.05
