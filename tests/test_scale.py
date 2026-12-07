import numpy as np
import pandas as pd
import pytest

from dicim_anomaly.scale import (
    ComboBinner,
    consensus_from_ratios,
    quantile_width_to_sigma,
    require_columns,
    require_finite,
    robust_std,
)


def test_robust_std_matches_normal_sigma_and_ignores_outliers():
    rng = np.random.default_rng(0)
    values = rng.normal(0, 2.0, 20_000)
    assert robust_std(values) == pytest.approx(2.0, rel=0.03)
    contaminated = np.concatenate([values, np.full(200, 1_000.0)])
    assert robust_std(contaminated) == pytest.approx(2.0, rel=0.05)


def test_robust_std_falls_back_when_mad_is_zero():
    assert robust_std([1.0, 1.0, 1.0, 5.0]) > 0
    with pytest.raises(ValueError):
        robust_std([])
    with pytest.raises(ValueError):
        robust_std([1.0, np.nan])


def test_quantile_width_for_10_90_is_2563():
    assert quantile_width_to_sigma(0.1, 0.9) == pytest.approx(2.563, abs=1e-3)


def test_consensus_is_second_largest_and_two_vote_rule():
    ratios = np.array([[0.5, 1.2, 2.0], [1.5, 0.9, 0.2], [1.0, 1.0, 0.0]])
    score, alert = consensus_from_ratios(ratios)
    np.testing.assert_allclose(score, [1.2, 0.9, 1.0])
    assert alert.tolist() == [True, False, True]
    with pytest.raises(ValueError):
        consensus_from_ratios(np.ones((2, 2)))


def test_combo_binner_keys_and_open_outer_edges():
    frame = pd.DataFrame({"prog": ["a", "b"] * 50, "load": np.linspace(0, 10, 100)})
    binner = ComboBinner.fit(frame, categorical=["prog"], numeric=["load"], n_bins=4)
    keys = binner.keys(frame)
    assert keys.nunique() == 8
    outside = binner.keys(pd.DataFrame({"prog": ["a", "a"], "load": [-100.0, 100.0]}))
    assert outside.iloc[0] == keys.iloc[0] and outside.iloc[1] == keys.iloc[-2]


def test_combo_binner_constant_column_and_no_columns():
    frame = pd.DataFrame({"x": [3.0] * 10})
    assert ComboBinner.fit(frame, [], ["x"]).keys(frame).nunique() == 1
    assert (ComboBinner.fit(frame, [], []).keys(frame) == "all").all()


def test_require_helpers():
    frame = pd.DataFrame({"a": [1.0, np.inf], "b": ["x", None]})
    with pytest.raises(ValueError, match="missing required"):
        require_columns(frame, ["c"])
    with pytest.raises(ValueError, match="non-finite"):
        require_finite(frame, ["a"])
    with pytest.raises(ValueError, match="missing value"):
        require_finite(frame, ["b"])
