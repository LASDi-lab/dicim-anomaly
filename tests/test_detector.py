import numpy as np
import pandas as pd
import pytest

from dicim_anomaly import AnomalyDetector, DetectorConfig, load_detector


def test_fit_splits_by_group_without_leakage(config, train):
    detector = AnomalyDetector(config).fit(train)
    assert detector.is_fitted
    assert not detector.train_groups & detector.calibration_groups
    assert detector.metadata["calibrated_on"] == "held-out split"


def test_calibration_rate_close_to_target(fitted):
    for name, stats in fitted.summary()["targets"].items():
        # >=2-of-3 at 0.2 % per criterion: at most 0.2 %, usually 0.1-0.2 %
        assert stats["anomaly_rate"] <= 0.0025, name
        assert 0.6 < stats["interval_coverage"] < 0.95, name


def test_detects_injected_faults_and_few_false_alarms(fitted, test_set):
    scored = fitted.score(test_set)
    truth = scored["injected_fault"]
    for target, fault in [("energy", "energy"), ("cycle_time", "time"), ("torque", "torque")]:
        caught = scored.loc[truth == fault, f"{target}_anomaly"].mean()
        assert caught > 0.8, (target, caught)
    false_alarms = scored.loc[truth == "none", "anomaly"].mean()
    assert false_alarms < 0.02


def test_score_columns_and_predict(fitted, test_set):
    scored = fitted.score(test_set.head(5))
    for column in ["energy_expected", "energy_lower", "energy_upper", "energy_score", "energy_votes",
                   "energy_z_combo", "torque_anomaly", "anomaly", "anomaly_score"]:
        assert column in scored
    assert (scored["energy_lower"] <= scored["energy_upper"]).all()
    predicted = fitted.predict(test_set.head(5).drop(columns=["energy_wh", "duration_s", "torque_max_nm"]))
    np.testing.assert_allclose(predicted["energy_expected"], scored["energy_expected"])


def test_score_one_matches_batch(fitted, test_set):
    row = test_set.iloc[0]
    result = fitted.score_one(
        row[["program", "temperature", "load_kg", "speed_rpm"]].to_dict(),
        {"energy": row.energy_wh, "cycle_time": row.duration_s, "torque_max_nm": row.torque_max_nm},
    )
    batch = fitted.score(test_set.head(1)).iloc[0]
    assert result["targets"]["energy"]["score"] == pytest.approx(batch["energy_score"])
    assert result["anomaly"] == bool(batch["anomaly"])
    with pytest.raises(ValueError, match="missing"):
        fitted.score_one({"program": "eco"}, {})


def test_unseen_category_is_scored(fitted, test_set):
    rows = test_set.head(3).copy()
    rows["program"] = "brand-new-program"
    assert np.isfinite(fitted.score(rows)["energy_score"]).all()


def test_recalibration_rejects_training_machines(fitted, train):
    with pytest.raises(ValueError, match="also used for training"):
        AnomalyDetector(fitted.config).fit(train).calibrate(train)


def test_without_group_column(train):
    config = DetectorConfig.from_dict({
        "inputs": {"numeric": ["load_kg", "speed_rpm"], "categorical": ["program", "temperature"]},
        "targets": {"energy": "energy_wh"},
        "model": {"max_iter": 50},
    })
    detector = AnomalyDetector(config).fit(train.drop(columns="machine_id"))
    assert detector.is_fitted and not detector.train_groups


def test_bad_data_errors(config, train):
    detector = AnomalyDetector(config)
    with pytest.raises(ValueError, match="missing required"):
        detector.fit(train.drop(columns="energy_wh"))
    broken = train.copy()
    broken.loc[3, "load_kg"] = np.nan
    with pytest.raises(ValueError, match="missing value"):
        detector.fit(broken)
    with pytest.raises(RuntimeError, match="not fitted"):
        detector.score(train)


def test_save_and_load_round_trip(fitted, test_set, tmp_path):
    fitted.save(tmp_path / "model")
    assert (tmp_path / "model" / "metadata.json").exists()
    loaded = load_detector(tmp_path / "model")
    pd.testing.assert_frame_equal(loaded.score(test_set), fitted.score(test_set))


def test_log_transform_reports_original_units_and_rejects_negatives(fitted, test_set):
    scored = fitted.score(test_set.head(20))
    np.testing.assert_allclose(scored["energy_residual"], scored["energy_wh"] - scored["energy_expected"])
    assert scored["energy_expected"].median() > 100  # Wh, not log units
    negative = test_set.head(2).copy()
    negative["energy_wh"] = -1.0
    with pytest.raises(ValueError, match="negative"):
        fitted.score(negative)


def test_log_transform_catches_relative_faults_on_small_values(config, train, healthy, test_set):
    # Cold washes use little energy, so +35 % is small in Wh; without the log transform the
    # absolute global sigma (set by hot washes) misses it.
    cold = (test_set["injected_fault"] == "energy") & (test_set["temperature"] == 20)
    assert cold.sum() > 0
    raw = config.to_dict()
    raw["targets"] = {"energy": {"column": "energy_wh"}}
    absolute = AnomalyDetector(DetectorConfig.from_dict(raw)).fit(train, calibration=healthy)
    relative = AnomalyDetector(config).fit(train, calibration=healthy)
    assert relative.score(test_set)["energy_anomaly"][cold].mean() > absolute.score(test_set)["energy_anomaly"][cold].mean()


def test_tiny_dataset_still_fits():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"x": rng.uniform(0, 1, 30)})
    frame["y"] = 2 * frame.x + rng.normal(0, 0.1, 30)
    config = DetectorConfig.from_dict({"inputs": {"numeric": ["x"]}, "targets": {"y": "y"}})
    assert AnomalyDetector(config).fit(frame).is_fitted
