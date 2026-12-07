import pytest

from dicim_anomaly import ConfigError, DetectorConfig, TargetSpec

BASE = {
    "inputs": {"categorical": ["program"], "numeric": ["load"]},
    "targets": {"energy": {"column": "energy_wh", "unit": "Wh"}, "time": "duration_s"},
}


def test_from_dict_and_round_trip():
    config = DetectorConfig.from_dict(BASE)
    assert config.inputs == ("program", "load")
    assert config.targets["time"] == TargetSpec("duration_s")
    assert config.combo_columns == ("program", "load")
    assert DetectorConfig.from_dict(config.to_dict()) == config


def test_from_yaml_resolves_data_paths(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "data: {train: data/train.csv}\n"
        "inputs: {numeric: [load]}\n"
        "targets: {energy: energy_wh}\n",
        encoding="utf-8",
    )
    config = DetectorConfig.from_yaml(path)
    assert config.data["train"] == str((tmp_path / "data" / "train.csv").resolve())


@pytest.mark.parametrize(
    "change, message",
    [
        ({"tagrets": {}}, "unknown key"),
        ({"targets": {}}, "at least one target"),
        ({"inputs": {}}, "at least one input"),
        ({"inputs": {"numeric": ["energy_wh"]}}, "both as input and target"),
        ({"model": {"quantiles": [0.9, 0.1]}}, "quantiles"),
        ({"calibration": {"target_rate": 2}}, "target_rate"),
        ({"calibration": {"combo_columns": ["nope"]}}, "combo_columns"),
        ({"group": "load"}, "group column"),
        ({"targets": {"energy": {"unit": "Wh"}}}, "needs a 'column'"),
        ({"targets": {"energy": {"column": "e", "transform": "sqrt"}}}, "transform"),
    ],
)
def test_invalid_configs_fail_loudly(change, message):
    with pytest.raises(ConfigError, match=message):
        DetectorConfig.from_dict({**BASE, **change})
