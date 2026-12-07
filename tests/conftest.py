import pytest

from dicim_anomaly import AnomalyDetector, DetectorConfig
from dicim_anomaly.datasets import make_synthetic

CONFIG = {
    "group": "machine_id",
    "inputs": {"categorical": ["program", "temperature"], "numeric": ["load_kg", "speed_rpm"]},
    "targets": {
        "energy": {"column": "energy_wh", "unit": "Wh", "transform": "log"},
        "cycle_time": {"column": "duration_s", "unit": "s", "transform": "log"},
        "torque": {"column": "torque_max_nm", "unit": "Nm"},
    },
    "model": {"max_iter": 150},
}


@pytest.fixture(scope="session")
def config():
    return DetectorConfig.from_dict(CONFIG)


@pytest.fixture(scope="session")
def train():
    return make_synthetic(40, 120, fault_share=0.01, seed=1, machine_prefix="F")


@pytest.fixture(scope="session")
def healthy():
    return make_synthetic(25, 120, seed=2, machine_prefix="H")


@pytest.fixture(scope="session")
def test_set():
    return make_synthetic(20, 120, fault_share=0.05, seed=3, machine_prefix="T")


@pytest.fixture(scope="session")
def fitted(config, train, healthy):
    return AnomalyDetector(config).fit(train, calibration=healthy)
