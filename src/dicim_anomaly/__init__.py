"""dicim-anomaly: learn the expected value of a measurement from its settings and flag deviations."""

__version__ = "0.1.0"

from dicim_anomaly.config import (  # noqa: E402
    CalibrationParams,
    ConfigError,
    DetectorConfig,
    ModelParams,
    TargetSpec,
)
from dicim_anomaly.detector import AnomalyDetector  # noqa: E402
from dicim_anomaly.io import load_detector, read_table  # noqa: E402

__all__ = [
    "AnomalyDetector",
    "CalibrationParams",
    "ConfigError",
    "DetectorConfig",
    "ModelParams",
    "TargetSpec",
    "load_detector",
    "read_table",
    "__version__",
]
