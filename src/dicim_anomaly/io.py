"""Reading tables and saving/loading fitted detectors.

A saved detector is a directory with two files:

* ``detector.joblib`` - the fitted detector (models and calibration);
* ``metadata.json``   - a human-readable summary: configuration, cutoffs, rates.

``joblib`` files are pickles: load only detectors you trust, and with the same
scikit-learn version they were saved with (recorded in ``metadata.json``).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import pandas as pd
import sklearn

FORMAT_VERSION = 1
MODEL_FILE = "detector.joblib"
METADATA_FILE = "metadata.json"


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Parquet file into a DataFrame."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"unsupported file type {path.suffix!r}; use .csv or .parquet")


def write_table(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".parquet", ".pq"}:
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, index=False)


def save_detector(detector, directory: str | Path) -> Path:
    if not detector.is_fitted:
        raise RuntimeError("only a fitted detector can be saved")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump({"format_version": FORMAT_VERSION, "detector": detector}, directory / MODEL_FILE, compress=3)
    metadata = {"format_version": FORMAT_VERSION, **detector.summary()}
    (directory / METADATA_FILE).write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return directory


def load_detector(directory: str | Path):
    """Load a detector saved with :meth:`AnomalyDetector.save`."""
    from dicim_anomaly.detector import AnomalyDetector

    path = Path(directory)
    if path.is_dir():
        path = path / MODEL_FILE
    if not path.exists():
        raise FileNotFoundError(f"no saved detector at {path}")
    payload = joblib.load(path)
    if not isinstance(payload, dict) or payload.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path} is not a dicim-anomaly detector of format version {FORMAT_VERSION}")
    detector = payload["detector"]
    if not isinstance(detector, AnomalyDetector):
        raise ValueError(f"{path} does not contain an AnomalyDetector")
    saved = detector.metadata.get("sklearn_version")
    if saved and saved != sklearn.__version__:
        warnings.warn(
            f"detector was saved with scikit-learn {saved}, running {sklearn.__version__}; "
            "predictions may differ - refit or pin the version",
            stacklevel=2,
        )
    return detector
