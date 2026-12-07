"""The user-facing detector: learn what is normal, then flag measurements that deviate.

Typical use::

    from dicim_anomaly import AnomalyDetector, DetectorConfig

    config = DetectorConfig.from_yaml("config.yaml")
    detector = AnomalyDetector(config).fit(train_df)
    detector.calibrate(healthy_df)            # optional: thresholds on known-healthy data
    scored = detector.score(new_df)           # one row per measurement, column "anomaly"
    detector.save("model/")
"""

from __future__ import annotations

import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

from dicim_anomaly import __version__
from dicim_anomaly.config import DetectorConfig
from dicim_anomaly.scale import ComboBinner, quantile_width_to_sigma, require_columns, require_finite
from dicim_anomaly.target import CRITERIA, TargetDetector, build_model, fit_model

#: HistGradientBoostingRegressor handles at most this many categories per column.
MAX_CATEGORIES = 254


class AnomalyDetector:
    """Predicts the expected value of every target and flags measurements that deviate."""

    def __init__(self, config: DetectorConfig):
        if not isinstance(config, DetectorConfig):
            raise TypeError("config must be a DetectorConfig (use DetectorConfig.from_yaml / from_dict)")
        self.config = config
        self.targets: dict[str, TargetDetector] = {}
        self.binner: ComboBinner | None = None
        self.categories: dict[str, dict[str, int]] = {}
        self.train_groups: frozenset[str] = frozenset()
        self.calibration_groups: frozenset[str] = frozenset()
        self.metadata: dict[str, Any] = {}

    # ------------------------------------------------------------------ helpers
    @property
    def is_fitted(self) -> bool:
        return bool(self.targets) and all(t.cutoffs for t in self.targets.values())

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("the detector is not fitted yet; call fit() first")

    def _target_columns(self) -> list[str]:
        return [spec.column for spec in self.config.targets.values()]

    def _validate(self, data: pd.DataFrame, name: str, *, with_targets: bool, with_group: bool) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame")
        if data.empty:
            raise ValueError(f"{name} is empty")
        columns = list(self.config.inputs)
        if with_targets:
            columns += self._target_columns()
        if with_group and self.config.group:
            columns.append(self.config.group)
        require_columns(data, columns, name)
        require_finite(data, columns, name)
        for column in self.config.numeric:
            if not pd.api.types.is_numeric_dtype(data[column]):
                raise ValueError(f"{name}.{column} is declared numeric but is not; list it under 'categorical'")

    def _fit_categories(self, data: pd.DataFrame) -> None:
        self.categories = {}
        for column in self.config.categorical:
            values = sorted(data[column].astype(str).unique())
            if len(values) > MAX_CATEGORIES:
                raise ValueError(
                    f"categorical input {column!r} has {len(values)} distinct values; at most "
                    f"{MAX_CATEGORIES} are supported - declare it numeric or group rare values"
                )
            self.categories[column] = {value: code for code, value in enumerate(values)}

    def _matrix(self, data: pd.DataFrame) -> pd.DataFrame:
        """Model input matrix: categorical values as integer codes (unseen -> missing)."""
        X = pd.DataFrame(index=data.index)
        for column in self.config.categorical:
            X[column] = data[column].astype(str).map(self.categories[column]).astype(float)
        for column in self.config.numeric:
            X[column] = data[column].astype(float)
        return X

    def _combo_keys(self, data: pd.DataFrame) -> pd.Series:
        assert self.binner is not None
        return self.binner.keys(data)

    def _groups(self, data: pd.DataFrame) -> pd.Series:
        return data[self.config.group].astype(str)

    # ------------------------------------------------------------------ training
    def fit(self, data: pd.DataFrame, calibration: pd.DataFrame | None = None) -> "AnomalyDetector":
        """Fit the models and calibrate the thresholds.

        The rows are split into a training part and a held-out part. With a ``group``
        column the split is by group (machine/device), so no device is on both sides.
        The models are fitted on the training part and the thresholds are calibrated on
        the held-out part. If ``calibration`` is given (e.g. known-healthy machines), the
        thresholds are afterwards recalibrated on it instead.
        """
        config = self.config
        self._validate(data, "data", with_targets=True, with_group=True)
        data = data.reset_index(drop=True)
        cal = config.calibration

        if config.group:
            groups = self._groups(data)
            if groups.nunique() < 2:
                raise ValueError(f"at least two distinct values of '{config.group}' are needed to split by group")
            splitter = GroupShuffleSplit(n_splits=1, test_size=cal.test_size, random_state=config.random_state)
            train_idx, held_idx = next(splitter.split(data, groups=groups))
        else:
            if len(data) < 10:
                raise ValueError("at least 10 rows are needed")
            splitter = ShuffleSplit(n_splits=1, test_size=cal.test_size, random_state=config.random_state)
            train_idx, held_idx = next(splitter.split(data))
        train, held = data.iloc[train_idx], data.iloc[held_idx]

        self._fit_categories(train)
        X_train = self._matrix(train)
        mask = [column in config.categorical for column in X_train.columns]
        lower_q, upper_q = config.model.quantiles
        width = quantile_width_to_sigma(lower_q, upper_q)

        self.targets = {}
        for name, spec in config.targets.items():
            target = TargetDetector(
                name=name,
                column=spec.column,
                unit=spec.unit,
                point_model=build_model(config.model, mask, config.random_state),
                lower_model=build_model(config.model, mask, config.random_state, lower_q),
                upper_model=build_model(config.model, mask, config.random_state, upper_q),
                quantiles=(lower_q, upper_q),
                width_to_sigma=width,
                transform=spec.transform,
            )
            y = target.forward(train[spec.column].to_numpy(dtype=float))
            target.point_model = fit_model(target.point_model, X_train, y)
            target.lower_model = fit_model(target.lower_model, X_train, y)
            target.upper_model = fit_model(target.upper_model, X_train, y)
            self.targets[name] = target

        if config.group:
            self.train_groups = frozenset(self._groups(train))
        self.metadata = {
            "library_version": __version__,
            "sklearn_version": sklearn.__version__,
            "python_version": platform.python_version(),
            "fitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_rows": int(len(data)),
            "n_train_rows": int(len(train)),
            "n_train_groups": len(self.train_groups) if config.group else None,
        }
        self._calibrate(held, source="held-out split")
        if calibration is not None:
            self.calibrate(calibration)
        return self

    def calibrate(self, data: pd.DataFrame, target_rate: float | None = None) -> "AnomalyDetector":
        """Recalibrate thresholds on another population without refitting the models.

        Use known-healthy machines here when you have them: the thresholds then mean
        "flags ``target_rate`` of healthy measurements per criterion".
        """
        if not self.targets:
            raise RuntimeError("the detector is not fitted yet; call fit() first")
        self._validate(data, "calibration", with_targets=True, with_group=True)
        if self.config.group:
            overlap = set(self._groups(data)) & self.train_groups
            if overlap:
                raise ValueError(
                    f"{len(overlap)} calibration group(s) were also used for training, e.g. "
                    f"{sorted(overlap)[:3]}; calibrate on machines the models have not seen"
                )
        self._calibrate(data.reset_index(drop=True), source="calibration data", target_rate=target_rate)
        return self

    def _calibrate(self, data: pd.DataFrame, *, source: str, target_rate: float | None = None) -> None:
        cal = self.config.calibration
        rate = cal.target_rate if target_rate is None else float(target_rate)
        if not 0 < rate < 1:
            raise ValueError("target_rate must be between 0 and 1")
        combo = self.config.combo_columns
        self.binner = ComboBinner.fit(
            data,
            categorical=[c for c in combo if c in self.config.categorical],
            numeric=[c for c in combo if c in self.config.numeric],
            n_bins=cal.n_bins,
        )
        X = self._matrix(data)
        keys = self._combo_keys(data)
        for target in self.targets.values():
            target.calibrate(
                X,
                keys,
                data[target.column].to_numpy(dtype=float),
                target_rate=rate,
                shrinkage_prior_n=cal.shrinkage_prior_n,
                quantile_floor_fraction=cal.quantile_floor_fraction,
            )
        if self.config.group:
            self.calibration_groups = frozenset(self._groups(data))
        self.metadata["calibrated_on"] = source
        self.metadata["n_calibration_rows"] = int(len(data))
        self.metadata["n_calibration_groups"] = len(self.calibration_groups) if self.config.group else None
        self.metadata["target_rate"] = rate

    # ------------------------------------------------------------------ inference
    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """Expected value and quantile interval of every target; no measurements needed."""
        self._require_fitted()
        self._validate(data, "data", with_targets=False, with_group=False)
        X = self._matrix(data)
        out = pd.DataFrame(index=data.index)
        for name, target in self.targets.items():
            for key, values in target.predict(X).items():
                out[f"{name}_{key}"] = values
        return out

    def score(self, data: pd.DataFrame) -> pd.DataFrame:
        """Score measurements against their expected values.

        Returns ``data`` with, per target ``t``: ``t_expected``, ``t_lower``, ``t_upper``,
        ``t_residual``, ``t_z_<criterion>``, ``t_ratio_<criterion>``, ``t_votes``,
        ``t_score`` (>= 1 means anomaly) and ``t_anomaly``; plus ``anomaly`` (any target)
        and ``anomaly_score`` (largest target score).
        """
        self._require_fitted()
        self._validate(data, "data", with_targets=True, with_group=False)
        X = self._matrix(data)
        keys = self._combo_keys(data)
        parts = [
            target.score(X, keys, data[target.column].to_numpy(dtype=float)).drop(columns=f"{name}_observed")
            for name, target in self.targets.items()
        ]
        result = pd.concat([data, *parts], axis=1)
        names = list(self.targets)
        result["anomaly"] = result[[f"{n}_anomaly" for n in names]].any(axis=1)
        result["anomaly_score"] = result[[f"{n}_score" for n in names]].max(axis=1)
        return result

    def score_one(self, inputs: Mapping[str, Any], observed: Mapping[str, float]) -> dict[str, Any]:
        """Score a single measurement.

        ``inputs`` maps input columns to values; ``observed`` maps target names (or
        target columns) to measured values. Returns ``{"anomaly": bool, "targets": {...}}``.
        """
        row: dict[str, Any] = {column: inputs[column] for column in self.config.inputs if column in inputs}
        missing = [column for column in self.config.inputs if column not in row]
        if missing:
            raise ValueError(f"inputs are missing: {missing}")
        for name, spec in self.config.targets.items():
            if name in observed:
                row[spec.column] = observed[name]
            elif spec.column in observed:
                row[spec.column] = observed[spec.column]
            else:
                raise ValueError(f"observed value is missing for target {name!r}")
        scored = self.score(pd.DataFrame([row])).iloc[0]
        targets = {}
        for name, target in self.targets.items():
            targets[name] = {
                "observed": float(row[target.column]),
                "expected": float(scored[f"{name}_expected"]),
                "lower": float(scored[f"{name}_lower"]),
                "upper": float(scored[f"{name}_upper"]),
                "residual": float(scored[f"{name}_residual"]),
                "unit": target.unit,
                "score": float(scored[f"{name}_score"]),
                "criteria_triggered": [c for c in CRITERIA if scored[f"{name}_ratio_{c}"] >= 1.0],
                "is_anomaly": bool(scored[f"{name}_anomaly"]),
            }
        return {"anomaly": bool(scored["anomaly"]), "targets": targets}

    # ------------------------------------------------------------------ reporting / persistence
    def summary(self) -> dict[str, Any]:
        """Configuration, data sizes and per-target calibration results."""
        return {
            **self.metadata,
            "config": self.config.to_dict(),
            "targets": {
                name: {"column": t.column, "unit": t.unit, **t.calibration_stats}
                for name, t in self.targets.items()
            },
        }

    def save(self, directory: str | Path) -> Path:
        from dicim_anomaly.io import save_detector

        return save_detector(self, directory)

    def __repr__(self) -> str:
        state = "fitted" if self.is_fitted else "not fitted"
        return f"AnomalyDetector(targets={list(self.config.targets)}, inputs={list(self.config.inputs)}, {state})"
