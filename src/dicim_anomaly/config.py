"""Detector configuration: which columns are inputs, which are targets, and how to calibrate.

A configuration can be built in Python or loaded from YAML::

    config = DetectorConfig.from_yaml("config.yaml")

Every key is validated, so a typo fails loudly instead of being silently ignored.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when a configuration is incomplete or inconsistent."""


def _check_keys(section: str, given: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(given) - allowed)
    if unknown:
        raise ConfigError(f"unknown key(s) in '{section}': {unknown}; allowed: {sorted(allowed)}")


TRANSFORMS = ("none", "log")


@dataclass(frozen=True)
class TargetSpec:
    """One measured quantity whose expected value is predicted from the inputs.

    ``transform: log`` models ``log(1 + value)`` instead of the value, so deviations are
    judged relative to the expected value (e.g. +30 %) rather than in absolute units.
    Use it for non-negative targets whose spread grows with their size, such as energy
    or duration across very different programs.
    """

    column: str
    unit: str = ""
    transform: str = "none"

    def __post_init__(self) -> None:
        if self.transform not in TRANSFORMS:
            raise ConfigError(f"target transform must be one of {TRANSFORMS}, got {self.transform!r}")


@dataclass(frozen=True)
class ModelParams:
    """Hyperparameters of the gradient-boosted point and quantile models."""

    max_iter: int = 300
    learning_rate: float = 0.06
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 20
    early_stopping: bool = True
    validation_fraction: float = 0.1
    n_iter_no_change: int = 20
    quantiles: tuple[float, float] = (0.1, 0.9)

    def __post_init__(self) -> None:
        if len(self.quantiles) != 2:
            raise ConfigError("model.quantiles must hold exactly two values [lower, upper]")
        lower, upper = self.quantiles
        if not 0 < lower < 0.5 < upper < 1:
            raise ConfigError("model.quantiles must satisfy 0 < lower < 0.5 < upper < 1")
        if self.max_iter < 1 or self.learning_rate <= 0:
            raise ConfigError("model.max_iter must be >= 1 and model.learning_rate > 0")


@dataclass(frozen=True)
class CalibrationParams:
    """How the anomaly thresholds are set on the calibration population."""

    #: Share of the calibration population each criterion may flag (0.002 = 0.2 %).
    target_rate: float = 0.002
    #: Share of groups (or rows) held out of training to calibrate on.
    test_size: float = 0.2
    #: Columns that define a "settings combination" for the combo criterion.
    #: None = every input column.
    combo_columns: tuple[str, ...] | None = None
    #: Quantile bins per numeric combo column.
    n_bins: int = 5
    #: Empirical-Bayes prior weight (in rows) pulling a combo sigma to the global one.
    shrinkage_prior_n: float = 100.0
    #: Lower bound on the quantile sigma, as a share of the global sigma.
    quantile_floor_fraction: float = 0.0

    def __post_init__(self) -> None:
        if not 0 < self.target_rate < 1:
            raise ConfigError("calibration.target_rate must be between 0 and 1")
        if not 0 < self.test_size < 1:
            raise ConfigError("calibration.test_size must be between 0 and 1")
        if self.n_bins < 1:
            raise ConfigError("calibration.n_bins must be >= 1")
        if self.shrinkage_prior_n < 0 or self.quantile_floor_fraction < 0:
            raise ConfigError("calibration.shrinkage_prior_n and quantile_floor_fraction must be >= 0")


@dataclass(frozen=True)
class DetectorConfig:
    """Everything the detector needs to know about your data.

    ``categorical`` and ``numeric`` are the inputs (settings, parameters) the expected
    value is predicted from. ``targets`` maps a short name to the measured column
    (e.g. energy, cycle time, torque). ``group`` is an optional column identifying the
    machine/device, so that no device appears in both training and calibration.
    """

    targets: dict[str, TargetSpec]
    categorical: tuple[str, ...] = ()
    numeric: tuple[str, ...] = ()
    group: str | None = None
    model: ModelParams = field(default_factory=ModelParams)
    calibration: CalibrationParams = field(default_factory=CalibrationParams)
    random_state: int = 42
    #: Optional data paths, used by the command-line interface only.
    data: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        targets = {
            str(name): spec if isinstance(spec, TargetSpec) else TargetSpec(column=str(spec))
            for name, spec in dict(self.targets).items()
        }
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "categorical", tuple(self.categorical))
        object.__setattr__(self, "numeric", tuple(self.numeric))

        if not targets:
            raise ConfigError("at least one target is required")
        if not self.inputs:
            raise ConfigError("at least one input column (categorical or numeric) is required")
        duplicated = {c for c in self.inputs if self.inputs.count(c) > 1}
        if duplicated:
            raise ConfigError(f"input column(s) listed more than once: {sorted(duplicated)}")
        target_columns = [spec.column for spec in targets.values()]
        overlap = set(target_columns) & set(self.inputs)
        if overlap:
            raise ConfigError(f"column(s) used both as input and target: {sorted(overlap)}")
        if len(set(target_columns)) != len(target_columns):
            raise ConfigError("two targets point to the same column")
        if self.group is not None and (self.group in self.inputs or self.group in target_columns):
            raise ConfigError("the group column cannot also be an input or a target")
        combo = self.calibration.combo_columns
        if combo is not None:
            unknown = set(combo) - set(self.inputs)
            if unknown:
                raise ConfigError(f"calibration.combo_columns must be input columns; unknown: {sorted(unknown)}")
        _check_keys("data", self.data, {"train", "calibration"})

    @property
    def inputs(self) -> tuple[str, ...]:
        return self.categorical + self.numeric

    @property
    def combo_columns(self) -> tuple[str, ...]:
        combo = self.calibration.combo_columns
        return self.inputs if combo is None else tuple(combo)

    # ------------------------------------------------------------------ (de)serialisation
    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "DetectorConfig":
        raw = dict(raw or {})
        _check_keys(
            "config", raw, {"data", "group", "inputs", "targets", "calibration", "model", "random_state"}
        )
        inputs = dict(raw.get("inputs") or {})
        _check_keys("inputs", inputs, {"categorical", "numeric"})

        targets: dict[str, TargetSpec] = {}
        for name, spec in dict(raw.get("targets") or {}).items():
            if isinstance(spec, str):
                targets[str(name)] = TargetSpec(column=spec)
            elif isinstance(spec, Mapping):
                _check_keys(f"targets.{name}", spec, {"column", "unit", "transform"})
                if "column" not in spec:
                    raise ConfigError(f"targets.{name} needs a 'column'")
                targets[str(name)] = TargetSpec(
                    column=str(spec["column"]),
                    unit=str(spec.get("unit", "")),
                    transform=str(spec.get("transform", "none")),
                )
            else:
                raise ConfigError(f"targets.{name} must be a column name or {{column, unit}}")

        calibration = dict(raw.get("calibration") or {})
        _check_keys("calibration", calibration, set(CalibrationParams.__dataclass_fields__))
        combo = calibration.get("combo_columns")
        if combo in (None, "auto"):
            calibration["combo_columns"] = None
        else:
            calibration["combo_columns"] = tuple(combo)

        model = dict(raw.get("model") or {})
        _check_keys("model", model, set(ModelParams.__dataclass_fields__))
        if "quantiles" in model:
            model["quantiles"] = tuple(float(q) for q in model["quantiles"])

        return cls(
            targets=targets,
            categorical=tuple(inputs.get("categorical") or ()),
            numeric=tuple(inputs.get("numeric") or ()),
            group=raw.get("group"),
            model=ModelParams(**model),
            calibration=CalibrationParams(**calibration),
            random_state=int(raw.get("random_state", 42)),
            data={str(k): str(v) for k, v in dict(raw.get("data") or {}).items()},
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DetectorConfig":
        """Load a configuration; relative data paths are resolved against the YAML file."""
        path = Path(path)
        with path.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        config = cls.from_dict(raw)
        resolved = {
            key: str((path.parent / value).resolve()) if not Path(value).is_absolute() else value
            for key, value in config.data.items()
        }
        object.__setattr__(config, "data", resolved)
        return config

    def to_dict(self) -> dict[str, Any]:
        calibration = asdict(self.calibration)
        calibration["combo_columns"] = (
            "auto" if self.calibration.combo_columns is None else list(self.calibration.combo_columns)
        )
        model = asdict(self.model)
        model["quantiles"] = list(self.model.quantiles)
        return {
            "data": dict(self.data),
            "group": self.group,
            "inputs": {"categorical": list(self.categorical), "numeric": list(self.numeric)},
            "targets": {
                name: {"column": s.column, "unit": s.unit, "transform": s.transform}
                for name, s in self.targets.items()
            },
            "calibration": calibration,
            "model": model,
            "random_state": self.random_state,
        }
