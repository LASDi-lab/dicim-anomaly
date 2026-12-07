"""One target: a point model, two quantile models and three calibrated criteria.

A measurement is scored in four steps.

1. The point model predicts the expected value from the inputs alone.
2. The residual is the gap between what was measured and that prediction.
3. The gap is divided by three sigma estimates (global, combo, quantile - see
   :mod:`dicim_anomaly.scale`), each with its own cutoff, calibrated so that the
   criterion alone flags ``target_rate`` of the calibration population. That gives
   three ratios; a ratio of 1 or more means "this criterion votes".
4. The measurement is an anomaly when **at least two of the three criteria vote**.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from dicim_anomaly.config import ModelParams
from dicim_anomaly.scale import consensus_from_ratios, robust_std

CRITERIA: tuple[str, str, str] = ("global", "combo", "quantile")


def build_model(
    params: ModelParams,
    categorical_mask: list[bool],
    random_state: int,
    quantile: float | None = None,
) -> HistGradientBoostingRegressor:
    kwargs: dict[str, Any] = {
        "categorical_features": categorical_mask if any(categorical_mask) else None,
        "max_iter": params.max_iter,
        "learning_rate": params.learning_rate,
        "max_leaf_nodes": params.max_leaf_nodes,
        "min_samples_leaf": params.min_samples_leaf,
        "early_stopping": params.early_stopping,
        "validation_fraction": params.validation_fraction,
        "n_iter_no_change": params.n_iter_no_change,
        "random_state": random_state,
    }
    if quantile is not None:
        kwargs["loss"] = "quantile"
        kwargs["quantile"] = quantile
    return HistGradientBoostingRegressor(**kwargs)


def fit_model(model: HistGradientBoostingRegressor, X: pd.DataFrame, y: np.ndarray) -> HistGradientBoostingRegressor:
    try:
        return model.fit(X, y)
    except ValueError:
        # Very small datasets cannot form the internal early-stopping validation set.
        if len(X) >= 50:
            raise
        params = model.get_params()
        params.update(early_stopping=False, min_samples_leaf=1)
        return HistGradientBoostingRegressor(**params).fit(X, y)


@dataclass
class TargetDetector:
    """Fitted models and calibrated scales for one target column."""

    name: str
    column: str
    unit: str
    point_model: Any
    lower_model: Any
    upper_model: Any
    quantiles: tuple[float, float]
    #: Width of the quantile band of a standard normal, used to turn it into a sigma.
    width_to_sigma: float
    #: "none" or "log": the space the models and criteria work in (see TargetSpec).
    transform: str = "none"
    global_sigma: float = float("nan")
    combo_sigma: dict[str, float] = field(default_factory=dict)
    combo_counts: dict[str, int] = field(default_factory=dict)
    cutoffs: dict[str, float] = field(default_factory=dict)
    quantile_sigma_floor: float = 0.0
    target_rate: float = float("nan")
    calibration_stats: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ transform
    def forward(self, values: np.ndarray) -> np.ndarray:
        """Measured values -> the space the models work in."""
        values = np.asarray(values, dtype=float)
        if self.transform == "log":
            if (values < 0).any():
                raise ValueError(f"target {self.name!r} uses transform 'log' but has negative values")
            return np.log1p(values)
        return values

    def inverse(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        return np.expm1(values) if self.transform == "log" else values

    # ------------------------------------------------------------------ prediction
    def _predict_model_space(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        expected = np.asarray(self.point_model.predict(X), dtype=float)
        lower = np.asarray(self.lower_model.predict(X), dtype=float)
        upper = np.asarray(self.upper_model.predict(X), dtype=float)
        if not all(np.isfinite(values).all() for values in (expected, lower, upper)):
            raise ValueError(f"target {self.name!r}: the model predicts non-finite values")
        return {"expected": expected, "lower": np.minimum(lower, upper), "upper": np.maximum(lower, upper)}

    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Expected value and quantile band, in the target's own units."""
        return {key: self.inverse(values) for key, values in self._predict_model_space(X).items()}

    def _sigmas(self, predicted: dict[str, np.ndarray], combo_keys: pd.Series) -> dict[str, np.ndarray]:
        n = len(predicted["expected"])
        combo = combo_keys.map(self.combo_sigma).fillna(self.global_sigma).to_numpy(dtype=float)
        quantile = np.maximum(
            (predicted["upper"] - predicted["lower"]) / self.width_to_sigma,
            max(self.quantile_sigma_floor, 1e-12),
        )
        return {"global": np.full(n, self.global_sigma, dtype=float), "combo": combo, "quantile": quantile}

    def score(self, X: pd.DataFrame, combo_keys: pd.Series, observed: np.ndarray) -> pd.DataFrame:
        """Per-row predictions, z-values, ratios and the >=2-of-3 decision."""
        if not self.cutoffs:
            raise RuntimeError(f"target {self.name!r} is not calibrated")
        observed = np.asarray(observed, dtype=float)
        predicted = self._predict_model_space(X)
        residual = self.forward(observed) - predicted["expected"]
        sigma = self._sigmas(predicted, combo_keys)
        ratio = {c: np.abs(residual) / (sigma[c] * self.cutoffs[c]) for c in CRITERIA}
        matrix = np.column_stack([ratio[c] for c in CRITERIA])
        score, anomaly = consensus_from_ratios(matrix)

        out = pd.DataFrame(index=X.index)
        p = self.name
        expected = self.inverse(predicted["expected"])
        out[f"{p}_observed"] = observed
        out[f"{p}_expected"] = expected
        out[f"{p}_lower"] = self.inverse(predicted["lower"])
        out[f"{p}_upper"] = self.inverse(predicted["upper"])
        out[f"{p}_residual"] = observed - expected
        for c in CRITERIA:
            out[f"{p}_z_{c}"] = residual / sigma[c]
            out[f"{p}_ratio_{c}"] = ratio[c]
        out[f"{p}_votes"] = (matrix >= 1.0).sum(axis=1).astype(int)
        out[f"{p}_score"] = score
        out[f"{p}_anomaly"] = anomaly
        return out

    # ------------------------------------------------------------------ calibration
    def calibrate(
        self,
        X: pd.DataFrame,
        combo_keys: pd.Series,
        observed: np.ndarray,
        *,
        target_rate: float,
        shrinkage_prior_n: float,
        quantile_floor_fraction: float,
    ) -> None:
        """Set the three sigmas and cutoffs on a calibration population (models untouched).

        Sigmas are in the model space: target units, or log units with ``transform: log``.
        """
        predicted = self._predict_model_space(X)
        residual = self.forward(observed) - predicted["expected"]
        global_sigma = robust_std(residual)

        combo_sigma: dict[str, float] = {}
        combo_counts: dict[str, int] = {}
        for key, values in pd.Series(residual, index=combo_keys.index).groupby(combo_keys):
            n = int(len(values))
            local = robust_std(values.to_numpy(dtype=float)) if n > 1 else global_sigma
            combo_counts[str(key)] = n
            combo_sigma[str(key)] = float(
                np.sqrt((n * local**2 + shrinkage_prior_n * global_sigma**2) / (n + shrinkage_prior_n))
            )

        self.global_sigma = global_sigma
        self.combo_sigma = combo_sigma
        self.combo_counts = combo_counts
        self.quantile_sigma_floor = float(quantile_floor_fraction * global_sigma)
        sigma = self._sigmas(predicted, combo_keys)
        z = {c: np.abs(residual) / sigma[c] for c in CRITERIA}
        self.cutoffs = {c: float(np.percentile(z[c], 100 * (1 - target_rate))) for c in CRITERIA}
        self.cutoffs = {c: max(value, 1e-12) for c, value in self.cutoffs.items()}
        self.target_rate = float(target_rate)

        ratios = np.column_stack([z[c] / self.cutoffs[c] for c in CRITERIA])
        _, anomaly = consensus_from_ratios(ratios)
        self.calibration_stats = {
            "n_rows": int(len(residual)),
            "global_sigma": float(global_sigma),
            "cutoffs": dict(self.cutoffs),
            "n_combos": len(combo_sigma),
            "anomalies": int(anomaly.sum()),
            "anomaly_rate": float(anomaly.mean()),
            "transform": self.transform,
            "interval_coverage": float(np.mean(
                (self.forward(observed) >= predicted["lower"]) & (self.forward(observed) <= predicted["upper"])
            )),
            # in the target's own units, whatever the transform
            "mae": float(np.mean(np.abs(np.asarray(observed, dtype=float) - self.inverse(predicted["expected"])))),
        }
