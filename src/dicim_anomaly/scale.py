"""Residual-scale estimators shared by the three anomaly criteria.

The point model answers "what should this measurement have been". A criterion only
answers "how surprising is the gap", and the three criteria differ in exactly one
thing: where the sigma that normalises that gap comes from.

* ``global``   - one robust sigma for the whole calibration population.
* ``combo``    - a sigma per settings combination, shrunk towards the global one so a
                 rare combination cannot claim a confident scale of its own.
* ``quantile`` - a sigma read off two quantile models, which generalises across
                 similar (not identical) settings.
"""

from __future__ import annotations

from statistics import NormalDist
from typing import Sequence

import numpy as np
import pandas as pd


def require_columns(df: pd.DataFrame, columns: Sequence[str], name: str = "data") -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required column(s): {missing}")


def require_finite(df: pd.DataFrame, columns: Sequence[str], name: str = "data") -> None:
    for column in columns:
        values = df[column]
        n_missing = int(values.isna().sum())
        if n_missing:
            raise ValueError(f"{name}.{column} contains {n_missing} missing value(s)")
        if pd.api.types.is_numeric_dtype(values):
            if not np.isfinite(values.to_numpy(dtype=float, copy=False)).all():
                raise ValueError(f"{name}.{column} contains non-finite values")


def quantile_width_to_sigma(lower: float, upper: float) -> float:
    """Width of the [lower, upper] quantile band of a standard normal (2.563 for 0.1/0.9)."""
    normal = NormalDist()
    return normal.inv_cdf(upper) - normal.inv_cdf(lower)


def robust_std(values: Sequence[float]) -> float:
    """MAD-based standard deviation.

    Plain variance is not usable here: a few genuine anomalies inflate the very
    variance that is supposed to catch them.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("residuals must be non-empty and finite")
    value = 1.4826 * np.median(np.abs(arr - np.median(arr)))
    if value <= 0:
        value = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return max(float(value), 1e-12)


class ComboBinner:
    """Turns input settings into a "combination" key for the combo criterion.

    Categorical columns enter the key as they are. Each numeric column is cut into
    quantile bins whose edges are learned on the calibration data; the outer edges
    are open (+/- infinity) so values outside the calibration range still get a bin.
    """

    def __init__(
        self,
        categorical: Sequence[str],
        edges: dict[str, np.ndarray],
        labels: dict[str, list[str]],
    ):
        self.categorical = list(categorical)
        self.edges = {column: np.asarray(values, dtype=float) for column, values in edges.items()}
        self.labels = {column: list(values) for column, values in labels.items()}
        for column in self.edges:
            if len(self.labels[column]) != len(self.edges[column]) - 1:
                raise ValueError(f"combo bins for {column!r}: need one label per bin")

    @property
    def columns(self) -> list[str]:
        return [*self.categorical, *self.edges]

    @staticmethod
    def _qcut_bins(values: pd.Series, n_bins: int) -> tuple[np.ndarray, list[str]]:
        numeric = values.to_numpy(dtype=float)
        if len(numeric) == 0:
            return np.asarray([-np.inf, np.inf]), ["all"]
        try:
            categories = pd.qcut(values, n_bins, duplicates="drop").cat.categories
        except (TypeError, ValueError):
            categories = pd.IntervalIndex([])
        if len(categories) == 0:
            return np.asarray([-np.inf, np.inf]), ["all"]
        edges = np.asarray([categories[0].left, *[interval.right for interval in categories]], dtype=float)
        edges[0], edges[-1] = -np.inf, np.inf
        return edges, [str(interval) for interval in categories]

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        categorical: Sequence[str],
        numeric: Sequence[str],
        n_bins: int = 5,
    ) -> "ComboBinner":
        require_columns(frame, [*categorical, *numeric], "combo calibration")
        edges: dict[str, np.ndarray] = {}
        labels: dict[str, list[str]] = {}
        for column in numeric:
            edges[column], labels[column] = cls._qcut_bins(frame[column], n_bins)
        return cls(categorical, edges, labels)

    def keys(self, frame: pd.DataFrame) -> pd.Series:
        """One combination key per row."""
        require_columns(frame, self.columns, "combo frame")
        parts = [frame[column].astype(str) for column in self.categorical]
        for column, edges in self.edges.items():
            labels = np.asarray(self.labels[column], dtype=object)
            # qcut intervals are right-closed: a value on an inner edge belongs to the
            # bin on its left (side='left').
            index = np.searchsorted(edges[1:-1], frame[column].to_numpy(dtype=float), side="left")
            index = np.clip(index, 0, len(labels) - 1)
            parts.append(pd.Series(labels[index], index=frame.index))
        if not parts:
            return pd.Series("all", index=frame.index)
        key = parts[0]
        for part in parts[1:]:
            key = key + "|" + part
        return key


def consensus_from_ratios(ratios: np.ndarray | Sequence[Sequence[float]]) -> tuple[np.ndarray, np.ndarray]:
    """Return the second-largest criterion ratio and the equivalent ">= 2 votes" flag.

    A ratio is ``|residual| / (sigma * cutoff)``, so a criterion votes at ratio >= 1.
    The second largest of three ratios is >= 1 exactly when at least two criteria vote,
    and stays continuous, so it can rank measurements as well as flag them.
    """
    values = np.asarray(ratios, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("ratios must be a finite matrix of shape (n, 3)")
    score = np.sort(values, axis=1)[:, -2]
    return score, (values >= 1.0).sum(axis=1) >= 2
