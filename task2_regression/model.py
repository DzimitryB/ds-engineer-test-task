"""Shared code for train.py and predict.py: data loading and the model.

The exploratory analysis (eda.ipynb) shows that the target is fully
determined by two of the 53 features::

    target = feature_6 ** 2 + feature_7

so the model is a linear regression on ``feature_6 ** 2`` and ``feature_7``.
The coefficients are learned from the data, not hard-coded: training finds
``1.0, 1.0`` and an intercept of ``0``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

TARGET = "target"
FEATURE_COLUMNS = [str(i) for i in range(53)]
"""Column names of the 53 anonymised features, as in the CSV header."""


def load_features(path: str | Path) -> pd.DataFrame:
    """Read a CSV and return its 53 feature columns, in a fixed order.

    Raises:
        ValueError: if a feature column is missing or contains missing,
            infinite or non-numeric values.
    """
    data = pd.read_csv(path)
    missing = [c for c in FEATURE_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(f"{path}: missing feature columns {missing}")
    features = data[FEATURE_COLUMNS]
    if not all(pd.api.types.is_numeric_dtype(t) for t in features.dtypes):
        raise ValueError(f"{path}: feature columns must be numeric")
    if features.isna().any().any():
        raise ValueError(f"{path}: feature columns contain missing values")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: feature columns contain infinite values")
    return features


def load_target(path: str | Path) -> pd.Series:
    """Read the target column of a training CSV."""
    data = pd.read_csv(path, usecols=[TARGET])
    if data[TARGET].isna().any():
        raise ValueError(f"{path}: target contains missing values")
    if not np.isfinite(data[TARGET].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: target contains infinite values")
    return data[TARGET]


def make_features(features: pd.DataFrame) -> pd.DataFrame:
    """Build the model inputs: the square of feature 6 and feature 7."""
    return pd.DataFrame(
        {"6_squared": features["6"] ** 2, "7": features["7"]},
        index=features.index,
    )


def build_model() -> Pipeline:
    """Feature engineering followed by a linear regression."""
    return Pipeline(
        [
            ("features", FunctionTransformer(make_features)),
            ("regression", LinearRegression()),
        ]
    )


def rmse(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - y_pred) ** 2)))
