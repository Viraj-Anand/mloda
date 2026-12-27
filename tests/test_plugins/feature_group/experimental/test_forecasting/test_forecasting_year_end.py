"""A linear forecast across a year end in ISO week 1 stays near the level of the history (issue 3730)."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from mloda_plugins.feature_group.experimental.forecasting.base import ForecastingFeatureGroup
from mloda_plugins.feature_group.experimental.forecasting.pandas import PandasForecasting

pytest.importorskip("sklearn")


def _history(rows: int) -> pd.DataFrame:
    times = pd.date_range(end="2024-12-29", periods=rows, freq="D")
    values = 100 + np.random.default_rng(0).normal(0, 5, rows)
    return pd.DataFrame({"reference_time": times, "sales": values})


@pytest.mark.parametrize("rows", [200, 360])
def test_linear_forecast_over_year_end_stays_near_history_level(rows: int) -> None:
    df = _history(rows)
    X, y = PandasForecasting._create_features(df, "sales", "reference_time", [1])
    assert "weekofyear" not in X.columns
    model, scaler = PandasForecasting._train_model(X, y, "linear")
    artifact: dict[str, Any] = {"model": model, "scaler": scaler, "feature_names": X.columns.tolist(), "lag_features": [1]}
    future = list(pd.date_range("2024-12-30", periods=5, freq="D"))  # 30, 31 Dec are ISO week 1 of 2025
    forecasts, _ = PandasForecasting._forecast_steps(artifact, df, future, "sales", "reference_time")
    assert np.all(np.abs(np.ravel(forecasts) - 100) < 25)


def test_contract_version_is_raised() -> None:
    assert ForecastingFeatureGroup.CONTRACT_VERSION == 5


def test_model_saved_with_weekofyear_still_predicts() -> None:
    df = _history(200)
    X, y = PandasForecasting._create_features(df, "sales", "reference_time", [1])
    X["weekofyear"] = pd.Series(pd.DatetimeIndex(df["reference_time"]).isocalendar().week.to_numpy(), index=df.index).loc[X.index]
    model, scaler = PandasForecasting._train_model(X, y, "ridge")
    artifact: dict[str, Any] = {"model": model, "scaler": scaler, "feature_names": X.columns.tolist(), "lag_features": [1]}
    future = list(pd.date_range("2024-12-30", periods=2, freq="D"))
    forecasts, _ = PandasForecasting._forecast_steps(artifact, df, future, "sales", "reference_time")
    assert np.isfinite(forecasts).all()
