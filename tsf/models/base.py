from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


class BaseForecaster(ABC):
    """Abstract base class for all time series forecasting models."""

    name: str = "Base"
    color: str = "#ffffff"

    def __init__(self) -> None:
        self.model = None
        self.history: Optional[pd.Series] = None
        self.last_date: Optional[pd.Timestamp] = None
        self.freq: Optional[str] = None
        self._scaler = None

    @abstractmethod
    def fit(self, series: pd.Series, params: Dict) -> None:
        """Fit the model to the provided time series."""

    @abstractmethod
    def predict(self, horizon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (forecast, lower_ci, upper_ci) arrays of length `horizon`."""

    def evaluate(self, series: pd.Series, params: Dict, test_frac: float = 0.15) -> Dict:
        """Evaluate on a held-out test split; return MAE, RMSE, MAPE."""
        n = len(series)
        test_size = max(2, min(int(n * test_frac), 60))
        if n - test_size < 10:
            return {}
        train, test = series.iloc[:-test_size], series.iloc[-test_size:]
        try:
            clone = self.__class__()
            clone.fit(train, params)
            forecast, _, _ = clone.predict(test_size)
            actual = test.values
            pred = forecast[: len(actual)]
            mae = float(np.mean(np.abs(actual - pred)))
            rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
            mask = actual != 0
            mape = float(np.mean(np.abs((actual[mask] - pred[mask]) / actual[mask])) * 100) if mask.any() else None
            return {
                "MAE": round(mae, 4),
                "RMSE": round(rmse, 4),
                "MAPE": round(mape, 2) if mape is not None else None,
            }
        except Exception:
            return {}

    def get_future_dates(
        self, last_date: pd.Timestamp, horizon: int, freq: Optional[str]
    ) -> pd.DatetimeIndex:
        """Build a DatetimeIndex for the forecast horizon."""
        if freq:
            try:
                return pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]
            except Exception:
                pass
        return pd.date_range(start=last_date, periods=horizon + 1, freq="D")[1:]

    @classmethod
    def get_default_params(cls) -> Dict:
        return {}

    @classmethod
    def is_available(cls) -> bool:
        return True
