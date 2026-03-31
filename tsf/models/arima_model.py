from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .base import BaseForecaster


class ARIMAForecaster(BaseForecaster):
    name = "ARIMA"
    color = "#58a6ff"

    def fit(self, series: pd.Series, params: Dict) -> None:
        from statsmodels.tsa.arima.model import ARIMA

        self.history = series.copy()
        self.last_date = series.index[-1]
        self.freq = str(series.index.freq) if series.index.freq else None

        if params.get("auto", False):
            try:
                import pmdarima as pm

                auto = pm.auto_arima(
                    series, seasonal=False, stepwise=True,
                    suppress_warnings=True, error_action="ignore",
                )
                p, d, q = auto.order
            except Exception:
                p, d, q = params.get("p", 2), params.get("d", 1), params.get("q", 2)
        else:
            p, d, q = params.get("p", 2), params.get("d", 1), params.get("q", 2)

        self.model = ARIMA(series, order=(p, d, q)).fit()

    def predict(self, horizon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        res = self.model.get_forecast(steps=horizon)
        forecast = res.predicted_mean.values
        ci = res.conf_int(alpha=0.05)
        return forecast, ci.iloc[:, 0].values, ci.iloc[:, 1].values

    @classmethod
    def get_default_params(cls) -> Dict:
        return {"p": 2, "d": 1, "q": 2, "auto": False}

    @classmethod
    def is_available(cls) -> bool:
        try:
            import statsmodels  # noqa: F401
            return True
        except ImportError:
            return False


class SARIMAForecaster(BaseForecaster):
    name = "SARIMA"
    color = "#79c0ff"

    def fit(self, series: pd.Series, params: Dict) -> None:
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        self.history = series.copy()
        self.last_date = series.index[-1]
        self.freq = str(series.index.freq) if series.index.freq else None

        if params.get("auto", False):
            try:
                import pmdarima as pm

                auto = pm.auto_arima(
                    series, seasonal=True, m=params.get("m", 12),
                    stepwise=True, suppress_warnings=True, error_action="ignore",
                )
                p, d, q = auto.order
                P, D, Q, m = auto.seasonal_order
            except Exception:
                p, d, q = params.get("p", 1), params.get("d", 1), params.get("q", 1)
                P, D, Q, m = params.get("P", 1), params.get("D", 1), params.get("Q", 1), params.get("m", 12)
        else:
            p, d, q = params.get("p", 1), params.get("d", 1), params.get("q", 1)
            P, D, Q, m = params.get("P", 1), params.get("D", 1), params.get("Q", 1), params.get("m", 12)

        self.model = SARIMAX(series, order=(p, d, q), seasonal_order=(P, D, Q, m)).fit(disp=False)

    def predict(self, horizon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        res = self.model.get_forecast(steps=horizon)
        forecast = res.predicted_mean.values
        ci = res.conf_int(alpha=0.05)
        return forecast, ci.iloc[:, 0].values, ci.iloc[:, 1].values

    @classmethod
    def get_default_params(cls) -> Dict:
        return {"p": 1, "d": 1, "q": 1, "P": 1, "D": 1, "Q": 1, "m": 12, "auto": False}

    @classmethod
    def is_available(cls) -> bool:
        try:
            import statsmodels  # noqa: F401
            return True
        except ImportError:
            return False
