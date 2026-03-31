from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from .base import BaseForecaster


class ETSForecaster(BaseForecaster):
    name = "ETS"
    color = "#56d364"

    def fit(self, series: pd.Series, params: Dict) -> None:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        self.history = series.copy()
        self.last_date = series.index[-1]
        self.freq = str(series.index.freq) if series.index.freq else None

        trend: Optional[str] = params.get("trend", "add")
        seasonal: Optional[str] = params.get("seasonal", "add")
        if trend == "None":
            trend = None
        if seasonal == "None":
            seasonal = None

        damped = bool(params.get("damped_trend", False)) if trend else False
        sp = int(params.get("seasonal_periods", 12))

        if seasonal and len(series) < 2 * sp:
            seasonal = None

        self.model = ExponentialSmoothing(
            series,
            trend=trend,
            seasonal=seasonal,
            damped_trend=damped,
            seasonal_periods=sp if seasonal else None,
        ).fit(optimized=True)

    def predict(self, horizon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        fc = self.model.forecast(horizon).values
        sigma = float(np.std(self.model.resid))
        z = norm.ppf(0.975)
        steps = np.sqrt(np.arange(1, horizon + 1))
        lower = fc - z * sigma * steps
        upper = fc + z * sigma * steps
        return fc, lower, upper

    @classmethod
    def get_default_params(cls) -> Dict:
        return {"trend": "add", "seasonal": "add", "damped_trend": False, "seasonal_periods": 12}

    @classmethod
    def is_available(cls) -> bool:
        try:
            import statsmodels  # noqa: F401
            return True
        except ImportError:
            return False
