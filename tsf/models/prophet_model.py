from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .base import BaseForecaster


class ProphetForecaster(BaseForecaster):
    name = "Prophet"
    color = "#f78166"

    def fit(self, series: pd.Series, params: Dict) -> None:
        import logging
        # Silence Stan / cmdstanpy chain progress messages
        for _log in ("prophet", "cmdstanpy", "cmdstan", "stan"):
            logging.getLogger(_log).setLevel(logging.ERROR)
        from prophet import Prophet

        self.history = series.copy()
        self.last_date = series.index[-1]
        self.freq = str(series.index.freq) if series.index.freq else None

        def _to_bool_or_auto(val):
            if val == "True":
                return True
            if val == "False":
                return False
            return "auto"

        df_prophet = pd.DataFrame({"ds": series.index, "y": series.values}).reset_index(drop=True)

        model = Prophet(
            changepoint_prior_scale=params.get("changepoint_prior_scale", 0.05),
            seasonality_prior_scale=params.get("seasonality_prior_scale", 10.0),
            yearly_seasonality=_to_bool_or_auto(params.get("yearly_seasonality", "auto")),
            weekly_seasonality=_to_bool_or_auto(params.get("weekly_seasonality", "auto")),
            daily_seasonality=_to_bool_or_auto(params.get("daily_seasonality", "auto")),
            interval_width=0.95,
        )
        model.fit(df_prophet)
        self.model = model
        self._n_history = len(df_prophet)
        self._freq_str = self._resolve_freq()

    def _resolve_freq(self) -> str:
        freq = self.freq or ""
        mapping = {
            "D": "D", "B": "B", "W": "W", "MS": "MS", "ME": "ME",
            "QS": "QS", "YS": "YS", "h": "h", "H": "h", "min": "min", "T": "min",
        }
        for key, val in mapping.items():
            if freq.startswith(key):
                return val
        return "D"

    def predict(self, horizon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        future = self.model.make_future_dataframe(periods=horizon, freq=self._freq_str)
        fc = self.model.predict(future)
        tail = fc.tail(horizon)
        return tail["yhat"].values, tail["yhat_lower"].values, tail["yhat_upper"].values

    @classmethod
    def get_default_params(cls) -> Dict:
        return {
            "changepoint_prior_scale": 0.05,
            "seasonality_prior_scale": 10.0,
            "yearly_seasonality": "auto",
            "weekly_seasonality": "auto",
            "daily_seasonality": "auto",
        }

    @classmethod
    def is_available(cls) -> bool:
        try:
            from prophet import Prophet  # noqa: F401
            return True
        except ImportError:
            return False
