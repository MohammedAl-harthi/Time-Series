from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .base import BaseForecaster


def _lag_features(data: np.ndarray, n_lags: int) -> Tuple[np.ndarray, np.ndarray]:
    """Create lagged feature matrix from a 1-D array."""
    n = len(data)
    X = np.stack([data[i : n - n_lags + i] for i in range(n_lags)], axis=1)
    y = data[n_lags:]
    return X.astype(np.float32), y.astype(np.float32)


class _GBMBase(BaseForecaster):
    name = "GBM"
    color = "#e3b341"

    def _build_model(self, params: Dict):
        raise NotImplementedError

    def fit(self, series: pd.Series, params: Dict) -> None:
        from sklearn.preprocessing import StandardScaler

        self.history = series.copy()
        self.last_date = series.index[-1]
        self.freq = str(series.index.freq) if series.index.freq else None

        n_lags = int(params.get("n_lags", 30))
        values = series.values.astype(np.float64)

        self._scaler = StandardScaler()
        scaled = self._scaler.fit_transform(values.reshape(-1, 1)).flatten()

        X, y = _lag_features(scaled, n_lags)
        self.model = self._build_model(params)
        self.model.fit(X, y)

        self._n_lags = n_lags
        self._last_seq = scaled[-n_lags:].copy()

    def predict(self, horizon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        forecasts: list[float] = []
        seq = self._last_seq.copy()
        for _ in range(horizon):
            x = seq[-self._n_lags:].reshape(1, -1).astype(np.float32)
            pred = float(self.model.predict(x)[0])
            forecasts.append(pred)
            seq = np.append(seq, pred)

        fc = self._scaler.inverse_transform(
            np.array(forecasts, dtype=np.float32).reshape(-1, 1)
        ).flatten()
        sigma = float(np.std(self.history.values)) * 0.1
        return fc, fc - 1.96 * sigma, fc + 1.96 * sigma

    @classmethod
    def is_available(cls) -> bool:
        try:
            from sklearn.preprocessing import StandardScaler  # noqa: F401
            return True
        except ImportError:
            return False


class XGBoostForecaster(_GBMBase):
    name = "XGBoost"
    color = "#e3b341"

    def _build_model(self, params: Dict):
        import xgboost as xgb

        return xgb.XGBRegressor(
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=int(params.get("max_depth", 6)),
            learning_rate=float(params.get("learning_rate", 0.1)),
            subsample=0.8,
            colsample_bytree=0.8,
            verbosity=0,
            n_jobs=-1,
        )

    @classmethod
    def get_default_params(cls) -> Dict:
        return {"n_lags": 30, "n_estimators": 200, "max_depth": 6, "learning_rate": 0.1}

    @classmethod
    def is_available(cls) -> bool:
        try:
            import xgboost  # noqa: F401
            from sklearn.preprocessing import StandardScaler  # noqa: F401
            return True
        except ImportError:
            return False


class LightGBMForecaster(_GBMBase):
    name = "LightGBM"
    color = "#d29922"

    def _build_model(self, params: Dict):
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=int(params.get("max_depth", -1)),
            learning_rate=float(params.get("learning_rate", 0.1)),
            num_leaves=int(params.get("num_leaves", 31)),
            subsample=0.8,
            colsample_bytree=0.8,
            verbose=-1,
            n_jobs=-1,
        )

    @classmethod
    def get_default_params(cls) -> Dict:
        return {"n_lags": 30, "n_estimators": 200, "max_depth": -1, "learning_rate": 0.1, "num_leaves": 31}

    @classmethod
    def is_available(cls) -> bool:
        try:
            import lightgbm  # noqa: F401
            from sklearn.preprocessing import StandardScaler  # noqa: F401
            return True
        except ImportError:
            return False
