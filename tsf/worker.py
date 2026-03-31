from __future__ import annotations

import traceback
from typing import Dict, List, Type

import numpy as np
import pandas as pd
from PyQt6.QtCore import QThread, pyqtSignal

from tsf.models.base import BaseForecaster


class ForecastWorker(QThread):
    """Runs forecasting models in a background thread to keep the UI responsive."""

    progress = pyqtSignal(int)            # 0–100
    log = pyqtSignal(str)                 # status message
    model_done = pyqtSignal(str, dict)    # model_name, results dict
    all_done = pyqtSignal()
    error_signal = pyqtSignal(str, str)   # model_name, traceback

    def __init__(
        self,
        series: pd.Series,
        model_classes: List[Type[BaseForecaster]],
        params: Dict[str, Dict],
        horizon: int,
    ) -> None:
        super().__init__()
        self.series = series
        self.model_classes = model_classes
        self.params = params
        self.horizon = horizon
        self._stop_flag = False

    def stop(self) -> None:
        self._stop_flag = True

    def run(self) -> None:
        n = len(self.model_classes)
        for idx, ModelClass in enumerate(self.model_classes):
            if self._stop_flag:
                self.log.emit("Cancelled.")
                break

            name = ModelClass.name
            self.log.emit(f"▶ [{idx + 1}/{n}] {name} — evaluating on test split…")
            try:
                mp = self.params.get(name, {})
                forecaster = ModelClass()

                metrics = forecaster.evaluate(self.series, mp)
                m_str = (
                    f"MAE={metrics.get('MAE', '—')}  "
                    f"RMSE={metrics.get('RMSE', '—')}  "
                    f"MAPE={metrics.get('MAPE', '—')}%"
                    if metrics
                    else "metrics unavailable"
                )

                self.log.emit(f"  ↳ fitting on full series…")
                forecaster.fit(self.series, mp)

                self.log.emit(f"  ↳ generating {self.horizon}-step forecast…")
                fc, lo, hi = forecaster.predict(self.horizon)

                freq_str = str(self.series.index.freq) if self.series.index.freq else None
                future_dates = forecaster.get_future_dates(self.series.index[-1], self.horizon, freq_str)

                results: Dict = {
                    "model_name": name,
                    "forecast": fc,
                    "lower_ci": lo,
                    "upper_ci": hi,
                    "future_dates": future_dates,
                    "metrics": metrics,
                    "color": ModelClass.color,
                }
                self.model_done.emit(name, results)
                self.log.emit(f"  ✓ {name} done  ({m_str})")

            except Exception as exc:
                tb = traceback.format_exc()
                self.error_signal.emit(name, tb)
                self.log.emit(f"  ✗ {name} failed: {exc}")

            self.progress.emit(int((idx + 1) / n * 100))

        self.all_done.emit()
