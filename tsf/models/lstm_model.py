from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .base import BaseForecaster


def _make_sequences(data: np.ndarray, lookback: int) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


class _RNNForecasterBase(BaseForecaster):
    """Shared PyTorch implementation for LSTM and GRU."""

    _cell_type: str = "LSTM"
    name = "RNN"
    color = "#d2a8ff"

    def fit(self, series: pd.Series, params: Dict) -> None:
        from sklearn.preprocessing import MinMaxScaler

        self.history = series.copy()
        self.last_date = series.index[-1]
        self.freq = str(series.index.freq) if series.index.freq else None

        lookback   = int(params.get("lookback", 30))
        units      = int(params.get("units", 64))
        n_layers   = int(params.get("layers", 2))
        dropout    = float(params.get("dropout", 0.2))
        epochs     = int(params.get("epochs", 50))
        batch_size = int(params.get("batch_size", 32))

        self._scaler = MinMaxScaler()
        scaled = self._scaler.fit_transform(
            series.values.reshape(-1, 1)
        ).flatten().astype(np.float32)

        X, y = _make_sequences(scaled, lookback)
        X_t = torch.from_numpy(X).unsqueeze(-1)   # (N, T, 1)
        y_t = torch.from_numpy(y)

        # Build model
        RNNCell = nn.LSTM if self._cell_type == "LSTM" else nn.GRU
        model = _RNNNet(RNNCell, input_size=1, hidden_size=units,
                        num_layers=n_layers, dropout=dropout)

        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()
        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True
        )

        best_loss = float("inf")
        best_state = None
        patience_count = 0

        model.train()
        for _ in range(epochs):
            total = 0.0
            for xb, yb in loader:
                opt.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += loss.item()
            avg = total / len(loader)
            if avg < best_loss:
                best_loss = avg
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
            if patience_count >= 10:
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()

        self.model = model
        self._lookback = lookback
        self._last_seq = scaled[-lookback:].copy()

    def predict(self, horizon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        forecasts: list[float] = []
        seq = self._last_seq.copy()
        self.model.eval()
        with torch.no_grad():
            for _ in range(horizon):
                x = torch.from_numpy(
                    seq[-self._lookback:].astype(np.float32)
                ).unsqueeze(0).unsqueeze(-1)   # (1, T, 1)
                pred = float(self.model(x).item())
                forecasts.append(pred)
                seq = np.append(seq, np.float32(pred))

        fc = self._scaler.inverse_transform(
            np.array(forecasts, dtype=np.float32).reshape(-1, 1)
        ).flatten()
        sigma = float(np.std(self.history.values)) * 0.1
        return fc, fc - 1.96 * sigma, fc + 1.96 * sigma

    @classmethod
    def get_default_params(cls) -> Dict:
        return {
            "lookback": 30, "units": 64, "layers": 2,
            "dropout": 0.2, "epochs": 50, "batch_size": 32,
        }

    @classmethod
    def is_available(cls) -> bool:
        try:
            import torch  # noqa: F401
            from sklearn.preprocessing import MinMaxScaler  # noqa: F401
            return True
        except ImportError:
            return False


class _RNNNet(nn.Module):
    """Thin wrapper so LSTM and GRU share the same forward logic."""

    def __init__(
        self,
        cell_cls,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        drop = dropout if num_layers > 1 else 0.0
        self.rnn = cell_cls(
            input_size, hidden_size,
            num_layers=num_layers,
            dropout=drop,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class LSTMForecaster(_RNNForecasterBase):
    name = "LSTM"
    color = "#d2a8ff"
    _cell_type = "LSTM"


class GRUForecaster(_RNNForecasterBase):
    name = "GRU"
    color = "#ffa657"
    _cell_type = "GRU"
