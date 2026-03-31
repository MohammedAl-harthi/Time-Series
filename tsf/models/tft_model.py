from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .base import BaseForecaster
from .lstm_model import _make_sequences


class TFTForecaster(BaseForecaster):
    """
    Simplified Temporal Fusion Transformer using PyTorch.
    Implements a Transformer encoder over temporal windows — capturing
    the core attention-based temporal reasoning of the full TFT architecture.
    """

    name = "TFT"
    color = "#ff7b72"

    def fit(self, series: pd.Series, params: Dict) -> None:
        import torch
        import torch.nn as nn
        from sklearn.preprocessing import MinMaxScaler

        self.history = series.copy()
        self.last_date = series.index[-1]
        self.freq = str(series.index.freq) if series.index.freq else None

        lookback = int(params.get("lookback", 30))
        hidden_size = int(params.get("hidden_size", 64))
        num_heads = int(params.get("attention_heads", 4))
        dropout = float(params.get("dropout", 0.1))
        epochs = int(params.get("epochs", 50))
        batch_size = int(params.get("batch_size", 32))
        lr = float(params.get("learning_rate", 1e-3))

        # Ensure hidden_size divisible by num_heads
        while hidden_size % num_heads != 0:
            num_heads = max(1, num_heads - 1)

        self._scaler = MinMaxScaler()
        scaled = self._scaler.fit_transform(
            series.values.reshape(-1, 1)
        ).flatten().astype(np.float32)

        X, y = _make_sequences(scaled, lookback)
        X_t = torch.from_numpy(X).unsqueeze(-1)   # (N, T, 1)
        y_t = torch.from_numpy(y)

        class _TFT(nn.Module):
            def __init__(self, h: int, heads: int, drop: float) -> None:
                super().__init__()
                self.proj = nn.Linear(1, h)
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=h, nhead=heads, dim_feedforward=h * 4,
                    dropout=drop, batch_first=True,
                )
                self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
                self.gate = nn.Sequential(nn.Linear(h, h), nn.Sigmoid())
                self.head = nn.Linear(h, 1)

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                x = self.proj(x)
                enc = self.encoder(x)
                last = enc[:, -1, :]
                gated = last * self.gate(last)
                return self.head(gated).squeeze(-1)

        model = _TFT(hidden_size, num_heads, dropout)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
        criterion = nn.HuberLoss()

        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        best_loss = float("inf")
        best_state = None
        patience_count = 0

        model.train()
        for epoch in range(epochs):
            total = 0.0
            for xb, yb in loader:
                opt.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += loss.item()
            avg = total / len(loader)
            scheduler.step(avg)
            if avg < best_loss:
                best_loss = avg
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
            if patience_count >= 15:
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()

        self.model = model
        self._lookback = lookback
        self._last_seq = scaled[-lookback:].copy()
        self._torch = torch

    def predict(self, horizon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        import torch

        forecasts: list[float] = []
        seq = self._last_seq.copy()
        self.model.eval()
        with torch.no_grad():
            for _ in range(horizon):
                x = torch.from_numpy(seq[-self._lookback:]).unsqueeze(0).unsqueeze(-1)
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
            "lookback": 30,
            "hidden_size": 64,
            "attention_heads": 4,
            "dropout": 0.1,
            "epochs": 50,
            "batch_size": 32,
            "learning_rate": 0.001,
        }

    @classmethod
    def is_available(cls) -> bool:
        try:
            import torch  # noqa: F401
            from sklearn.preprocessing import MinMaxScaler  # noqa: F401
            return True
        except ImportError:
            return False
