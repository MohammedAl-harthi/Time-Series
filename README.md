<div align="center">

# 📈 Time Series Forecaster

**A dark-themed PyQt6 desktop app for multi-algorithm time series forecasting.**  
Load any data file, pick your algorithms, and compare forecasts side-by-side — all in one window.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![PyQt6](https://img.shields.io/badge/PyQt6-6.4%2B-41CD52?logo=qt&logoColor=white)](https://pypi.org/project/PyQt6/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![App Screenshot](screenshots/Image1.png)

</div>

---

## Features

- **Universal file loader** — CSV, TXT, Excel (`.xlsx` / `.xls`), JSON, XML
- **9 forecasting algorithms** — classical stats, neural networks, and gradient boosting
- **Multi-model overlay** — run all selected models and compare forecasts on the same plot with 95 % confidence bands
- **Background threading** — models train in a `QThread` so the UI never freezes
- **Test-split evaluation** — automatic MAE / RMSE / MAPE metrics on a held-out window
- **Interactive plot toolbar** — pan, zoom, save via the embedded Matplotlib toolbar
- **Export to CSV** — date, forecast, lower/upper CI for every model
- **Fully dark-themed** — GitHub-dark colour scheme throughout

---

## Algorithms

| # | Algorithm | Library | Best for |
|---|-----------|---------|----------|
| 1 | **ARIMA** | `statsmodels` + optional `pmdarima` auto-detect | Stationary / differenced series |
| 2 | **SARIMA** | `statsmodels` + optional `pmdarima` auto-detect | Seasonal patterns |
| 3 | **Prophet** | `prophet` (Meta) | Business time series with holidays / trend changes |
| 4 | **ETS** (Holt-Winters) | `statsmodels` | Trend + seasonality decomposition |
| 5 | **LSTM** | `PyTorch` | Long-range temporal dependencies |
| 6 | **GRU** | `PyTorch` | Faster alternative to LSTM |
| 7 | **TFT** (Temporal Fusion Transformer) | `PyTorch` | Attention-based, complex multi-pattern series |
| 8 | **XGBoost** on lag features | `xgboost` | Non-linear tabular patterns |
| 9 | **LightGBM** on lag features | `lightgbm` | Fast gradient boosting at scale |

---

## Screenshots

<div align="center">

### Forecast Plot — ARIMA + ETS on Yahoo Finance daily stock data (1,258 rows)

![Forecast](screenshots/Screenshot%202026-03-31%20at%203.13.14%E2%80%AFpm.png)

</div>

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/MohammedAl-harthi/Time-Series.git
cd Time-Series
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
.venv\Scripts\activate      # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **macOS note:** TensorFlow is **not** required. LSTM, GRU and TFT all run on PyTorch, which fully supports macOS (including Apple Silicon via MPS).

### 4. Run the app

```bash
python main.py
```

---

## Usage

| Step | Action |
|------|--------|
| **1** | Click **Load File…** and open any CSV / Excel / JSON / XML file |
| **2** | Select your **Date column** and **Target column** |
| **3** | Set a **Frequency** (or leave on Auto-detect) |
| **4** | Choose a **Forecast horizon** (number of future steps) |
| **5** | Tick one or more **algorithms** from the left panel |
| **6** | Adjust **hyperparameters** in the tabbed panel below |
| **7** | Click **▶ Run Forecast** and watch results appear live |
| **8** | Switch between **Forecast Plot**, **Data Preview**, **Metrics**, and **Log** tabs |
| **9** | Click **Export Results…** to save forecasts as a CSV |

---

## Project Structure

```
Time-Series/
├── main.py                    # Entry point
├── requirements.txt
└── tsf/
    ├── style.py               # Dark QSS stylesheet + Matplotlib RC params
    ├── data_loader.py         # File I/O (CSV, TXT, Excel, JSON, XML)
    ├── worker.py              # QThread background runner
    ├── main_window.py         # Full PyQt6 UI
    └── models/
        ├── base.py            # Abstract BaseForecaster (fit / predict / evaluate)
        ├── arima_model.py     # ARIMA + SARIMA
        ├── prophet_model.py   # Facebook / Meta Prophet
        ├── ets_model.py       # Exponential Smoothing (Holt-Winters)
        ├── lstm_model.py      # LSTM & GRU (PyTorch)
        ├── tft_model.py       # Temporal Fusion Transformer (PyTorch)
        └── gbm_model.py       # XGBoost & LightGBM (lag features)
```

---

## Requirements

| Package | Purpose |
|---------|---------|
| `PyQt6` | UI framework |
| `matplotlib` | Embedded forecast plot |
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical arrays |
| `statsmodels` | ARIMA, SARIMA, ETS |
| `prophet` | Meta Prophet |
| `torch` | LSTM, GRU, TFT |
| `xgboost` | XGBoost |
| `lightgbm` | LightGBM |
| `scikit-learn` | Data scaling |
| `pmdarima` | Optional auto ARIMA/SARIMA order detection |
| `openpyxl` / `lxml` | Excel and XML file support |

---

## Supported Input Formats

| Format | Extensions |
|--------|-----------|
| CSV | `.csv` |
| Text (delimited) | `.txt` (auto-detects `,` `;` `\t` `\|`) |
| Excel | `.xlsx`, `.xls` |
| JSON | `.json` |
| XML | `.xml` |

---

## Metrics

Each model is evaluated on an automatic **held-out test split** (last 15 % of the series) before fitting on the full data for forecasting.

| Metric | Description |
|--------|-------------|
| **MAE** | Mean Absolute Error |
| **RMSE** | Root Mean Squared Error |
| **MAPE** | Mean Absolute Percentage Error (%) |

---

## macOS Notes

On macOS, the app sets the following at startup to prevent segfaults caused by Qt's Objective-C runtime conflicting with `cmdstanpy` (Prophet) and PyTorch subprocess spawning:

```python
os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"
multiprocessing.set_start_method("spawn", force=True)
```

These are applied automatically — no manual configuration needed.

---

## License

MIT © [Mohammed Al-Harthi](https://github.com/MohammedAl-harthi)
