"""
Time Series Forecaster
======================
PyQt6 desktop application for multi-algorithm time series forecasting.

Supported input formats : CSV, TXT, Excel (.xlsx/.xls), JSON, XML
Supported algorithms    : ARIMA, SARIMA, Prophet, ETS,
                          LSTM, GRU, TFT (simplified), XGBoost, LightGBM

Usage
-----
    python main.py

Install dependencies first:
    pip install -r requirements.txt
"""

import os
import sys
import multiprocessing

# ── macOS: prevent fork() crash when Qt + Stan/cmdstanpy subprocesses coexist
# Qt initialises the Objective-C runtime; any subsequent fork() is blocked by
# the OS unless this variable is set BEFORE the first Objective-C allocation.
os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"

# Force Python's multiprocessing to use 'spawn' instead of 'fork' on macOS.
# 'fork' + Qt event loop = guaranteed segfault on Apple Silicon / macOS 12+.
if sys.platform == "darwin":
    multiprocessing.set_start_method("spawn", force=True)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt

from tsf.main_window import MainWindow


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("Time Series Forecaster")
    app.setOrganizationName("TSF")

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
