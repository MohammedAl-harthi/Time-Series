from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Type

import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QFont, QColor, QIcon
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QFrame, QGroupBox, QHBoxLayout, QLabel, QMainWindow, QProgressBar,
    QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter,
    QStatusBar, QTabWidget, QTableWidget, QTableWidgetItem, QTextEdit,
    QVBoxLayout, QWidget,
)

from tsf.data_loader import (
    FREQUENCY_OPTIONS, detect_date_columns, detect_numeric_columns,
    load_file, prepare_series,
)
from tsf.models import ALL_MODELS
from tsf.models.base import BaseForecaster
from tsf.style import DARK_STYLESHEET, PLOT_RC
from tsf.worker import ForecastWorker

# ---------------------------------------------------------------------------
# Parameter definitions for each model
# ---------------------------------------------------------------------------
PARAM_DEFS: Dict[str, list] = {
    "ARIMA": [
        {"name": "p", "label": "AR order (p)", "type": "int", "default": 2, "min": 0, "max": 20},
        {"name": "d", "label": "Diff order (d)", "type": "int", "default": 1, "min": 0, "max": 5},
        {"name": "q", "label": "MA order (q)", "type": "int", "default": 2, "min": 0, "max": 20},
        {"name": "auto", "label": "Auto-detect (pmdarima)", "type": "bool", "default": False},
    ],
    "SARIMA": [
        {"name": "p", "label": "AR order (p)", "type": "int", "default": 1, "min": 0, "max": 10},
        {"name": "d", "label": "Diff order (d)", "type": "int", "default": 1, "min": 0, "max": 3},
        {"name": "q", "label": "MA order (q)", "type": "int", "default": 1, "min": 0, "max": 10},
        {"name": "P", "label": "Seasonal AR (P)", "type": "int", "default": 1, "min": 0, "max": 5},
        {"name": "D", "label": "Seasonal diff (D)", "type": "int", "default": 1, "min": 0, "max": 2},
        {"name": "Q", "label": "Seasonal MA (Q)", "type": "int", "default": 1, "min": 0, "max": 5},
        {"name": "m", "label": "Seasonal period (m)", "type": "int", "default": 12, "min": 2, "max": 365},
        {"name": "auto", "label": "Auto-detect (pmdarima)", "type": "bool", "default": False},
    ],
    "Prophet": [
        {"name": "changepoint_prior_scale", "label": "Changepoint scale", "type": "float",
         "default": 0.05, "min": 0.001, "max": 10.0, "decimals": 3, "step": 0.01},
        {"name": "seasonality_prior_scale", "label": "Seasonality scale", "type": "float",
         "default": 10.0, "min": 0.01, "max": 100.0, "decimals": 2, "step": 1.0},
        {"name": "yearly_seasonality", "label": "Yearly seasonality", "type": "choice",
         "choices": ["auto", "True", "False"], "default": "auto"},
        {"name": "weekly_seasonality", "label": "Weekly seasonality", "type": "choice",
         "choices": ["auto", "True", "False"], "default": "auto"},
        {"name": "daily_seasonality", "label": "Daily seasonality", "type": "choice",
         "choices": ["auto", "True", "False"], "default": "auto"},
    ],
    "ETS": [
        {"name": "trend", "label": "Trend", "type": "choice",
         "choices": ["add", "mul", "None"], "default": "add"},
        {"name": "seasonal", "label": "Seasonal", "type": "choice",
         "choices": ["add", "mul", "None"], "default": "add"},
        {"name": "damped_trend", "label": "Damped trend", "type": "bool", "default": False},
        {"name": "seasonal_periods", "label": "Seasonal periods", "type": "int",
         "default": 12, "min": 2, "max": 365},
    ],
    "LSTM": [
        {"name": "lookback", "label": "Lookback window", "type": "int", "default": 30, "min": 5, "max": 200},
        {"name": "units", "label": "Hidden units", "type": "int", "default": 64, "min": 8, "max": 512},
        {"name": "layers", "label": "LSTM layers", "type": "int", "default": 2, "min": 1, "max": 5},
        {"name": "dropout", "label": "Dropout", "type": "float",
         "default": 0.2, "min": 0.0, "max": 0.8, "decimals": 2, "step": 0.05},
        {"name": "epochs", "label": "Max epochs", "type": "int", "default": 50, "min": 1, "max": 500},
        {"name": "batch_size", "label": "Batch size", "type": "int", "default": 32, "min": 8, "max": 256},
    ],
    "GRU": [
        {"name": "lookback", "label": "Lookback window", "type": "int", "default": 30, "min": 5, "max": 200},
        {"name": "units", "label": "Hidden units", "type": "int", "default": 64, "min": 8, "max": 512},
        {"name": "layers", "label": "GRU layers", "type": "int", "default": 2, "min": 1, "max": 5},
        {"name": "dropout", "label": "Dropout", "type": "float",
         "default": 0.2, "min": 0.0, "max": 0.8, "decimals": 2, "step": 0.05},
        {"name": "epochs", "label": "Max epochs", "type": "int", "default": 50, "min": 1, "max": 500},
        {"name": "batch_size", "label": "Batch size", "type": "int", "default": 32, "min": 8, "max": 256},
    ],
    "TFT": [
        {"name": "lookback", "label": "Lookback window", "type": "int", "default": 30, "min": 5, "max": 200},
        {"name": "hidden_size", "label": "Hidden size", "type": "int", "default": 64, "min": 16, "max": 512},
        {"name": "attention_heads", "label": "Attention heads", "type": "int", "default": 4, "min": 1, "max": 16},
        {"name": "dropout", "label": "Dropout", "type": "float",
         "default": 0.1, "min": 0.0, "max": 0.8, "decimals": 2, "step": 0.05},
        {"name": "epochs", "label": "Max epochs", "type": "int", "default": 50, "min": 1, "max": 500},
        {"name": "batch_size", "label": "Batch size", "type": "int", "default": 32, "min": 8, "max": 256},
        {"name": "learning_rate", "label": "Learning rate", "type": "float",
         "default": 0.001, "min": 1e-5, "max": 0.1, "decimals": 5, "step": 0.0001},
    ],
    "XGBoost": [
        {"name": "n_lags", "label": "Lag features", "type": "int", "default": 30, "min": 1, "max": 200},
        {"name": "n_estimators", "label": "Estimators", "type": "int", "default": 200, "min": 10, "max": 2000},
        {"name": "max_depth", "label": "Max depth", "type": "int", "default": 6, "min": 1, "max": 20},
        {"name": "learning_rate", "label": "Learning rate", "type": "float",
         "default": 0.1, "min": 0.001, "max": 1.0, "decimals": 3, "step": 0.01},
    ],
    "LightGBM": [
        {"name": "n_lags", "label": "Lag features", "type": "int", "default": 30, "min": 1, "max": 200},
        {"name": "n_estimators", "label": "Estimators", "type": "int", "default": 200, "min": 10, "max": 2000},
        {"name": "num_leaves", "label": "Num leaves", "type": "int", "default": 31, "min": 2, "max": 1024},
        {"name": "learning_rate", "label": "Learning rate", "type": "float",
         "default": 0.1, "min": 0.001, "max": 1.0, "decimals": 3, "step": 0.01},
    ],
}

# Model color dots for legend
MODEL_COLORS = {m.name: m.color for m in ALL_MODELS}


# ---------------------------------------------------------------------------
# Helper widgets
# ---------------------------------------------------------------------------

def _sep() -> QFrame:
    f = QFrame()
    f.setObjectName("separator")
    f.setFrameShape(QFrame.Shape.HLine)
    f.setFixedHeight(1)
    return f


def _label(text: str, muted: bool = False, bold: bool = False, size: int = 0) -> QLabel:
    lbl = QLabel(text)
    if muted:
        lbl.setObjectName("lbl_muted")
    if bold:
        font = lbl.font()
        font.setBold(True)
        lbl.setFont(font)
    if size:
        font = lbl.font()
        font.setPointSize(size)
        lbl.setFont(font)
    return lbl


class _ColorDot(QLabel):
    def __init__(self, color: str) -> None:
        super().__init__("●")
        self.setStyleSheet(f"color: {color}; font-size: 14px;")
        self.setFixedWidth(18)


class _ParamBox(QWidget):
    """Dynamic parameter form generated from PARAM_DEFS."""

    def __init__(self, model_name: str) -> None:
        super().__init__()
        self._widgets: Dict[str, QWidget] = {}
        layout = QFormLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)
        layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        defs = PARAM_DEFS.get(model_name, [])
        for d in defs:
            w: QWidget
            if d["type"] == "int":
                w = QSpinBox()
                w.setRange(d.get("min", 0), d.get("max", 9999))
                w.setValue(d["default"])
            elif d["type"] == "float":
                w = QDoubleSpinBox()
                w.setRange(d.get("min", 0.0), d.get("max", 9999.0))
                w.setDecimals(d.get("decimals", 3))
                w.setSingleStep(d.get("step", 0.01))
                w.setValue(d["default"])
            elif d["type"] == "bool":
                w = QCheckBox()
                w.setChecked(d["default"])
            elif d["type"] == "choice":
                w = QComboBox()
                w.addItems(d["choices"])
                if d["default"] in d["choices"]:
                    w.setCurrentText(d["default"])
            else:
                continue

            lbl = QLabel(d["label"])
            lbl.setObjectName("lbl_muted")
            layout.addRow(lbl, w)
            self._widgets[d["name"]] = w

    def get_params(self) -> Dict:
        out = {}
        for name, w in self._widgets.items():
            if isinstance(w, QCheckBox):
                out[name] = w.isChecked()
            elif isinstance(w, QComboBox):
                out[name] = w.currentText()
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                out[name] = w.value()
        return out


# ---------------------------------------------------------------------------
# Matplotlib canvas wrapper
# ---------------------------------------------------------------------------

class _MplCanvas(FigureCanvasQTAgg):
    def __init__(self) -> None:
        with plt.rc_context(PLOT_RC):
            fig = Figure(figsize=(10, 5), tight_layout=True)
        self.axes = fig.add_subplot(111)
        super().__init__(fig)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)


# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Time Series Forecaster")
        self.setMinimumSize(1280, 780)
        self.resize(1400, 860)

        self._df: Optional[pd.DataFrame] = None
        self._series: Optional[pd.Series] = None
        self._results: Dict[str, dict] = {}
        self._worker: Optional[ForecastWorker] = None
        self._model_checkboxes: Dict[str, QCheckBox] = {}
        self._param_boxes: Dict[str, _ParamBox] = {}

        self.setStyleSheet(DARK_STYLESHEET)
        self._build_ui()
        self._status("Ready — load a data file to begin.")

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([340, 1060])

        central = QWidget()
        central.setLayout(QVBoxLayout())
        central.layout().setContentsMargins(0, 0, 0, 0)
        central.layout().addWidget(splitter)
        self.setCentralWidget(central)

        bar = QStatusBar()
        bar.setSizeGripEnabled(False)
        self.setStatusBar(bar)
        self._status_lbl = QLabel()
        self._status_lbl.setObjectName("lbl_muted")
        bar.addWidget(self._status_lbl)

    # ── Left control panel ────────────────────────────────────────────

    def _build_left_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(340)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        container = QWidget()
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(12, 12, 12, 12)
        vbox.setSpacing(10)

        # --- Title ---
        title = QLabel("TS Forecaster")
        title.setObjectName("lbl_title")
        vbox.addWidget(title)
        vbox.addWidget(_sep())

        # --- Load Data ---
        grp_load = QGroupBox("Data Source")
        gl = QVBoxLayout(grp_load)
        gl.setSpacing(6)
        self._btn_load = QPushButton("  Load File…")
        self._btn_load.setObjectName("btn_load")
        self._btn_load.setToolTip("CSV, TXT, Excel, JSON, XML")
        self._btn_load.clicked.connect(self._on_load_file)
        self._lbl_file = QLabel("No file loaded")
        self._lbl_file.setObjectName("lbl_muted")
        self._lbl_file.setWordWrap(True)
        self._lbl_info = QLabel("")
        self._lbl_info.setObjectName("lbl_muted")
        gl.addWidget(self._btn_load)
        gl.addWidget(self._lbl_file)
        gl.addWidget(self._lbl_info)
        vbox.addWidget(grp_load)

        # --- Columns ---
        grp_cols = QGroupBox("Series Configuration")
        gcl = QFormLayout(grp_cols)
        gcl.setSpacing(6)
        gcl.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._combo_date = QComboBox()
        self._combo_date.setToolTip("Column containing timestamps")
        self._combo_target = QComboBox()
        self._combo_target.setToolTip("Numeric column to forecast")
        self._combo_freq = QComboBox()
        self._combo_freq.addItems(list(FREQUENCY_OPTIONS.keys()))
        self._combo_freq.setToolTip("Time series frequency")

        gcl.addRow(_label("Date column", muted=True), self._combo_date)
        gcl.addRow(_label("Target column", muted=True), self._combo_target)
        gcl.addRow(_label("Frequency", muted=True), self._combo_freq)
        vbox.addWidget(grp_cols)

        # --- Forecast Horizon ---
        grp_hz = QGroupBox("Forecast")
        ghz = QFormLayout(grp_hz)
        ghz.setSpacing(6)
        ghz.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self._spin_horizon = QSpinBox()
        self._spin_horizon.setRange(1, 3650)
        self._spin_horizon.setValue(30)
        self._spin_horizon.setSuffix("  steps")
        ghz.addRow(_label("Horizon", muted=True), self._spin_horizon)
        vbox.addWidget(grp_hz)

        # --- Algorithm Selection ---
        grp_algos = QGroupBox("Algorithms")
        galg = QVBoxLayout(grp_algos)
        galg.setSpacing(4)
        for m in ALL_MODELS:
            row = QHBoxLayout()
            cb = QCheckBox(m.name)
            avail = m.is_available()
            if not avail:
                cb.setToolTip("Required packages not installed")
                cb.setEnabled(False)
            else:
                cb.setChecked(m.name in ("ARIMA", "ETS"))
            dot = _ColorDot(m.color)
            row.addWidget(dot)
            row.addWidget(cb)
            row.addStretch()
            galg.addLayout(row)
            self._model_checkboxes[m.name] = cb
        vbox.addWidget(grp_algos)

        # --- Hyperparameters ---
        grp_params = QGroupBox("Hyperparameters")
        gpv = QVBoxLayout(grp_params)
        gpv.setSpacing(0)

        self._param_tabs = QTabWidget()
        self._param_tabs.setUsesScrollButtons(True)
        for m in ALL_MODELS:
            if PARAM_DEFS.get(m.name):
                pbox = _ParamBox(m.name)
                self._param_tabs.addTab(pbox, m.name)
                self._param_boxes[m.name] = pbox
        gpv.addWidget(self._param_tabs)
        vbox.addWidget(grp_params)

        # --- Actions ---
        self._btn_run = QPushButton("▶  Run Forecast")
        self._btn_run.setObjectName("btn_run")
        self._btn_run.setEnabled(False)
        self._btn_run.clicked.connect(self._on_run)

        self._btn_stop = QPushButton("■  Stop")
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._on_stop)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setFixedHeight(6)

        self._btn_export = QPushButton("  Export Results…")
        self._btn_export.setObjectName("btn_export")
        self._btn_export.setEnabled(False)
        self._btn_export.clicked.connect(self._on_export)

        vbox.addWidget(self._btn_run)
        vbox.addWidget(self._btn_stop)
        vbox.addWidget(self._progress)
        vbox.addWidget(self._btn_export)
        vbox.addStretch()

        scroll.setWidget(container)
        return scroll

    # ── Right results panel ───────────────────────────────────────────

    def _build_right_panel(self) -> QWidget:
        self._tabs = QTabWidget()

        # Plot tab
        plot_widget = QWidget()
        pvbox = QVBoxLayout(plot_widget)
        pvbox.setContentsMargins(8, 8, 8, 4)
        pvbox.setSpacing(4)
        self._canvas = _MplCanvas()
        self._toolbar = NavigationToolbar2QT(self._canvas, plot_widget)
        self._toolbar.setStyleSheet(
            "QToolBar { background: #161b22; border: none; spacing: 4px; }"
            "QToolButton { background: #21262d; border: 1px solid #30363d; "
            "border-radius: 4px; padding: 3px; color: #e6edf3; }"
            "QToolButton:hover { background: #30363d; }"
        )
        pvbox.addWidget(self._toolbar)
        pvbox.addWidget(self._canvas)
        self._tabs.addTab(plot_widget, "Forecast Plot")

        # Data Preview tab
        self._tbl_data = QTableWidget()
        self._tbl_data.setAlternatingRowColors(True)
        self._tbl_data.horizontalHeader().setStretchLastSection(True)
        self._tabs.addTab(self._tbl_data, "Data Preview")

        # Metrics tab
        metrics_w = QWidget()
        mvbox = QVBoxLayout(metrics_w)
        mvbox.setContentsMargins(8, 8, 8, 8)
        self._tbl_metrics = QTableWidget()
        self._tbl_metrics.setAlternatingRowColors(True)
        self._tbl_metrics.setColumnCount(4)
        self._tbl_metrics.setHorizontalHeaderLabels(["Model", "MAE", "RMSE", "MAPE (%)"])
        self._tbl_metrics.horizontalHeader().setStretchLastSection(True)
        mvbox.addWidget(_label("Test-split evaluation metrics", muted=True))
        mvbox.addWidget(self._tbl_metrics)
        self._tabs.addTab(metrics_w, "Metrics")

        # Log tab
        log_w = QWidget()
        lvbox = QVBoxLayout(log_w)
        lvbox.setContentsMargins(8, 8, 8, 8)
        self._log_edit = QTextEdit()
        self._log_edit.setReadOnly(True)
        lvbox.addWidget(self._log_edit)
        self._tabs.addTab(log_w, "Log")

        self._draw_empty_plot()
        return self._tabs

    # ------------------------------------------------------------------
    # File loading
    # ------------------------------------------------------------------

    def _on_load_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Time Series File",
            str(Path.home()),
            "All Supported (*.csv *.txt *.xlsx *.xls *.json *.xml);;"
            "CSV (*.csv);;Text (*.txt);;Excel (*.xlsx *.xls);;"
            "JSON (*.json);;XML (*.xml)",
        )
        if not path:
            return
        try:
            df = load_file(path)
            self._df = df
            self._lbl_file.setText(Path(path).name)
            self._lbl_info.setText(f"{len(df):,} rows × {df.shape[1]} cols")

            date_cols = detect_date_columns(df)
            num_cols = detect_numeric_columns(df)

            self._combo_date.clear()
            self._combo_date.addItems(date_cols if date_cols else df.columns.tolist())
            self._combo_target.clear()
            self._combo_target.addItems(num_cols if num_cols else df.columns.tolist())

            self._populate_data_table(df)
            self._btn_run.setEnabled(True)
            self._status(f"Loaded: {Path(path).name}  ({len(df):,} rows, {df.shape[1]} columns)")
        except Exception as exc:
            self._log(f"Error loading file: {exc}")
            self._status(f"Failed to load file: {exc}")

    def _populate_data_table(self, df: pd.DataFrame, max_rows: int = 500) -> None:
        preview = df.head(max_rows)
        self._tbl_data.setRowCount(len(preview))
        self._tbl_data.setColumnCount(len(df.columns))
        self._tbl_data.setHorizontalHeaderLabels(df.columns.tolist())
        for r, row in enumerate(preview.itertuples(index=False)):
            for c, val in enumerate(row):
                item = QTableWidgetItem(str(val) if val is not None else "")
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self._tbl_data.setItem(r, c, item)
        self._tbl_data.resizeColumnsToContents()

    # ------------------------------------------------------------------
    # Run / Stop
    # ------------------------------------------------------------------

    def _on_run(self) -> None:
        if self._df is None:
            return

        date_col = self._combo_date.currentText()
        target_col = self._combo_target.currentText()
        freq_key = self._combo_freq.currentText()
        freq = FREQUENCY_OPTIONS.get(freq_key, None)
        horizon = self._spin_horizon.value()

        try:
            series = prepare_series(self._df, date_col, target_col, freq)
        except Exception as exc:
            self._log(f"Error preparing series: {exc}")
            self._status(f"Series preparation failed: {exc}")
            return

        if len(series) < 10:
            self._status("Not enough data points (minimum 10 required).")
            return

        self._series = series
        self._results.clear()
        self._tbl_metrics.setRowCount(0)
        self._log_edit.clear()
        self._progress.setValue(0)

        selected = [
            m for m in ALL_MODELS
            if self._model_checkboxes.get(m.name, QCheckBox()).isChecked()
        ]
        if not selected:
            self._status("Select at least one algorithm.")
            return

        params = {m.name: self._param_boxes[m.name].get_params()
                  for m in selected if m.name in self._param_boxes}

        self._log(f"Series: {len(series)} points  [{series.index[0]}  →  {series.index[-1]}]")
        self._log(f"Frequency: {series.index.freq or 'irregular'}")
        self._log(f"Horizon: {horizon} steps")
        self._log(f"Models: {[m.name for m in selected]}\n")

        self._draw_history_only(series)

        self._btn_run.setEnabled(False)
        self._btn_stop.setEnabled(True)
        self._btn_export.setEnabled(False)

        self._worker = ForecastWorker(series, selected, params, horizon)
        self._worker.log.connect(self._log)
        self._worker.progress.connect(self._progress.setValue)
        self._worker.model_done.connect(self._on_model_done)
        self._worker.all_done.connect(self._on_all_done)
        self._worker.error_signal.connect(self._on_model_error)
        self._worker.start()
        self._status("Running forecasts…")

    def _on_stop(self) -> None:
        if self._worker:
            self._worker.stop()
        self._btn_stop.setEnabled(False)
        self._status("Stopping…")

    # ------------------------------------------------------------------
    # Worker callbacks
    # ------------------------------------------------------------------

    def _on_model_done(self, name: str, results: dict) -> None:
        self._results[name] = results
        self._update_plot()
        self._update_metrics_row(name, results.get("metrics", {}))

    def _on_model_error(self, name: str, tb: str) -> None:
        self._log(f"\n--- {name} ERROR ---\n{tb}\n")

    def _on_all_done(self) -> None:
        self._btn_run.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._btn_export.setEnabled(bool(self._results))
        self._status(f"Done — {len(self._results)} model(s) completed.")
        self._tabs.setCurrentIndex(0)

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------

    def _draw_empty_plot(self) -> None:
        ax = self._canvas.axes
        ax.clear()
        with plt.rc_context(PLOT_RC):
            ax.set_facecolor(PLOT_RC["axes.facecolor"])
            ax.text(
                0.5, 0.5, "Load data and run forecast to see results",
                transform=ax.transAxes, ha="center", va="center",
                color="#484f58", fontsize=14,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        self._canvas.draw_idle()

    def _draw_history_only(self, series: pd.Series) -> None:
        ax = self._canvas.axes
        ax.clear()
        with plt.rc_context(PLOT_RC):
            ax.set_facecolor(PLOT_RC["axes.facecolor"])
            ax.plot(series.index, series.values, color="#e6edf3", linewidth=1.2,
                    label="Historical", zorder=3)
            ax.set_title("Time Series — Waiting for forecasts…", pad=10)
            ax.set_xlabel("")
            ax.set_ylabel("Value")
            ax.grid(True, alpha=0.4)
            ax.legend(loc="upper left", fontsize=9)
            ax.tick_params(axis="x", rotation=30)
        self._canvas.draw_idle()

    def _update_plot(self) -> None:
        if self._series is None:
            return
        ax = self._canvas.axes
        ax.clear()
        with plt.rc_context(PLOT_RC):
            ax.set_facecolor(PLOT_RC["axes.facecolor"])
            series = self._series
            ax.plot(series.index, series.values, color="#e6edf3", linewidth=1.4,
                    label="Historical", zorder=5)

            for name, res in self._results.items():
                color = res["color"]
                fc = res["forecast"]
                lo = res["lower_ci"]
                hi = res["upper_ci"]
                dates = res["future_dates"]
                all_dates = list(series.index[-1:]) + list(dates)
                all_fc = np.concatenate([[series.values[-1]], fc])
                all_lo = np.concatenate([[series.values[-1]], lo])
                all_hi = np.concatenate([[series.values[-1]], hi])
                ax.plot(all_dates, all_fc, color=color, linewidth=1.8,
                        label=name, zorder=4)
                ax.fill_between(all_dates, all_lo, all_hi, color=color, alpha=0.12, zorder=2)

            ax.axvline(x=series.index[-1], color="#484f58", linestyle="--",
                       linewidth=0.9, alpha=0.7, label="Forecast start")
            ax.set_title("Time Series Forecast", pad=10)
            ax.set_ylabel("Value")
            ax.grid(True, alpha=0.4)
            ax.legend(loc="upper left", fontsize=9, framealpha=0.85)
            ax.tick_params(axis="x", rotation=30)
        self._canvas.draw_idle()

    # ------------------------------------------------------------------
    # Metrics table
    # ------------------------------------------------------------------

    def _update_metrics_row(self, name: str, metrics: dict) -> None:
        row = self._tbl_metrics.rowCount()
        self._tbl_metrics.insertRow(row)
        color = MODEL_COLORS.get(name, "#ffffff")

        name_item = QTableWidgetItem(f"  {name}")
        name_item.setForeground(QColor(color))
        name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self._tbl_metrics.setItem(row, 0, name_item)

        for col, key in enumerate(["MAE", "RMSE", "MAPE"], start=1):
            val = metrics.get(key)
            txt = f"{val}" if val is not None else "—"
            item = QTableWidgetItem(txt)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._tbl_metrics.setItem(row, col, item)

        self._tbl_metrics.resizeColumnsToContents()

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def _on_export(self) -> None:
        if not self._results:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Forecasts", str(Path.home() / "forecasts.csv"),
            "CSV (*.csv)",
        )
        if not path:
            return
        try:
            rows = []
            for name, res in self._results.items():
                for i, (dt, fc, lo, hi) in enumerate(
                    zip(res["future_dates"], res["forecast"],
                        res["lower_ci"], res["upper_ci"])
                ):
                    rows.append({
                        "model": name,
                        "step": i + 1,
                        "date": str(dt.date() if hasattr(dt, "date") else dt),
                        "forecast": round(float(fc), 6),
                        "lower_95ci": round(float(lo), 6),
                        "upper_95ci": round(float(hi), 6),
                    })
            df_out = pd.DataFrame(rows)
            df_out.to_csv(path, index=False)
            self._status(f"Exported {len(df_out)} rows to {Path(path).name}")
        except Exception as exc:
            self._status(f"Export failed: {exc}")

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _log(self, msg: str) -> None:
        self._log_edit.append(msg)

    def _status(self, msg: str) -> None:
        self._status_lbl.setText(msg)
