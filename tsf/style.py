DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #0d1117;
}
QWidget {
    background-color: #0d1117;
    color: #e6edf3;
    font-size: 13px;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
QScrollBar:vertical {
    background: #161b22;
    width: 8px;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #30363d;
    border-radius: 4px;
    min-height: 20px;
}
QScrollBar::handle:vertical:hover { background: #484f58; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QScrollBar:horizontal {
    background: #161b22;
    height: 8px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal {
    background: #30363d;
    border-radius: 4px;
    min-width: 20px;
}
QScrollBar::handle:horizontal:hover { background: #484f58; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }

QGroupBox {
    border: 1px solid #30363d;
    border-radius: 8px;
    margin-top: 14px;
    padding: 10px 8px 8px 8px;
    font-weight: bold;
    color: #8b949e;
    font-size: 11px;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    background-color: #0d1117;
}

QPushButton {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 7px 14px;
    color: #e6edf3;
    font-weight: 500;
}
QPushButton:hover { background-color: #30363d; border-color: #8b949e; }
QPushButton:pressed { background-color: #161b22; }
QPushButton:disabled { color: #484f58; border-color: #21262d; }

QPushButton#btn_run {
    background-color: #238636;
    border-color: #2ea043;
    color: white;
    font-weight: bold;
    font-size: 14px;
    padding: 10px;
}
QPushButton#btn_run:hover { background-color: #2ea043; }
QPushButton#btn_run:disabled {
    background-color: #161b22;
    border-color: #30363d;
    color: #484f58;
}

QPushButton#btn_load {
    background-color: #1f6feb;
    border-color: #388bfd;
    color: white;
    font-weight: bold;
}
QPushButton#btn_load:hover { background-color: #388bfd; }

QPushButton#btn_export {
    background-color: #6e40c9;
    border-color: #8b5cf6;
    color: white;
}
QPushButton#btn_export:hover { background-color: #7c3aed; }
QPushButton#btn_export:disabled {
    background-color: #161b22;
    border-color: #30363d;
    color: #484f58;
}

QComboBox {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 10px;
    color: #e6edf3;
    min-height: 28px;
}
QComboBox:hover { border-color: #58a6ff; }
QComboBox::drop-down { border: none; width: 20px; }
QComboBox::down-arrow { width: 10px; height: 10px; }
QComboBox QAbstractItemView {
    background-color: #21262d;
    border: 1px solid #30363d;
    selection-background-color: #1f6feb;
    color: #e6edf3;
    outline: none;
}

QSpinBox, QDoubleSpinBox {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 8px;
    color: #e6edf3;
    min-height: 28px;
}
QSpinBox:hover, QDoubleSpinBox:hover { border-color: #58a6ff; }
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    background-color: #30363d;
    border: none;
    width: 16px;
    border-radius: 3px;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover,
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: #484f58;
}

QCheckBox { spacing: 8px; color: #e6edf3; }
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 3px;
    border: 1px solid #484f58;
    background-color: #21262d;
}
QCheckBox::indicator:checked {
    background-color: #1f6feb;
    border-color: #388bfd;
}
QCheckBox::indicator:hover { border-color: #58a6ff; }

QTabWidget::pane {
    border: 1px solid #30363d;
    border-radius: 0 8px 8px 8px;
    background-color: #161b22;
}
QTabBar::tab {
    background-color: transparent;
    color: #8b949e;
    padding: 8px 18px;
    margin-right: 2px;
    border-bottom: 2px solid transparent;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}
QTabBar::tab:selected { color: #58a6ff; border-bottom: 2px solid #58a6ff; background-color: #161b22; }
QTabBar::tab:hover:!selected { color: #e6edf3; background-color: #21262d; }

QProgressBar {
    border: 1px solid #30363d;
    border-radius: 4px;
    background-color: #21262d;
    color: transparent;
    height: 6px;
    text-align: center;
}
QProgressBar::chunk { background-color: #1f6feb; border-radius: 4px; }

QLabel { color: #e6edf3; }
QLabel#lbl_muted { color: #8b949e; font-size: 12px; }
QLabel#lbl_title {
    color: #e6edf3;
    font-size: 18px;
    font-weight: bold;
    letter-spacing: -0.3px;
}
QLabel#lbl_badge {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 2px 6px;
    color: #8b949e;
    font-size: 11px;
}

QTableWidget {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
    gridline-color: #21262d;
    color: #e6edf3;
    alternate-background-color: #1c2128;
}
QTableWidget::item { padding: 5px 8px; border: none; }
QTableWidget::item:selected { background-color: #1f6feb; color: white; }
QHeaderView::section {
    background-color: #21262d;
    color: #8b949e;
    border: none;
    border-right: 1px solid #30363d;
    border-bottom: 1px solid #30363d;
    padding: 6px 10px;
    font-weight: bold;
    font-size: 12px;
}

QTextEdit {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 6px;
    color: #8b949e;
    font-family: 'Menlo', 'Monaco', 'Courier New', monospace;
    font-size: 12px;
    padding: 4px;
}

QLineEdit {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 10px;
    color: #e6edf3;
    min-height: 28px;
}
QLineEdit:hover { border-color: #58a6ff; }
QLineEdit:focus { border-color: #1f6feb; }

QSplitter::handle { background-color: #30363d; }
QSplitter::handle:horizontal { width: 2px; }
QSplitter::handle:vertical { height: 2px; }

QStatusBar {
    background-color: #161b22;
    border-top: 1px solid #30363d;
    color: #8b949e;
    font-size: 12px;
}

QToolTip {
    background-color: #21262d;
    border: 1px solid #30363d;
    color: #e6edf3;
    padding: 4px 8px;
    border-radius: 4px;
}

QFrame#separator {
    background-color: #30363d;
    max-height: 1px;
}
"""

PLOT_RC = {
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#8b949e",
    "axes.titlecolor": "#e6edf3",
    "text.color": "#e6edf3",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "grid.color": "#21262d",
    "grid.linestyle": "-",
    "grid.alpha": 0.7,
    "legend.facecolor": "#21262d",
    "legend.edgecolor": "#30363d",
    "legend.labelcolor": "#e6edf3",
    "figure.dpi": 100,
    "savefig.facecolor": "#0d1117",
    "savefig.edgecolor": "#0d1117",
}
