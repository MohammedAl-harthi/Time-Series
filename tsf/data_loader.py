from __future__ import annotations

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

SUPPORTED_EXTENSIONS = {
    ".csv": "CSV",
    ".txt": "Text (CSV/TSV/custom delimiter)",
    ".xlsx": "Excel (xlsx)",
    ".xls": "Excel (xls)",
    ".json": "JSON",
    ".xml": "XML",
}

FREQUENCY_OPTIONS = {
    "Auto-detect": None,
    "Daily (D)": "D",
    "Business Days (B)": "B",
    "Weekly (W)": "W",
    "Monthly Start (MS)": "MS",
    "Monthly End (ME)": "ME",
    "Quarterly Start (QS)": "QS",
    "Yearly Start (YS)": "YS",
    "Hourly (h)": "h",
    "Minutely (min)": "min",
}


def load_file(path: str) -> pd.DataFrame:
    """Load a data file into a DataFrame. Supports CSV, TXT, Excel, JSON, XML."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}")

    df: Optional[pd.DataFrame] = None

    if ext in (".csv", ".txt"):
        for sep in [",", ";", "\t", "|", " "]:
            try:
                candidate = pd.read_csv(path, sep=sep, engine="python")
                if candidate.shape[1] > 1:
                    df = candidate
                    break
            except Exception:
                continue
        if df is None:
            df = pd.read_csv(path)

    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path, engine="openpyxl" if ext == ".xlsx" else "xlrd")

    elif ext == ".json":
        try:
            df = pd.read_json(path)
        except Exception:
            df = pd.read_json(path, orient="records")
        if isinstance(df, pd.Series):
            df = df.to_frame()

    elif ext == ".xml":
        df = pd.read_xml(path)

    if df is None or df.empty:
        raise ValueError("File loaded but is empty or could not be parsed.")

    df.columns = [str(c).strip() for c in df.columns]
    return df


def detect_date_columns(df: pd.DataFrame) -> list[str]:
    """Return column names that likely contain datetime data."""
    date_cols: list[str] = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            date_cols.append(col)
            continue
        if df[col].dtype == object or str(df[col].dtype).startswith("string"):
            sample = df[col].dropna().head(20)
            try:
                parsed = pd.to_datetime(sample, errors="coerce")
                if parsed.notna().sum() >= max(1, len(sample) * 0.7):
                    date_cols.append(col)
            except Exception:
                pass
    return date_cols


def detect_numeric_columns(df: pd.DataFrame) -> list[str]:
    """Return column names with numeric data."""
    return df.select_dtypes(include=[np.number]).columns.tolist()


def prepare_series(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    freq: Optional[str] = None,
) -> pd.Series:
    """Convert DataFrame columns into a DatetimeIndex time series."""
    work = df[[date_col, target_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col])
    work = work.sort_values(date_col).drop_duplicates(subset=[date_col])
    work = work.set_index(date_col)
    series = pd.to_numeric(work[target_col], errors="coerce").dropna()
    series.index.freq = None

    if freq:
        try:
            series = series.asfreq(freq, method="pad")
        except Exception:
            pass
    else:
        try:
            inf = pd.infer_freq(series.index)
            if inf:
                series = series.asfreq(inf, method="pad")
        except Exception:
            pass

    return series


def infer_frequency(df: pd.DataFrame, date_col: str) -> Optional[str]:
    """Try to infer time series frequency from a date column."""
    try:
        dates = pd.to_datetime(df[date_col], errors="coerce").dropna().sort_values()
        return pd.infer_freq(dates)
    except Exception:
        return None
