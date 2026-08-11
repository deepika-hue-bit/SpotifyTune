"""Shared helpers for paths, logging, and lightweight stats."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return a module-level logger for SpotifyTune."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("spotifytune")


def ensure_dirs(*paths: Path) -> None:
    """Create directories if they do not already exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def save_json(obj: Any, path: Path) -> None:
    """Write a JSON artifact with UTF-8 encoding."""
    ensure_dirs(path.parent)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return str(obj)


def iqr_bounds(series: pd.Series, factor: float = 1.5) -> tuple[float, float]:
    """Return (lower, upper) Tukey IQR fences for a numeric series."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - factor * iqr), float(q3 + factor * iqr)


def summarize_missing(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Return missing counts and percentages per column."""
    out: dict[str, dict[str, float]] = {}
    n = len(df)
    for col in df.columns:
        miss = int(df[col].isna().sum())
        if miss:
            out[col] = {"missing": miss, "pct": round(100.0 * miss / n, 4)}
    return out
