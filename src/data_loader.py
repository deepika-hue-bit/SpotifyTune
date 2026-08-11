"""
Load the original Spotify catalog CSV.

This module never modifies or overwrites the raw file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import EXPECTED_COLUMNS, RAW_CSV_PATH, resolve_raw_csv_path
from src.utils import setup_logging

logger = setup_logging()


def load_raw_tracks(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the raw Spotify CSV into a DataFrame.

    Parameters
    ----------
    csv_path:
        Optional explicit path. If omitted, uses config.resolve_raw_csv_path().

    Returns
    -------
    pd.DataFrame
        Untouched raw catalog (except Pandas dtype inference).
    """
    path = Path(csv_path) if csv_path is not None else resolve_raw_csv_path()
    if not path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {path}")

    logger.info("Loading raw CSV from %s", path)
    df = pd.read_csv(path, low_memory=False)
    logger.info("Loaded shape=%s", df.shape)

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        logger.warning("Expected columns missing from CSV: %s", missing_cols)

    extra_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra_cols:
        logger.info("Additional columns present (kept): %s", extra_cols)

    return df


def dataset_overview(df: pd.DataFrame) -> dict:
    """
    Compute a concise quality overview used by EDA and preprocessing reports.

    Adapts to columns that actually exist — does not invent fields.
    """
    overview: dict = {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing": {
            c: int(df[c].isna().sum())
            for c in df.columns
            if df[c].isna().any()
        },
        "duplicate_rows": int(df.duplicated().sum()),
    }

    if "track_id" in df.columns:
        overview["unique_track_ids"] = int(df["track_id"].nunique())
        overview["duplicate_track_ids"] = int(df["track_id"].duplicated().sum())

    if "artist_name" in df.columns:
        overview["unique_artists"] = int(df["artist_name"].nunique())

    if "genre" in df.columns:
        overview["unique_genres"] = int(df["genre"].nunique())
        overview["genre_counts"] = df["genre"].value_counts().to_dict()

    if "country" in df.columns:
        overview["unique_countries"] = int(df["country"].nunique())
        overview["country_counts"] = df["country"].value_counts().to_dict()

    if "release_date" in df.columns:
        dates = pd.to_datetime(df["release_date"], errors="coerce")
        overview["date_min"] = str(dates.min()) if dates.notna().any() else None
        overview["date_max"] = str(dates.max()) if dates.notna().any() else None
        overview["unparseable_dates"] = int(dates.isna().sum())

    if "popularity" in df.columns:
        overview["popularity_min"] = int(df["popularity"].min())
        overview["popularity_max"] = int(df["popularity"].max())
        overview["popularity_median"] = float(df["popularity"].median())

    if "stream_count" in df.columns:
        overview["stream_count_min"] = int(df["stream_count"].min())
        overview["stream_count_max"] = int(df["stream_count"].max())
        overview["stream_count_median"] = float(df["stream_count"].median())

    return overview


def get_raw_csv_path() -> Path:
    """Return the resolved raw CSV path (for notebooks / UI)."""
    return resolve_raw_csv_path() if RAW_CSV_PATH.exists() else resolve_raw_csv_path()
