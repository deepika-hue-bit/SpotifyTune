"""
Shared catalog loading and track-index helpers.

All recommenders read the featured artifact table; none touch the raw CSV.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import FEATURED_CSV, FEATURED_PARQUET
from src.utils import setup_logging

logger = setup_logging()

DISPLAY_COLS = [
    "track_id",
    "track_name",
    "artist_name",
    "album_name",
    "genre",
    "country",
    "label",
    "popularity",
    "stream_count",
    "release_year",
    "danceability",
    "energy",
    "loudness",
    "instrumentalness",
    "tempo",
    "duration_minutes",
    "key",
    "mode",
    "explicit",
    "normalized_popularity",
    "log_stream_count",
    "music_profile_summary",
]


def load_featured_catalog(path: Optional[Path] = None) -> pd.DataFrame:
    """Load featured tracks (parquet preferred)."""
    if path is not None:
        path = Path(path)
        if path.suffix.lower() == ".parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path, low_memory=False)

    if FEATURED_PARQUET.exists():
        logger.info("Loading featured catalog: %s", FEATURED_PARQUET)
        return pd.read_parquet(FEATURED_PARQUET)
    if FEATURED_CSV.exists():
        logger.info("Loading featured catalog: %s", FEATURED_CSV)
        return pd.read_csv(FEATURED_CSV, low_memory=False)

    raise FileNotFoundError(
        "Featured catalog missing. Run: python -m src.feature_engineering"
    )


def build_id_index(df: pd.DataFrame) -> dict[str, int]:
    """Map track_id -> row position (dataframe order / matrix row)."""
    return {str(tid): i for i, tid in enumerate(df["track_id"].astype(str).tolist())}


def resolve_track_index(
    df: pd.DataFrame,
    id_index: dict[str, int],
    *,
    track_id: Optional[str] = None,
    track_name: Optional[str] = None,
    artist_name: Optional[str] = None,
) -> int:
    """
    Resolve a seed track to a row index.

    Raises ValueError on missing / ambiguous selections.
    """
    if track_id is not None:
        key = str(track_id)
        if key not in id_index:
            raise ValueError(f"Unknown track_id: {track_id}")
        return id_index[key]

    if track_name is None:
        raise ValueError("Provide track_id or track_name")

    mask = df["track_name"].astype(str).str.lower() == str(track_name).lower()
    if artist_name:
        mask &= df["artist_name"].astype(str).str.lower() == str(artist_name).lower()
    hits = df.index[mask].tolist()
    if not hits:
        raise ValueError(f"No track found for name={track_name!r} artist={artist_name!r}")
    if len(hits) > 1 and not artist_name:
        raise ValueError(
            f"Ambiguous track_name={track_name!r} ({len(hits)} matches). "
            "Provide artist_name or track_id."
        )
    # df may not be RangeIndex after filters; use position via id
    tid = str(df.loc[hits[0], "track_id"])
    return id_index[tid]


def search_tracks(
    df: pd.DataFrame,
    query: str,
    *,
    limit: int = 20,
) -> pd.DataFrame:
    """Case-insensitive substring search over track_name and artist_name."""
    q = (query or "").strip()
    if not q:
        return df.head(0).copy()
    ql = q.lower()
    name = df["track_name"].astype(str).str.lower()
    artist = df["artist_name"].astype(str).str.lower()
    hit = name.str.contains(ql, regex=False) | artist.str.contains(ql, regex=False)
    cols = [c for c in DISPLAY_COLS if c in df.columns]
    return df.loc[hit, cols].head(limit).reset_index(drop=True)
