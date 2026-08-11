"""
Reproducible preprocessing pipeline for SpotifyTune.

Design principles
-----------------
* Never modify or overwrite the original CSV.
* Write cleaned outputs only to artifacts/.
* Prefer imputation / type fixes over aggressive row deletion.
* Do not blindly drop IQR outliers — long-tail streams/popularity are
  informative for discovery and popularity-bias experiments.
* Avoid leakage-prone transforms that require future user interaction data
  (none available in this catalog).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    FIGURES_DIR,
    PREPROCESS_REPORT,
    PROCESSED_CSV,
    PROCESSED_PARQUET,
    RESULTS_DIR,
)
from src.data_loader import dataset_overview, load_raw_tracks
from src.utils import ensure_dirs, iqr_bounds, save_json, setup_logging, summarize_missing

logger = setup_logging()


@dataclass
class PreprocessResult:
    """Container for cleaned data and a machine-readable decision log."""

    data: pd.DataFrame
    report: dict[str, Any] = field(default_factory=dict)


def _clean_text(series: pd.Series) -> pd.Series:
    """Strip whitespace; convert empty strings to NA."""
    out = series.astype("string").str.strip()
    out = out.mask(out.str.len() == 0, pd.NA)
    # Normalize common null tokens seen as strings
    out = out.mask(out.str.lower().isin(["nan", "none", "null", "n/a"]), pd.NA)
    return out


def clean_tracks(
    df: pd.DataFrame,
    *,
    drop_missing_titles: bool = False,
) -> PreprocessResult:
    """
    Apply deterministic cleaning rules to a raw catalog DataFrame.

    Parameters
    ----------
    df:
        Raw tracks DataFrame.
    drop_missing_titles:
        If True, drop rows with missing track_name after cleaning.
        Default False — keep rows and impute a placeholder so audio-based
        recommenders can still use the track.

    Returns
    -------
    PreprocessResult
        Cleaned frame + decision report.
    """
    report: dict[str, Any] = {
        "decisions": [],
        "input_shape": list(df.shape),
        "raw_overview": dataset_overview(df),
    }
    work = df.copy()

    # --- Text fields ---
    text_cols = [
        c
        for c in ["track_id", "track_name", "artist_name", "album_name", "genre", "country", "label"]
        if c in work.columns
    ]
    for col in text_cols:
        before = int(work[col].isna().sum())
        work[col] = _clean_text(work[col])
        after = int(work[col].isna().sum())
        report["decisions"].append(
            {
                "step": f"normalize_text:{col}",
                "reason": "Strip whitespace and normalize empty/null tokens to NA.",
                "missing_before": before,
                "missing_after": after,
            }
        )

    # Impute missing titles/albums — do not invent musical content
    if "track_name" in work.columns:
        n_miss = int(work["track_name"].isna().sum())
        if drop_missing_titles and n_miss:
            work = work.dropna(subset=["track_name"]).copy()
            report["decisions"].append(
                {
                    "step": "drop_missing_track_name",
                    "reason": "Optional: titles required for display; user enabled drop.",
                    "rows_removed": n_miss,
                }
            )
        elif n_miss:
            work["track_name"] = work["track_name"].fillna("Unknown Track")
            report["decisions"].append(
                {
                    "step": "impute_track_name",
                    "reason": (
                        "Keep rows for audio recommenders; placeholder avoids silent NA "
                        "in UI search without fabricating real titles."
                    ),
                    "rows_imputed": n_miss,
                }
            )

    if "album_name" in work.columns:
        n_miss = int(work["album_name"].isna().sum())
        if n_miss:
            work["album_name"] = work["album_name"].fillna("Unknown Album")
            report["decisions"].append(
                {
                    "step": "impute_album_name",
                    "reason": "Missing albums are rare; placeholder preserves rows.",
                    "rows_imputed": n_miss,
                }
            )

    # --- Exact duplicate rows ---
    n_dup_rows = int(work.duplicated().sum())
    if n_dup_rows:
        work = work.drop_duplicates().copy()
        report["decisions"].append(
            {
                "step": "drop_exact_duplicate_rows",
                "reason": "Exact duplicates add no information and inflate popularity counts.",
                "rows_removed": n_dup_rows,
            }
        )
    else:
        report["decisions"].append(
            {
                "step": "drop_exact_duplicate_rows",
                "reason": "No exact duplicate rows found.",
                "rows_removed": 0,
            }
        )

    # --- Duplicate track_id (keep first) ---
    if "track_id" in work.columns:
        n_dup_id = int(work["track_id"].duplicated().sum())
        if n_dup_id:
            work = work.drop_duplicates(subset=["track_id"], keep="first").copy()
            report["decisions"].append(
                {
                    "step": "dedupe_track_id",
                    "reason": "track_id must be unique for indexing recommenders.",
                    "rows_removed": n_dup_id,
                }
            )
        else:
            report["decisions"].append(
                {
                    "step": "dedupe_track_id",
                    "reason": "All track_id values already unique.",
                    "rows_removed": 0,
                }
            )

    # Soft duplicates (same title+artist, different IDs): flag only — keep both.
    # Different IDs may still be distinct catalog entries; deleting risks data loss.
    if {"track_name", "artist_name"}.issubset(work.columns):
        soft_mask = work.duplicated(subset=["track_name", "artist_name"], keep=False)
        report["soft_duplicate_rows"] = int(soft_mask.sum())
        report["decisions"].append(
            {
                "step": "flag_soft_duplicates",
                "reason": (
                    "Same title+artist with different track_id are flagged but retained. "
                    "Blind deletion could remove legitimate distinct releases."
                ),
                "rows_flagged": int(soft_mask.sum()),
            }
        )
        work["is_soft_duplicate"] = soft_mask.astype(int)

    # --- Dates ---
    if "release_date" in work.columns:
        parsed = pd.to_datetime(work["release_date"], errors="coerce")
        n_bad = int(parsed.isna().sum())
        work["release_date"] = parsed
        work["release_year"] = parsed.dt.year.astype("Int64")
        work["release_month"] = parsed.dt.month.astype("Int64")
        work["release_decade"] = ((parsed.dt.year // 10) * 10).astype("Int64")
        report["decisions"].append(
            {
                "step": "parse_release_date",
                "reason": (
                    "Convert to datetime and derive year/month/decade for EDA and "
                    "context filters. Invalid dates become NA (not fabricated)."
                ),
                "unparseable": n_bad,
            }
        )

    # --- Numeric types & validity clamps ---
    # Clamp only values outside physically/API-valid ranges; do not delete rows.
    clamps = {
        "danceability": (0.0, 1.0),
        "energy": (0.0, 1.0),
        "instrumentalness": (0.0, 1.0),
        "popularity": (0.0, 100.0),
    }
    for col, (lo, hi) in clamps.items():
        if col not in work.columns:
            continue
        n_out = int(((work[col] < lo) | (work[col] > hi)).sum())
        if n_out:
            work[col] = work[col].clip(lo, hi)
        report["decisions"].append(
            {
                "step": f"clip_valid_range:{col}",
                "reason": f"Enforce valid range [{lo}, {hi}] without dropping rows.",
                "values_clipped": n_out,
            }
        )

    if "key" in work.columns:
        # Spotify musical key is 0–11; leave as categorical integer
        n_bad_key = int(((work["key"] < 0) | (work["key"] > 11)).sum())
        report["decisions"].append(
            {
                "step": "validate_key",
                "reason": "Key should be integer 0–11. Out-of-range values flagged only.",
                "invalid_count": n_bad_key,
            }
        )

    for col in ["mode", "explicit"]:
        if col in work.columns:
            work[col] = work[col].astype("Int64")
            report["decisions"].append(
                {
                    "step": f"cast:{col}",
                    "reason": f"{col} is binary; store as nullable integer.",
                }
            )

    # Duration / tempo / streams: reject only impossible non-positive values
    if "duration_ms" in work.columns:
        n_bad = int((work["duration_ms"] <= 0).sum())
        if n_bad:
            # Replace impossible durations with median (rare); keep row
            med = float(work.loc[work["duration_ms"] > 0, "duration_ms"].median())
            work.loc[work["duration_ms"] <= 0, "duration_ms"] = med
        report["decisions"].append(
            {
                "step": "fix_nonpositive_duration",
                "reason": "Duration must be positive; impute median if needed.",
                "rows_fixed": n_bad,
            }
        )
        work["duration_minutes"] = work["duration_ms"] / 60000.0

    if "tempo" in work.columns:
        n_bad = int((work["tempo"] <= 0).sum())
        if n_bad:
            med = float(work.loc[work["tempo"] > 0, "tempo"].median())
            work.loc[work["tempo"] <= 0, "tempo"] = med
        report["decisions"].append(
            {
                "step": "fix_nonpositive_tempo",
                "reason": "Tempo (BPM) must be positive; impute median if needed.",
                "rows_fixed": n_bad,
            }
        )

    if "stream_count" in work.columns:
        n_neg = int((work["stream_count"] < 0).sum())
        if n_neg:
            work.loc[work["stream_count"] < 0, "stream_count"] = 0
        # log1p for EDA / later modeling — derived, not leakage
        work["log_stream_count"] = np.log1p(work["stream_count"].astype(float))
        report["decisions"].append(
            {
                "step": "log_stream_count",
                "reason": (
                    "Stream counts are heavily right-skewed; log1p stabilizes scale "
                    "for plots and similarity weighting. Raw stream_count retained."
                ),
                "negative_fixed": n_neg,
            }
        )

    # --- Outlier policy (document, do not delete) ---
    outlier_summary: dict[str, Any] = {}
    for col in [
        c
        for c in [
            "duration_ms",
            "popularity",
            "danceability",
            "energy",
            "loudness",
            "instrumentalness",
            "tempo",
            "stream_count",
        ]
        if c in work.columns
    ]:
        low, high = iqr_bounds(work[col])
        mask = (work[col] < low) | (work[col] > high)
        outlier_summary[col] = {
            "n_flagged": int(mask.sum()),
            "pct": round(100.0 * mask.mean(), 3),
            "lower": low,
            "upper": high,
        }
    report["outlier_iqr_flags"] = outlier_summary
    report["decisions"].append(
        {
            "step": "outlier_policy",
            "reason": (
                "IQR flags are recorded for transparency. Rows are NOT removed: "
                "high stream_count / popularity are meaningful hits, and audio "
                "extremes are valid musical variation. Discovery experiments need "
                "the full popularity spectrum."
            ),
            "action": "flag_only",
        }
    )

    # --- Light scaling helpers for EDA (stored as extra columns; raw kept) ---
    if "popularity" in work.columns:
        work["normalized_popularity"] = work["popularity"].astype(float) / 100.0
        report["decisions"].append(
            {
                "step": "normalized_popularity",
                "reason": "Map popularity to [0,1] for comparable plotting and later hybrid weights.",
            }
        )

    # Categorical dtype for memory / groupbys (optional but helpful)
    for col in ["genre", "country", "label"]:
        if col in work.columns:
            work[col] = work[col].astype("category")

    report["output_shape"] = list(work.shape)
    report["missing_after"] = summarize_missing(work)
    report["cleaned_overview"] = dataset_overview(work)

    return PreprocessResult(data=work, report=report)


def save_processed(
    result: PreprocessResult,
    *,
    csv_path=PROCESSED_CSV,
    parquet_path=PROCESSED_PARQUET,
    report_path=PREPROCESS_REPORT,
) -> dict[str, str]:
    """Persist cleaned data and the preprocessing report. Never touches the raw CSV."""
    ensure_dirs(ARTIFACTS_DIR, RESULTS_DIR, FIGURES_DIR)
    result.data.to_csv(csv_path, index=False)
    try:
        result.data.to_parquet(parquet_path, index=False)
        parquet_ok = True
    except Exception as exc:  # noqa: BLE001 — parquet engine may be optional
        logger.warning("Parquet save skipped (%s). CSV artifact still written.", exc)
        parquet_ok = False

    save_json(result.report, report_path)
    paths = {
        "csv": str(csv_path),
        "report": str(report_path),
    }
    if parquet_ok:
        paths["parquet"] = str(parquet_path)
    logger.info("Saved processed artifacts: %s", paths)
    return paths


def run_preprocessing_pipeline(
    csv_path: Optional[str] = None,
    *,
    drop_missing_titles: bool = False,
) -> PreprocessResult:
    """
    End-to-end: load raw CSV → clean → save artifacts.

    The original file is read-only.
    """
    ensure_dirs(ARTIFACTS_DIR, RESULTS_DIR, FIGURES_DIR)
    raw = load_raw_tracks(csv_path)
    result = clean_tracks(raw, drop_missing_titles=drop_missing_titles)
    save_processed(result)
    return result


if __name__ == "__main__":
    out = run_preprocessing_pipeline()
    print(f"Cleaned shape: {out.data.shape}")
    print(f"Decisions logged: {len(out.report['decisions'])}")
    print(f"Report: {PREPROCESS_REPORT}")
