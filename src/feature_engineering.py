"""
Feature engineering for SpotifyTune (Step 4).

Builds recommendation-ready features from the *processed* catalog only:
  * interpretable music profiles (per-track dicts)
  * scaled audio feature matrix (+ optional key/mode one-hots)
  * content-text fields for later TF-IDF / metadata similarity

Does NOT train or run recommenders.
Does NOT modify the original raw CSV.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    AUDIO_CATEGORICAL_FOR_MATRIX,
    AUDIO_MATRIX_META,
    AUDIO_MATRIX_NPY,
    AUDIO_SCALE_FEATURES,
    AUDIO_SCALER_JOBLIB,
    CONTENT_TEXT_FIELDS,
    FEATURE_REPORT,
    FEATURED_CSV,
    FEATURED_PARQUET,
    MODELS_DIR,
    MUSIC_PROFILES_SAMPLE,
    PROCESSED_CSV,
    PROCESSED_PARQUET,
    RESULTS_DIR,
)
from src.utils import ensure_dirs, save_json, setup_logging

logger = setup_logging()


@dataclass
class FeatureEngineeringResult:
    """Feature frame, scaled audio matrix, and a decision/report log."""

    data: pd.DataFrame
    audio_matrix: np.ndarray
    audio_feature_names: list[str]
    scaler: StandardScaler
    report: dict[str, Any] = field(default_factory=dict)


def load_processed_tracks(path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the cleaned catalog from artifacts/.

    Prefers parquet when available; falls back to CSV.
    Never reads a path that would overwrite the raw dataset.
    """
    if path is not None:
        path = Path(path)
        if path.suffix.lower() == ".parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path, low_memory=False)

    if PROCESSED_PARQUET.exists():
        logger.info("Loading processed parquet: %s", PROCESSED_PARQUET)
        return pd.read_parquet(PROCESSED_PARQUET)
    if PROCESSED_CSV.exists():
        logger.info("Loading processed CSV: %s", PROCESSED_CSV)
        return pd.read_csv(PROCESSED_CSV, low_memory=False)

    raise FileNotFoundError(
        "Processed dataset not found. Run preprocessing first "
        "(python -m src.preprocessing)."
    )


def _as_str_series(series: pd.Series) -> pd.Series:
    """Category/string-safe conversion for text joins."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        return series.astype(str)
    return series.astype("string").fillna("").astype(str)


def build_content_text(
    df: pd.DataFrame,
    fields: Sequence[str] = CONTENT_TEXT_FIELDS,
) -> pd.Series:
    """
    Build a single content document per track for later TF-IDF.

    Reasoning
    ---------
    * genre / artist / album / label / country are stable metadata.
    * track_name is omitted from the primary blob: in this catalog titles are
      weak semantic descriptors and would inject TF-IDF noise.
    * Identifiers (track_id) and popularity/stream counts are excluded to avoid
      leakage into "content similarity".
    """
    parts: list[pd.Series] = []
    used: list[str] = []
    for col in fields:
        if col not in df.columns:
            logger.warning("Content field missing, skipped: %s", col)
            continue
        parts.append(_as_str_series(df[col]).str.strip())
        used.append(col)

    if not parts:
        raise ValueError("No content text fields available in the dataframe.")

    # Space-separated tokens; empty fields collapse cleanly
    text = parts[0]
    for part in parts[1:]:
        text = text + " " + part
    text = text.str.replace(r"\s+", " ", regex=True).str.strip()

    logger.info("Built content_text from fields: %s", used)
    return text


def build_content_text_with_title(df: pd.DataFrame) -> pd.Series:
    """
    Optional secondary text blob that includes track_name.

    Kept separate so primary content similarity can ignore noisy titles while
    search/display can still use title text later if desired.
    """
    base = build_content_text(df)
    if "track_name" not in df.columns:
        return base
    titles = _as_str_series(df["track_name"]).str.strip()
    return (titles + " " + base).str.replace(r"\s+", " ", regex=True).str.strip()


def _ensure_duration_minutes(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if "duration_minutes" not in work.columns and "duration_ms" in work.columns:
        work["duration_minutes"] = work["duration_ms"].astype(float) / 60000.0
    return work


def build_audio_matrix(
    df: pd.DataFrame,
    *,
    scale_features: Sequence[str] = AUDIO_SCALE_FEATURES,
    categorical_features: Sequence[str] = AUDIO_CATEGORICAL_FOR_MATRIX,
    scaler: Optional[StandardScaler] = None,
    fit: bool = True,
) -> tuple[np.ndarray, list[str], StandardScaler, OneHotEncoder | None]:
    """
    Construct a scaled numeric matrix for audio similarity (used later).

    Continuous features are StandardScaler-normalized so tempo/loudness/duration
    do not dominate cosine / Euclidean distance.

    key (0–11) and mode (0/1) are one-hot encoded — they are categorical pitch
    attributes, not interval-scaled quantities.

    Excludes popularity and stream_count (not acoustic similarity signals;
    would bake popularity bias into "audio" neighbors).
    """
    work = _ensure_duration_minutes(df)

    missing = [c for c in scale_features if c not in work.columns]
    if missing:
        raise ValueError(f"Missing audio scale features: {missing}")

    X_cont = work.loc[:, list(scale_features)].astype(float).to_numpy()
    if scaler is None:
        scaler = StandardScaler()
    if fit:
        X_scaled = scaler.fit_transform(X_cont)
    else:
        X_scaled = scaler.transform(X_cont)

    feature_names = list(scale_features)
    encoder: OneHotEncoder | None = None
    blocks = [X_scaled]

    cat_cols = [c for c in categorical_features if c in work.columns]
    if cat_cols:
        # sklearn >=1.2 uses sparse_output; fall back for older versions
        try:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float64,
            )
        except TypeError:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse=False,
                dtype=np.float64,
            )
        X_cat = work.loc[:, cat_cols].astype(float)
        if fit:
            X_oh = encoder.fit_transform(X_cat)
        else:
            X_oh = encoder.transform(X_cat)
        blocks.append(np.asarray(X_oh, dtype=np.float64))
        oh_names = encoder.get_feature_names_out(cat_cols).tolist()
        feature_names.extend(oh_names)

    matrix = np.hstack(blocks).astype(np.float64, copy=False)
    return matrix, feature_names, scaler, encoder


def build_music_profile(row: pd.Series) -> dict[str, Any]:
    """
    Interpretable music profile for one track.

    Used later for explanations ("similar energy and danceability") and mood
    distance — not a trained model output.
    """
    profile: dict[str, Any] = {
        "track_id": row.get("track_id"),
        "track_name": row.get("track_name"),
        "artist_name": row.get("artist_name"),
        "genre": row.get("genre") if not isinstance(row.get("genre"), float) else None,
        "country": row.get("country") if not isinstance(row.get("country"), float) else None,
        "audio": {
            "danceability": _f(row, "danceability"),
            "energy": _f(row, "energy"),
            "loudness": _f(row, "loudness"),
            "instrumentalness": _f(row, "instrumentalness"),
            "tempo": _f(row, "tempo"),
            "duration_minutes": _f(row, "duration_minutes"),
            "key": _int(row, "key"),
            "mode": _int(row, "mode"),
        },
        "context": {
            "release_year": _int(row, "release_year"),
            "release_decade": _int(row, "release_decade"),
            "explicit": _int(row, "explicit"),
            "label": row.get("label") if row.get("label") == row.get("label") else None,
        },
        # Popularity kept for discovery explanations — not part of audio matrix
        "popularity": {
            "popularity": _int(row, "popularity"),
            "normalized_popularity": _f(row, "normalized_popularity"),
            "stream_count": _int(row, "stream_count"),
            "log_stream_count": _f(row, "log_stream_count"),
        },
    }
    return profile


def build_music_profiles(
    df: pd.DataFrame,
    *,
    sample_n: Optional[int] = None,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Build profiles for all rows, or a reproducible sample for inspection."""
    work = _ensure_duration_minutes(df)
    if sample_n is not None and sample_n < len(work):
        work = work.sample(n=sample_n, random_state=random_state)
    return [build_music_profile(row) for _, row in work.iterrows()]


def _f(row: pd.Series, key: str) -> Optional[float]:
    if key not in row.index or pd.isna(row[key]):
        return None
    return float(row[key])


def _int(row: pd.Series, key: str) -> Optional[int]:
    if key not in row.index or pd.isna(row[key]):
        return None
    return int(row[key])


def add_engineered_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Add feature columns to a copy of the processed frame.

    Derived features use only information available on the same row (no
    cross-user leakage; no interaction histories exist in this dataset).
    """
    decisions: list[dict[str, Any]] = []
    work = _ensure_duration_minutes(df)

    # --- content text ---
    work["content_text"] = build_content_text(work)
    decisions.append(
        {
            "feature": "content_text",
            "reason": (
                "Primary metadata document for later TF-IDF/content similarity. "
                f"Fields: {CONTENT_TEXT_FIELDS}. Excludes track_id and popularity/streams."
            ),
        }
    )

    work["content_text_with_title"] = build_content_text_with_title(work)
    decisions.append(
        {
            "feature": "content_text_with_title",
            "reason": (
                "Secondary text blob including track_name for optional search/display. "
                "Not the default content-similarity input because titles are weak semantics."
            ),
        }
    )

    # --- ensure release helpers exist (preprocessing usually already added these) ---
    if "release_year" not in work.columns and "release_date" in work.columns:
        dates = pd.to_datetime(work["release_date"], errors="coerce")
        work["release_year"] = dates.dt.year.astype("Int64")
        work["release_month"] = dates.dt.month.astype("Int64")
        work["release_decade"] = ((dates.dt.year // 10) * 10).astype("Int64")
        decisions.append(
            {
                "feature": "release_year/month/decade",
                "reason": "Derived from release_date for context filters and profiles.",
            }
        )
    else:
        decisions.append(
            {
                "feature": "release_year/month/decade",
                "reason": "Already present from preprocessing; reused without recomputation side effects.",
            }
        )

    if "log_stream_count" not in work.columns and "stream_count" in work.columns:
        work["log_stream_count"] = np.log1p(work["stream_count"].astype(float))
        decisions.append(
            {
                "feature": "log_stream_count",
                "reason": "Stabilize skewed streams for discovery scoring later; not used in audio matrix.",
            }
        )

    if "normalized_popularity" not in work.columns and "popularity" in work.columns:
        work["normalized_popularity"] = work["popularity"].astype(float) / 100.0
        decisions.append(
            {
                "feature": "normalized_popularity",
                "reason": "Map popularity to [0,1] for hybrid/discovery weights later.",
            }
        )

    # Compact profile summary string for notebooks / debugging (not for TF-IDF)
    work["music_profile_summary"] = (
        "genre="
        + _as_str_series(work["genre"])
        + " | energy="
        + work["energy"].round(2).astype(str)
        + " | danceability="
        + work["danceability"].round(2).astype(str)
        + " | tempo="
        + work["tempo"].round(1).astype(str)
        + " | instrumentalness="
        + work["instrumentalness"].round(2).astype(str)
        + " | popularity="
        + work["popularity"].astype(str)
    )
    decisions.append(
        {
            "feature": "music_profile_summary",
            "reason": (
                "Human-readable one-line profile for inspection and future explanations. "
                "Not fed into similarity matrices."
            ),
        }
    )

    # Explicit binary as float helper for optional preference filters later
    if "explicit" in work.columns:
        work["explicit_flag"] = work["explicit"].fillna(0).astype(int)
        decisions.append(
            {
                "feature": "explicit_flag",
                "reason": "Integer 0/1 flag for context filtering; not an audio similarity feature.",
            }
        )

    report = {
        "decisions": decisions,
        "n_rows": int(len(work)),
        "n_cols": int(work.shape[1]),
        "new_columns": [
            c
            for c in [
                "content_text",
                "content_text_with_title",
                "music_profile_summary",
                "explicit_flag",
            ]
            if c in work.columns
        ],
    }
    return work, report


def engineer_features(
    df: Optional[pd.DataFrame] = None,
    *,
    profile_sample_n: int = 25,
) -> FeatureEngineeringResult:
    """
    Full Step-4 pipeline: engineered columns + scaled audio matrix + sample profiles.
    """
    if df is None:
        df = load_processed_tracks()

    featured, col_report = add_engineered_columns(df)
    matrix, feature_names, scaler, encoder = build_audio_matrix(featured, fit=True)

    profiles_sample = build_music_profiles(featured, sample_n=profile_sample_n)

    report: dict[str, Any] = {
        **col_report,
        "audio_matrix_shape": list(matrix.shape),
        "audio_feature_names": feature_names,
        "audio_scale_features": list(AUDIO_SCALE_FEATURES),
        "audio_categorical_one_hot": list(AUDIO_CATEGORICAL_FOR_MATRIX),
        "excluded_from_audio_matrix": [
            "track_id",
            "track_name",
            "artist_name",
            "album_name",
            "genre",
            "country",
            "label",
            "popularity",
            "normalized_popularity",
            "stream_count",
            "log_stream_count",
        ],
        "exclusion_reason": (
            "Identifiers and metadata belong in content/text channels. "
            "Popularity/streams measure fame, not timbre — including them in the "
            "audio matrix would confound acoustic similarity with popularity bias."
        ),
        "content_text_fields": list(CONTENT_TEXT_FIELDS),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "one_hot_categories": (
            {name: cats.tolist() for name, cats in zip(AUDIO_CATEGORICAL_FOR_MATRIX, encoder.categories_)}
            if encoder is not None
            else {}
        ),
        "music_profiles_sample_n": len(profiles_sample),
        "notes": [
            "No recommenders trained in this step.",
            "Original raw CSV is not modified.",
            "Mood labels are not present; profiles support later inferred mood matching only.",
        ],
    }
    # stash encoder on scaler object? better keep in report + save separately if needed
    report["_has_one_hot_encoder"] = encoder is not None

    result = FeatureEngineeringResult(
        data=featured,
        audio_matrix=matrix,
        audio_feature_names=feature_names,
        scaler=scaler,
        report=report,
    )
    # Attach encoder for saving without changing dataclass public API much
    result.report["encoder_path_hint"] = str(MODELS_DIR / "audio_onehot_encoder.joblib")
    result._encoder = encoder  # type: ignore[attr-defined]
    result._profiles_sample = profiles_sample  # type: ignore[attr-defined]
    return result


def save_feature_artifacts(result: FeatureEngineeringResult) -> dict[str, str]:
    """Persist feature table, matrix, scaler, and reports under artifacts/models/reports."""
    ensure_dirs(ARTIFACTS_DIR, MODELS_DIR, RESULTS_DIR)

    result.data.to_csv(FEATURED_CSV, index=False)
    paths: dict[str, str] = {"featured_csv": str(FEATURED_CSV)}

    try:
        result.data.to_parquet(FEATURED_PARQUET, index=False)
        paths["featured_parquet"] = str(FEATURED_PARQUET)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Featured parquet save skipped: %s", exc)

    np.save(AUDIO_MATRIX_NPY, result.audio_matrix)
    paths["audio_matrix"] = str(AUDIO_MATRIX_NPY)

    meta = {
        "shape": list(result.audio_matrix.shape),
        "feature_names": result.audio_feature_names,
        "row_index_is_dataframe_order": True,
        "track_id_column": "track_id",
        "aligned_with": "tracks_featured row order",
    }
    save_json(meta, AUDIO_MATRIX_META)
    paths["audio_matrix_meta"] = str(AUDIO_MATRIX_META)

    joblib.dump(result.scaler, AUDIO_SCALER_JOBLIB)
    paths["audio_scaler"] = str(AUDIO_SCALER_JOBLIB)

    encoder = getattr(result, "_encoder", None)
    if encoder is not None:
        enc_path = MODELS_DIR / "audio_onehot_encoder.joblib"
        joblib.dump(encoder, enc_path)
        paths["audio_onehot_encoder"] = str(enc_path)

    profiles = getattr(result, "_profiles_sample", [])
    save_json(profiles, MUSIC_PROFILES_SAMPLE)
    paths["music_profiles_sample"] = str(MUSIC_PROFILES_SAMPLE)

    # Strip non-serializable hints before saving report
    report = {k: v for k, v in result.report.items() if not k.startswith("_")}
    save_json(report, FEATURE_REPORT)
    paths["feature_report"] = str(FEATURE_REPORT)

    logger.info("Saved feature artifacts: %s", paths)
    return paths


def run_feature_engineering_pipeline(
    processed_path: Optional[Path] = None,
    *,
    profile_sample_n: int = 25,
) -> FeatureEngineeringResult:
    """Load processed data → engineer features → save artifacts."""
    df = load_processed_tracks(processed_path)
    result = engineer_features(df, profile_sample_n=profile_sample_n)
    save_feature_artifacts(result)
    return result


if __name__ == "__main__":
    out = run_feature_engineering_pipeline()
    print(f"Featured shape: {out.data.shape}")
    print(f"Audio matrix: {out.audio_matrix.shape}")
    print(f"Audio features ({len(out.audio_feature_names)}): {out.audio_feature_names[:8]}...")
    print(f"Report: {FEATURE_REPORT}")
