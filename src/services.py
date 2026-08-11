"""
Cached loaders for Streamlit and scripts.

Precomputed artifacts are loaded once per process — no retraining on app start.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import pandas as pd

from src.audio_recommender import AudioRecommender
from src.catalog import load_featured_catalog
from src.config import DEFAULT_HYBRID_PRESET, MODELS_DIR, RESULTS_DIR, resolve_raw_csv_path
from src.content_recommender import CONTENT_MATRIX, CONTENT_NN, CONTENT_VECTORIZER, ContentRecommender
from src.evaluation import EVAL_REPORT
from src.hybrid_recommender import WEIGHT_PRESETS, HybridRecommender
from src.mood_recommender import MoodRecommender
from src.popularity_baseline import PopularityBaseline

POPULARITY_BIAS_REPORT = RESULTS_DIR / "popularity_bias_experiment.json"
AUDIO_NN_FILE = MODELS_DIR / "audio_nn.joblib"
MOOD_MATRIX_NPY = MODELS_DIR / "mood_audio_scaled.npy"


@lru_cache(maxsize=1)
def get_catalog() -> pd.DataFrame:
    return load_featured_catalog()


@lru_cache(maxsize=1)
def get_baseline() -> PopularityBaseline:
    return PopularityBaseline(get_catalog(), rank_by="combined")


@lru_cache(maxsize=1)
def get_content() -> ContentRecommender:
    return ContentRecommender.load(get_catalog())


@lru_cache(maxsize=1)
def get_audio() -> AudioRecommender:
    return AudioRecommender.load(get_catalog())


@lru_cache(maxsize=1)
def get_hybrid() -> HybridRecommender:
    """Single catalog load; uses evaluation-selected discovery_heavy preset."""
    data = get_catalog()
    weights = WEIGHT_PRESETS.get(DEFAULT_HYBRID_PRESET, WEIGHT_PRESETS["discovery_heavy"])
    return HybridRecommender(
        data,
        get_content(),
        get_audio(),
        get_baseline(),
        weights=weights,
    )


@lru_cache(maxsize=1)
def get_mood() -> MoodRecommender:
    return MoodRecommender.from_artifacts(get_catalog())


def catalog_stats() -> dict[str, Any]:
    df = get_catalog()
    dates = pd.to_datetime(df["release_date"], errors="coerce")
    return {
        "n_tracks": int(len(df)),
        "n_artists": int(df["artist_name"].nunique()),
        "n_genres": int(df["genre"].nunique()),
        "n_countries": int(df["country"].nunique()),
        "date_min": str(dates.min().date()) if dates.notna().any() else "—",
        "date_max": str(dates.max().date()) if dates.notna().any() else "—",
        "raw_csv": str(resolve_raw_csv_path()),
        "hybrid_preset": DEFAULT_HYBRID_PRESET,
    }


def load_eval_report() -> dict[str, Any] | None:
    if not EVAL_REPORT.exists():
        return None
    return json.loads(EVAL_REPORT.read_text(encoding="utf-8"))


def load_bias_report() -> dict[str, Any] | None:
    if not POPULARITY_BIAS_REPORT.exists():
        return None
    return json.loads(POPULARITY_BIAS_REPORT.read_text(encoding="utf-8"))


def ensure_models_built() -> bool:
    """Return True if runtime artifacts exist for the Streamlit app."""
    return (
        CONTENT_NN.exists()
        and CONTENT_VECTORIZER.exists()
        and CONTENT_MATRIX.exists()
        and AUDIO_NN_FILE.exists()
    )


def missing_artifact_paths() -> list[str]:
    checks = {
        "content_nn": CONTENT_NN,
        "content_vectorizer": CONTENT_VECTORIZER,
        "content_matrix": CONTENT_MATRIX,
        "audio_nn": AUDIO_NN_FILE,
        "featured_parquet": None,
    }
    from src.config import FEATURED_PARQUET

    checks["featured_parquet"] = FEATURED_PARQUET
    return [name for name, path in checks.items() if path is not None and not path.exists()]
