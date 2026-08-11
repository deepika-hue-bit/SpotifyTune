"""
Project-wide paths and constants.

The raw Spotify CSV is never moved or overwritten. Processed outputs are
written only under artifacts/ and reports/.
"""

from __future__ import annotations

from pathlib import Path

# Project root = parent of src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Processed artifacts (never overwrite the raw CSV)
PROCESSED_CSV = ARTIFACTS_DIR / "tracks_cleaned.csv"
PROCESSED_PARQUET = ARTIFACTS_DIR / "tracks_cleaned.parquet"
PREPROCESS_REPORT = RESULTS_DIR / "preprocessing_report.json"
QUALITY_REPORT = RESULTS_DIR / "dataset_quality_report.json"

# Feature-engineering artifacts (Step 4) — separate from raw CSV
FEATURED_CSV = ARTIFACTS_DIR / "tracks_featured.csv"
FEATURED_PARQUET = ARTIFACTS_DIR / "tracks_featured.parquet"
AUDIO_MATRIX_NPY = ARTIFACTS_DIR / "audio_feature_matrix.npy"
AUDIO_MATRIX_META = ARTIFACTS_DIR / "audio_feature_matrix_meta.json"
AUDIO_SCALER_JOBLIB = MODELS_DIR / "audio_scaler.joblib"
FEATURE_REPORT = RESULTS_DIR / "feature_engineering_report.json"
MUSIC_PROFILES_SAMPLE = ARTIFACTS_DIR / "music_profiles_sample.json"

# Popularity baseline artifacts (Step 5)
BASELINE_REPORT = RESULTS_DIR / "popularity_baseline_report.json"
BASELINE_TOP_GLOBAL = ARTIFACTS_DIR / "baseline_top_global.csv"

# Expected schema from the actual CSV inspection (Step 1)
EXPECTED_COLUMNS = [
    "track_id",
    "track_name",
    "artist_name",
    "album_name",
    "release_date",
    "genre",
    "duration_ms",
    "popularity",
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "instrumentalness",
    "tempo",
    "stream_count",
    "country",
    "explicit",
    "label",
]

AUDIO_FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "instrumentalness",
    "tempo",
    "duration_ms",
]

# Continuous audio fields scaled for nearest-neighbor search (Step 8 later).
# key/mode are musical categories — handled as separate one-hot columns, not z-scored with tempo.
AUDIO_SCALE_FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "instrumentalness",
    "tempo",
    "duration_minutes",
]

AUDIO_CATEGORICAL_FOR_MATRIX = ["key", "mode"]

CATEGORICAL_FEATURES = ["genre", "country", "label", "key", "mode", "explicit"]

# Content fields used to build text for later TF-IDF (not recommenders yet).
# track_name is intentionally excluded from the primary content blob — titles in this
# catalog are weak semantic signals and would dominate TF-IDF noise.
CONTENT_TEXT_FIELDS = ["genre", "artist_name", "album_name", "label", "country"]

# Identifiers / targets that must NOT enter similarity feature matrices
LEAKAGE_EXCLUDE = [
    "track_id",
    "track_name",
    "stream_count",
    "log_stream_count",
    "popularity",
    "normalized_popularity",
]

RANDOM_STATE = 42

# Default hybrid weights for the app (offline eval selected discovery_heavy on proxy objective)
DEFAULT_HYBRID_PRESET = "discovery_heavy"


def resolve_raw_csv_path() -> Path:
    """
    Locate the original Spotify CSV without moving or copying it.

    Search order (first existing match wins):
      1. data/*.csv
      2. project-root *.csv matching spotify*.csv
      3. any *.csv in project root

    Raises
    ------
    FileNotFoundError
        If no CSV is found in the expected locations.
    """
    data_candidates = sorted(DATA_DIR.glob("*.csv"))
    if data_candidates:
        return data_candidates[0]

    root_spotify = sorted(PROJECT_ROOT.glob("spotify*.csv"))
    if root_spotify:
        return root_spotify[0]

    root_any = sorted(PROJECT_ROOT.glob("*.csv"))
    if root_any:
        return root_any[0]

    raise FileNotFoundError(
        "No Spotify CSV found. Expected a .csv under data/ or the project root. "
        "Do not create synthetic data — place the real file and retry."
    )


# Resolved at import for convenience; notebooks may call resolve_raw_csv_path() again.
RAW_CSV_PATH = resolve_raw_csv_path()
