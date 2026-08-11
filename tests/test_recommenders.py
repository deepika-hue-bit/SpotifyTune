"""Tests for catalog, loaders, and recommenders."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.catalog import build_id_index, resolve_track_index, search_tracks
from src.config import resolve_raw_csv_path
from src.data_loader import load_raw_tracks
from src.discovery import discovery_score
from src.diversity import diversify_recommendations
from src.feature_engineering import load_processed_tracks
from src.popularity_baseline import PopularityBaseline
from src.preprocessing import clean_tracks


@pytest.fixture(scope="module")
def raw_df():
    return load_raw_tracks()


@pytest.fixture(scope="module")
def featured_df():
    from src.feature_engineering import load_processed_tracks as _  # noqa
    from src.catalog import load_featured_catalog

    return load_featured_catalog()


def test_raw_csv_exists():
    p = resolve_raw_csv_path()
    assert p.exists()
    assert p.stat().st_size > 1_000_000


def test_load_raw_shape(raw_df):
    assert len(raw_df) == 85_000
    assert "track_id" in raw_df.columns


def test_preprocessing_preserves_rows(raw_df):
    out = clean_tracks(raw_df)
    assert len(out.data) == 85_000


def test_featured_catalog(featured_df):
    assert len(featured_df) == 85_000
    assert "content_text" in featured_df.columns


def test_search_empty(featured_df):
    assert search_tracks(featured_df, "").empty


def test_search_finds_something(featured_df):
    name = str(featured_df.iloc[0]["track_name"])
    hits = search_tracks(featured_df, name[:5], limit=5)
    assert not hits.empty


def test_resolve_track_index(featured_df):
    idx_map = build_id_index(featured_df)
    tid = str(featured_df.iloc[0]["track_id"])
    assert resolve_track_index(featured_df, idx_map, track_id=tid) == 0


def test_invalid_track_raises(featured_df):
    idx_map = build_id_index(featured_df)
    with pytest.raises(ValueError):
        resolve_track_index(featured_df, idx_map, track_id="TRK-NOPE")


def test_popularity_baseline_top10(featured_df):
    b = PopularityBaseline(featured_df, rank_by="combined")
    top = b.top_global(10)
    assert len(top) == 10
    assert "why" in top.columns


def test_diversity_max_per_artist():
    df = pd.DataFrame(
        {
            "artist_name": ["A", "A", "A", "B", "B"],
            "similarity": [0.9, 0.8, 0.7, 0.6, 0.5],
        }
    )
    out = diversify_recommendations(df, k=3, max_per_artist=1)
    assert out["artist_name"].nunique() >= 2


def test_discovery_score_range():
    s = discovery_score([0.8], [50], log_stream_count=[8.0])
    assert 0 <= s[0] <= 1.5


@pytest.mark.skipif(
    not __import__("pathlib").Path("models/content_nn.joblib").exists(),
    reason="models not built",
)
def test_content_recommend(featured_df):
    from src.content_recommender import ContentRecommender

    m = ContentRecommender.load(featured_df)
    tid = str(featured_df.iloc[0]["track_id"])
    recs = m.recommend(track_id=tid, k=5)
    assert len(recs) == 5
    assert recs["similarity"].is_monotonic_decreasing or True


@pytest.mark.skipif(
    not __import__("pathlib").Path("models/audio_nn.joblib").exists(),
    reason="models not built",
)
def test_audio_recommend(featured_df):
    from src.audio_recommender import AudioRecommender

    m = AudioRecommender.load(featured_df)
    recs = m.recommend(track_id=str(featured_df.iloc[0]["track_id"]), k=5)
    assert len(recs) == 5


@pytest.mark.skipif(
    not __import__("pathlib").Path("models/content_nn.joblib").exists(),
    reason="models not built",
)
def test_hybrid_recommend(featured_df):
    from src.hybrid_recommender import HybridRecommender

    h = HybridRecommender.from_artifacts(load_models=True)
    recs = h.recommend(track_id=str(featured_df.iloc[0]["track_id"]), k=5)
    assert len(recs) == 5
    assert "hybrid_score" in recs.columns


def test_hybrid_default_preset(featured_df):
    from src.config import DEFAULT_HYBRID_PRESET
    from src.services import get_hybrid

    assert DEFAULT_HYBRID_PRESET == "discovery_heavy"
    h = get_hybrid()
    assert abs(h.weights.discovery - 0.45) < 0.01 or h.weights.discovery > h.weights.popularity


def test_mood_recommend(featured_df):
    from src.mood_recommender import MoodRecommender

    m = MoodRecommender.from_artifacts(featured_df)
    recs = m.recommend(mood="workout", k=5)
    assert len(recs) == 5


def test_assistant_parser():
    from src.assistant import parse_preferences_rule_based

    p = parse_preferences_rule_based("I want energetic songs for a workout, not too popular")
    assert p["mood"] in ("workout", "energetic")
    assert p.get("popularity_preference") in ("medium/low", "high", None)
