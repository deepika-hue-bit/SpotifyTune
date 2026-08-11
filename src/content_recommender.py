"""
Content-based recommender using TF-IDF over metadata text.

Primary document field: ``content_text`` (genre, artist, album, label, country).
Track titles are intentionally not the primary signal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from src.catalog import DISPLAY_COLS, build_id_index, load_featured_catalog, resolve_track_index
from src.config import ARTIFACTS_DIR, MODELS_DIR, RESULTS_DIR
from src.diversity import diversify_recommendations
from src.utils import ensure_dirs, save_json, setup_logging

logger = setup_logging()

CONTENT_VECTORIZER = MODELS_DIR / "content_tfidf.joblib"
CONTENT_NN = MODELS_DIR / "content_nn.joblib"
CONTENT_MATRIX = ARTIFACTS_DIR / "content_tfidf_matrix.npz"
CONTENT_REPORT = RESULTS_DIR / "content_recommender_report.json"


class ContentRecommender:
    """TF-IDF + cosine NearestNeighbors content recommender."""

    def __init__(
        self,
        data: pd.DataFrame,
        vectorizer: TfidfVectorizer,
        matrix,
        nn: NearestNeighbors,
    ) -> None:
        self.data = data.reset_index(drop=True)
        self.vectorizer = vectorizer
        self.matrix = matrix
        self.nn = nn
        self.id_index = build_id_index(self.data)

    @classmethod
    def build(
        cls,
        data: Optional[pd.DataFrame] = None,
        *,
        max_features: int = 50_000,
        n_neighbors: int = 200,
        text_col: str = "content_text",
    ) -> "ContentRecommender":
        df = load_featured_catalog() if data is None else data.reset_index(drop=True)
        if text_col not in df.columns:
            raise ValueError(f"Missing {text_col}; run feature engineering first.")

        texts = df[text_col].astype(str).fillna("")
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            min_df=2,
            lowercase=True,
        )
        logger.info("Fitting TF-IDF on %s documents...", len(texts))
        matrix = vectorizer.fit_transform(texts)
        # cosine distance via brute-force NN on sparse TF-IDF
        nn = NearestNeighbors(
            n_neighbors=min(n_neighbors, len(df)),
            metric="cosine",
            algorithm="brute",
        )
        nn.fit(matrix)
        logger.info("Content NN fitted; matrix shape=%s", matrix.shape)
        return cls(df, vectorizer, matrix, nn)

    @classmethod
    def load(cls, data: Optional[pd.DataFrame] = None) -> "ContentRecommender":
        from scipy import sparse

        df = load_featured_catalog() if data is None else data.reset_index(drop=True)
        vectorizer = joblib.load(CONTENT_VECTORIZER)
        nn = joblib.load(CONTENT_NN)
        matrix = sparse.load_npz(CONTENT_MATRIX)
        if matrix.shape[0] != len(df):
            raise ValueError(
                f"Content matrix rows ({matrix.shape[0]}) != catalog ({len(df)}). Rebuild."
            )
        return cls(df, vectorizer, matrix, nn)

    def save(self) -> dict[str, str]:
        from scipy import sparse

        ensure_dirs(MODELS_DIR, ARTIFACTS_DIR, RESULTS_DIR)
        joblib.dump(self.vectorizer, CONTENT_VECTORIZER)
        joblib.dump(self.nn, CONTENT_NN)
        sparse.save_npz(CONTENT_MATRIX, self.matrix)
        report = {
            "model": "content_tfidf_nn",
            "n_tracks": int(len(self.data)),
            "n_features": int(self.matrix.shape[1]),
            "text_field": "content_text",
            "metric": "cosine",
            "notes": [
                "Uses metadata TF-IDF; primary fields exclude track_name.",
                "No user interaction data.",
            ],
        }
        save_json(report, CONTENT_REPORT)
        return {
            "vectorizer": str(CONTENT_VECTORIZER),
            "nn": str(CONTENT_NN),
            "matrix": str(CONTENT_MATRIX),
            "report": str(CONTENT_REPORT),
        }

    def recommend(
        self,
        *,
        track_id: Optional[str] = None,
        track_name: Optional[str] = None,
        artist_name: Optional[str] = None,
        k: int = 10,
        candidate_pool: int = 100,
        max_per_artist: int = 2,
        apply_diversity: bool = True,
    ) -> pd.DataFrame:
        idx = resolve_track_index(
            self.data,
            self.id_index,
            track_id=track_id,
            track_name=track_name,
            artist_name=artist_name,
        )
        seed = self.data.iloc[idx]
        n_query = min(max(candidate_pool, k) + 1, len(self.data))
        distances, indices = self.nn.kneighbors(self.matrix[idx], n_neighbors=n_query)
        distances = distances.ravel()
        indices = indices.ravel()

        rows = []
        for dist, j in zip(distances, indices):
            if int(j) == idx:
                continue
            sim = float(1.0 - dist)  # cosine distance -> similarity
            row = self.data.iloc[int(j)].copy()
            row["similarity"] = sim
            row["why"] = self._explain(seed, row, sim)
            rows.append(row)

        cand = pd.DataFrame(rows)
        if cand.empty:
            return cand

        cand = cand.sort_values("similarity", ascending=False)
        if apply_diversity:
            out = diversify_recommendations(
                cand, k=k, max_per_artist=max_per_artist, similarity_col="similarity"
            )
        else:
            out = cand.head(k).copy()
            out["diversity_rank"] = range(1, len(out) + 1)

        cols = [c for c in DISPLAY_COLS + ["similarity", "why", "diversity_rank"] if c in out.columns]
        return out.loc[:, cols].reset_index(drop=True)

    @staticmethod
    def _explain(seed: pd.Series, cand: pd.Series, sim: float) -> str:
        parts = [f"content similarity {sim:.2f}"]
        if str(seed.get("genre")) == str(cand.get("genre")):
            parts.append(f"same genre ({cand.get('genre')})")
        if str(seed.get("label")) == str(cand.get("label")):
            parts.append("same label")
        if str(seed.get("country")) == str(cand.get("country")):
            parts.append(f"same country ({cand.get('country')})")
        if str(seed.get("artist_name")) == str(cand.get("artist_name")):
            parts.append("same artist")
        return "Recommended because: " + "; ".join(parts) + "."


def build_content_recommender() -> ContentRecommender:
    model = ContentRecommender.build()
    paths = model.save()
    logger.info("Saved content recommender: %s", paths)
    return model


if __name__ == "__main__":
    m = build_content_recommender()
    sample_id = str(m.data.iloc[0]["track_id"])
    print(m.recommend(track_id=sample_id, k=5).to_string(index=False))
