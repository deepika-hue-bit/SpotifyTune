"""
Audio-based recommender using scaled audio feature matrix + NearestNeighbors.
"""

from __future__ import annotations

from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.catalog import DISPLAY_COLS, build_id_index, load_featured_catalog, resolve_track_index
from src.config import (
    ARTIFACTS_DIR,
    AUDIO_MATRIX_NPY,
    MODELS_DIR,
    RESULTS_DIR,
)
from src.diversity import diversify_recommendations
from src.utils import ensure_dirs, save_json, setup_logging

logger = setup_logging()

AUDIO_NN = MODELS_DIR / "audio_nn.joblib"
AUDIO_REPORT = RESULTS_DIR / "audio_recommender_report.json"

AUDIO_COMPARE_COLS = ["danceability", "energy", "tempo", "instrumentalness", "loudness"]


class AudioRecommender:
    """Cosine NN over the precomputed scaled audio matrix."""

    def __init__(
        self,
        data: pd.DataFrame,
        matrix: np.ndarray,
        nn: NearestNeighbors,
    ) -> None:
        self.data = data.reset_index(drop=True)
        self.matrix = matrix
        self.nn = nn
        self.id_index = build_id_index(self.data)
        if len(self.data) != self.matrix.shape[0]:
            raise ValueError("Audio matrix / catalog length mismatch")

    @classmethod
    def build(
        cls,
        data: Optional[pd.DataFrame] = None,
        matrix: Optional[np.ndarray] = None,
        *,
        n_neighbors: int = 200,
    ) -> "AudioRecommender":
        df = load_featured_catalog() if data is None else data.reset_index(drop=True)
        if matrix is None:
            if not AUDIO_MATRIX_NPY.exists():
                raise FileNotFoundError("audio_feature_matrix.npy missing; run feature engineering")
            matrix = np.load(AUDIO_MATRIX_NPY)
        nn = NearestNeighbors(
            n_neighbors=min(n_neighbors, len(df)),
            metric="cosine",
            algorithm="brute",
        )
        logger.info("Fitting audio NN on matrix %s", matrix.shape)
        nn.fit(matrix)
        return cls(df, matrix, nn)

    @classmethod
    def load(cls, data: Optional[pd.DataFrame] = None) -> "AudioRecommender":
        df = load_featured_catalog() if data is None else data.reset_index(drop=True)
        matrix = np.load(AUDIO_MATRIX_NPY)
        nn = joblib.load(AUDIO_NN)
        return cls(df, matrix, nn)

    def save(self) -> dict[str, str]:
        ensure_dirs(MODELS_DIR, RESULTS_DIR)
        joblib.dump(self.nn, AUDIO_NN)
        report = {
            "model": "audio_nn",
            "n_tracks": int(len(self.data)),
            "matrix_shape": list(self.matrix.shape),
            "metric": "cosine",
            "excludes": ["popularity", "stream_count", "track_id"],
        }
        save_json(report, AUDIO_REPORT)
        return {"nn": str(AUDIO_NN), "report": str(AUDIO_REPORT)}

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
        distances, indices = self.nn.kneighbors(
            self.matrix[idx].reshape(1, -1), n_neighbors=n_query
        )
        distances, indices = distances.ravel(), indices.ravel()

        rows = []
        for dist, j in zip(distances, indices):
            if int(j) == idx:
                continue
            sim = float(1.0 - dist)
            row = self.data.iloc[int(j)].copy()
            row["similarity"] = sim
            row["why"] = self._explain(seed, row, sim)
            rows.append(row)

        cand = pd.DataFrame(rows).sort_values("similarity", ascending=False)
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
        close = []
        for col in AUDIO_COMPARE_COLS:
            if col not in seed.index or col not in cand.index:
                continue
            try:
                delta = abs(float(seed[col]) - float(cand[col]))
            except (TypeError, ValueError):
                continue
            # column-specific thresholds
            thr = 0.12 if col in ("danceability", "energy", "instrumentalness") else (
                12.0 if col == "tempo" else 6.0
            )
            if delta <= thr:
                close.append(col)
        parts = [f"audio similarity {sim:.2f}"]
        if close:
            parts.append("similar " + ", ".join(close))
        if str(seed.get("genre")) == str(cand.get("genre")):
            parts.append(f"same genre ({cand.get('genre')})")
        return "Recommended because: " + "; ".join(parts) + "."


def build_audio_recommender() -> AudioRecommender:
    model = AudioRecommender.build()
    paths = model.save()
    logger.info("Saved audio recommender: %s", paths)
    return model


if __name__ == "__main__":
    m = build_audio_recommender()
    print(m.recommend(track_id=str(m.data.iloc[0]["track_id"]), k=5).to_string(index=False))
