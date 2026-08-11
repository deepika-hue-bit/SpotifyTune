"""
Mood-based and cold-start recommenders.

IMPORTANT: The catalog has no ground-truth mood labels. Moods are *inferred*
from audio-feature target profiles and must be described as such in the UI/paper.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.catalog import DISPLAY_COLS, load_featured_catalog
from src.config import AUDIO_SCALE_FEATURES, MODELS_DIR
from src.diversity import diversify_recommendations
from src.utils import setup_logging

logger = setup_logging()

MOOD_SCALER_JOBLIB = MODELS_DIR / "mood_scaler.joblib"
MOOD_MATRIX_NPY = MODELS_DIR / "mood_audio_scaled.npy"

# Inferred target profiles on raw (unscaled) feature space — documented heuristics
MOOD_PROFILES: dict[str, dict[str, float]] = {
    "happy": {"danceability": 0.75, "energy": 0.70, "tempo": 120, "instrumentalness": 0.15, "loudness": -12, "duration_minutes": 3.5},
    "chill": {"danceability": 0.45, "energy": 0.30, "tempo": 90, "instrumentalness": 0.45, "loudness": -20, "duration_minutes": 4.0},
    "energetic": {"danceability": 0.70, "energy": 0.90, "tempo": 140, "instrumentalness": 0.10, "loudness": -8, "duration_minutes": 3.5},
    "sad": {"danceability": 0.35, "energy": 0.25, "tempo": 80, "instrumentalness": 0.25, "loudness": -22, "duration_minutes": 4.2},
    "focus": {"danceability": 0.40, "energy": 0.35, "tempo": 95, "instrumentalness": 0.65, "loudness": -18, "duration_minutes": 4.0},
    "workout": {"danceability": 0.80, "energy": 0.92, "tempo": 150, "instrumentalness": 0.10, "loudness": -7, "duration_minutes": 3.5},
    "party": {"danceability": 0.85, "energy": 0.85, "tempo": 128, "instrumentalness": 0.05, "loudness": -6, "duration_minutes": 3.4},
    "calm": {"danceability": 0.30, "energy": 0.20, "tempo": 75, "instrumentalness": 0.55, "loudness": -24, "duration_minutes": 4.5},
}


class MoodRecommender:
    """Nearest tracks to an inferred mood / custom audio preference vector."""

    def __init__(self, data: Optional[pd.DataFrame] = None) -> None:
        self.data = (data if data is not None else load_featured_catalog()).reset_index(drop=True)
        for col in AUDIO_SCALE_FEATURES:
            if col not in self.data.columns:
                raise ValueError(f"Missing audio column {col}")
        self.scaler = StandardScaler()
        self.X = self.scaler.fit_transform(self.data[AUDIO_SCALE_FEATURES].astype(float))

    @classmethod
    def from_artifacts(cls, data: Optional[pd.DataFrame] = None) -> "MoodRecommender":
        """Load precomputed scaled matrix when available (faster app cold start)."""
        import joblib

        df = (data if data is not None else load_featured_catalog()).reset_index(drop=True)
        if MOOD_MATRIX_NPY.exists() and MOOD_SCALER_JOBLIB.exists():
            obj = cls.__new__(cls)
            obj.data = df
            obj.scaler = joblib.load(MOOD_SCALER_JOBLIB)
            obj.X = np.load(MOOD_MATRIX_NPY)
            if obj.X.shape[0] != len(df):
                logger.warning("Mood matrix row mismatch; refitting scaler.")
                return cls(df)
            return obj
        return cls(df)

    @staticmethod
    def save_artifacts(recommender: "MoodRecommender") -> None:
        import joblib

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        np.save(MOOD_MATRIX_NPY, recommender.X)
        joblib.dump(recommender.scaler, MOOD_SCALER_JOBLIB)

    def recommend(
        self,
        mood: Optional[str] = None,
        *,
        energy: Optional[float] = None,
        danceability: Optional[float] = None,
        tempo: Optional[float] = None,
        instrumentalness: Optional[float] = None,
        genre: Optional[str] = None,
        country: Optional[str] = None,
        explicit: Optional[int] = None,
        year_min: Optional[int] = None,
        year_max: Optional[int] = None,
        popularity_preference: Optional[str] = None,
        k: int = 10,
        max_per_artist: int = 2,
    ) -> pd.DataFrame:
        """
        Cold-start / mood recommendations without a seed track.

        User slider overrides (0–1 for most; tempo in BPM) adjust the mood target.
        """
        target = self._build_target(
            mood,
            energy=energy,
            danceability=danceability,
            tempo=tempo,
            instrumentalness=instrumentalness,
        )
        target_df = pd.DataFrame([dict(zip(AUDIO_SCALE_FEATURES, target))])
        t = self.scaler.transform(target_df)[0]
        # Euclidean distance in scaled space; convert to similarity
        dists = np.linalg.norm(self.X - t, axis=1)
        # Softmax-ish similarity
        sim = 1.0 / (1.0 + dists)

        work = self.data.copy()
        work["similarity"] = sim
        work = self._filter(
            work,
            genre=genre,
            country=country,
            explicit=explicit,
            year_min=year_min,
            year_max=year_max,
            popularity_preference=popularity_preference,
        )
        work = work.sort_values("similarity", ascending=False)
        work["why"] = work.apply(
            lambda r: self._explain(mood, r, float(r["similarity"]), target), axis=1
        )

        out = diversify_recommendations(
            work, k=k, max_per_artist=max_per_artist, similarity_col="similarity"
        )
        cols = [c for c in DISPLAY_COLS + ["similarity", "why", "diversity_rank"] if c in out.columns]
        return out.loc[:, cols].reset_index(drop=True)

    def _build_target(
        self,
        mood: Optional[str],
        **overrides: Optional[float],
    ) -> list[float]:
        base = {
            "danceability": 0.5,
            "energy": 0.5,
            "loudness": -18.0,
            "instrumentalness": 0.3,
            "tempo": 120.0,
            "duration_minutes": 3.8,
        }
        if mood:
            key = mood.strip().lower()
            if key not in MOOD_PROFILES:
                raise ValueError(
                    f"Unknown mood {mood!r}. Choose from: {sorted(MOOD_PROFILES)}"
                )
            base.update(MOOD_PROFILES[key])

        # Slider overrides (None = keep mood default)
        for name in ("energy", "danceability", "tempo", "instrumentalness"):
            if overrides.get(name) is not None:
                base[name] = float(overrides[name])

        return [float(base[c]) for c in AUDIO_SCALE_FEATURES]

    @staticmethod
    def _filter(
        df: pd.DataFrame,
        *,
        genre: Optional[str],
        country: Optional[str],
        explicit: Optional[int],
        year_min: Optional[int],
        year_max: Optional[int],
        popularity_preference: Optional[str],
    ) -> pd.DataFrame:
        out = df
        if genre:
            filtered = out[out["genre"].astype(str) == str(genre)]
            if not filtered.empty:
                out = filtered
        if country:
            filtered = out[out["country"].astype(str) == str(country)]
            if not filtered.empty:
                out = filtered
        if explicit is not None:
            filtered = out[out["explicit"].astype(int) == int(explicit)]
            if not filtered.empty:
                out = filtered
        if year_min is not None:
            filtered = out[out["release_year"].fillna(0).astype(int) >= int(year_min)]
            if not filtered.empty:
                out = filtered
        if year_max is not None:
            filtered = out[out["release_year"].fillna(9999).astype(int) <= int(year_max)]
            if not filtered.empty:
                out = filtered
        if popularity_preference:
            pref = popularity_preference.lower()
            if pref in ("low", "medium/low", "underrated"):
                filtered = out[out["popularity"] <= 55]
                if len(filtered) >= 10:
                    out = filtered
            elif pref == "high":
                filtered = out[out["popularity"] >= 60]
                if len(filtered) >= 10:
                    out = filtered
        return out

    @staticmethod
    def _explain(
        mood: Optional[str],
        row: pd.Series,
        sim: float,
        target: list[float],
    ) -> str:
        label = mood or "custom audio preferences"
        parts = [
            f"inferred mood match for '{label}' (similarity {sim:.2f})",
            "not a ground-truth mood label",
        ]
        # highlight closest matched controls
        mapping = list(AUDIO_SCALE_FEATURES)
        close = []
        for i, name in enumerate(mapping):
            if name not in ("energy", "danceability", "tempo", "instrumentalness"):
                continue
            try:
                delta = abs(float(row[name]) - float(target[i]))
            except Exception:
                continue
            thr = 15 if name == "tempo" else 0.15
            if delta <= thr:
                close.append(name)
        if close:
            parts.append("close on " + ", ".join(close))
        return "Recommended because: " + "; ".join(parts) + "."


def list_moods() -> list[str]:
    return sorted(MOOD_PROFILES.keys())
