"""
Hybrid recommender: content + audio + popularity + discovery, with diversity.

Weights are configurable baselines evaluated offline — not claimed optimal a priori.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.audio_recommender import AudioRecommender
from src.catalog import DISPLAY_COLS, load_featured_catalog, resolve_track_index
from src.content_recommender import ContentRecommender
from src.discovery import discovery_score, explain_discovery
from src.diversity import diversify_recommendations
from src.popularity_baseline import PopularityBaseline
from src.utils import setup_logging

logger = setup_logging()


@dataclass
class HybridWeights:
    content: float = 0.35
    audio: float = 0.35
    popularity: float = 0.10
    discovery: float = 0.20

    def normalized(self) -> "HybridWeights":
        s = self.content + self.audio + self.popularity + self.discovery
        if s <= 0:
            raise ValueError("Weights must sum to a positive value")
        return HybridWeights(
            content=self.content / s,
            audio=self.audio / s,
            popularity=self.popularity / s,
            discovery=self.discovery / s,
        )

    def as_dict(self) -> dict[str, float]:
        n = self.normalized()
        return {
            "content": n.content,
            "audio": n.audio,
            "popularity": n.popularity,
            "discovery": n.discovery,
        }


# Documented alternatives for evaluation experiments
WEIGHT_PRESETS: dict[str, HybridWeights] = {
    "balanced": HybridWeights(0.35, 0.35, 0.10, 0.20),
    "audio_heavy": HybridWeights(0.20, 0.50, 0.10, 0.20),
    "content_heavy": HybridWeights(0.50, 0.20, 0.10, 0.20),
    "discovery_heavy": HybridWeights(0.25, 0.25, 0.05, 0.45),
    "popularity_tilt": HybridWeights(0.25, 0.25, 0.35, 0.15),
}


class HybridRecommender:
    """Combine content NN, audio NN, popularity, and discovery scoring."""

    def __init__(
        self,
        data: pd.DataFrame,
        content: ContentRecommender,
        audio: AudioRecommender,
        popularity: PopularityBaseline,
        weights: Optional[HybridWeights] = None,
    ) -> None:
        self.data = data.reset_index(drop=True)
        self.content = content
        self.audio = audio
        self.popularity = popularity
        self.weights = (weights or HybridWeights()).normalized()
        # Align id indexes — assume same row order from featured catalog
        self.id_index = content.id_index

    @classmethod
    def from_artifacts(
        cls,
        weights: Optional[HybridWeights] = None,
        *,
        load_models: bool = True,
    ) -> "HybridRecommender":
        data = load_featured_catalog()
        if load_models:
            content = ContentRecommender.load(data)
            audio = AudioRecommender.load(data)
        else:
            content = ContentRecommender.build(data)
            audio = AudioRecommender.build(data)
        popularity = PopularityBaseline(data, rank_by="combined")
        return cls(data, content, audio, popularity, weights=weights)

    def recommend(
        self,
        *,
        track_id: Optional[str] = None,
        track_name: Optional[str] = None,
        artist_name: Optional[str] = None,
        k: int = 10,
        candidate_pool: int = 150,
        max_per_artist: int = 2,
        genre: Optional[str] = None,
        country: Optional[str] = None,
        explicit: Optional[int] = None,
        year_min: Optional[int] = None,
        year_max: Optional[int] = None,
        popularity_max: Optional[int] = None,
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
        pool = max(candidate_pool, k * 10)

        content_recs = self.content.recommend(
            track_id=str(seed["track_id"]),
            k=pool,
            candidate_pool=pool,
            apply_diversity=False,
        )
        audio_recs = self.audio.recommend(
            track_id=str(seed["track_id"]),
            k=pool,
            candidate_pool=pool,
            apply_diversity=False,
        )

        c_map = dict(zip(content_recs["track_id"].astype(str), content_recs["similarity"]))
        a_map = dict(zip(audio_recs["track_id"].astype(str), audio_recs["similarity"]))
        cand_ids = list(dict.fromkeys(list(c_map.keys()) + list(a_map.keys())))

        # popularity component: catalog-normalized score already on baseline.data
        pop_lookup = self.popularity.data.set_index(
            self.popularity.data["track_id"].astype(str)
        )["baseline_score"]
        pop_max = float(pop_lookup.max()) if len(pop_lookup) else 1.0

        rows = []
        w = self.weights
        for tid in cand_ids:
            if tid not in self.id_index:
                continue
            j = self.id_index[tid]
            row = self.data.iloc[j].copy()
            c_sim = float(c_map.get(tid, 0.0))
            a_sim = float(a_map.get(tid, 0.0))
            pop_s = float(pop_lookup.get(tid, 0.0)) / pop_max if pop_max else 0.0
            # relevance proxy for discovery = max content/audio
            rel = max(c_sim, a_sim)
            disc = float(
                discovery_score(
                    [rel],
                    [row["popularity"]],
                    log_stream_count=[row.get("log_stream_count", np.log1p(row["stream_count"]))],
                )[0]
            )
            hybrid = (
                w.content * c_sim
                + w.audio * a_sim
                + w.popularity * pop_s
                + w.discovery * disc
            )
            row["content_similarity"] = c_sim
            row["audio_similarity"] = a_sim
            row["popularity_component"] = pop_s
            row["discovery_score"] = disc
            row["hybrid_score"] = hybrid
            row["similarity"] = hybrid
            row["why"] = self._explain(seed, row, c_sim, a_sim, disc)
            rows.append(row)

        cand = pd.DataFrame(rows)
        if cand.empty:
            return cand

        cand = self._apply_context_filters(
            cand,
            genre=genre,
            country=country,
            explicit=explicit,
            year_min=year_min,
            year_max=year_max,
            popularity_max=popularity_max,
        )
        cand = cand.sort_values("hybrid_score", ascending=False)

        if apply_diversity:
            out = diversify_recommendations(
                cand, k=k, max_per_artist=max_per_artist, similarity_col="hybrid_score"
            )
        else:
            out = cand.head(k).copy()
            out["diversity_rank"] = range(1, len(out) + 1)

        extra = [
            "content_similarity",
            "audio_similarity",
            "popularity_component",
            "discovery_score",
            "hybrid_score",
            "similarity",
            "why",
            "diversity_rank",
        ]
        cols = [c for c in DISPLAY_COLS + extra if c in out.columns]
        return out.loc[:, cols].reset_index(drop=True)

    def recommend_discovery(
        self,
        *,
        track_id: Optional[str] = None,
        k: int = 10,
        popularity_max: int = 60,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Hybrid recommendations biased toward less-popular relevant tracks."""
        weights = HybridWeights(0.25, 0.25, 0.05, 0.45)
        original = self.weights
        self.weights = weights.normalized()
        try:
            return self.recommend(
                track_id=track_id, k=k, popularity_max=popularity_max, **kwargs
            )
        finally:
            self.weights = original

    @staticmethod
    def _apply_context_filters(
        cand: pd.DataFrame,
        *,
        genre: Optional[str],
        country: Optional[str],
        explicit: Optional[int],
        year_min: Optional[int],
        year_max: Optional[int],
        popularity_max: Optional[int],
    ) -> pd.DataFrame:
        out = cand
        if genre is not None and "genre" in out.columns:
            filtered = out[out["genre"].astype(str) == str(genre)]
            if len(filtered) >= max(3, min(5, len(out) // 5)):
                out = filtered
        if country is not None and "country" in out.columns:
            filtered = out[out["country"].astype(str) == str(country)]
            if not filtered.empty:
                out = filtered
        if explicit is not None and "explicit" in out.columns:
            filtered = out[out["explicit"].astype(int) == int(explicit)]
            if not filtered.empty:
                out = filtered
        if year_min is not None and "release_year" in out.columns:
            filtered = out[out["release_year"].fillna(0).astype(int) >= int(year_min)]
            if not filtered.empty:
                out = filtered
        if year_max is not None and "release_year" in out.columns:
            filtered = out[out["release_year"].fillna(9999).astype(int) <= int(year_max)]
            if not filtered.empty:
                out = filtered
        if popularity_max is not None and "popularity" in out.columns:
            filtered = out[out["popularity"].astype(int) <= int(popularity_max)]
            # soft filter: if too few remain, keep original ranked list
            if len(filtered) >= 5:
                out = filtered
        return out

    @staticmethod
    def _explain(
        seed: pd.Series,
        cand: pd.Series,
        c_sim: float,
        a_sim: float,
        disc: float,
    ) -> str:
        genre_match = str(seed.get("genre")) == str(cand.get("genre"))
        energy_delta = None
        dance_delta = None
        try:
            energy_delta = float(cand["energy"]) - float(seed["energy"])
            dance_delta = float(cand["danceability"]) - float(seed["danceability"])
        except Exception:
            pass

        if disc >= 0.55 and float(cand["popularity"]) < float(seed["popularity"]):
            return explain_discovery(
                similarity=max(c_sim, a_sim),
                seed_popularity=float(seed["popularity"]),
                cand_popularity=float(cand["popularity"]),
                genre_match=genre_match,
                energy_delta=energy_delta,
                dance_delta=dance_delta,
            )

        parts = [f"hybrid score from content {c_sim:.2f} + audio {a_sim:.2f}"]
        if genre_match:
            parts.append(f"same genre ({cand.get('genre')})")
        if energy_delta is not None and abs(energy_delta) <= 0.15:
            parts.append("similar energy")
        if dance_delta is not None and abs(dance_delta) <= 0.15:
            parts.append("similar danceability")
        if float(cand["popularity"]) + 15 < float(seed["popularity"]):
            parts.append("notably less popular (discovery-friendly)")
        return "Recommended because: " + "; ".join(parts) + "."
