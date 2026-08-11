"""
Popularity baseline recommender (Step 5).

A deliberately simple chart/hit baseline used later as a comparison point for
content-based, audio-based, hybrid, and discovery recommenders.

Research framing
----------------
This baseline answers: "If we only recommend already-popular tracks, what do
users get?" Later models are evaluated on whether they improve discovery,
diversity, and catalog coverage beyond this popularity-driven approach.

Does NOT use audio similarity, content TF-IDF, or user histories.
Does NOT modify the raw CSV or overwrite feature-engineering artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    BASELINE_REPORT,
    BASELINE_TOP_GLOBAL,
    FEATURED_CSV,
    FEATURED_PARQUET,
    RESULTS_DIR,
)
from src.utils import ensure_dirs, save_json, setup_logging

logger = setup_logging()

RankBy = Literal["popularity", "stream_count", "combined"]

DISPLAY_COLUMNS = [
    "track_id",
    "track_name",
    "artist_name",
    "genre",
    "country",
    "popularity",
    "stream_count",
    "release_year",
    "baseline_score",
    "baseline_rank",
    "why",
]


@dataclass
class PopularityBaseline:
    """
    Precomputed popularity rankings over a track catalog.

    Parameters
    ----------
    data:
        Featured/processed track table (must include popularity / streams).
    rank_by:
        Ranking mode:
        - ``popularity``: Spotify-style popularity (0–100)
        - ``stream_count``: raw stream counts
        - ``combined``: 0.7 * normalized_popularity + 0.3 * min-max(log streams)
          (documented baseline blend — not claimed optimal)
    """

    data: pd.DataFrame
    rank_by: RankBy = "combined"
    report: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.data = self.data.copy()
        self._validate_columns()
        self._attach_scores()
        self.report = {
            "model": "popularity_baseline",
            "rank_by": self.rank_by,
            "n_tracks": int(len(self.data)),
            "description": (
                "Non-personalized chart baseline. Recommendations are the highest "
                "scoring tracks globally or within an optional genre/country slice."
            ),
            "limitations": [
                "No personalization — ignores seed tracks and musical similarity.",
                "Strong popularity bias — repeatedly surfaces already-famous tracks.",
                "No user interaction histories used or claimed.",
                "Combined weights (0.7 popularity / 0.3 log-streams) are a documented "
                "starting baseline, not an optimized hyperparameter fit.",
            ],
        }

    @classmethod
    def from_artifacts(
        cls,
        path: Optional[Path] = None,
        *,
        rank_by: RankBy = "combined",
    ) -> "PopularityBaseline":
        """Load featured (preferred) or cleaned catalog and build the baseline."""
        df = _load_catalog(path)
        return cls(df, rank_by=rank_by)

    def _validate_columns(self) -> None:
        required = ["track_id", "track_name", "artist_name", "popularity"]
        missing = [c for c in required if c not in self.data.columns]
        if missing:
            raise ValueError(f"Catalog missing required columns: {missing}")
        if self.rank_by in ("stream_count", "combined") and "stream_count" not in self.data.columns:
            raise ValueError("stream_count required for rank_by='stream_count' or 'combined'")

    def _attach_scores(self) -> None:
        """Compute a single baseline_score column used for sorting."""
        pop = self.data["popularity"].astype(float)
        if "normalized_popularity" in self.data.columns:
            pop_n = self.data["normalized_popularity"].astype(float)
        else:
            pop_n = pop / 100.0

        if "log_stream_count" in self.data.columns:
            log_s = self.data["log_stream_count"].astype(float)
        elif "stream_count" in self.data.columns:
            log_s = pd.Series(
                np.log1p(self.data["stream_count"].astype(float)),
                index=self.data.index,
            )
        else:
            log_s = None

        if self.rank_by == "popularity":
            score = pop
            why_template = "Ranked by catalog popularity score ({popularity}/100)."
        elif self.rank_by == "stream_count":
            score = self.data["stream_count"].astype(float)
            why_template = "Ranked by stream count ({stream_count:,} streams)."
        else:
            # combined: scale log streams to [0, 1] within the catalog
            assert log_s is not None
            lo, hi = float(log_s.min()), float(log_s.max())
            if hi > lo:
                stream_n = (log_s - lo) / (hi - lo)
            else:
                stream_n = pd.Series(0.0, index=self.data.index)
            score = 0.7 * pop_n + 0.3 * stream_n
            why_template = (
                "Combined baseline: 0.7×normalized popularity ({popularity}/100) "
                "+ 0.3×scaled log streams ({stream_count:,} streams)."
            )

        self.data["baseline_score"] = score.astype(float)
        self._why_template = why_template
        # Stable sort: score desc, then popularity, then streams, then track_id
        sort_cols = ["baseline_score"]
        ascending = [False]
        if "popularity" in self.data.columns:
            sort_cols.append("popularity")
            ascending.append(False)
        if "stream_count" in self.data.columns:
            sort_cols.append("stream_count")
            ascending.append(False)
        sort_cols.append("track_id")
        ascending.append(True)
        self.data = self.data.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)
        self.data["baseline_rank"] = range(1, len(self.data) + 1)

    def _format_why(self, row: pd.Series) -> str:
        return self._why_template.format(
            popularity=int(row["popularity"]),
            stream_count=int(row["stream_count"]) if "stream_count" in row.index else 0,
        )

    def _slice(
        self,
        *,
        genre: Optional[str] = None,
        country: Optional[str] = None,
    ) -> pd.DataFrame:
        out = self.data
        if genre is not None:
            if "genre" not in out.columns:
                raise ValueError("genre filter requested but genre column missing")
            out = out[out["genre"].astype(str) == str(genre)]
        if country is not None:
            if "country" not in out.columns:
                raise ValueError("country filter requested but country column missing")
            out = out[out["country"].astype(str) == str(country)]
        return out

    def recommend(
        self,
        k: int = 10,
        *,
        genre: Optional[str] = None,
        country: Optional[str] = None,
        exclude_track_ids: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """
        Return top-K popular tracks, optionally restricted by genre and/or country.

        Parameters
        ----------
        k:
            Number of recommendations (Top-K).
        genre, country:
            Optional exact filters. If a filter yields fewer than K rows, returns
            all matches (does not invent tracks).
        exclude_track_ids:
            Optional IDs to skip (e.g., a seed track when comparing to other models).
        """
        if k <= 0:
            raise ValueError("k must be a positive integer")

        subset = self._slice(genre=genre, country=country)
        if exclude_track_ids:
            exclude = set(map(str, exclude_track_ids))
            subset = subset[~subset["track_id"].astype(str).isin(exclude)]

        if subset.empty:
            logger.warning(
                "No tracks matched filters genre=%s country=%s", genre, country
            )
            return pd.DataFrame(columns=DISPLAY_COLUMNS)

        top = subset.head(k).copy()
        top["why"] = top.apply(self._format_why, axis=1)
        # Scope label for clarity in evaluations / UI later
        scope = []
        if genre:
            scope.append(f"genre={genre}")
        if country:
            scope.append(f"country={country}")
        top["baseline_scope"] = "global" if not scope else ", ".join(scope)

        cols = [c for c in DISPLAY_COLUMNS + ["baseline_scope"] if c in top.columns]
        return top.loc[:, cols].reset_index(drop=True)

    def top_global(self, k: int = 10) -> pd.DataFrame:
        """Top-K tracks across the full catalog."""
        return self.recommend(k=k)

    def top_by_genre(self, genre: str, k: int = 10) -> pd.DataFrame:
        """Top-K tracks within a genre."""
        return self.recommend(k=k, genre=genre)

    def top_by_country(self, country: str, k: int = 10) -> pd.DataFrame:
        """Top-K tracks within a country."""
        return self.recommend(k=k, country=country)

    def available_genres(self) -> list[str]:
        if "genre" not in self.data.columns:
            return []
        return sorted(self.data["genre"].astype(str).unique().tolist())

    def available_countries(self) -> list[str]:
        if "country" not in self.data.columns:
            return []
        return sorted(self.data["country"].astype(str).unique().tolist())

    def summary_stats(self) -> dict[str, Any]:
        """Compact stats for reports / later model comparison."""
        top10 = self.top_global(10)
        return {
            "rank_by": self.rank_by,
            "n_tracks": int(len(self.data)),
            "n_genres": len(self.available_genres()),
            "n_countries": len(self.available_countries()),
            "top10_mean_popularity": float(top10["popularity"].mean()) if len(top10) else None,
            "top10_mean_stream_count": float(top10["stream_count"].mean())
            if len(top10) and "stream_count" in top10.columns
            else None,
            "catalog_mean_popularity": float(self.data["popularity"].mean()),
            "catalog_median_popularity": float(self.data["popularity"].median()),
            "genres": self.available_genres(),
            "countries": self.available_countries(),
        }


def _load_catalog(path: Optional[Path] = None) -> pd.DataFrame:
    if path is not None:
        path = Path(path)
        if path.suffix.lower() == ".parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path, low_memory=False)

    if FEATURED_PARQUET.exists():
        logger.info("Loading featured parquet for baseline: %s", FEATURED_PARQUET)
        return pd.read_parquet(FEATURED_PARQUET)
    if FEATURED_CSV.exists():
        logger.info("Loading featured CSV for baseline: %s", FEATURED_CSV)
        return pd.read_csv(FEATURED_CSV, low_memory=False)

    raise FileNotFoundError(
        "Featured catalog not found. Run feature engineering first "
        "(python -m src.feature_engineering)."
    )


def save_baseline_artifacts(
    baseline: PopularityBaseline,
    *,
    k_global: int = 50,
) -> dict[str, str]:
    """Persist global top chart + JSON report (does not touch raw CSV)."""
    ensure_dirs(ARTIFACTS_DIR, RESULTS_DIR)
    top = baseline.top_global(k_global)
    top.to_csv(BASELINE_TOP_GLOBAL, index=False)

    # Per-genre / per-country top-5 snapshots for the report
    genre_snapshots = {
        g: baseline.top_by_genre(g, k=5)[
            ["track_id", "track_name", "artist_name", "popularity", "stream_count"]
        ].to_dict(orient="records")
        for g in baseline.available_genres()
    }
    country_snapshots = {
        c: baseline.top_by_country(c, k=5)[
            ["track_id", "track_name", "artist_name", "popularity", "stream_count"]
        ].to_dict(orient="records")
        for c in baseline.available_countries()
    }

    report = {
        **baseline.report,
        **baseline.summary_stats(),
        "top_global_k": k_global,
        "top_global": top[
            [c for c in ["track_id", "track_name", "artist_name", "genre", "country", "popularity", "stream_count", "baseline_score"] if c in top.columns]
        ].to_dict(orient="records"),
        "top5_by_genre": genre_snapshots,
        "top5_by_country": country_snapshots,
    }
    save_json(report, BASELINE_REPORT)
    paths = {
        "top_global_csv": str(BASELINE_TOP_GLOBAL),
        "report": str(BASELINE_REPORT),
    }
    logger.info("Saved popularity baseline artifacts: %s", paths)
    return paths


def run_popularity_baseline(
    *,
    rank_by: RankBy = "combined",
    k_global: int = 50,
) -> PopularityBaseline:
    """Build baseline from artifacts and save report outputs."""
    baseline = PopularityBaseline.from_artifacts(rank_by=rank_by)
    save_baseline_artifacts(baseline, k_global=k_global)
    return baseline


if __name__ == "__main__":
    model = run_popularity_baseline()
    print(model.summary_stats())
    print("\nTop 10 global:")
    print(model.top_global(10).to_string(index=False))
