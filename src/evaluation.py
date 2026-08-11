"""
Offline evaluation for SpotifyTune recommenders.

CRITICAL LIMITATION
-------------------
This catalog has **no user listening / interaction histories**.
True Precision@K / Recall@K against held-out user preferences cannot be
computed legitimately. We therefore report:

* Proxy relevance: genre-match rate vs seed (content coherence proxy)
* Catalog / recommendation coverage
* Artist & genre diversity
* Novelty (mean inverse popularity)
* Popularity bias (mean / % high-popularity recommendations)
* Intra-list compactness proxy (mean seed-similarity)

Results are measured on real model outputs — never fabricated.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from src.audio_recommender import AudioRecommender
from src.catalog import load_featured_catalog
from src.config import FIGURES_DIR, RESULTS_DIR
from src.content_recommender import ContentRecommender
from src.diversity import artist_diversity_score
from src.hybrid_recommender import WEIGHT_PRESETS, HybridRecommender, HybridWeights
from src.mood_recommender import MoodRecommender
from src.popularity_baseline import PopularityBaseline
from src.utils import ensure_dirs, save_json, setup_logging

logger = setup_logging()

EVAL_REPORT = RESULTS_DIR / "evaluation_report.json"
BIAS_REPORT = RESULTS_DIR / "popularity_bias_experiment.json"


def _safe_mean(series) -> float:
    if series is None or len(series) == 0:
        return float("nan")
    return float(np.mean(series))


def evaluate_list(
    recs: pd.DataFrame,
    *,
    seed: Optional[pd.Series] = None,
    k: int = 10,
    high_pop_threshold: int = 80,
) -> dict[str, Any]:
    """Compute offline metrics for a single Top-K list."""
    if recs is None or recs.empty:
        return {
            "k": k,
            "n": 0,
            "mean_popularity": None,
            "pct_high_popularity": None,
            "mean_novelty": None,
            "artist_diversity": None,
            "genre_diversity": None,
            "genre_match_rate": None,
            "mean_similarity": None,
            "unique_artists": 0,
            "unique_genres": 0,
        }

    top = recs.head(k)
    pop = top["popularity"].astype(float)
    metrics: dict[str, Any] = {
        "k": int(k),
        "n": int(len(top)),
        "mean_popularity": _safe_mean(pop),
        "median_popularity": float(np.median(pop)),
        "pct_high_popularity": float((pop >= high_pop_threshold).mean()),
        "mean_novelty": _safe_mean(1.0 - pop / 100.0),
        "artist_diversity": artist_diversity_score(top),
        "genre_diversity": float(top["genre"].nunique() / max(len(top), 1)),
        "unique_artists": int(top["artist_name"].nunique()),
        "unique_genres": int(top["genre"].nunique()),
        "coverage_tracks": int(top["track_id"].nunique()),
    }
    if "similarity" in top.columns:
        metrics["mean_similarity"] = _safe_mean(top["similarity"].astype(float))
    elif "hybrid_score" in top.columns:
        metrics["mean_similarity"] = _safe_mean(top["hybrid_score"].astype(float))
    else:
        metrics["mean_similarity"] = None

    if seed is not None and "genre" in top.columns:
        metrics["genre_match_rate"] = float(
            (top["genre"].astype(str) == str(seed.get("genre"))).mean()
        )
    else:
        metrics["genre_match_rate"] = None

    return metrics


def run_model_comparison(
    *,
    n_seeds: int = 40,
    k: int = 10,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Compare baseline / content / audio / hybrid / discovery / mood on random seeds.

    Mood is evaluated in cold-start mode (no seed track) averaged over moods.
    """
    ensure_dirs(RESULTS_DIR, FIGURES_DIR)
    data = load_featured_catalog()
    rng = np.random.default_rng(random_state)
    seed_idx = rng.choice(len(data), size=min(n_seeds, len(data)), replace=False)

    logger.info("Loading recommenders for evaluation...")
    baseline = PopularityBaseline(data, rank_by="combined")
    content = ContentRecommender.load(data)
    audio = AudioRecommender.load(data)
    hybrid = HybridRecommender(data, content, audio, baseline, weights=WEIGHT_PRESETS["balanced"])
    mood = MoodRecommender(data)

    model_fns: dict[str, Callable[[pd.Series], pd.DataFrame]] = {
        "popularity": lambda seed: baseline.top_global(k),
        "content": lambda seed: content.recommend(track_id=str(seed["track_id"]), k=k),
        "audio": lambda seed: audio.recommend(track_id=str(seed["track_id"]), k=k),
        "hybrid": lambda seed: hybrid.recommend(track_id=str(seed["track_id"]), k=k),
        "discovery": lambda seed: hybrid.recommend_discovery(
            track_id=str(seed["track_id"]), k=k, popularity_max=60
        ),
    }

    aggregates: dict[str, list[dict[str, Any]]] = {name: [] for name in model_fns}
    coverage: dict[str, set[str]] = {name: set() for name in model_fns}

    for i in seed_idx:
        seed = data.iloc[int(i)]
        for name, fn in model_fns.items():
            recs = fn(seed)
            metrics = evaluate_list(recs, seed=seed, k=k)
            aggregates[name].append(metrics)
            if not recs.empty:
                coverage[name].update(recs["track_id"].astype(str).tolist())

    # Mood cold-start
    mood_metrics = []
    mood_cov: set[str] = set()
    for mood_name in ["energetic", "chill", "workout", "sad", "party", "focus"]:
        recs = mood.recommend(mood=mood_name, k=k)
        mood_metrics.append(evaluate_list(recs, k=k))
        mood_cov.update(recs["track_id"].astype(str).tolist())

    def _agg(rows: list[dict[str, Any]], covered: set[str]) -> dict[str, Any]:
        keys = [
            "mean_popularity",
            "pct_high_popularity",
            "mean_novelty",
            "artist_diversity",
            "genre_diversity",
            "genre_match_rate",
            "mean_similarity",
        ]
        out: dict[str, Any] = {"n_evals": len(rows)}
        for key in keys:
            vals = [r[key] for r in rows if r.get(key) is not None]
            out[key] = float(np.mean(vals)) if vals else None
        out["catalog_coverage"] = len(covered) / len(data)
        out["unique_recommended_tracks"] = len(covered)
        return out

    summary = {name: _agg(rows, coverage[name]) for name, rows in aggregates.items()}
    summary["mood_coldstart"] = _agg(mood_metrics, mood_cov)

    # Weight preset mini-experiment on a smaller seed set
    weight_results = {}
    mini = seed_idx[: min(15, len(seed_idx))]
    for preset_name, weights in WEIGHT_PRESETS.items():
        hybrid.weights = weights.normalized()
        rows = []
        cov: set[str] = set()
        for i in mini:
            seed = data.iloc[int(i)]
            recs = hybrid.recommend(track_id=str(seed["track_id"]), k=k)
            rows.append(evaluate_list(recs, seed=seed, k=k))
            cov.update(recs["track_id"].astype(str).tolist())
        weight_results[preset_name] = {
            **_agg(rows, cov),
            "weights": weights.as_dict(),
        }
    # restore balanced
    hybrid.weights = WEIGHT_PRESETS["balanced"].normalized()

    # Select reported default weights: maximize novelty * artist_diversity * genre_match proxy
    def _score(row: dict[str, Any]) -> float:
        nov = row.get("mean_novelty") or 0
        div = row.get("artist_diversity") or 0
        gm = row.get("genre_match_rate") or 0
        return 0.4 * nov + 0.3 * div + 0.3 * gm

    best_preset = max(weight_results.items(), key=lambda kv: _score(kv[1]))[0]

    report = {
        "limitation": (
            "No user interaction histories available. Precision@K/Recall@K against "
            "true user preference are NOT computed. Metrics below are offline proxies."
        ),
        "n_seeds": int(len(seed_idx)),
        "k": k,
        "model_comparison": summary,
        "hybrid_weight_experiment": weight_results,
        "selected_hybrid_weights_preset": best_preset,
        "selection_rule": (
            "Maximize 0.4*novelty + 0.3*artist_diversity + 0.3*genre_match_rate "
            "on a held-in seed sample (proxy objective for discovery-oriented hybrid)."
        ),
    }
    save_json(report, EVAL_REPORT)

    bias = {
        "question": (
            "Does SpotifyTune reduce popularity bias vs a pure popularity baseline?"
        ),
        "models": {
            name: {
                "mean_popularity": summary[name]["mean_popularity"],
                "pct_high_popularity": summary[name]["pct_high_popularity"],
                "mean_novelty": summary[name]["mean_novelty"],
                "catalog_coverage": summary[name]["catalog_coverage"],
                "artist_diversity": summary[name]["artist_diversity"],
                "genre_diversity": summary[name]["genre_diversity"],
            }
            for name in ["popularity", "content", "audio", "hybrid", "discovery"]
        },
    }
    save_json(bias, BIAS_REPORT)
    logger.info("Wrote evaluation reports to %s and %s", EVAL_REPORT, BIAS_REPORT)
    return report


def comparison_table(report: Optional[dict[str, Any]] = None) -> pd.DataFrame:
    """Flat comparison table for notebooks / Streamlit."""
    if report is None:
        if not EVAL_REPORT.exists():
            raise FileNotFoundError("Run evaluation first")
        import json

        report = json.loads(EVAL_REPORT.read_text(encoding="utf-8"))
    rows = []
    for name, metrics in report["model_comparison"].items():
        rows.append({"model": name, **metrics})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rep = run_model_comparison(n_seeds=30, k=10)
    print(comparison_table(rep).to_string(index=False))
    print("Selected hybrid preset:", rep["selected_hybrid_weights_preset"])
