"""
Build / refresh all model artifacts required by the Streamlit app.

Safe to re-run. Never modifies the raw CSV.
"""

from __future__ import annotations

import time

from src.audio_recommender import build_audio_recommender
from src.content_recommender import build_content_recommender
from src.evaluation import run_model_comparison
from src.popularity_baseline import run_popularity_baseline
from src.utils import setup_logging

logger = setup_logging()


def main(*, run_eval: bool = True, eval_seeds: int = 30) -> None:
    t0 = time.perf_counter()
    logger.info("Building popularity baseline...")
    run_popularity_baseline()

    logger.info("Building content recommender...")
    build_content_recommender()

    logger.info("Building audio recommender...")
    build_audio_recommender()

    logger.info("Caching mood recommender matrix...")
    from src.catalog import load_featured_catalog
    from src.mood_recommender import MoodRecommender

    mood = MoodRecommender(load_featured_catalog())
    MoodRecommender.save_artifacts(mood)

    if run_eval:
        logger.info("Running offline evaluation (%s seeds)...", eval_seeds)
        run_model_comparison(n_seeds=eval_seeds, k=10)

    elapsed = time.perf_counter() - t0
    logger.info("Artifact build complete in %.1fs", elapsed)


if __name__ == "__main__":
    main()
