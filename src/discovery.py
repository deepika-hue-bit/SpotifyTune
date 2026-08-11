"""Discovery scoring — reward relevance while preferring less-popular tracks."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def novelty_from_popularity(
    popularity: pd.Series | np.ndarray,
    *,
    max_popularity: float = 100.0,
) -> np.ndarray:
    """Novelty in [0, 1]: higher when popularity is lower."""
    pop = np.asarray(popularity, dtype=float)
    return 1.0 - np.clip(pop / max_popularity, 0.0, 1.0)


def novelty_from_streams(log_stream_count: pd.Series | np.ndarray) -> np.ndarray:
    """
    Catalog-relative novelty from log streams (min-max inverted).
    """
    x = np.asarray(log_stream_count, dtype=float)
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi <= lo:
        return np.ones_like(x)
    scaled = (x - lo) / (hi - lo)
    return 1.0 - scaled


def discovery_score(
    similarity: pd.Series | np.ndarray,
    popularity: pd.Series | np.ndarray,
    *,
    log_stream_count: Optional[pd.Series | np.ndarray] = None,
    sim_weight: float = 0.55,
    novelty_weight: float = 0.45,
) -> np.ndarray:
    """
    DiscoveryScore = sim_weight * similarity + novelty_weight * novelty.

    Novelty blends inverse popularity with optional inverse log-stream rank.
    Weights are documented baselines for experimentation — not claimed optimal.
    """
    sim = np.asarray(similarity, dtype=float)
    nov_pop = novelty_from_popularity(popularity)
    if log_stream_count is not None:
        nov = 0.7 * nov_pop + 0.3 * novelty_from_streams(log_stream_count)
    else:
        nov = nov_pop
    return sim_weight * sim + novelty_weight * nov


def explain_discovery(
    *,
    similarity: float,
    seed_popularity: float,
    cand_popularity: float,
    genre_match: bool,
    energy_delta: Optional[float] = None,
    dance_delta: Optional[float] = None,
) -> str:
    """Build a factual discovery explanation from measured quantities."""
    parts = []
    if genre_match:
        parts.append("same genre")
    parts.append(f"content/audio relevance {similarity:.2f}")
    if cand_popularity < seed_popularity:
        parts.append(
            f"lower popularity ({int(cand_popularity)} vs seed {int(seed_popularity)})"
        )
    else:
        parts.append(f"popularity {int(cand_popularity)} (not a pure chart pick)")
    if energy_delta is not None and abs(energy_delta) <= 0.15:
        parts.append("similar energy")
    if dance_delta is not None and abs(dance_delta) <= 0.15:
        parts.append("similar danceability")
    return "Discovery pick: " + "; ".join(parts) + "."
