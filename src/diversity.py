"""Diversity-aware re-ranking for Top-K recommendation lists."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd


def diversify_recommendations(
    candidates: pd.DataFrame,
    *,
    k: int,
    max_per_artist: int = 2,
    similarity_col: str = "similarity",
    artist_col: str = "artist_name",
    min_similarity_gap: Optional[float] = None,
) -> pd.DataFrame:
    """
    Greedy diversity filter over an already-scored candidate list.

    Strategy
    --------
    1. Candidates must be pre-sorted by relevance/score (descending).
    2. Accept a row if the artist has not already reached ``max_per_artist``.
    3. Optional ``min_similarity_gap``: skip a candidate whose similarity is
       nearly identical to the last accepted item (reduces near-duplicates).

    This is a lightweight MMR-style / quota re-ranker — transparent and fast
    for ~85k catalogs when applied to a short candidate pool (e.g. top 200).
    """
    if candidates.empty or k <= 0:
        return candidates.head(0).copy()

    work = candidates.reset_index(drop=True)
    artist_counts: dict[str, int] = {}
    selected_idx: list[int] = []
    last_sim: Optional[float] = None

    for i, row in work.iterrows():
        artist = str(row.get(artist_col, ""))
        if artist_counts.get(artist, 0) >= max_per_artist:
            continue

        sim = float(row[similarity_col]) if similarity_col in work.columns else None
        if (
            min_similarity_gap is not None
            and last_sim is not None
            and sim is not None
            and abs(last_sim - sim) < min_similarity_gap
            and artist_counts.get(artist, 0) > 0
        ):
            # Very close score + same-artist already handled; skip near-twins
            continue

        selected_idx.append(int(i))
        artist_counts[artist] = artist_counts.get(artist, 0) + 1
        if sim is not None:
            last_sim = sim
        if len(selected_idx) >= k:
            break

    # If diversity constraints left us short, fill from remaining by score
    if len(selected_idx) < k:
        remaining = [i for i in range(len(work)) if i not in selected_idx]
        for i in remaining:
            selected_idx.append(i)
            if len(selected_idx) >= k:
                break

    out = work.iloc[selected_idx].copy().reset_index(drop=True)
    out["diversity_rank"] = np.arange(1, len(out) + 1)
    return out.head(k)


def artist_diversity_score(recs: pd.DataFrame, artist_col: str = "artist_name") -> float:
    """Unique-artists / K (1 = all different artists)."""
    if recs.empty:
        return 0.0
    return float(recs[artist_col].nunique() / max(len(recs), 1))


def intra_list_similarity(similarities: Sequence[float]) -> float:
    """
    Proxy ILS: mean pairwise similarity of recommended items to the seed
    is not true pairwise ILS; for offline lists without item-item matrix we
    report mean seed-similarity as a compactness proxy (documented as such).
    """
    if not len(similarities):
        return 0.0
    return float(np.mean(similarities))
