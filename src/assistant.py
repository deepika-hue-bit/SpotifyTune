"""Optional NL → structured preference helper (no paid LLM required).

If LANGCHAIN / an API key is unavailable, a deterministic rule-based parser is used.
The LLM must never invent track recommendations — it only emits preference dicts
consumed by MoodRecommender / HybridRecommender.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from src.mood_recommender import MOOD_PROFILES


def parse_preferences_rule_based(text: str) -> dict[str, Any]:
    """
    Lightweight keyword parser for cold-start / mood requests.

    Returns a structured preference dict — never a list of invented songs.
    """
    t = (text or "").lower()
    prefs: dict[str, Any] = {
        "mood": None,
        "energy": None,
        "danceability": None,
        "tempo": None,
        "instrumentalness": None,
        "genre": None,
        "country": None,
        "popularity_preference": None,
        "year_min": None,
        "explicit": None,
        "source": "rule_based_parser",
    }

    for mood in MOOD_PROFILES:
        if mood in t:
            prefs["mood"] = mood
            break
    # synonyms
    synonym = {
        "relax": "chill",
        "study": "focus",
        "gym": "workout",
        "dance": "party",
        "sleep": "calm",
        "hype": "energetic",
    }
    if prefs["mood"] is None:
        for word, mood in synonym.items():
            if word in t:
                prefs["mood"] = mood
                break

    if "underrated" in t or "less popular" in t or "not extremely popular" in t or "not too popular" in t:
        prefs["popularity_preference"] = "medium/low"
    elif "popular" in t or "chart" in t or "hit" in t:
        prefs["popularity_preference"] = "high"

    if "high energy" in t or "energetic" in t:
        prefs["energy"] = 0.85
    if "low energy" in t:
        prefs["energy"] = 0.25

    genres = [
        "pop", "rock", "metal", "jazz", "classical", "hip-hop", "hip hop",
        "r&b", "edm", "folk", "indie", "country", "reggaeton",
    ]
    for g in genres:
        if g in t:
            prefs["genre"] = "Hip-Hop" if g in ("hip-hop", "hip hop") else (
                "R&B" if g == "r&b" else g.title() if g != "edm" else "EDM"
            )
            break

    countries = {
        "india": "India",
        "japan": "Japan",
        "brazil": "Brazil",
        "mexico": "Mexico",
        "france": "France",
        "germany": "Germany",
        "canada": "Canada",
        "australia": "Australia",
        "uk": "United Kingdom",
        "united kingdom": "United Kingdom",
        "usa": "United States",
        "us ": "United States",
        "united states": "United States",
        "english": None,  # language not in schema
    }
    for key, val in countries.items():
        if key in t and val:
            prefs["country"] = val
            break

    year_match = re.search(r"(20\d{2})\s*(onwards|onward|\+|and after|or later)?", t)
    if year_match and year_match.group(2):
        prefs["year_min"] = int(year_match.group(1))
    elif "from 2022" in t or "2022 onwards" in t:
        prefs["year_min"] = 2022

    if "non-explicit" in t or "no explicit" in t or "clean" in t:
        prefs["explicit"] = 0
    elif "explicit" in t:
        prefs["explicit"] = 1

    if prefs["mood"] is None and any(w in t for w in ("song", "music", "track", "recommend")):
        prefs["mood"] = "chill"  # safe default for vague queries

    return prefs


def parse_preferences(text: str, *, use_llm: bool = False) -> dict[str, Any]:
    """
    Parse natural language into structured preferences.

    ``use_llm=True`` attempts an optional LangChain/OpenAI path when dependencies
    and ``OPENAI_API_KEY`` exist; otherwise falls back to the rule-based parser.
    """
    if use_llm:
        llm_prefs = _try_llm_parse(text)
        if llm_prefs is not None:
            return llm_prefs
    return parse_preferences_rule_based(text)


def _try_llm_parse(text: str) -> Optional[dict[str, Any]]:
    """Optional LangChain orchestration — never invents song titles."""
    import os

    if not os.environ.get("OPENAI_API_KEY"):
        return None
    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI
    except Exception:
        return None

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Extract music recommendation preferences as JSON with keys: "
                "mood, energy, danceability, tempo, instrumentalness, genre, country, "
                "popularity_preference, year_min, explicit. "
                "mood must be one of: "
                + ", ".join(sorted(MOOD_PROFILES))
                + ". Do NOT invent song or artist names. Use null for unknown fields.",
            ),
            ("human", "{text}"),
        ]
    )
    try:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        chain = prompt | llm
        resp = chain.invoke({"text": text})
        import json

        content = resp.content
        # extract JSON object
        start, end = content.find("{"), content.rfind("}")
        if start >= 0 and end > start:
            data = json.loads(content[start : end + 1])
            data["source"] = "langchain_openai"
            return data
    except Exception:
        return None
    return None
