"""
SpotifyTune — Streamlit entry point (Streamlit Community Cloud).

Loads precomputed artifacts only; does not retrain on startup.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.assistant import parse_preferences
from src.catalog import search_tracks
from src.mood_recommender import list_moods
from src.services import (
    catalog_stats,
    ensure_models_built,
    get_audio,
    get_baseline,
    get_catalog,
    get_content,
    get_hybrid,
    get_mood,
    load_bias_report,
    load_eval_report,
    missing_artifact_paths,
)

st.set_page_config(
    page_title="SpotifyTune",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
    .stApp { background-color: #0f0f0f; color: #f5f5f5; }
    section[data-testid="stSidebar"] { background-color: #161616; }
    div[data-testid="stMetric"] {
        background: #1e1e1e; padding: 12px; border-radius: 10px;
        border: 1px solid #2a2a2a;
    }
    .rec-card {
        background: #1a1a1a; border-radius: 12px; padding: 14px 16px;
        margin-bottom: 10px; border: 1px solid #2d2d2d;
    }
    h1, h2, h3 { color: #ffffff !important; }
    .tag { color: #1ed760; font-weight: 600; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading catalog & models…")
def _bootstrap():
    if not ensure_models_built():
        return None
    return {
        "stats": catalog_stats(),
        "df": get_catalog(),
        "baseline": get_baseline(),
        "content": get_content(),
        "audio": get_audio(),
        "hybrid": get_hybrid(),
        "mood": get_mood(),
    }


def render_rec_cards(recs: pd.DataFrame, score_col: str = "similarity") -> None:
    if recs is None or recs.empty:
        st.info("No recommendations matched your request.")
        return
    for _, row in recs.iterrows():
        score = row.get(score_col) or row.get("hybrid_score") or row.get("discovery_score")
        score_txt = f"{float(score):.3f}" if score is not None and pd.notna(score) else "—"
        st.markdown(
            f"""<div class="rec-card">
            <strong>{row.get('track_name','')}</strong> — {row.get('artist_name','')}<br/>
            <span class="tag">{row.get('genre','')}</span> · {row.get('country','')} ·
            Popularity {int(row.get('popularity',0))} · Score {score_txt}<br/>
            <small>{row.get('why','')}</small>
            </div>""",
            unsafe_allow_html=True,
        )


def page_home(ctx):
    st.title("SpotifyTune")
    st.subheader("Discover music beyond popularity.")
    s = ctx["stats"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Tracks", f"{s['n_tracks']:,}")
    c2.metric("Artists", f"{s['n_artists']:,}")
    c3.metric("Genres", s["n_genres"])
    c4.metric("Countries", s["n_countries"])
    c5.metric("Years", f"{s['date_min']} → {s['date_max']}")
    st.markdown(
        """
        **SpotifyTune** is an explainable hybrid music recommendation system for catalog discovery.
        It combines metadata (content), audio features, popularity awareness, discovery scoring,
        and diversity-aware ranking — without claiming personalization from user listening histories
        (none exist in this dataset).

        Use the sidebar to explore song-based, mood, discovery, analytics, and model comparison views.
        """
    )
    st.caption(f"Raw catalog (read-only): `{s['raw_csv']}`")
    st.caption(f"Default hybrid weights: **{s.get('hybrid_preset', 'discovery_heavy')}** (from offline proxy evaluation)")


def _track_label(row: pd.Series) -> str:
    return f"{row['track_name']} — {row['artist_name']} ({row['track_id']})"


def page_song(ctx):
    st.header("Song Recommender")
    df = ctx["df"]
    hybrid = ctx["hybrid"]
    k = st.slider("Top-K", 5, 25, 10)
    model = st.selectbox("Engine", ["Hybrid", "Content", "Audio"])
    if model == "Hybrid":
        st.caption("Hybrid uses the **discovery_heavy** preset (see Model Comparison).")
    q = st.text_input("Search track or artist", placeholder="Type at least 2 characters…")
    hits = search_tracks(df, q, limit=20) if q and len(q.strip()) >= 2 else pd.DataFrame()
    seed_id = ""
    if not hits.empty:
        labels = hits.apply(_track_label, axis=1).tolist()
        pick = st.selectbox("Select seed track", labels)
        seed_id = pick.rsplit("(", 1)[-1].rstrip(")")
    else:
        seed_id = st.text_input("Or paste Track ID", "")

    if seed_id:
        try:
            seed = df[df["track_id"].astype(str) == seed_id.strip()].iloc[0]
        except IndexError:
            st.error("Invalid track_id")
            return
        st.markdown(f"**Seed:** {seed['track_name']} — {seed['artist_name']} ({seed['genre']})")
        st.write(
            f"Energy {seed['energy']:.2f} · Danceability {seed['danceability']:.2f} · "
            f"Tempo {seed['tempo']:.0f} · Popularity {seed['popularity']}"
        )
        if model == "Hybrid":
            recs = hybrid.recommend(track_id=seed_id.strip(), k=k)
            score_col = "hybrid_score"
        elif model == "Content":
            recs = ctx["content"].recommend(track_id=seed_id.strip(), k=k)
            score_col = "similarity"
        else:
            recs = ctx["audio"].recommend(track_id=seed_id.strip(), k=k)
            score_col = "similarity"
        render_rec_cards(recs, score_col=score_col)


def page_mood(ctx):
    st.header("Mood Discovery")
    st.caption("Moods are **inferred** from audio profiles — not ground-truth labels.")
    mood = st.selectbox("Mood", list_moods())
    df = ctx["df"]
    genres = sorted(df["genre"].astype(str).unique())
    countries = sorted(df["country"].astype(str).unique())
    g1, g2 = st.columns(2)
    genre = g1.selectbox("Genre (optional)", ["—"] + genres)
    country = g2.selectbox("Country (optional)", ["—"] + countries)
    explicit = st.selectbox("Explicit", ["Any", "Non-explicit", "Explicit"])
    energy = st.slider("Energy", 0.0, 1.0, 0.5)
    dance = st.slider("Danceability", 0.0, 1.0, 0.5)
    tempo = st.slider("Tempo (BPM)", 60, 200, 120)
    instr = st.slider("Instrumentalness", 0.0, 0.8, 0.3)
    k = st.slider("Top-K", 5, 20, 10, key="mood_k")

    with st.expander("Optional AI assistant (rule-based; no API required)"):
        nl = st.text_area("Describe what you want", key="mood_nl")
        apply_nl = st.button("Apply assistant to sliders", key="apply_nl")
        if nl and apply_nl:
            prefs = parse_preferences(nl, use_llm=False)
            st.session_state["mood_prefs"] = prefs
            st.json(prefs)
        elif nl:
            st.caption("Click **Apply assistant to sliders** to map text → mood/filters.")

    prefs = st.session_state.get("mood_prefs", {})
    if prefs.get("mood"):
        mood = prefs["mood"]
        st.info(f"Assistant mood: **{mood}** (inferred, not a dataset label)")
    if prefs.get("energy") is not None:
        energy = float(prefs["energy"])
    if prefs.get("danceability") is not None:
        dance = float(prefs["danceability"])
    if prefs.get("tempo") is not None:
        tempo = int(prefs["tempo"])
    if prefs.get("instrumentalness") is not None:
        instr = float(prefs["instrumentalness"])
    if prefs.get("genre"):
        genre = prefs["genre"]
    if prefs.get("country"):
        country = prefs["country"]

    if st.button("Recommend", key="mood_go"):
        exp = None
        if explicit == "Non-explicit":
            exp = 0
        elif explicit == "Explicit":
            exp = 1
        recs = ctx["mood"].recommend(
            mood=mood,
            energy=energy,
            danceability=dance,
            tempo=float(tempo),
            instrumentalness=instr,
            genre=None if genre == "—" else genre,
            country=None if country == "—" else country,
            explicit=exp,
            popularity_preference=prefs.get("popularity_preference"),
            year_min=prefs.get("year_min"),
            k=k,
        )
        render_rec_cards(recs)


def page_discovery(ctx):
    st.header("Discovery Mode")
    st.caption("Less-popular but relevant tracks (popularity cap + discovery weighting).")
    df = ctx["df"]
    q = st.text_input("Search seed track", key="disc_q")
    hits = search_tracks(df, q, limit=10) if q else pd.DataFrame()
    if q and not hits.empty:
        st.dataframe(hits[["track_id", "track_name", "artist_name", "popularity"]], hide_index=True)
    if not hits.empty:
        labels = hits.apply(_track_label, axis=1).tolist()
        disc_pick = st.selectbox("Select seed track", labels, key="disc_pick")
        seed_id = disc_pick.rsplit("(", 1)[-1].rstrip(")")
    else:
        seed_id = st.text_input("Seed track ID", key="disc_seed_manual")
    k = st.slider("Top-K", 5, 20, 10, key="disc_k")
    pop_max = st.slider("Max popularity", 20, 80, 60)
    if seed_id and st.button("Find discovery picks"):
        recs = ctx["hybrid"].recommend_discovery(
            track_id=seed_id.strip(), k=k, popularity_max=pop_max
        )
        if not recs.empty:
            st.dataframe(
                recs[
                    [
                        c
                        for c in [
                            "track_name",
                            "artist_name",
                            "genre",
                            "popularity",
                            "discovery_score",
                            "similarity",
                            "why",
                        ]
                        if c in recs.columns
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
        render_rec_cards(recs, score_col="discovery_score")


def page_analytics(ctx):
    st.header("Analytics")
    df = ctx["df"]
    fig_year = px.histogram(
        df, x=pd.to_datetime(df["release_date"]).dt.year, nbins=20, title="Tracks by year"
    )
    fig_year.update_layout(template="plotly_dark", paper_bgcolor="#0f0f0f", plot_bgcolor="#1a1a1a")
    st.plotly_chart(fig_year, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        gc = df["genre"].astype(str).value_counts().reset_index()
        gc.columns = ["genre", "count"]
        fig_g = px.bar(gc, x="count", y="genre", orientation="h", title="Genre distribution")
        fig_g.update_layout(template="plotly_dark", paper_bgcolor="#0f0f0f", plot_bgcolor="#1a1a1a")
        st.plotly_chart(fig_g, use_container_width=True)
    with c2:
        fig_p = px.histogram(df, x="popularity", nbins=40, title="Popularity distribution")
        fig_p.update_layout(template="plotly_dark", paper_bgcolor="#0f0f0f", plot_bgcolor="#1a1a1a")
        st.plotly_chart(fig_p, use_container_width=True)

    sample = df.sample(min(5000, len(df)), random_state=42)
    fig_s = px.scatter(
        sample,
        x="popularity",
        y=np.log1p(sample["stream_count"].astype(float)),
        opacity=0.4,
        title="Popularity vs log streams (sample)",
    )
    fig_s.update_layout(template="plotly_dark", paper_bgcolor="#0f0f0f", plot_bgcolor="#1a1a1a")
    st.plotly_chart(fig_s, use_container_width=True)

    audio_cols = ["danceability", "energy", "tempo", "instrumentalness"]
    melt = df[audio_cols].melt(var_name="feature", value_name="value")
    fig_a = px.box(melt, x="feature", y="value", title="Audio feature distributions")
    fig_a.update_layout(template="plotly_dark", paper_bgcolor="#0f0f0f", plot_bgcolor="#1a1a1a")
    st.plotly_chart(fig_a, use_container_width=True)


def page_models(ctx):
    st.header("Model Comparison")
    rep = load_eval_report()
    bias = load_bias_report()
    if rep is None:
        st.warning("Evaluation report missing. Run: `python -m src.build_models`")
        return
    st.info(rep["limitation"])
    rows = []
    for name, m in rep["model_comparison"].items():
        rows.append({"model": name, **m})
    table = pd.DataFrame(rows)
    st.dataframe(table, use_container_width=True, hide_index=True)

    if bias and "models" in bias:
        bdf = pd.DataFrame(bias["models"]).T.reset_index().rename(columns={"index": "model"})
        fig = px.bar(
            bdf,
            x="model",
            y="mean_popularity",
            title="Mean popularity of recommendations (bias experiment)",
            color="model",
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="#0f0f0f", plot_bgcolor="#1a1a1a")
        st.plotly_chart(fig, use_container_width=True)
        fig2 = px.bar(bdf, x="model", y="mean_novelty", title="Mean novelty (higher = less popular picks)")
        fig2.update_layout(template="plotly_dark", paper_bgcolor="#0f0f0f", plot_bgcolor="#1a1a1a")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Hybrid weight experiment")
    st.json(rep.get("hybrid_weight_experiment", {}))
    st.caption(f"Selected preset: **{rep.get('selected_hybrid_weights_preset')}** · App default: **discovery_heavy**")


def main():
    ctx = _bootstrap()
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Home", "Song Recommender", "Mood Discovery", "Discovery Mode", "Analytics", "Model Comparison"],
    )
    if ctx is None:
        missing = missing_artifact_paths()
        st.error(
            "Model artifacts not found. Deploy or local setup requires featured parquet + saved models.\n\n"
            "Missing: " + ", ".join(missing) if missing else "unknown"
        )
        st.code("python -m src.feature_engineering\npython -m src.build_models")
        return
    pages = {
        "Home": page_home,
        "Song Recommender": page_song,
        "Mood Discovery": page_mood,
        "Discovery Mode": page_discovery,
        "Analytics": page_analytics,
        "Model Comparison": page_models,
    }
    pages[page](ctx)


if __name__ == "__main__":
    main()
