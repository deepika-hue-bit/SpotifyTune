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
    /* Base theme */
    .stApp { background-color: #0f0f0f; color: #f5f5f5; }
    section[data-testid="stSidebar"] {
        background-color: #161616;
        position: sticky; top: 0; align-self: flex-start;
    }
    /* Main column: natural vertical scroll, no horizontal bleed */
    section.main .block-container {
        max-width: 1180px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }
    section.main { overflow-x: hidden; }
    div[data-testid="stMetric"] {
        background: #1e1e1e; padding: 12px; border-radius: 10px;
        border: 1px solid #2a2a2a;
    }
    .rec-card {
        background: #1a1a1a; border-radius: 12px; padding: 14px 16px;
        margin-bottom: 10px; border: 1px solid #2d2d2d;
        word-wrap: break-word; overflow-wrap: anywhere;
    }
    h1, h2, h3 { color: #ffffff !important; }
    .tag { color: #1ed760; font-weight: 600; }
    .section-caption { color: #b3b3b3; font-size: 0.95rem; margin-bottom: 0.75rem; }
    .preset-badge {
        display: inline-block; background: #1ed76022; border: 1px solid #1ed760;
        color: #1ed760; padding: 4px 10px; border-radius: 999px; font-size: 0.85rem;
        font-weight: 600; margin-right: 8px;
    }
    /* Prefer page scroll over tiny nested dataframe panes */
    div[data-testid="stDataFrame"] div[style*="overflow"] {
        max-height: none !important;
    }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

APP_DEFAULT_HYBRID = "discovery_heavy"
PLOTLY_THEME = dict(
    template="plotly_dark",
    paper_bgcolor="#0f0f0f",
    plot_bgcolor="#1a1a1a",
    font=dict(color="#e8e8e8"),
    margin=dict(l=40, r=24, t=48, b=40),
)


def _apply_plotly(fig):
    fig.update_layout(**PLOTLY_THEME)
    fig.update_layout(autosize=True)
    return fig


def section(title: str, caption: str | None = None) -> None:
    st.subheader(title)
    if caption:
        st.markdown(f'<p class="section-caption">{caption}</p>', unsafe_allow_html=True)


def _fmt_pct(x: float | None) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{100.0 * float(x):.2f}%"


def _model_comparison_display_df(rep: dict) -> pd.DataFrame:
    rows = []
    for name, m in rep.get("model_comparison", {}).items():
        rows.append(
            {
                "Model": name.replace("_", " ").title(),
                "Mean popularity": round(float(m["mean_popularity"]), 2)
                if m.get("mean_popularity") is not None
                else None,
                "Mean novelty": round(float(m["mean_novelty"]), 3)
                if m.get("mean_novelty") is not None
                else None,
                "Artist diversity": round(float(m["artist_diversity"]), 3)
                if m.get("artist_diversity") is not None
                else None,
                "Genre diversity": round(float(m["genre_diversity"]), 3)
                if m.get("genre_diversity") is not None
                else None,
                "Mean similarity": round(float(m["mean_similarity"]), 3)
                if m.get("mean_similarity") is not None
                else None,
                "Genre match rate": _fmt_pct(m.get("genre_match_rate")),
                "Catalog coverage": _fmt_pct(m.get("catalog_coverage")),
                "Unique rec. tracks": m.get("unique_recommended_tracks"),
            }
        )
    return pd.DataFrame(rows)


def _hybrid_weights_display_df(rep: dict) -> pd.DataFrame:
    exp = rep.get("hybrid_weight_experiment", {})
    rows = []
    for preset, m in exp.items():
        w = m.get("weights", {})
        rows.append(
            {
                "Preset": preset,
                "Content w": w.get("content"),
                "Audio w": w.get("audio"),
                "Popularity w": w.get("popularity"),
                "Discovery w": w.get("discovery"),
                "Mean popularity": round(float(m["mean_popularity"]), 2),
                "Mean novelty": round(float(m["mean_novelty"]), 3),
                "Artist diversity": round(float(m["artist_diversity"]), 3),
                "Genre diversity": round(float(m["genre_diversity"]), 3),
                "Mean similarity": round(float(m["mean_similarity"]), 3),
                "Catalog coverage": _fmt_pct(m.get("catalog_coverage")),
            }
        )
    df = pd.DataFrame(rows)
    selected = rep.get("selected_hybrid_weights_preset", "")
    df["Notes"] = df["Preset"].apply(
        lambda p: "★ Eval selected · App default"
        if p == APP_DEFAULT_HYBRID and p == selected
        else ("★ App default" if p == APP_DEFAULT_HYBRID else ("Eval selected" if p == selected else ""))
    )
    return df


def _highlight_hybrid_row(row: pd.Series) -> list[str]:
    if row.get("Preset") == APP_DEFAULT_HYBRID:
        return ["background-color: #1a3d2e; color: #eafff3"] * len(row)
    return [""] * len(row)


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
    section("Catalog overview", "Live stats from the featured catalog artifact.")
    s = ctx["stats"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Tracks", f"{s['n_tracks']:,}")
    c2.metric("Artists", f"{s['n_artists']:,}")
    c3.metric("Genres", s["n_genres"])
    c4.metric("Countries", s["n_countries"])
    c5.metric("Years", f"{s['date_min']} → {s['date_max']}")

    st.divider()
    section("About this project")
    st.markdown(
        """
        **SpotifyTune** is an explainable hybrid music recommendation system for catalog discovery.
        It combines metadata (content), audio features, popularity awareness, discovery scoring,
        and diversity-aware ranking — without claiming personalization from user listening histories
        (none exist in this dataset).

        Use the sidebar to explore song-based, mood, discovery, analytics, and model comparison views.
        """
    )
    st.divider()
    section("Configuration")
    st.markdown(
        f'<span class="preset-badge">{s.get("hybrid_preset", APP_DEFAULT_HYBRID)}</span> '
        "Default hybrid weight preset (offline proxy evaluation).",
        unsafe_allow_html=True,
    )
    st.caption(f"Raw catalog (read-only): `{s['raw_csv']}`")


def _track_label(row: pd.Series) -> str:
    return f"{row['track_name']} — {row['artist_name']} ({row['track_id']})"


def page_song(ctx):
    st.header("Song Recommender")
    section("Search & settings", "Pick a seed track, then compare hybrid vs content vs audio engines.")
    df = ctx["df"]
    hybrid = ctx["hybrid"]
    c1, c2 = st.columns([1, 2])
    with c1:
        k = st.slider("Top-K", 5, 25, 10)
        model = st.selectbox("Engine", ["Hybrid", "Content", "Audio"])
    with c2:
        if model == "Hybrid":
            st.markdown(
                f'<span class="preset-badge">{APP_DEFAULT_HYBRID}</span> Hybrid preset active.',
                unsafe_allow_html=True,
            )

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
        st.divider()
        section("Seed track", "Audio snapshot for the selected item.")
        st.markdown(f"**{seed['track_name']}** — {seed['artist_name']} ({seed['genre']})")
        st.write(
            f"Energy {seed['energy']:.2f} · Danceability {seed['danceability']:.2f} · "
            f"Tempo {seed['tempo']:.0f} · Popularity {seed['popularity']}"
        )
        st.divider()
        section("Recommendations")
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
    section("Preferences", "Moods are inferred from audio profiles — not ground-truth labels.")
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
            st.success("Preferences applied to sliders below.")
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

    st.divider()
    section("Recommendations")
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
    section("Seed track", "Surface less-popular but relevant tracks (popularity cap + discovery weighting).")
    df = ctx["df"]
    q = st.text_input("Search seed track", key="disc_q", placeholder="Track or artist name…")
    hits = search_tracks(df, q, limit=10) if q and len(q.strip()) >= 2 else pd.DataFrame()
    if not hits.empty:
        labels = hits.apply(_track_label, axis=1).tolist()
        disc_pick = st.selectbox("Select seed track", labels, key="disc_pick")
        seed_id = disc_pick.rsplit("(", 1)[-1].rstrip(")")
    else:
        seed_id = st.text_input("Seed track ID", key="disc_seed_manual")
    c1, c2 = st.columns(2)
    k = c1.slider("Top-K", 5, 20, 10, key="disc_k")
    pop_max = c2.slider("Max popularity", 20, 80, 60)

    st.divider()
    section("Discovery picks")
    if seed_id and st.button("Find discovery picks", type="primary"):
        recs = ctx["hybrid"].recommend_discovery(
            track_id=seed_id.strip(), k=k, popularity_max=pop_max
        )
        render_rec_cards(recs, score_col="discovery_score")


def page_analytics(ctx):
    st.header("Analytics")
    section("Release & catalog shape", "Interactive views over the full featured catalog.")
    df = ctx["df"]
    fig_year = px.histogram(
        df, x=pd.to_datetime(df["release_date"]).dt.year, nbins=20, title="Tracks by year"
    )
    st.plotly_chart(_apply_plotly(fig_year), use_container_width=True)

    st.divider()
    section("Genre & popularity")
    c1, c2 = st.columns(2)
    with c1:
        gc = df["genre"].astype(str).value_counts().reset_index()
        gc.columns = ["genre", "count"]
        fig_g = px.bar(gc, x="count", y="genre", orientation="h", title="Genre distribution")
        st.plotly_chart(_apply_plotly(fig_g), use_container_width=True)
    with c2:
        fig_p = px.histogram(df, x="popularity", nbins=40, title="Popularity distribution")
        st.plotly_chart(_apply_plotly(fig_p), use_container_width=True)

    st.divider()
    section("Streams & audio features")
    sample = df.sample(min(5000, len(df)), random_state=42)
    fig_s = px.scatter(
        sample,
        x="popularity",
        y=np.log1p(sample["stream_count"].astype(float)),
        opacity=0.4,
        title="Popularity vs log streams (sample)",
    )
    st.plotly_chart(_apply_plotly(fig_s), use_container_width=True)

    audio_cols = ["danceability", "energy", "tempo", "instrumentalness"]
    melt = df[audio_cols].melt(var_name="feature", value_name="value")
    fig_a = px.box(melt, x="feature", y="value", title="Audio feature distributions")
    st.plotly_chart(_apply_plotly(fig_a), use_container_width=True)


def page_models(ctx):
    st.header("Model Comparison")
    rep = load_eval_report()
    bias = load_bias_report()
    if rep is None:
        st.warning("Evaluation report missing. Run: `python -m src.build_models`")
        return

    selected = rep.get("selected_hybrid_weights_preset", "")
    section(
        "Evaluation summary",
        "Offline proxy metrics only — no user listening histories in this catalog.",
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Evaluation seeds", rep.get("n_seeds", "—"))
    m2.metric("Top-K", rep.get("k", "—"))
    m3.metric("Eval-selected preset", selected or "—")
    st.markdown(
        f'<span class="preset-badge">{APP_DEFAULT_HYBRID}</span> '
        "Used as the live app hybrid default.",
        unsafe_allow_html=True,
    )
    st.info(rep["limitation"])

    st.divider()
    section("Recommender comparison", "Popularity baseline vs content, audio, hybrid, discovery, and mood.")
    cmp_df = _model_comparison_display_df(rep)
    st.dataframe(cmp_df, use_container_width=True, hide_index=True)

    chart_df = cmp_df.copy()
    chart_df["Model_key"] = chart_df["Model"]
    c1, c2 = st.columns(2)
    with c1:
        fig_pop = px.bar(
            chart_df,
            x="Model",
            y="Mean popularity",
            title="Mean popularity of recommendations",
            color="Model",
        )
        st.plotly_chart(_apply_plotly(fig_pop), use_container_width=True)
    with c2:
        fig_nov = px.bar(
            chart_df,
            x="Model",
            y="Mean novelty",
            title="Mean novelty (higher → less chart-heavy)",
            color="Model",
        )
        st.plotly_chart(_apply_plotly(fig_nov), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        div_melt = chart_df.melt(
            id_vars=["Model"],
            value_vars=["Artist diversity", "Genre diversity"],
            var_name="Metric",
            value_name="Score",
        )
        fig_div = px.bar(
            div_melt,
            x="Model",
            y="Score",
            color="Metric",
            title="Diversity metrics",
            barmode="group",
        )
        st.plotly_chart(_apply_plotly(fig_div), use_container_width=True)
    with c4:
        sim_df = chart_df.dropna(subset=["Mean similarity"])
        if not sim_df.empty:
            fig_sim = px.bar(
                sim_df,
                x="Model",
                y="Mean similarity",
                title="Mean seed similarity (where defined)",
                color="Model",
            )
            st.plotly_chart(_apply_plotly(fig_sim), use_container_width=True)

    if bias and "models" in bias:
        st.divider()
        section("Popularity bias experiment", "Head-chart bias vs discovery-oriented models.")
        bdf = pd.DataFrame(bias["models"]).T.reset_index().rename(columns={"index": "model"})
        bdf["model"] = bdf["model"].str.replace("_", " ").str.title()
        fig_bias = px.scatter(
            bdf,
            x="mean_popularity",
            y="mean_novelty",
            size="catalog_coverage",
            hover_name="model",
            title="Popularity vs novelty (bubble size = catalog coverage)",
            labels={
                "mean_popularity": "Mean popularity",
                "mean_novelty": "Mean novelty",
                "catalog_coverage": "Coverage",
            },
        )
        st.plotly_chart(_apply_plotly(fig_bias), use_container_width=True)

    st.divider()
    section(
        "Hybrid weight experiment",
        "Alternative hybrid presets measured on a held-in seed sample (proxy objective).",
    )
    hw_df = _hybrid_weights_display_df(rep)
    styled = hw_df.style.apply(_highlight_hybrid_row, axis=1)
    st.dataframe(styled, use_container_width=True, hide_index=True)

    hw_chart = hw_df.melt(
        id_vars=["Preset"],
        value_vars=["Content w", "Audio w", "Popularity w", "Discovery w"],
        var_name="Component",
        value_name="Weight",
    )
    fig_w = px.bar(
        hw_chart,
        x="Preset",
        y="Weight",
        color="Component",
        title="Hybrid component weights by preset",
        barmode="stack",
        category_orders={"Preset": hw_df["Preset"].tolist()},
    )
    st.plotly_chart(_apply_plotly(fig_w), use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        fig_hw_nov = px.bar(
            hw_df,
            x="Preset",
            y="Mean novelty",
            title="Novelty by hybrid preset",
            color="Preset",
        )
        st.plotly_chart(_apply_plotly(fig_hw_nov), use_container_width=True)
    with c6:
        fig_hw_cov = px.bar(
            hw_df,
            x="Preset",
            y="Mean popularity",
            title="Mean popularity by hybrid preset",
            color="Preset",
        )
        st.plotly_chart(_apply_plotly(fig_hw_cov), use_container_width=True)

    st.divider()
    section("Notes")
    st.markdown(
        f"""
        - **Eval-selected preset:** `{selected}` (from `{rep.get('selection_rule', 'documented proxy rule')}`).
        - **App default:** `{APP_DEFAULT_HYBRID}` — powers the Hybrid engine in Song Recommender.
        - Precision@K / Recall@K are **not** reported because interaction data is unavailable.
        """
    )

    with st.expander("Technical details (raw evaluation JSON)"):
        st.json(rep)
        if bias:
            st.markdown("**Popularity bias experiment (raw)**")
            st.json(bias)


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
