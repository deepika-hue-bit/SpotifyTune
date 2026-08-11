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
    .stat-card {
        background: linear-gradient(145deg, #1a1a1a, #141414);
        border: 1px solid #2d2d2d; border-radius: 14px;
        padding: 16px 18px; min-height: 88px;
    }
    .stat-card .stat-label { color: #b3b3b3; font-size: 0.85rem; margin-bottom: 4px; }
    .stat-card .stat-value { color: #fff; font-size: 1.35rem; font-weight: 700; }
    .music-card {
        background: linear-gradient(135deg, #1db95433, #1a1a1a);
        border: 1px solid #1db95455; border-radius: 16px;
        padding: 18px 20px; margin: 12px 0 16px 0;
    }
    .music-card .title { font-size: 1.25rem; font-weight: 700; color: #fff; }
    .music-card .meta { color: #ccc; margin-top: 6px; }
    .step-card {
        background: #1a1a1a; border: 1px solid #333; border-radius: 12px;
        padding: 16px; height: 100%;
    }
    .step-num { color: #1ed760; font-weight: 800; font-size: 1.1rem; }
    .rec-card {
        background: #1a1a1a; border-radius: 12px; padding: 14px 16px;
        margin-bottom: 10px; border: 1px solid #2d2d2d;
        word-wrap: break-word; overflow-wrap: anywhere;
    }
    .rec-card .rec-title { font-size: 1.05rem; font-weight: 700; color: #fff; }
    .rec-card .rec-artist { color: #ccc; margin-bottom: 8px; }
    .rec-card .pill {
        display: inline-block; background: #2a2a2a; border-radius: 999px;
        padding: 2px 10px; margin: 2px 4px 2px 0; font-size: 0.8rem; color: #ddd;
    }
    .why-box {
        margin-top: 10px; padding: 10px 12px; background: #121212;
        border-left: 3px solid #1ed760; border-radius: 6px; font-size: 0.9rem; color: #ccc;
    }
    .underrated { border-color: #1ed760 !important; box-shadow: 0 0 0 1px #1ed76044; }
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
DISCOVERY_MODEL_KEY = "discovery"
NA = "N/A"

MOOD_UI = [
    ("happy", "😊 Happy"),
    ("chill", "🌙 Chill"),
    ("energetic", "⚡ Energetic"),
    ("sad", "💧 Sad"),
    ("focus", "🎯 Focus"),
    ("workout", "💪 Workout"),
    ("party", "🎉 Party"),
    ("calm", "🍃 Calm"),
]

ENGINE_LABELS = {
    "Hybrid": "Best mix (recommended)",
    "Content": "Similar artists & style",
    "Audio": "Similar sound & feel",
}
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


def stat_card(label: str, value: str, icon: str = "") -> None:
    st.markdown(
        f"""<div class="stat-card">
        <div class="stat-label">{icon} {label}</div>
        <div class="stat-value">{value}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def _similarity_pct(score) -> float:
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return 0.0
    return float(np.clip(float(score) * 100.0, 0.0, 100.0))


def render_seed_card(row: pd.Series) -> None:
    st.markdown(
        f"""<div class="music-card">
        <div class="title">🎵 {row.get('track_name','')}</div>
        <div class="meta">{row.get('artist_name','')} · {row.get('genre','')} · {row.get('country','')}</div>
        </div>""",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Popularity",
        int(row.get("popularity", 0)),
        help="How widely listened-to this song is (0–100).",
    )
    c2.metric(
        "Energy",
        f"{float(row.get('energy', 0)) * 100:.0f}%",
        help="How intense/upbeat the track feels.",
    )
    c3.metric(
        "Danceability",
        f"{float(row.get('danceability', 0)) * 100:.0f}%",
        help="How easy it is to dance to.",
    )
    st.caption(
        f"Music style snapshot · Tempo {float(row.get('tempo', 0)):.0f} BPM · "
        f"Loudness {float(row.get('loudness', 0)):.0f} dB"
    )


def render_rec_cards(
    recs: pd.DataFrame,
    score_col: str = "similarity",
    *,
    highlight_low_popularity: bool = False,
    pop_threshold: int = 55,
) -> None:
    if recs is None or recs.empty:
        st.info("👋 No songs matched yet. Try another search or loosen your filters.")
        return
    for _, row in recs.iterrows():
        score = row.get(score_col) or row.get("hybrid_score") or row.get("discovery_score")
        sim_pct = _similarity_pct(score)
        pop = int(row.get("popularity", 0))
        extra = " underrated" if highlight_low_popularity and pop <= pop_threshold else ""
        why = row.get("why", "")
        why_html = (
            f'<div class="why-box"><strong>Why this song?</strong><br/>{why}</div>' if why else ""
        )
        st.markdown(
            f"""<div class="rec-card{extra}">
            <div class="rec-title">{row.get('track_name','')}</div>
            <div class="rec-artist">{row.get('artist_name','')}</div>
            <span class="pill">{row.get('genre','')}</span>
            <span class="pill">Popularity {pop}</span>
            <span class="pill">Match {sim_pct:.0f}%</span>
            {why_html}
            </div>""",
            unsafe_allow_html=True,
        )
        st.caption("How similar? (match strength)")
        st.progress(sim_pct / 100.0)
        st.caption("Popularity — how well-known the song is")
        st.progress(min(pop / 100.0, 1.0))


@st.cache_data(show_spinner="Finding songs for your mood…", ttl=600)
def _cached_mood_recommend(
    mood: str,
    energy: float,
    danceability: float,
    tempo: float,
    instrumentalness: float,
    genre: str | None,
    country: str | None,
    explicit: int | None,
    k: int,
    popularity_preference: str | None,
    year_min: int | None,
) -> pd.DataFrame:
    """UI cache only — same MoodRecommender.recommend() call."""
    m = get_mood()
    return m.recommend(
        mood=mood,
        energy=energy,
        danceability=danceability,
        tempo=tempo,
        instrumentalness=instrumentalness,
        genre=genre,
        country=country,
        explicit=explicit,
        k=k,
        popularity_preference=popularity_preference,
        year_min=year_min,
    )


def _fmt_pct(x: float | None, decimals: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return NA
    return f"{100.0 * float(x):.{decimals}f}%"


def _fmt_num(x: float | None, decimals: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return NA
    return f"{float(x):.{decimals}f}"


def _model_comparison_numeric(rep: dict) -> pd.DataFrame:
    """Numeric metrics for charts (unchanged source values)."""
    rows = []
    for name, m in rep.get("model_comparison", {}).items():
        rows.append(
            {
                "model_key": name,
                "Model": name.replace("_", " ").title(),
                "mean_popularity": m.get("mean_popularity"),
                "mean_novelty": m.get("mean_novelty"),
                "artist_diversity": m.get("artist_diversity"),
                "genre_diversity": m.get("genre_diversity"),
                "mean_similarity": m.get("mean_similarity"),
                "genre_match_rate": m.get("genre_match_rate"),
                "catalog_coverage": m.get("catalog_coverage"),
                "unique_recommended_tracks": m.get("unique_recommended_tracks"),
            }
        )
    return pd.DataFrame(rows)


def _model_comparison_display_df(rep: dict) -> pd.DataFrame:
    num = _model_comparison_numeric(rep)
    display = pd.DataFrame(
        {
            "Approach": num["Model"],
            "How well-known (avg)": num["mean_popularity"].apply(lambda v: _fmt_num(v, 2)),
            "How new/unusual": num["mean_novelty"].apply(lambda v: _fmt_pct(v, 2)),
            "Variety of artists": num["artist_diversity"].apply(lambda v: _fmt_pct(v, 2)),
            "Variety of genres": num["genre_diversity"].apply(lambda v: _fmt_pct(v, 2)),
            "Match to seed song": num["mean_similarity"].apply(lambda v: _fmt_num(v, 2)),
            "Same genre as seed": num["genre_match_rate"].apply(lambda v: _fmt_pct(v, 2)),
            "Library explored": num["catalog_coverage"].apply(lambda v: _fmt_pct(v, 2)),
            "Different songs suggested": num["unique_recommended_tracks"].apply(
                lambda v: NA if v is None or (isinstance(v, float) and np.isnan(v)) else str(int(v))
            ),
            "_model_key": num["model_key"],
        }
    )
    return display


def _discovery_insight_text(rep: dict) -> str:
    mc = rep.get("model_comparison", {})
    if DISCOVERY_MODEL_KEY not in mc or "popularity" not in mc:
        return ""
    d = mc[DISCOVERY_MODEL_KEY]
    p = mc["popularity"]
    d_pop = d.get("mean_popularity")
    p_pop = p.get("mean_popularity")
    d_nov = d.get("mean_novelty")
    p_nov = p.get("mean_novelty")
    d_sim = d.get("mean_similarity")
    if d_pop is None or p_pop is None or d_nov is None or p_nov is None:
        return ""
    return (
        f"**Discovery** picks less-famous songs on average (**{_fmt_num(d_pop)}** popularity vs "
        f"**{_fmt_num(p_pop)}** for “most popular charts” mode) while feeling **more unusual/new "
        f"({_fmt_pct(d_nov)} vs {_fmt_pct(p_nov)})**. Match to your seed stays **{_fmt_num(d_sim)}** "
        f"on our offline check — useful for finding hidden gems, not chart repeats."
    )


def _hybrid_weights_display_df(rep: dict) -> pd.DataFrame:
    exp = rep.get("hybrid_weight_experiment", {})
    rows = []
    for preset, m in exp.items():
        w = m.get("weights", {})
        rows.append(
            {
                "Preset": preset,
                "Content": _fmt_num(w.get("content"), 2),
                "Audio": _fmt_num(w.get("audio"), 2),
                "Popularity": _fmt_num(w.get("popularity"), 2),
                "Discovery": _fmt_num(w.get("discovery"), 2),
                "Pop. (recs)": _fmt_num(m.get("mean_popularity"), 2),
                "Novelty": _fmt_pct(m.get("mean_novelty"), 2),
                "Artist div.": _fmt_pct(m.get("artist_diversity"), 2),
                "Genre div.": _fmt_pct(m.get("genre_diversity"), 2),
                "Similarity": _fmt_num(m.get("mean_similarity"), 2),
                "Coverage": _fmt_pct(m.get("catalog_coverage"), 2),
            }
        )
    df = pd.DataFrame(rows)
    selected = rep.get("selected_hybrid_weights_preset", "")
    df["Notes"] = df["Preset"].apply(
        lambda p: "★ Eval + app default"
        if p == APP_DEFAULT_HYBRID and p == selected
        else ("★ App default" if p == APP_DEFAULT_HYBRID else ("Eval selected" if p == selected else ""))
    )
    return df


def _highlight_discovery_model(row: pd.Series) -> list[str]:
    if row.get("_model_key") == DISCOVERY_MODEL_KEY:
        return ["background-color: #1a3d2e; color: #eafff3"] * len(row)
    return [""] * len(row)


def _highlight_hybrid_row(row: pd.Series) -> list[str]:
    if row.get("Preset") == APP_DEFAULT_HYBRID:
        return ["background-color: #1a3d2e; color: #eafff3"] * len(row)
    return [""] * len(row)


def _comparison_charts(num_df: pd.DataFrame) -> tuple:
    """Two compact charts from numeric evaluation metrics (no data changes)."""
    plot_df = num_df[num_df["model_key"] != "mood_coldstart"].copy()
    plot_df["Novelty %"] = plot_df["mean_novelty"].astype(float) * 100.0

    colors = [
        "#1ed760" if k == DISCOVERY_MODEL_KEY else "#535353"
        for k in plot_df["model_key"]
    ]
    fig_bias = px.bar(
        plot_df,
        x="Model",
        y="mean_popularity",
        title="How famous are the recommended songs?",
        text=plot_df["mean_popularity"].apply(lambda v: _fmt_num(v, 2)),
    )
    fig_bias.update_traces(marker_color=colors, textposition="outside")
    fig_bias.update_layout(showlegend=False, xaxis_tickangle=-25)

    fig_nov = px.bar(
        plot_df,
        x="Model",
        y="Novelty %",
        title="How new or unusual do recommendations feel?",
        text=plot_df["Novelty %"].apply(lambda v: f"{v:.2f}%"),
    )
    fig_nov.update_traces(marker_color=colors, textposition="outside")
    fig_nov.update_layout(showlegend=False, xaxis_tickangle=-25)
    return _apply_plotly(fig_bias), _apply_plotly(fig_nov)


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


def page_home(ctx):
    st.title("🎧 SpotifyTune")
    st.markdown("### Discover music beyond the popularity charts.")
    s = ctx["stats"]
    section("What's in this library?", "Quick snapshot of the songs you can explore.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card("Tracks", f"{s['n_tracks']:,}", "🎵")
    with c2:
        stat_card("Artists", f"{s['n_artists']:,}", "🎤")
    with c3:
        stat_card("Genres", str(s["n_genres"]), "🎸")
    with c4:
        stat_card("Years", f"{s['date_min']} – {s['date_max']}", "📅")

    section("How SpotifyTune works", "Three simple steps — no data science background needed.")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            """<div class="step-card"><div class="step-num">1 · Choose</div>
            Pick a song you like, a mood, or discovery mode.</div>""",
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """<div class="step-card"><div class="step-num">2 · Discover</div>
            We suggest similar tracks from the catalog — including hidden gems.</div>""",
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """<div class="step-card"><div class="step-num">3 · Understand</div>
            Every pick includes a plain-English “Why this song?” explanation.</div>""",
            unsafe_allow_html=True,
        )

    st.info("👈 Use the sidebar to open **Song Recommender** (start here), **Mood Discovery**, or **Discovery Mode**.")
    with st.expander("For technical users"):
        st.caption(f"Catalog file: `{s['raw_csv']}` · Hybrid preset: `{s.get('hybrid_preset', APP_DEFAULT_HYBRID)}`")
        st.caption("No personal listening history is used — recommendations come from song metadata and audio features.")


def _track_label(row: pd.Series) -> str:
    return f"{row['track_name']} — {row['artist_name']} ({row['track_id']})"


def page_song(ctx):
    st.header("🎵 Song Recommender")
    st.caption("Pick a song you enjoy — we'll suggest others that match its style and sound.")
    df = ctx["df"]
    hybrid = ctx["hybrid"]

    q = st.text_input(
        "🔍 Search for a song or artist",
        placeholder="Start typing a title or artist name…",
        help="Type at least 2 characters to search the catalog.",
    )
    hits = search_tracks(df, q, limit=20) if q and len(q.strip()) >= 2 else pd.DataFrame()
    seed_id = ""
    if not hits.empty:
        labels = hits.apply(_track_label, axis=1).tolist()
        pick = st.selectbox("Select your song", labels)
        seed_id = pick.rsplit("(", 1)[-1].rstrip(")")
    elif q and len(q.strip()) >= 2:
        st.warning("No matches — try a different spelling or a shorter search.")

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        engine = st.selectbox(
            "Recommendation style",
            list(ENGINE_LABELS.keys()),
            format_func=lambda x: ENGINE_LABELS[x],
            help="Hybrid blends sound + info about the artist; Audio focuses on how it sounds.",
        )
    with c2:
        k = st.slider(
            "How many suggestions?",
            5,
            25,
            10,
            help="Top-K — number of songs to show.",
        )
    with c3:
        st.metric("Suggestions", k)

    if not seed_id:
        st.info("👆 Search and select a song above to see recommendations.")
        return

    try:
        seed = df[df["track_id"].astype(str) == seed_id.strip()].iloc[0]
    except IndexError:
        st.error("We couldn't find that song ID — please pick another track from search.")
        return

    section("Your song")
    render_seed_card(seed)

    section("Songs you might like")
    if engine == "Hybrid":
        recs = hybrid.recommend(track_id=seed_id.strip(), k=k)
        score_col = "hybrid_score"
    elif engine == "Content":
        recs = ctx["content"].recommend(track_id=seed_id.strip(), k=k)
        score_col = "similarity"
    else:
        recs = ctx["audio"].recommend(track_id=seed_id.strip(), k=k)
        score_col = "similarity"
    render_rec_cards(recs, score_col=score_col)


def page_mood(ctx):
    st.header("🌈 Mood Discovery")
    st.caption("Choose a vibe — we'll match songs by how they *sound*, not by official mood labels.")

    if "mood_pick" not in st.session_state:
        st.session_state.mood_pick = "chill"

    section("Pick a mood", "Tap a button — emoji moods are guesses based on energy, tempo, and feel.")
    cols = st.columns(4)
    for i, (key, label) in enumerate(MOOD_UI):
        if cols[i % 4].button(label, key=f"mood_btn_{key}", use_container_width=True):
            st.session_state.mood_pick = key

    mood = st.session_state.mood_pick
    st.success(f"Current mood: **{dict(MOOD_UI).get(mood, mood.title())}**")

    df = ctx["df"]
    genres = sorted(df["genre"].astype(str).unique())
    countries = sorted(df["country"].astype(str).unique())

    section("Fine-tune (optional)", "Adjust sliders if you want more control.")
    energy = st.slider(
        "Energy — how intense/upbeat",
        0.0,
        1.0,
        0.5,
        help="Low = calm · High = pumped up.",
    )
    dance = st.slider(
        "Danceability — how dance-friendly",
        0.0,
        1.0,
        0.5,
        help="Low = slow/groovy · High = easy to dance to.",
    )
    tempo = st.slider(
        "Tempo — speed (BPM)",
        60,
        200,
        120,
        help="Beats per minute — higher feels faster.",
    )
    genre = country = "—"
    explicit = "Any"
    instr = 0.3
    k = 10
    with st.expander("More filters (optional)"):
        g1, g2 = st.columns(2)
        genre = g1.selectbox("Genre", ["—"] + genres)
        country = g2.selectbox("Country", ["—"] + countries)
        explicit = st.selectbox("Explicit lyrics", ["Any", "Non-explicit", "Explicit"])
        instr = st.slider("Instrumental (less vocals)", 0.0, 0.8, 0.3)
        k = st.slider("How many songs?", 5, 20, 10, key="mood_k")
        nl = st.text_area("Describe in words (optional assistant)", key="mood_nl", placeholder="e.g. chill songs, not too popular")
        if st.button("Apply to mood & sliders", key="apply_nl") and nl:
            prefs = parse_preferences(nl, use_llm=False)
            st.session_state["mood_prefs"] = prefs
            if prefs.get("mood"):
                st.session_state.mood_pick = prefs["mood"]
            st.rerun()

    prefs = st.session_state.get("mood_prefs", {})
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

    exp = None
    if explicit == "Non-explicit":
        exp = 0
    elif explicit == "Explicit":
        exp = 1

    section("Your playlist", "Updates when you change mood or sliders.")
    recs = _cached_mood_recommend(
        mood,
        energy,
        dance,
        float(tempo),
        instr,
        None if genre == "—" else genre,
        None if country == "—" else country,
        exp,
        k,
        prefs.get("popularity_preference"),
        prefs.get("year_min"),
    )
    render_rec_cards(recs, score_col="similarity")


def page_discovery(ctx):
    st.header("💎 Discovery Mode")
    st.markdown(
        "Find songs that **match your taste** but **aren't already everywhere** — "
        "great for hidden gems instead of chart hits."
    )
    df = ctx["df"]
    q = st.text_input("🔍 Start from a song you like", key="disc_q", placeholder="Search title or artist…")
    hits = search_tracks(df, q, limit=10) if q and len(q.strip()) >= 2 else pd.DataFrame()
    seed_id = ""
    if not hits.empty:
        labels = hits.apply(_track_label, axis=1).tolist()
        disc_pick = st.selectbox("Select seed song", labels, key="disc_pick")
        seed_id = disc_pick.rsplit("(", 1)[-1].rstrip(")")
    elif q and len(q.strip()) >= 2:
        st.warning("No songs found — try another search.")

    c1, c2 = st.columns(2)
    k = c1.slider("How many discoveries?", 5, 20, 10, key="disc_k")
    pop_max = c2.slider(
        "Max popularity (lower = more hidden)",
        20,
        80,
        60,
        help="Caps how famous suggestions can be. Lower values favor under-the-radar tracks.",
    )

    if not seed_id:
        st.info("Choose a seed song to compare **Popularity** vs **Discovery** picks.")
        return

    try:
        seed = df[df["track_id"].astype(str) == seed_id.strip()].iloc[0]
    except IndexError:
        st.error("Invalid song — please select from search results.")
        return

    render_seed_card(seed)
    recs = ctx["hybrid"].recommend_discovery(
        track_id=seed_id.strip(), k=k, popularity_max=pop_max
    )

    if recs.empty:
        st.warning("No discovery picks with these settings — try raising max popularity.")
        return

    avg_pop = float(recs["popularity"].mean())
    seed_pop = float(seed["popularity"])
    c1, c2 = st.columns(2)
    c1.metric("Your song's popularity", int(seed_pop), help="How well-known your seed track is.")
    c2.metric("Avg. discovery pick popularity", int(round(avg_pop)), help="Lower usually means less chart-heavy.")

    st.info(
        "ℹ️ **Discovery score** blends similarity to your song with a boost for less-famous tracks — "
        "higher means a stronger hidden-gem pick (still musically related)."
    )

    section("Underrated recommendations", "Green border = popularity at or below your cap.")
    render_rec_cards(
        recs,
        score_col="discovery_score",
        highlight_low_popularity=True,
        pop_threshold=pop_max,
    )


def page_analytics(ctx):
    st.header("📊 Explore the library")
    st.caption("Simple charts about the song collection — no stats homework required.")
    df = ctx["df"]

    section("How has music changed over the years?")
    years = pd.to_datetime(df["release_date"]).dt.year
    fig_year = px.histogram(df, x=years, nbins=20, title="Songs by release year")
    st.plotly_chart(_apply_plotly(fig_year), use_container_width=True)
    top_year = int(years.value_counts().idxmax())
    st.caption(f"💡 Most songs in the catalog were released around **{top_year}**.")

    c1, c2 = st.columns(2)
    with c1:
        section("Which genres are most common?")
        gc = df["genre"].astype(str).value_counts().reset_index()
        gc.columns = ["genre", "count"]
        fig_g = px.bar(gc, x="count", y="genre", orientation="h")
        st.plotly_chart(_apply_plotly(fig_g), use_container_width=True)
        st.caption(f"💡 **{gc.iloc[0]['genre']}** appears most often — genres are fairly balanced overall.")
    with c2:
        section("How popular are the songs?")
        fig_p = px.histogram(df, x="popularity", nbins=40)
        st.plotly_chart(_apply_plotly(fig_p), use_container_width=True)
        st.caption(
            f"💡 Typical popularity is around **{int(df['popularity'].median())}/100** — "
            "many tracks aren't chart-toppers."
        )

    with st.expander("For technical users — extra charts"):
        sample = df.sample(min(5000, len(df)), random_state=42)
        fig_s = px.scatter(
            sample,
            x="popularity",
            y=np.log1p(sample["stream_count"].astype(float)),
            opacity=0.35,
            title="Popularity vs streams (sample)",
        )
        st.plotly_chart(_apply_plotly(fig_s), use_container_width=True)


def page_models(ctx):
    st.header("📈 Which approach finds better music?")
    st.caption("Compare recommendation styles using simple scores — not personal Spotify history.")
    rep = load_eval_report()
    bias = load_bias_report()
    if rep is None:
        st.warning("Comparison data isn't loaded yet. An admin can run: `python -m src.build_models`")
        return

    st.info(rep["limitation"])

    insight = _discovery_insight_text(rep)
    if insight:
        st.success("✨ " + insight)

    section("Side-by-side scores", "Higher ‘new/unusual’ often means less repeating famous hits.")
    cmp_show = _model_comparison_display_df(rep)
    style_cols = [c for c in cmp_show.columns if c != "_model_key"]
    styled_cmp = (
        cmp_show[style_cols + ["_model_key"]]
        .style.apply(_highlight_discovery_model, axis=1)
        .hide(axis="columns", subset=["_model_key"])
    )
    st.dataframe(styled_cmp, use_container_width=True, hide_index=True)

    section("Visual comparison", "Green bars highlight the **Discovery** approach.")
    num_df = _model_comparison_numeric(rep)
    fig_pop, fig_nov = _comparison_charts(num_df)
    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(fig_pop, use_container_width=True)
        st.caption("Lower = less focused on already-famous songs.")
    with g2:
        st.plotly_chart(fig_nov, use_container_width=True)
        st.caption("Higher = picks feel more fresh/unusual vs chart-only mode.")

    section("Hybrid tuning presets", "How much each ingredient is weighted (for curious users).")
    st.caption(
        f"⭐ **{APP_DEFAULT_HYBRID}** is what the app uses today — balances discovery with similarity."
    )
    hw_df = _hybrid_weights_display_df(rep)
    st.dataframe(
        hw_df.style.apply(_highlight_hybrid_row, axis=1),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("For technical users — raw evaluation JSON"):
        st.json(rep)
        if bias:
            st.markdown("**Popularity bias experiment (raw)**")
            st.json(bias)


def main():
    ctx = _bootstrap()
    st.sidebar.title("🎧 SpotifyTune")
    st.sidebar.caption("Music discovery beyond the charts")
    page = st.sidebar.radio(
        "Where to go",
        [
            "🏠 Home",
            "🎵 Song Recommender",
            "🌈 Mood Discovery",
            "💎 Discovery Mode",
            "📊 Analytics",
            "📈 Model Comparison",
        ],
    )
    page_key = page.split(" ", 1)[-1] if " " in page else page
    if ctx is None:
        missing = missing_artifact_paths()
        st.error(
            "We're still setting up the music library on this server. "
            "Please try again later or ask the maintainer to build model files."
        )
        if missing:
            st.caption("Missing: " + ", ".join(missing))
        with st.expander("For technical users"):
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
    pages[page_key](ctx)


if __name__ == "__main__":
    main()
