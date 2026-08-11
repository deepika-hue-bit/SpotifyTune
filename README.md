# 🎵 SpotifyTune — Explainable Hybrid Music Recommendation & Discovery System

> **Discover music beyond the popularity charts.**

SpotifyTune is an end-to-end **Data Science and Machine Learning recommendation system** designed to recommend relevant music while also encouraging **novelty, diversity, and discovery**.

Instead of relying only on popularity, SpotifyTune combines **content similarity, audio characteristics, popularity awareness, discovery scoring, and diversity-aware ranking** to generate more varied recommendations.

---

## 🚀 Project Overview

Modern music recommendation systems can repeatedly recommend already-popular songs, creating a **popularity bias** that makes it harder for users to discover less-known music.

SpotifyTune investigates whether a recommendation system can provide relevant recommendations while reducing this popularity bias.

The system provides multiple recommendation strategies:

- 🎯 Popularity-based recommendations
- 📝 Content-based recommendations
- 🎧 Audio-feature recommendations
- 🔀 Hybrid recommendations
- 🔎 Discovery recommendations
- 🎭 Mood-based recommendations
- 🌱 Cold-start recommendations
- 🎨 Diversity-aware recommendations
- 💡 Explainable recommendations

---

## 🎯 Research Question

> **Can a hybrid, explainable and popularity-aware music recommendation system improve music discovery, novelty, and catalog coverage compared with conventional popularity-based and content-based approaches?**

---

## ✨ Key Features

### 🎵 Song Recommendations

Select a song and receive similar tracks based on:

- Music metadata
- Genre
- Artist information
- Audio characteristics
- Popularity
- Discovery potential

Each recommendation includes a simple explanation of **why the song was recommended**.

---

### 🎭 Mood Discovery

Discover music based on inferred audio-feature profiles for moods such as:

- 😊 Happy
- 😌 Chill
- ⚡ Energetic
- 😢 Sad
- 🎯 Focus
- 🏋️ Workout
- 🎉 Party
- 🌙 Calm

Users can also control:

- Energy
- Danceability
- Tempo
- Instrumentalness
- Genre
- Country
- Popularity preference

> Mood categories are **inferred from audio features** and are not ground-truth labels in the dataset.

---

### 🔎 Discovery Mode

SpotifyTune attempts to find songs that are:

- Relevant to the selected music
- Less popular
- Musically compatible
- More novel
- More diverse

The goal is:

**Similarity + Relevance + Novelty**

rather than simply:

**Popularity = Recommendation**

---

### 💡 Explainable Recommendations

SpotifyTune provides a simple explanation for recommendations.

For example:

> "Recommended because it has similar energy and danceability while being less popular."

Explanations are generated from actual feature comparisons and recommendation scores.

---

## 🧠 Recommendation Architecture

SpotifyTune uses several complementary approaches.

### 1. Popularity Baseline

Ranks tracks primarily using popularity/stream-related information.

This acts as the baseline for measuring popularity bias.

---

### 2. Content-Based Filtering

Uses textual and metadata information.

**Techniques:**

- TF-IDF
- Cosine similarity
- Nearest-neighbor search

---

### 3. Audio-Based Recommendation

Uses available audio characteristics such as:

- Danceability
- Energy
- Loudness
- Tempo
- Instrumentalness
- Duration
- Key
- Mode

Features are scaled before similarity search.

**Main technique:**

`NearestNeighbors`

---

### 4. Hybrid Recommendation

Combines multiple signals:

- Content similarity
- Audio similarity
- Popularity
- Discovery score

The system uses configurable weights.

The evaluation-selected configuration is:

**`discovery_heavy`**

---

### 5. Discovery Recommendation

Prioritizes recommendations that balance:

- Similarity
- Novelty
- Lower popularity
- Diversity

This is the main component used to investigate popularity bias.

---

### 6. Diversity-Aware Ranking

The system controls repetition by considering:

- Artist repetition
- Similarity between recommendations
- Recommendation diversity

This helps prevent the Top-K list from being dominated by very similar tracks or the same artist.

---

## 📊 Evaluation

Because the dataset does **not contain user listening histories or interaction data**, conventional recommendation metrics such as true Precision@K and Recall@K cannot be legitimately calculated.

Therefore, SpotifyTune uses offline proxy metrics including:

- Mean popularity
- Novelty
- Artist diversity
- Genre diversity
- Genre match rate
- Mean similarity
- Catalog coverage
- Popularity bias

### Evaluation Setup

- Evaluation seeds: **30**
- Top-K: **10**

### Results

| Model | Mean Popularity ↓ | Mean Novelty ↑ | Artist Diversity |
|---|---:|---:|---:|
| Popularity | **100.0** | 0.00 | 1.00 |
| Content | 47.6 | 0.52 | 0.98 |
| Audio | 46.9 | 0.53 | 1.00 |
| Hybrid | 53.6 | 0.46 | 1.00 |
| **Discovery** | **36.6** | **0.63** | **1.00** |
| Mood | 47.8 | 0.52 | 1.00 |

### Key Finding

The popularity baseline strongly favors highly popular tracks.

The Discovery approach produces:

- **Lower average popularity**
- **Higher novelty**
- **High artist diversity**

This suggests that the discovery-oriented approach can explore less-popular parts of the catalog while maintaining recommendation diversity.

> These results are offline proxy results and should not be interpreted as user-level recommendation accuracy.

---

## 🏗️ Project Architecture

```text
SpotifyTune/
│
├── data/
│   └── spotify_2015_2025_85k.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_recommendation_models.ipynb
│   └── 05_model_evaluation.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── popularity_baseline.py
│   ├── content_recommender.py
│   ├── audio_recommender.py
│   ├── hybrid_recommender.py
│   ├── discovery.py
│   ├── diversity.py
│   ├── mood_recommender.py
│   ├── evaluation.py
│   ├── build_models.py
│   ├── assistant.py
│   ├── services.py
│   └── utils.py
│
├── models/
├── artifacts/
├── reports/
│   └── results/
│
├── tests/
│   └── test_recommenders.py
│
├── app.py
├── requirements.txt
└── .gitignore
