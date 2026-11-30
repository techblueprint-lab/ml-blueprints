# Movie Recommendation Engine (TF-IDF + Cosine Similarity + Quality Blending)

How does Netflix or IMDb suggest *"More Like This"* in milliseconds across thousands of movies?

This project builds a **Content-Based Movie Recommender** on **3,201 real movies** (`data/movies.json`) using **TF-IDF + Cosine Similarity**, plus **IMDb Weighted Rating** blending so obscure 1-vote movies don't hijack your top results.

## What You'll Learn

1. **Build a Feature Soup:** Combine `Genre`, `Director`, `Creative Type`, `Source`, and `MPAA Rating` into a single weighted text profile per movie.
2. **Cosine Similarity (`0% → 100%`):** Measures the *angle* between two movie vectors — great for matching style regardless of text length.
3. **Blend Similarity + Quality (`70% / 30%`):** Pure similarity alone can recommend a `3.2/10` movie just because it shares a genre and studio. Blending in IMDb's Bayesian Weighted Rating surfaces movies people actually love.

## Quick Start

```bash
git clone https://github.com/techblueprint-lab/ml-blueprints.git
cd ml-blueprints/day-011-movie-recommender-cosine-similarity
pip install -r requirements.txt
python main.py
```

---

💻 Follow **`@techblueprint-lab`** for daily practical ML, Arduino & Raspberry Pi builds.
