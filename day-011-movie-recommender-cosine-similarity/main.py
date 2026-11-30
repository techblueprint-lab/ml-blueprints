"""
Content-Based Movie Recommender with TF-IDF + Cosine Similarity + IMDb Weighted Rating
TechBlueprint (@techblueprint-lab)

Dataset: 3,201 real movies (data/movies.json).
Key lessons:
  1. Cosine Similarity measures the angle between two movie feature vectors (0 to 1),
     not raw word count — so long descriptions don't bias the match.
  2. Pure similarity alone can recommend obscure low-rated movies. Blending
     Cosine Similarity (70%) + IMDb Weighted Rating (30%) gives recommendations
     people actually want to watch!
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "movies.json"
METRICS_PATH = BASE_DIR / "metrics.json"


def clean_token(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return str(val).strip().replace(" ", "_").lower()


def build_feature_soup(row: pd.Series) -> str:
    director = clean_token(row.get("Director"))
    genre = clean_token(row.get("Major Genre"))
    creative = clean_token(row.get("Creative Type"))
    source = clean_token(row.get("Source"))
    mpaa = clean_token(row.get("MPAA Rating"))
    dist = clean_token(row.get("Distributor"))
    # Weight director & genre slightly higher so style matches strongly
    parts = [genre, genre, director, director, creative, source, mpaa, dist]
    return " ".join(p for p in parts if p)


def main():
    raw = json.loads(DATA_PATH.read_text())
    df = pd.DataFrame(raw)
    df = df.dropna(subset=["Title"]).drop_duplicates(subset=["Title"]).reset_index(drop=True)

    df["IMDB Rating"] = pd.to_numeric(df["IMDB Rating"], errors="coerce")
    df["IMDB Votes"] = pd.to_numeric(df["IMDB Votes"], errors="coerce").fillna(0)
    C = float(df["IMDB Rating"].mean())
    m = float(df["IMDB Votes"].quantile(0.60))

    def weighted_rating(row):
        r = row["IMDB Rating"]
        v = row["IMDB Votes"]
        if pd.isna(r) or v <= 0:
            return C
        return (v / (v + m)) * r + (m / (v + m)) * C

    df["weighted_rating"] = df.apply(weighted_rating, axis=1)
    df["quality_norm"] = (df["weighted_rating"] - df["weighted_rating"].min()) / (
        df["weighted_rating"].max() - df["weighted_rating"].min()
    )
    df["soup"] = df.apply(build_feature_soup, axis=1)

    tfidf = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    tfidf_matrix = tfidf.fit_transform(df["soup"])
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    print(f"Indexed {len(df)} real movies | Vocabulary = {len(tfidf.get_feature_names_out())} feature tokens")

    def recommend(title: str, top_n: int = 5):
        matches = df.index[df["Title"] == title].tolist()
        if not matches:
            raise ValueError(f"Title not found: {title}")
        idx = matches[0]
        sims = sim_matrix[idx]
        # Blend 70% Cosine Similarity + 30% IMDb Quality Score
        blended = 0.70 * sims + 0.30 * df["quality_norm"].values
        order = np.argsort(blended)[::-1]
        recs = []
        for i in order:
            if i == idx:
                continue
            recs.append({
                "title": str(df.iloc[i]["Title"]),
                "genre": str(df.iloc[i]["Major Genre"] or "N/A"),
                "director": str(df.iloc[i]["Director"] or "Unknown"),
                "imdb": round(float(df.iloc[i]["IMDB Rating"]) if not pd.isna(df.iloc[i]["IMDB Rating"]) else C, 1),
                "similarity": round(float(sims[i]) * 100, 1),
                "score": round(float(blended[i]) * 100, 1),
            })
            if len(recs) >= top_n:
                break
        return recs

    demo_movies = ["The Dark Knight", "Toy Story"]
    demos = {}
    for title in demo_movies:
        recs = recommend(title, top_n=4)
        demos[title] = recs
        print(f"\nTop 4 Recommendations for '{title}':")
        for r in recs:
            print(
                f"  - {r['title']:28s} | {r['genre']:16s} | Sim={r['similarity']:5.1f}% "
                f"| IMDb={r['imdb']:.1f} | Score={r['score']:5.1f}%"
            )

    METRICS_PATH.write_text(
        json.dumps(
            {
                "n_movies": int(len(df)),
                "n_tokens": int(len(tfidf.get_feature_names_out())),
                "demos": demos,
            },
            indent=2,
        )
    )
    print(f"\nSaved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
