"""
Customer Segmentation with Unsupervised K-Means Clustering + Elbow Method
TechBlueprint (@techblueprint-lab)

Dataset: Real Mall Customers dataset (200 shoppers, zero labels).
Key lessons:
  1. Always scale features with StandardScaler before distance-based clustering.
  2. Use the Elbow Method (WCSS / Inertia) + Silhouette Score to pick K objectively.
  3. Turn raw cluster IDs into clear, actionable customer profiles.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "Mall_Customers.csv"
METRICS_PATH = BASE_DIR / "metrics.json"


def label_cluster(income_mean: float, spending_mean: float) -> dict:
    """Map centroid coordinates to a plain-English customer profile."""
    if income_mean >= 70 and spending_mean >= 65:
        return {"name": "VIP High-Spenders", "tag": "VIP", "color": "#10B981"}
    if income_mean >= 70 and spending_mean <= 35:
        return {"name": "Careful Wealthy", "tag": "Careful", "color": "#6366F1"}
    if income_mean <= 40 and spending_mean >= 65:
        return {"name": "Impulse Spenders", "tag": "Impulse", "color": "#F59E0B"}
    if income_mean <= 40 and spending_mean <= 35:
        return {"name": "Budget Savers", "tag": "Budget", "color": "#EF4444"}
    return {"name": "Balanced Middle", "tag": "Balanced", "color": "#3B82F6"}


def main():
    df = pd.read_csv(DATA_PATH)
    feature_cols = ["Annual Income (k$)", "Spending Score (1-100)"]
    X = df[feature_cols].values

    print(f"Loaded {len(df)} real shoppers (unlabeled)")
    print(df[["CustomerID", "Age", *feature_cols]].head(5).to_string(index=False))

    # 1. Scale features so income ($15k-$137k) and score (1-100) have equal weight
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 2. Elbow Method: test K = 1..10
    elbow = []
    for k in range(1, 11):
        km_test = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        km_test.fit(X_scaled)
        sil = float(silhouette_score(X_scaled, km_test.labels_)) if k >= 2 else None
        elbow.append({
            "k": k,
            "inertia": round(float(km_test.inertia_), 2),
            "silhouette": round(sil, 4) if sil is not None else None,
        })

    print("\n--- Elbow Method (Scaled WCSS & Silhouette) ---")
    for row in elbow:
        sil_txt = f"{row['silhouette']:.3f}" if row["silhouette"] is not None else "  n/a"
        mark = "  <-- ELBOW" if row["k"] == 5 else ""
        print(f"  K={row['k']:2d} | Inertia={row['inertia']:6.2f} | Silhouette={sil_txt}{mark}")

    # 3. Fit final K-Means with K = 5
    best_k = 5
    kmeans = KMeans(n_clusters=best_k, init="k-means++", n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    sil_final = float(silhouette_score(X_scaled, labels))

    # Transform centroids back to original ($k, score) units for human readability
    centroids_orig = scaler.inverse_transform(kmeans.cluster_centers_)

    clusters = []
    for cid in range(best_k):
        mask = labels == cid
        inc_mean = float(centroids_orig[cid, 0])
        spd_mean = float(centroids_orig[cid, 1])
        meta = label_cluster(inc_mean, spd_mean)
        clusters.append({
            "id": cid,
            "name": meta["name"],
            "tag": meta["tag"],
            "color": meta["color"],
            "count": int(mask.sum()),
            "pct": round(float(mask.sum()) / len(df) * 100.0, 1),
            "centroid_income": round(inc_mean, 1),
            "centroid_spending": round(spd_mean, 1),
        })

    # Sort clusters deterministically for display (VIP first)
    order = ["VIP", "Balanced", "Careful", "Impulse", "Budget"]
    clusters.sort(key=lambda c: order.index(c["tag"]))

    print(f"\n--- Final K-Means (K={best_k}) | Silhouette Score = {sil_final:.3f} ---")
    for c in clusters:
        print(
            f"  [{c['tag']:8s}] {c['name']:18s} | {c['count']:2d} shoppers ({c['pct']:4.1f}%) "
            f"| Avg Income: ${c['centroid_income']:5.1f}k | Avg Score: {c['centroid_spending']:4.1f}"
        )

    # Save structured metrics + real points for plotting / video graphics
    points = [
        {
            "income": float(df.iloc[i]["Annual Income (k$)"]),
            "spending": float(df.iloc[i]["Spending Score (1-100)"]),
            "cluster": int(labels[i]),
        }
        for i in range(len(df))
    ]

    output = {
        "n_samples": len(df),
        "best_k": best_k,
        "silhouette_score": round(sil_final, 4),
        "income_min": float(df["Annual Income (k$)"].min()),
        "income_max": float(df["Annual Income (k$)"].max()),
        "spending_min": float(df["Spending Score (1-100)"].min()),
        "spending_max": float(df["Spending Score (1-100)"].max()),
        "elbow": elbow,
        "clusters": clusters,
        "points": points,
    }
    METRICS_PATH.write_text(json.dumps(output, indent=2))
    print(f"\nSaved metrics & cluster coordinates to {METRICS_PATH}")


if __name__ == "__main__":
    main()
