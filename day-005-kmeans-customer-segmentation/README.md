# Customer Segmentation with K-Means Clustering (Zero Labels Needed)

How do apps like Spotify, Amazon, or retail teams group thousands of customers when there are **no labels** in the dataset?

This project uses **Unsupervised K-Means Clustering** on the real **Mall Customers** dataset (`200` shoppers) to uncover 5 distinct buyer groups using only **Annual Income** and **Spending Score** — without telling the model any target answers upfront.

## Why This Matters in Real ML Projects

1. **Always scale features first (`StandardScaler`)** — K-Means measures Euclidean distance. If one column is in thousands of dollars and another is 1–100, the larger scale dominates the clusters.
2. **Don't guess `K` randomly** — Run the **Elbow Method** (plotting inertia for `K = 1..10`) and verify cluster separation with the **Silhouette Score**.
3. **Name your clusters** — Cluster `0`, `1`, `2` mean nothing to a business team. Convert centroids back into real dollars and scores so every segment is immediately useful.

## Quick Start

```bash
git clone https://github.com/techblueprint-lab/ml-blueprints.git
cd ml-blueprints/day-005-kmeans-customer-segmentation
pip install -r requirements.txt
python main.py
```

## What You'll See

Running `python main.py` scales the 200 real shopper records, runs the Elbow Method (`K = 1..10`), fits `KMeans(n_clusters=5, init="k-means++")`, prints the Silhouette Score and all 5 customer segments, and exports `metrics.json`.

- **Dataset:** `data/Mall_Customers.csv` (`200` rows, `5` columns)
- **Algorithm:** `StandardScaler` + `KMeans(n_clusters=5, init="k-means++")`
- **Validation:** Elbow Method + Silhouette Score (`~0.555`)

---

💻 Follow **`@techblueprint-lab`** for daily practical ML, Arduino & Raspberry Pi builds.
