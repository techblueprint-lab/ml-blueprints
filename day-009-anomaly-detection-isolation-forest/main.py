"""
Server Anomaly Detection with Isolation Forest (Zero Labels Needed)
TechBlueprint (@techblueprint-lab)

Why Isolation Forest?
  Simple thresholds (like "alert if CPU > 85%") miss 2D contextual anomalies —
  such as a database deadlock where CPU drops to 12% while API latency spikes to 480ms!
  Isolation Forest isolates weird points with random tree splits in O(n log n) time.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "server_metrics.csv"
METRICS_PATH = BASE_DIR / "metrics.json"


def build_telemetry_dataset(seed: int = 42) -> pd.DataFrame:
    """Create 1,000 realistic server telemetry readings (965 normal + 35 real incidents)."""
    rng = np.random.default_rng(seed)

    # Normal correlated traffic: CPU (25%-70%) scales roughly with Latency (45ms-190ms)
    n_normal = 965
    cpu_norm = rng.normal(46.0, 10.5, n_normal).clip(15, 78)
    lat_norm = (35.0 + cpu_norm * 2.1 + rng.normal(0, 14.0, n_normal)).clip(30, 220)

    # 35 Anomalies:
    # 18 DB deadlocks (low CPU ~12%, high latency ~420ms) -> missed by CPU > 85% rule!
    n_deadlock = 18
    cpu_dl = rng.normal(14.0, 4.0, n_deadlock).clip(5, 24)
    lat_dl = rng.normal(430.0, 45.0, n_deadlock).clip(330, 540)

    # 17 DDoS / CPU saturation spikes (high CPU ~92%, high latency ~470ms)
    n_ddos = 17
    cpu_dd = rng.normal(91.0, 4.0, n_ddos).clip(82, 99)
    lat_dd = rng.normal(460.0, 50.0, n_ddos).clip(340, 580)

    cpu = np.concatenate([cpu_norm, cpu_dl, cpu_dd])
    lat = np.concatenate([lat_norm, lat_dl, lat_dd])
    is_anom = np.array([0] * n_normal + [1] * (n_deadlock + n_ddos))

    df = pd.DataFrame({
        "cpu_pct": np.round(cpu, 1),
        "latency_ms": np.round(lat, 1),
        "is_anomaly": is_anom,
    }).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


def main():
    df = build_telemetry_dataset()
    X = df[["cpu_pct", "latency_ms"]].values
    y_true = df["is_anomaly"].values

    print(f"Loaded {len(df)} server telemetry samples ({int(y_true.sum())} real incidents = {y_true.mean() * 100:.1f}%)")

    # Baseline: naive static CPU threshold (> 82%)
    static_preds = (df["cpu_pct"].values > 82.0).astype(int)
    static_rec = round(float(recall_score(y_true, static_preds)) * 100, 1)
    static_prec = round(float(precision_score(y_true, static_preds)) * 100, 1)

    # Unsupervised Isolation Forest (trained ONLY on X, zero y_true labels!)
    iso = IsolationForest(n_estimators=150, contamination=0.035, random_state=42)
    raw_pred = iso.fit_predict(X)  # -1 = anomaly, +1 = normal
    iso_preds = (raw_pred == -1).astype(int)

    iso_prec = round(float(precision_score(y_true, iso_preds)) * 100, 1)
    iso_rec = round(float(recall_score(y_true, iso_preds)) * 100, 1)
    iso_f1 = round(float(f1_score(y_true, iso_preds)) * 100, 1)

    print(f"Static Rule (CPU > 82%):    Precision={static_prec:5.1f}% | Recall={static_rec:5.1f}% (misses DB deadlocks!)")
    print(f"Isolation Forest (No Labels): Precision={iso_prec:5.1f}% | Recall={iso_rec:5.1f}% | F1={iso_f1:5.1f}%")

    # Export subset of 300 points + all anomalies for crisp plotting in video
    anoms = df[df["is_anomaly"] == 1]
    norms = df[df["is_anomaly"] == 0].sample(265, random_state=42)
    plot_df = pd.concat([norms, anoms]).reset_index(drop=True)
    plot_preds = (iso.predict(plot_df[["cpu_pct", "latency_ms"]].values) == -1).astype(int)

    points = [
        {
            "cpu": float(plot_df.iloc[i]["cpu_pct"]),
            "lat": float(plot_df.iloc[i]["latency_ms"]),
            "true_anom": int(plot_df.iloc[i]["is_anomaly"]),
            "pred_anom": int(plot_preds[i]),
        }
        for i in range(len(plot_df))
    ]

    METRICS_PATH.write_text(
        json.dumps(
            {
                "n_total": int(len(df)),
                "n_anomalies": int(y_true.sum()),
                "static_recall": static_rec,
                "static_precision": static_prec,
                "iso_precision": iso_prec,
                "iso_recall": iso_rec,
                "iso_f1": iso_f1,
                "points": points,
            },
            indent=2,
        )
    )
    print(f"Saved {METRICS_PATH}")


if __name__ == "__main__":
    main()
