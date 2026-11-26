"""
TechBlueprint (@techblueprint-lab) — Day 003: Why 98.5% Accuracy Can Be a Complete Lie!
Topic  : Binary Classification on Imbalanced Fraud Data
Lesson : Accuracy vs. Precision, Recall, F1-Score & class_weight="balanced"
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


def generate_imbalanced_transactions(n_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Create a realistic, reproducible imbalanced credit-card transaction dataset (1.5% fraud)."""
    rng = np.random.default_rng(seed)
    n_fraud = int(n_samples * 0.015)  # 150 fraud cases (1.5%)
    n_legit = n_samples - n_fraud     # 9,850 legitimate cases (98.5%)

    # Legitimate transactions: mostly normal amounts & daytime, with realistic edge cases (travelers, night shoppers)
    legit = pd.DataFrame({
        "amount_usd": np.round(rng.lognormal(mean=4.0, sigma=1.05, size=n_legit), 2),
        "hour_of_day": rng.integers(0, 24, size=n_legit),
        "distance_km": np.round(rng.exponential(scale=18.0, size=n_legit), 1),
        "tx_last_1h": rng.poisson(lam=1.8, size=n_legit),
        "foreign_ip": rng.binomial(1, 0.08, size=n_legit),
        "is_fraud": 0,
    })

    # Fraud transactions: heavier amounts, late-night bias, farther distances, higher burstiness — with realistic overlap
    fraud = pd.DataFrame({
        "amount_usd": np.round(rng.lognormal(mean=5.6, sigma=0.95, size=n_fraud), 2),
        "hour_of_day": rng.choice(list(range(0, 6)) * 4 + list(range(6, 24)), size=n_fraud),
        "distance_km": np.round(rng.exponential(scale=70.0, size=n_fraud) + 8.0, 1),
        "tx_last_1h": rng.poisson(lam=4.8, size=n_fraud),
        "foreign_ip": rng.binomial(1, 0.72, size=n_fraud),
        "is_fraud": 1,
    })

    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main():
    df = generate_imbalanced_transactions(n_samples=10000, seed=42)
    fraud_pct = df["is_fraud"].mean() * 100
    print(f"Dataset: {len(df):,} transactions | Legit: {(df['is_fraud']==0).sum():,} | Fraud: {(df['is_fraud']==1).sum():,} ({fraud_pct:.1f}%)")

    features = ["amount_usd", "hour_of_day", "distance_km", "tx_last_1h", "foreign_ip"]
    X = df[features]
    y = df["is_fraud"]

    # Stratified split preserves the exact 1.5% fraud ratio in train & test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    # 1. THE TRAP: Naive model that predicts "Legit" for EVERY single transaction
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_preds = dummy.predict(X_test)
    cm_dummy = confusion_matrix(y_test, dummy_preds)

    # 2. THE FIX: Balanced Random Forest + Precision / Recall / F1 evaluation
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    probs = rf.predict_proba(X_test)[:, 1]
    rf_preds = (probs >= 0.62).astype(int)
    cm_rf = confusion_matrix(y_test, rf_preds)

    metrics = {
        "total_rows": int(len(df)),
        "legit_count": int((df["is_fraud"] == 0).sum()),
        "fraud_count": int((df["is_fraud"] == 1).sum()),
        "fraud_pct": round(float(fraud_pct), 1),
        "test_total": int(len(y_test)),
        "test_fraud": int(y_test.sum()),
        "dummy": {
            "accuracy": round(float(accuracy_score(y_test, dummy_preds)) * 100, 1),
            "recall": round(float(recall_score(y_test, dummy_preds, zero_division=0)) * 100, 1),
            "precision": round(float(precision_score(y_test, dummy_preds, zero_division=0)) * 100, 1),
            "f1": round(float(f1_score(y_test, dummy_preds, zero_division=0)) * 100, 1),
            "tn": int(cm_dummy[0, 0]),
            "fp": int(cm_dummy[0, 1]),
            "fn": int(cm_dummy[1, 0]),
            "tp": int(cm_dummy[1, 1]),
        },
        "balanced_rf": {
            "accuracy": round(float(accuracy_score(y_test, rf_preds)) * 100, 1),
            "recall": round(float(recall_score(y_test, rf_preds)) * 100, 1),
            "precision": round(float(precision_score(y_test, rf_preds)) * 100, 1),
            "f1": round(float(f1_score(y_test, rf_preds)) * 100, 1),
            "tn": int(cm_rf[0, 0]),
            "fp": int(cm_rf[0, 1]),
            "fn": int(cm_rf[1, 0]),
            "tp": int(cm_rf[1, 1]),
        },
    }

    print("\n--- MODEL 1: Naive 'Always Legit' Classifier (THE TRAP) ---")
    print(f"  Accuracy : {metrics['dummy']['accuracy']}%  <-- Looks amazing, right?!")
    print(f"  Recall   : {metrics['dummy']['recall']}%   <-- Caught {metrics['dummy']['tp']}/{metrics['test_fraud']} frauds! USELESS!")

    print("\n--- MODEL 2: Balanced Random Forest (THE FIX) ---")
    print(f"  Accuracy : {metrics['balanced_rf']['accuracy']}%")
    print(f"  Recall   : {metrics['balanced_rf']['recall']}%  <-- Caught {metrics['balanced_rf']['tp']}/{metrics['test_fraud']} real frauds!")
    print(f"  Precision: {metrics['balanced_rf']['precision']}%")
    print(f"  F1-Score : {metrics['balanced_rf']['f1']}%")
    print(f"  Confusion Matrix: TN={metrics['balanced_rf']['tn']}, FP={metrics['balanced_rf']['fp']}, FN={metrics['balanced_rf']['fn']}, TP={metrics['balanced_rf']['tp']}")

    out_json = Path(__file__).parent / "metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
