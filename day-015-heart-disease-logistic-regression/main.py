"""
Heart Disease Risk Predictor — Clear 5-Step Pipeline + Why Logistic Regression
TechBlueprint (@techblueprint-lab)

Why did we choose Logistic Regression for this medical dataset?
  1. Calibrated Probability (0% -> 100%): Doctors need a risk score, not just a blind Yes/No.
  2. Small Dataset (303 patients): Complex models like deep neural networks easily overfit
     small tables; Logistic Regression generalizes cleanly.
  3. 100% Explainable Weights: Every feature (Chest Pain, Age, Max Heart Rate) gets a clear
     positive or negative weight so you can see WHY the model flagged high risk.
"""

from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "heart.csv"
METRICS_PATH = BASE_DIR / "metrics.json"

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "thalach"]


def train_heart_model():
    # Step 1: Import CSV
    df = pd.read_csv(DATA_PATH)

    # Step 2: Clean & normalize target (in this Kaggle CSV, 0=disease, 1=healthy -> flip so 1=disease)
    df = df[FEATURES + ["target"]].dropna().reset_index(drop=True)
    df["disease"] = 1 - df["target"]
    print(f"1-2. Loaded & cleaned {len(df)} patients ({int(df['disease'].sum())} heart-disease cases)")

    # Step 3: Split 80/20 & Fit Pipeline (Scaler + LogisticRegression)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["disease"], test_size=0.20, stratify=df["disease"], random_state=42
    )

    # Pipeline automatically scales inputs before fitting AND before every future prediction!
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    print("3. Fitted StandardScaler + LogisticRegression Pipeline")

    # Step 4: Evaluate Accuracy, Precision & Recall
    preds = pipe.predict(X_test)
    acc = round(float(accuracy_score(y_test, preds)) * 100, 1)
    prec = round(float(precision_score(y_test, preds)) * 100, 1)
    rec = round(float(recall_score(y_test, preds)) * 100, 1)
    print(f"4. Test Metrics (61 unseen patients): Accuracy={acc}% | Precision={prec}% | Recall={rec}%")

    return pipe, len(df), acc, prec, rec


def predict_risk(pipe: Pipeline, patient: dict) -> float:
    """Reusable helper: pass a dictionary of 6 health numbers, get % heart disease risk."""
    row = pd.DataFrame([patient])[FEATURES]
    prob = float(pipe.predict_proba(row)[0, 1]) * 100.0
    return round(prob, 1)


def main():
    pipe, n_rows, acc, prec, rec = train_heart_model()

    # Step 5: Practical usage — predict risk for two new patients
    low_risk_patient = {
        "age": 34, "sex": 0, "cp": 0, "trestbps": 118, "chol": 185, "thalach": 175
    }
    high_risk_patient = {
        "age": 62, "sex": 1, "cp": 3, "trestbps": 152, "chol": 268, "thalach": 118
    }

    p_low = predict_risk(pipe, low_risk_patient)
    p_high = predict_risk(pipe, high_risk_patient)
    print(f"5. Predictions: Healthy 34yo -> {p_low}% risk | High-Risk 62yo -> {p_high}% risk")

    METRICS_PATH.write_text(
        json.dumps(
            {
                "n_rows": n_rows,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "pred_low": p_low,
                "pred_high": p_high,
            },
            indent=2,
        )
    )
    print(f"Saved {METRICS_PATH}")


if __name__ == "__main__":
    main()
