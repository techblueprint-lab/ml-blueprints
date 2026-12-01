"""
Titanic Survival Predictor — Clean End-to-End ML Pipeline (Gradient Boosting)
TechBlueprint (@techblueprint-lab)

5 Clear Steps:
  1. Import CSV (891 real passengers)
  2. Clean missing Age & encode Sex (male=0, female=1)
  3. Fit GradientBoostingClassifier
  4. Evaluate Accuracy, Precision, Recall & Confusion Matrix
  5. Predict survival for two real-world passenger profiles
"""

from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "titanic.csv"
METRICS_PATH = BASE_DIR / "metrics.json"


def main():
    # 1. Import CSV
    df = pd.read_csv(DATA_PATH)
    missing_age = int(df["Age"].isna().sum())
    print(f"1. Imported {len(df)} passengers (missing Age: {missing_age}, missing Cabin: {int(df['Cabin'].isna().sum())})")

    # 2. Clean Dataset
    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
    clean_df = df[features + ["Survived"]].copy()
    clean_df["Age"] = clean_df["Age"].fillna(clean_df["Age"].median())
    clean_df["Fare"] = clean_df["Fare"].fillna(clean_df["Fare"].median())
    clean_df["Sex"] = clean_df["Sex"].map({"male": 0, "female": 1})
    print("2. Cleaned missing Age with median & encoded Sex (0=Male, 1=Female)")

    # 3. Split & Fit Gradient Boosting Model
    X = clean_df[features]
    y = clean_df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    model = GradientBoostingClassifier(n_estimators=120, max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    print("3. Fitted GradientBoostingClassifier on 712 training passengers")

    # 4. Accuracy, Precision, Recall & Confusion Matrix
    preds = model.predict(X_test)
    acc = round(float(accuracy_score(y_test, preds)) * 100, 1)
    prec = round(float(precision_score(y_test, preds)) * 100, 1)
    rec = round(float(recall_score(y_test, preds)) * 100, 1)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_test, preds).ravel()]
    print(f"4. Test Metrics (179 passengers): Accuracy={acc}% | Precision={prec}% | Recall={rec}%")
    print(f"   Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # 5. Predict New Passengers
    sample_passengers = pd.DataFrame([
        {"Pclass": 3, "Sex": 0, "Age": 22, "SibSp": 1, "Parch": 0, "Fare": 7.25},   # 3rd class young man
        {"Pclass": 1, "Sex": 1, "Age": 22, "SibSp": 0, "Parch": 0, "Fare": 71.28},  # 1st class young woman
    ])
    probs = model.predict_proba(sample_passengers)[:, 1]
    p1_prob = round(float(probs[0]) * 100, 1)
    p2_prob = round(float(probs[1]) * 100, 1)
    print(f"5. Predictions: 22yo 3rd-Class Male -> {p1_prob}% Survive | 22yo 1st-Class Female -> {p2_prob}% Survive")

    METRICS_PATH.write_text(
        json.dumps(
            {
                "n_rows": int(len(df)),
                "missing_age": missing_age,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "cm": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
                "pred_male_3rd": p1_prob,
                "pred_female_1st": p2_prob,
            },
            indent=2,
        )
    )
    print(f"Saved {METRICS_PATH}")


if __name__ == "__main__":
    main()
