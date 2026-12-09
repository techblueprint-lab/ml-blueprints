"""
Credit Risk / Loan Default Predictor (1,000 Real Applicants) — Line-by-Line Python
TechBlueprint Lab (@techblueprint-lab)
"""

import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

# Line 1: Import 1,000 real loan applicants with pandas
df = pd.read_csv(Path(__file__).parent / "data" / "german_credit.csv")

# Line 2: Select key loan features & create target (1 = Default Risk, 0 = Good Credit)
cols = ["duration", "amount", "age", "status", "savings", "purpose"]
df_clean = df[cols].dropna()
y = 1 - df.loc[df_clean.index, "credit_risk"]

# Line 3: One-hot encode text columns (checking status, savings, loan purpose)
X = pd.get_dummies(df_clean, drop_first=True)

# Line 4: Split 80% training and 20% unseen applicants (stratified 30% default ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Line 5: Choose RandomForestClassifier with class_weight="balanced"
model = RandomForestClassifier(
    n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
)

# Line 6: Fit the model — WHY Balanced Random Forest here?
# Loan defaults are imbalanced (~30%) and depend on non-linear rules (high amount + long duration + low savings).
# class_weight="balanced" penalizes missed defaults 2.3x harder, while 200 trees prevent overfitting!
model.fit(X_train, y_train)

# Line 7: Evaluate Accuracy, Precision, and Recall on 200 unseen applicants
preds = model.predict(X_test)
acc = float(accuracy_score(y_test, preds))
prec = float(precision_score(y_test, preds))
rec = float(recall_score(y_test, preds))

# Line 8: Predict default risk on an unseen high-risk applicant
probs = model.predict_proba(X_test)[:, 1]
idx = int(((y_test.values == 1) & (probs > 0.65)).argmax())
orig_row = df.loc[X_test.index[idx]]
pred_prob = float(probs[idx])

metrics = {
    "rows": int(len(df_clean)),
    "test_rows": int(len(X_test)),
    "accuracy_pct": round(acc * 100, 1),
    "precision_pct": round(prec * 100, 1),
    "recall_pct": round(rec * 100, 1),
    "sample_amount": int(orig_row["amount"]),
    "sample_duration": int(orig_row["duration"]),
    "sample_age": int(orig_row["age"]),
    "sample_actual_default": int(y_test.iloc[idx]),
    "sample_default_prob_pct": round(pred_prob * 100, 1),
}
(Path(__file__).parent / "metrics.json").write_text(json.dumps(metrics, indent=2))

print(f"Loaded {len(df_clean)} loan applicants | Test: {len(X_test)} unseen")
print(f"Test Metrics: Accuracy={acc*100:.1f}% | Precision={prec*100:.1f}% | Recall={rec*100:.1f}%")
print(f"Sample ({orig_row['duration']}mo, ${orig_row['amount']}, age {orig_row['age']}): Actual Default={y_test.iloc[idx]} | Risk={pred_prob*100:.1f}%")
