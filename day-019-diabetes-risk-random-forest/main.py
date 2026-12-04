"""
Diabetes Risk Predictor — Line-by-Line Python + Random Forest
TechBlueprint Lab (@techblueprint-lab)
"""

import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

# Line 1: Import the CSV dataset with pandas
df = pd.read_csv(Path(__file__).parent / "data" / "diabetes.csv")

# Line 2: Clean impossible 0s in medical columns (0 Glucose/BMI/BP is missing data)
cols_with_zeros = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[cols_with_zeros] = df[cols_with_zeros].replace(0, pd.NA)
missing_fixed = int(df[cols_with_zeros].isna().sum().sum())
df[cols_with_zeros] = df[cols_with_zeros].fillna(df[cols_with_zeros].median())

# Line 3: Separate features (X) and target label (y: 1 = Diabetic, 0 = Healthy)
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Line 4: Split 80% for training and 20% unseen patients for testing (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Line 5: Choose RandomForestClassifier (200 decision trees voting together)
model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)

# Line 6: Fit the model — WHY Random Forest here?
# Medical risk isn't a straight line: high Glucose + high BMI + Age interact non-linearly.
# A single tree overfits noise, while 200 trees average out noisy patients for stable predictions.
model.fit(X_train, y_train)

# Line 7: Evaluate Accuracy, Precision, and Recall on unseen test patients
preds = model.predict(X_test)
acc = float(accuracy_score(y_test, preds))
prec = float(precision_score(y_test, preds))
rec = float(recall_score(y_test, preds))

# Line 8: Predict risk for a single new unseen patient
sample = X_test.iloc[[7]]
actual_label = int(y_test.iloc[7])
pred_label = int(model.predict(sample)[0])
pred_prob = float(model.predict_proba(sample)[0][1])

metrics = {
    "rows": int(len(df)),
    "missing_values_fixed": missing_fixed,
    "test_rows": int(len(X_test)),
    "accuracy_pct": round(acc * 100, 1),
    "precision_pct": round(prec * 100, 1),
    "recall_pct": round(rec * 100, 1),
    "sample_patient": sample.iloc[0].to_dict(),
    "sample_actual": actual_label,
    "sample_predicted": pred_label,
    "sample_risk_pct": round(pred_prob * 100, 1),
}
(Path(__file__).parent / "metrics.json").write_text(json.dumps(metrics, indent=2))

print(f"Loaded {len(df)} patients (cleaned {missing_fixed} impossible zero readings)")
print(f"Test Metrics ({len(X_test)} unseen): Accuracy={acc*100:.1f}% | Precision={prec*100:.1f}% | Recall={rec*100:.1f}%")
print(f"Sample Prediction: Actual={actual_label} | Predicted={pred_label} (Risk={pred_prob*100:.1f}%)")
