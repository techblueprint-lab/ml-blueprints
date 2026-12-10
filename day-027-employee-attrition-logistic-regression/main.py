"""
Employee Attrition Predictor (1,470 IBM HR Records) — Line-by-Line Python
TechBlueprint Lab (@techblueprint-lab)
"""

import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score

# Line 1: Import 1,470 real employee records with pandas
df = pd.read_csv(Path(__file__).parent / "data" / "hr_attrition.csv")

# Line 2: Select key HR drivers & convert Attrition Yes/No into 1/0
cols = ["Age", "MonthlyIncome", "YearsAtCompany", "JobSatisfaction", "WorkLifeBalance", "OverTime"]
X = pd.get_dummies(df[cols], drop_first=True)
y = (df["Attrition"] == "Yes").astype(int)

# Line 3: Split 80% training and 20% unseen employees (stratified 16.1% quit rate)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Line 4: Build Pipeline(StandardScaler + Balanced LogisticRegression)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(class_weight="balanced", C=1.0, random_state=42)),
])

# Line 5 & 6: Fit the model — WHY Balanced Logistic Regression here?
# Only 16% of employees quit, and HR teams need clear, explainable drivers (like OverTime & Income).
# class_weight="balanced" penalizes missed quits 5x harder while outputting calibrated 0-100% risk!
pipe.fit(X_train, y_train)

# Line 7: Evaluate Accuracy, Precision, and Recall on 294 unseen employees
preds = pipe.predict(X_test)
acc = float(accuracy_score(y_test, preds))
prec = float(precision_score(y_test, preds))
rec = float(recall_score(y_test, preds))

# Line 8: Predict attrition risk for an unseen high-risk employee
probs = pipe.predict_proba(X_test)[:, 1]
idx = int(((y_test.values == 1) & (probs > 0.70)).argmax())
orig_row = df.loc[X_test.index[idx]]
pred_prob = float(probs[idx])

metrics = {
    "rows": int(len(df)),
    "test_rows": int(len(X_test)),
    "accuracy_pct": round(acc * 100, 1),
    "precision_pct": round(prec * 100, 1),
    "recall_pct": round(rec * 100, 1),
    "sample_age": int(orig_row["Age"]),
    "sample_income": int(orig_row["MonthlyIncome"]),
    "sample_overtime": str(orig_row["OverTime"]),
    "sample_actual": str(orig_row["Attrition"]),
    "sample_quit_prob_pct": round(pred_prob * 100, 1),
}
(Path(__file__).parent / "metrics.json").write_text(json.dumps(metrics, indent=2))

print(f"Loaded {len(df)} employees | Test: {len(X_test)} unseen")
print(f"Test Metrics: Accuracy={acc*100:.1f}% | Precision={prec*100:.1f}% | Recall={rec*100:.1f}%")
print(f"Sample (Age {orig_row['Age']}, ${orig_row['MonthlyIncome']}/mo, OverTime={orig_row['OverTime']}): Actual={orig_row['Attrition']} | Quit Risk={pred_prob*100:.1f}%")
