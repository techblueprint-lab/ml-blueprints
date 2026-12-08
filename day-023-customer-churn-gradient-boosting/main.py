"""
Customer Churn Predictor (7,043 Telco Customers) — Line-by-Line Python
TechBlueprint Lab (@techblueprint-lab)
"""

import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

# Line 1: Import 7,043 real telecom customers with pandas
df = pd.read_csv(Path(__file__).parent / "data" / "telco_churn.csv")

# Line 2: Clean TotalCharges (11 blank strings -> numeric -> fill with median)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
missing_charges = int(df["TotalCharges"].isna().sum())
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# Line 3: Select key business features, one-hot encode text, and map Churn Yes/No -> 1/0
cols = ["tenure", "MonthlyCharges", "TotalCharges", "Contract", "InternetService", "PaperlessBilling"]
X = pd.get_dummies(df[cols], drop_first=True)
y = (df["Churn"] == "Yes").astype(int)

# Line 4: Split 80% training and 20% unseen customers (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Line 5: Choose GradientBoostingClassifier (150 sequential error-correcting trees)
model = GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, max_depth=3, random_state=42)

# Line 6: Fit the model — WHY Gradient Boosting here?
# Churners are a minority (~26.5%) with mixed numeric (tenure, MonthlyCharges) + categorical (Contract) rules.
# Gradient Boosting builds trees sequentially, where each new tree focuses on customers the previous trees missed!
model.fit(X_train, y_train)

# Line 7: Evaluate Accuracy, Precision, and Recall on 1,409 unseen customers
preds = model.predict(X_test)
acc = float(accuracy_score(y_test, preds))
prec = float(precision_score(y_test, preds))
rec = float(recall_score(y_test, preds))

# Line 8: Predict churn risk for an unseen high-risk Month-to-Month customer
# Pick first true churner in test set that model flags accurately
probs = model.predict_proba(X_test)[:, 1]
idx = int(((y_test.values == 1) & (probs > 0.65)).argmax())
sample = X_test.iloc[[idx]]
orig_row = df.loc[X_test.index[idx]]
pred_prob = float(probs[idx])

metrics = {
    "rows": int(len(df)),
    "missing_charges_fixed": missing_charges,
    "test_rows": int(len(X_test)),
    "accuracy_pct": round(acc * 100, 1),
    "precision_pct": round(prec * 100, 1),
    "recall_pct": round(rec * 100, 1),
    "sample_tenure": int(orig_row["tenure"]),
    "sample_monthly": float(orig_row["MonthlyCharges"]),
    "sample_contract": str(orig_row["Contract"]),
    "sample_actual": str(orig_row["Churn"]),
    "sample_churn_prob_pct": round(pred_prob * 100, 1),
}
(Path(__file__).parent / "metrics.json").write_text(json.dumps(metrics, indent=2))

print(f"Loaded {len(df)} customers (fixed {missing_charges} blank TotalCharges)")
print(f"Test Metrics ({len(X_test)} unseen): Accuracy={acc*100:.1f}% | Precision={prec*100:.1f}% | Recall={rec*100:.1f}%")
print(f"Sample ({orig_row['tenure']}mo, ${orig_row['MonthlyCharges']}/mo, {orig_row['Contract']}): Actual={orig_row['Churn']} | Churn Risk={pred_prob*100:.1f}%")
