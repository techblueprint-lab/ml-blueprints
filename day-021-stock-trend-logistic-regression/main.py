"""
Stock Trend Predictor (AAPL Next-Day UP/DOWN) — Line-by-Line Python
TechBlueprint Lab (@techblueprint-lab)
"""

import json
from pathlib import Path
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score

# Line 1: Import 506 real trading days of Apple (AAPL) with pandas
df = pd.read_csv(Path(__file__).parent / "data" / "aapl_daily.csv")

# Line 2: Build simple trend indicators & target (1 = tomorrow closes higher, 0 = lower)
df["Return_1d"] = df["AAPL.Close"].pct_change()
df["SMA_5"] = df["AAPL.Close"].rolling(5).mean() / df["AAPL.Close"] - 1.0
df["SMA_20"] = df["AAPL.Close"].rolling(20).mean() / df["AAPL.Close"] - 1.0
df["Volatility_5"] = df["Return_1d"].rolling(5).std()
df["Target_Up"] = (df["AAPL.Close"].shift(-1) > df["AAPL.Close"]).astype(int)

# Line 3: Drop initial NaN rolling rows so every row has clean numbers
df = df.dropna().reset_index(drop=True)
features = ["Return_1d", "SMA_5", "SMA_20", "Volatility_5"]
X, y = df[features], df["Target_Up"]

# Line 4: Chronological 80/20 split (never shuffle time series — zero future leakage!)
split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# Line 5: Choose Pipeline(StandardScaler + LogisticRegression)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(C=0.5, random_state=42)),
])

# Line 6: Fit the model — WHY LogisticRegression here?
# Daily stock returns are noisy; deep trees memorize past market noise and fail live.
# LogisticRegression applies L2 regularization and outputs calibrated 0-100% UP probabilities.
pipe.fit(X_train, y_train)

# Line 7: Evaluate Accuracy and Precision on unseen future trading days
preds = pipe.predict(X_test)
acc = float(accuracy_score(y_test, preds))
prec = float(precision_score(y_test, preds))

# Line 8: Predict next-day trend on the latest unseen test day
sample = X_test.iloc[[-1]]
latest_date = str(df["Date"].iloc[-1])
latest_close = float(df["AAPL.Close"].iloc[-1])
actual_up = int(y_test.iloc[-1])
pred_up = int(pipe.predict(sample)[0])
prob_up = float(pipe.predict_proba(sample)[0][1])

metrics = {
    "rows_clean": int(len(df)),
    "train_days": int(len(X_train)),
    "test_days": int(len(X_test)),
    "accuracy_pct": round(acc * 100, 1),
    "precision_pct": round(prec * 100, 1),
    "latest_date": latest_date,
    "latest_close": round(latest_close, 2),
    "sample_actual_up": actual_up,
    "sample_pred_up": pred_up,
    "sample_prob_up_pct": round(prob_up * 100, 1),
}
(Path(__file__).parent / "metrics.json").write_text(json.dumps(metrics, indent=2))

print(f"Loaded {len(df)} clean AAPL trading days | Split: {len(X_train)} train / {len(X_test)} future test")
print(f"Test Metrics ({len(X_test)} unseen days): Accuracy={acc*100:.1f}% | Precision={prec*100:.1f}%")
print(f"Sample ({latest_date} @ ${latest_close:.2f}): Pred={'UP' if pred_up else 'DOWN'} ({prob_up*100:.1f}% prob) | Actual={'UP' if actual_up else 'DOWN'}")
