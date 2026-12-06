# Stock Trend Predictor — Logistic Regression (Line-by-Line Python)

Predict next-day **UP / DOWN** trend on real historical Apple (`AAPL`) daily market data (`data/aapl_daily.csv`), explaining every Python line one by one and **why `LogisticRegression` is chosen right at `model.fit()`**.

## Quickstart
```bash
pip install -r requirements.txt
python3 main.py
```

## Why `LogisticRegression` at `model.fit()`?
Daily stock returns are noisy. High-variance models (like deep trees) memorize past market noise and fail out-of-sample. `Pipeline([StandardScaler(), LogisticRegression(C=0.5)])` applies L2 regularization and outputs calibrated `0–100%` Up/Down probabilities on a strict chronological 80/20 split (zero future data leakage).

---
Built by **TechBlueprint Lab** (`@techblueprint-lab`)
