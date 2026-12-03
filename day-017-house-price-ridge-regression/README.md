# House Price Predictor (Line-by-Line Python + Why Ridge Regression at `model.fit()`)

A beginner-friendly, line-by-line walkthrough of predicting real estate prices on **20,640 California homes** (`data/housing.csv`) using **`Pipeline([StandardScaler(), Ridge(alpha=10.0)])`**.

## Why Choose Ridge Regression at `model.fit()`?

Housing datasets have strongly correlated columns (`total_rooms`, `total_bedrooms`, `households`, `population`). Plain `LinearRegression` can produce unstable, oversized weights when correlated features compete. **`Ridge(alpha=10.0)`** adds an **L2 penalty** during `model.fit()` that shrinks noisy coefficients so predictions stay reliable on unseen homes.

## Line-by-Line Code Guide

1. `pd.read_csv("data/housing.csv")` — Load `20,640` home records.
2. `.fillna(median)` + `pd.get_dummies(...)` — Fix `207` missing bedroom values and encode `ocean_proximity`.
3. `train_test_split(..., test_size=0.20)` — Hold out `4,128` unseen homes for testing.
4. `Pipeline([StandardScaler(), Ridge(alpha=10.0)])` + `.fit()` — Scale features & train with L2 regularization.
5. `pipe.predict(X_test)` — Evaluate **MAE** (`~$50,600`) & **R²** and predict real home prices.

## Quick Start

```bash
git clone https://github.com/techblueprint-lab/ml-blueprints.git
cd ml-blueprints/day-017-house-price-ridge-regression
pip install -r requirements.txt
python main.py
```

---

💻 Follow **`@techblueprint-lab`** for daily practical ML, Arduino & Raspberry Pi builds.
