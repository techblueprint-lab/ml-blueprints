# Customer Churn Predictor — Gradient Boosting (Line-by-Line Python)

Predict telecom customer churn on **7,043 real customer records** (`data/telco_churn.csv`), explaining every Python line one by one and **why `GradientBoostingClassifier` is chosen right at `model.fit()`**.

## Quickstart
```bash
pip install -r requirements.txt
python3 main.py
```

## Why `GradientBoostingClassifier` at `model.fit()`?
Churners make up ~26.5% of customers and depend on mixed rules (`tenure`, `MonthlyCharges`, `Contract`). `GradientBoostingClassifier` trains 150 shallow trees **sequentially**, where each new tree focuses specifically on the customers previous trees misclassified.

---
Built by **TechBlueprint Lab** (`@techblueprint-lab`)
