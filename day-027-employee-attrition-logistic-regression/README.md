# Employee Attrition Predictor — Balanced Logistic Regression

Predict employee attrition risk on **1,470 real IBM HR records** (`data/hr_attrition.csv`), explaining every Python line one by one and **why `LogisticRegression(class_weight="balanced")` is chosen right at `model.fit()`**.

## Quickstart
```bash
pip install -r requirements.txt
python3 main.py
```

## Why Balanced Logistic Regression at `model.fit()`?
Only ~16% of employees leave, and HR teams need **explainable risk drivers** (`OverTime`, `MonthlyIncome`, `YearsAtCompany`). `class_weight="balanced"` penalizes missed quits ~5x harder while outputting calibrated `0–100%` risk probabilities.

---
Built by **TechBlueprint Lab** (`@techblueprint-lab`)
