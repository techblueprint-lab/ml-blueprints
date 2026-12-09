# Credit Risk / Loan Default Predictor — Balanced Random Forest

Predict loan default risk on **1,000 real applicants** (`data/german_credit.csv`), explaining every Python line one by one and **why `RandomForestClassifier(class_weight="balanced")` is chosen right at `model.fit()`**.

## Quickstart
```bash
pip install -r requirements.txt
python3 main.py
```

## Why Balanced Random Forest at `model.fit()`?
Only ~30% of applicants default, and risk depends on non-linear rules (`duration` + `amount` + `checking status`). Setting `class_weight="balanced"` penalizes missed defaults 2.3x harder while 200 trees average out noise.

---
Built by **TechBlueprint Lab** (`@techblueprint-lab`)
