# Diabetes Risk Predictor — Random Forest (Line-by-Line Python)

Predict diabetes risk on **768 real patient records** (`data/diabetes.csv`), explaining every Python line one by one and **why `RandomForestClassifier` is chosen right at `model.fit()`**.

## Quickstart
```bash
pip install -r requirements.txt
python3 main.py
```

## Why `RandomForestClassifier` at `model.fit()`?
Medical features like **Glucose**, **BMI**, and **Age** interact with non-linear thresholds (for example, high Glucose combined with high BMI). A single Decision Tree overfits noisy patients, while `RandomForestClassifier(n_estimators=200)` averages 200 trees so predictions stay accurate and stable.

---
Built by **TechBlueprint Lab** (`@techblueprint-lab`)
