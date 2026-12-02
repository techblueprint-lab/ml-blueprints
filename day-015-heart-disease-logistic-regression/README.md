# Heart Disease Risk Predictor (Why Logistic Regression? + Clean Python Usage)

A clean, beginner-friendly Machine Learning project on **303 real patient records** (`data/heart.csv`) using a `scikit-learn` **`Pipeline([StandardScaler(), LogisticRegression()])`**.

## Why Choose Logistic Regression for This Project?

1. **Outputs Calibrated Probabilities (`0% → 100%`):** In medical screening, a risk score (e.g., `83%` vs `14%`) is far more useful than a plain `0` or `1`.
2. **Ideal for Small Clinical Tables (`303` rows):** Deep neural networks or huge tree ensembles easily overfit 300 rows. Logistic Regression stays stable and generalizes well.
3. **100% Explainable:** Every input (`age`, `cp` chest pain, `trestbps` blood pressure, `chol` cholesterol, `thalach` max heart rate) has a transparent coefficient.

## How the Code Is Written & Used

- **`Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())])`** bundles scaling and prediction together so new patient data is automatically scaled the exact same way as training data.
- **`predict_risk(pipe, patient_dict)`** takes a plain Python dictionary of 6 health numbers and returns the predicted `%` risk using `pipe.predict_proba(...)`.

## Quick Start

```bash
git clone https://github.com/techblueprint-lab/ml-blueprints.git
cd ml-blueprints/day-015-heart-disease-logistic-regression
pip install -r requirements.txt
python main.py
```

---

💻 Follow **`@techblueprint-lab`** for daily practical ML, Arduino & Raspberry Pi builds.
