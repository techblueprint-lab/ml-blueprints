# Titanic Survival Predictor (Import CSV → Clean → Fit → Metrics → Predict)

A clean, beginner-friendly end-to-end Machine Learning project on the real **Kaggle Titanic dataset (`891` passengers)** using **Gradient Boosting (`GradientBoostingClassifier`)**.

## 5 Clear Steps

1. **Import CSV:** Load `data/titanic.csv` (`891` rows, `12` columns).
2. **Clean Dataset:** Fill `177` missing `Age` values with the median and encode `Sex` (`male = 0`, `female = 1`).
3. **Fit Model:** Train `GradientBoostingClassifier` on `80%` of the data (`712` passengers).
4. **Check Metrics:** Evaluate **Accuracy**, **Precision**, **Recall**, and the **Confusion Matrix** on `179` unseen test passengers.
5. **Predict:** Test two real passenger profiles (`22yo 3rd-Class Male` vs `22yo 1st-Class Female`).

## Quick Start

```bash
git clone https://github.com/techblueprint-lab/ml-blueprints.git
cd ml-blueprints/day-013-titanic-survival-predictor
pip install -r requirements.txt
python main.py
```

---

💻 Follow **`@techblueprint-lab`** for daily practical ML, Arduino & Raspberry Pi builds.
