# Building Energy Consumption Predictor (Gradient Boosting)

Predict hourly building energy consumption (`Energy_kWh`) from square footage, outside temperature, occupancy, HVAC state, and day type using `GradientBoostingRegressor` in Python + scikit-learn.

## Why Gradient Boosting at `model.fit()`?
- **Non-linear U-shaped temperature curve:** Both freezing winters and hot summers spike HVAC power — a straight line (`LinearRegression`) misses this curve.
- **Feature interactions:** `SquareFeet × HVAC_On × |Temp - 20°C|` compounds automatically in decision trees.
- **Residual boosting:** Each tree corrects the kWh error left by the previous trees, hitting **96.6% R²** and **7.29 kWh MAE** on 240 unseen buildings.

## Results
- **Dataset:** `1,200` building records (`240` unseen test rows)
- **MAE:** `7.29 kWh`
- **R²:** `0.966` (`96.6%` variance explained)
- **Sample Prediction (`3,702 sqft`, `9.9°C`, `Occ=14`, `HVAC=1`):** Actual `84.7 kWh` vs Predicted `81.0 kWh`

## Quick Start
```bash
pip install -r requirements.txt
python main.py
```
