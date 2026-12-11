"""
Building Energy Consumption Predictor (kWh)
Gradient Boosting Regressor — Line-by-Line Python + Why This Model at fit()
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load the building energy CSV dataset
DATA_PATH = Path(__file__).parent / "data" / "energy_usage.csv"
df = pd.read_csv(DATA_PATH)

# 2. Separate features (X) and target Energy_kWh (y), one-hot encode DayType
X = pd.get_dummies(df.drop(columns=["Energy_kWh"]), drop_first=True)
y = df["Energy_kWh"]

# 3. Split 80% training, 20% unseen test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 4. Choose GradientBoostingRegressor & fit() on training data
#    Why? Energy usage is non-linear (both hot & cold temps spike HVAC kWh)
#    and sequential trees fix each other's residual errors automatically.
model = GradientBoostingRegressor(
    n_estimators=150, learning_rate=0.08, max_depth=3, random_state=42
)
model.fit(X_train, y_train)

# 5. Evaluate on unseen test buildings
y_pred = model.predict(X_test)
mae = float(mean_absolute_error(y_test, y_pred))
r2 = float(r2_score(y_test, y_pred))

# 6. Predict a real unseen building profile
sample_idx = X_test.index[0]
sample_row = X_test.iloc[[0]]
actual_kwh = float(y_test.iloc[0])
pred_kwh = float(model.predict(sample_row)[0])
raw_sample = df.loc[sample_idx]

print(f"Loaded {len(df)} building records | Test: {len(X_test)} unseen")
print(f"MAE = {mae:.2f} kWh | R2 = {r2:.3f} ({r2*100:.1f}% variance explained)")
print(
    f"Sample ({int(raw_sample['SquareFeet'])} sqft, {raw_sample['OutsideTempC']}C, "
    f"Occ={int(raw_sample['Occupancy'])}, HVAC={int(raw_sample['HVAC_On'])}): "
    f"Actual={actual_kwh:.1f} kWh | Predicted={pred_kwh:.1f} kWh"
)

metrics = {
    "total_rows": int(len(df)),
    "test_rows": int(len(X_test)),
    "mae_kwh": round(mae, 2),
    "r2_score": round(r2, 4),
    "sample": {
        "sqft": int(raw_sample["SquareFeet"]),
        "temp_c": float(raw_sample["OutsideTempC"]),
        "occupancy": int(raw_sample["Occupancy"]),
        "hvac_on": int(raw_sample["HVAC_On"]),
        "actual_kwh": round(actual_kwh, 1),
        "pred_kwh": round(pred_kwh, 1),
    },
}
(Path(__file__).parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
