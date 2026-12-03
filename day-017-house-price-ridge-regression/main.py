"""
House Price Predictor — Line-by-Line Python + Why Ridge Regression at model.fit()
TechBlueprint (@techblueprint-lab)

Dataset: 20,640 real California homes (data/housing.csv).
Why choose Ridge Regression here?
  Housing features like total_rooms, total_bedrooms, households, and population
  are strongly correlated (multicollinear). Plain LinearRegression can blow up weights
  when correlated features compete. Ridge(alpha=10.0) adds an L2 penalty during
  model.fit() that shrinks noisy weights so predictions stay stable on new homes.
"""

from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "housing.csv"
METRICS_PATH = BASE_DIR / "metrics.json"


def main():
    # Line 1: Import CSV into a pandas DataFrame (20,640 rows)
    df = pd.read_csv(DATA_PATH)
    missing_beds = int(df["total_bedrooms"].isna().sum())

    # Line 2: Clean 207 missing bedroom values with the median
    df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())

    # Line 3: Convert text category (ocean_proximity) into 0/1 columns
    df = pd.get_dummies(df, columns=["ocean_proximity"], drop_first=True)

    # Line 4: Separate inputs (X) and target house price (y)
    X = df.drop(columns=["median_house_value"])
    y = df["median_house_value"]

    # Line 5: Split 80% for training, 20% held out for honest testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # Line 6: Bundle StandardScaler + Ridge inside a single Pipeline
    # Why Ridge? L2 regularization shrinks correlated room/population weights!
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=10.0)),
    ])

    # Line 7: Fit the model on 16,512 training homes
    pipe.fit(X_train, y_train)

    # Line 8: Predict on 4,128 unseen test homes and check MAE & R²
    preds = pipe.predict(X_test)
    mae = round(float(mean_absolute_error(y_test, preds)))
    r2 = round(float(r2_score(y_test, preds)) * 100, 1)

    print(f"Loaded {len(df)} homes (cleaned {missing_beds} missing bedroom values)")
    print(f"Test Metrics (4,128 unseen homes): MAE = ${mae:,} | R² = {r2}%")

    # Line 9: Predict a single sample home from the test set
    sample_home = X_test.iloc[[0]]
    actual_price = round(float(y_test.iloc[0]))
    pred_price = round(float(pipe.predict(sample_home)[0]))
    print(f"Sample Prediction: Actual = ${actual_price:,} | Predicted = ${pred_price:,}")

    METRICS_PATH.write_text(
        json.dumps(
            {
                "n_rows": int(len(df)),
                "missing_beds": missing_beds,
                "mae": mae,
                "r2": r2,
                "actual_price": actual_price,
                "pred_price": pred_price,
            },
            indent=2,
        )
    )
    print(f"Saved {METRICS_PATH}")


if __name__ == "__main__":
    main()
