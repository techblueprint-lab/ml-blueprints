# TechBlueprint — AI & Machine Learning Blueprints (`@techblueprint-lab`)

Daily practical Machine Learning & AI blueprints with real datasets, clean Python code, and clear visual takeaways — covering **Classification, Clustering, NLP, Anomaly Detection, Model Diagnostics, Time Series, and Regression**.

## Published ML Blueprints

| Day | Project | Practical ML Takeaway | Model | Folder |
| :---: | :--- | :--- | :--- | :--- |
| **001** | **Medical Insurance Cost Predictor** | Categorical encoding + Feature Importance (`R² = 89%`, `MAE = $2,536`) | Random Forest Regressor | [`day-001-medical-cost-predictor`](day-001-medical-cost-predictor/) |
| **003** | **Why 98.5% Accuracy Lies (Fraud Classifier)** | Imbalanced data trap: Accuracy vs. Precision, Recall (`0% → 75.7%`) & F1-Score | Balanced Random Forest | [`day-003-accuracy-trap-fraud-classifier`](day-003-accuracy-trap-fraud-classifier/) |
| **005** | **Customer Segmentation (Zero Labels)** | Unsupervised clustering: `StandardScaler`, Elbow Method (`K=5`) & Silhouette Score (`0.555`) | K-Means (`k-means++`) | [`day-005-kmeans-customer-segmentation`](day-005-kmeans-customer-segmentation/) |
| **007** | **NLP Spam Detector (5,572 Real SMS)** | TF-IDF word weights + raising threshold (`0.50→0.65`) cuts blocked legit texts `15→2` (`98.5%` Precision) | TF-IDF + Logistic Regression | [`day-007-nlp-spam-detector`](day-007-nlp-spam-detector/) |
| **009** | **Server Anomaly Detection (Zero Labels)** | Static `CPU > 82%` misses DB deadlocks (`48.6%` Recall) vs. Isolation Forest (`97.1%` F1) | Isolation Forest | [`day-009-anomaly-detection-isolation-forest`](day-009-anomaly-detection-isolation-forest/) |
| **011** | **Movie Recommender (3,176 Real Movies)** | Content-based Feature Soup + Cosine Similarity blended (`70/30`) with IMDb Weighted Rating | TF-IDF + Cosine Similarity | [`day-011-movie-recommender-cosine-similarity`](day-011-movie-recommender-cosine-similarity/) |
| **013** | **Titanic Survival Predictor (891 Passengers)** | Clean 5-step pipeline: Import CSV → Clean → Fit → Accuracy (`80.4%`) & Precision (`82.7%`) → Predict | Gradient Boosting | [`day-013-titanic-survival-predictor`](day-013-titanic-survival-predictor/) |
| **015** | **Heart Disease Risk Predictor (303 Patients)** | Why Logistic Regression (`0–100%` risk + explainable weights) + `Pipeline` usage (`82.0%` Acc) | Logistic Regression | [`day-015-heart-disease-logistic-regression`](day-015-heart-disease-logistic-regression/) |
| **017** | **House Price Predictor (20,640 Homes)** | Line-by-line Python + why `Ridge(alpha=10.0)` at `model.fit()` tames correlated features | Ridge Regression | [`day-017-house-price-ridge-regression`](day-017-house-price-ridge-regression/) |
| **019** | **Diabetes Risk Predictor (768 Patients)** | Line-by-line Python + why `RandomForestClassifier` at `model.fit()` captures non-linear thresholds (`72.7%` Acc) | Random Forest | [`day-019-diabetes-risk-random-forest`](day-019-diabetes-risk-random-forest/) |
| **021** | **Stock Trend Predictor (AAPL Daily)** | Line-by-line Python + chronological split + why `LogisticRegression` at `model.fit()` (`75.0%` UP Precision) | Logistic Regression | [`day-021-stock-trend-logistic-regression`](day-021-stock-trend-logistic-regression/) |
| **023** | **Customer Churn Predictor (7,043 Telco)** | Line-by-line Python + why `GradientBoostingClassifier` at `model.fit()` (`79.3%` Acc, `64.0%` Prec) | Gradient Boosting | [`day-023-customer-churn-gradient-boosting`](day-023-customer-churn-gradient-boosting/) |
| **025** | **Credit Risk Predictor (1,000 Loans)** | Line-by-line Python + why `RandomForestClassifier(class_weight="balanced")` at `model.fit()` (`68.3%` Default Recall) | Balanced Random Forest | [`day-025-credit-risk-random-forest`](day-025-credit-risk-random-forest/) |
| **027** | **Employee Attrition Predictor (1,470 HR)** | Line-by-line Python + why `LogisticRegression(class_weight="balanced")` at `model.fit()` (`78.7%` Quit Recall) | Balanced Logistic Regression | [`day-027-employee-attrition-logistic-regression`](day-027-employee-attrition-logistic-regression/) |
| **029** | **Building Energy Predictor (1,200 Buildings)** | Line-by-line Python + why `GradientBoostingRegressor` at `model.fit()` (`96.6%` R², `7.29 kWh` MAE) | Gradient Boosting | [`day-029-energy-consumption-gradient-boosting`](day-029-energy-consumption-gradient-boosting/) |

## Quick Start

```bash
git clone https://github.com/techblueprint-lab/ml-blueprints.git
cd ml-blueprints/day-003-accuracy-trap-fraud-classifier
pip install -r requirements.txt
python main.py
```

👉 Follow **`@techblueprint-lab`** on YouTube, Facebook, TikTok & LinkedIn for daily tech blueprints!
