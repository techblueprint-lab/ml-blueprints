# How to Choose & Benchmark Machine Learning Models (The Complete Framework)

This guide accompanies the **ML Model Selection & Benchmarking Framework** video. It answers two critical questions every ML engineer faces:
1. **Is there a framework for choosing the right model based on dataset characteristics and what you want to predict?**
2. **How do you apply multiple different models to the exact same dataset fairly — and how do you learn and master this skill?**

---

## Part 1: The 4-Step Model Selection Framework (Dataset → Candidate Models)

Before writing `model.fit()`, profile your dataset along **4 axes**:

### Axis 1: What Are You Predicting? (Target `y`)
| Target Type | Candidate Model Families | Key Metrics |
|---|---|---|
| **Continuous Number** (Price, kWh, Cost) | Linear, Ridge/Lasso, Random Forest, Gradient Boosting | `MAE`, `RMSE`, `R²` |
| **Binary Category** (Yes/No, Fraud, Churn) | Logistic Regression, Random Forest, Gradient Boosting, SVM | `Precision`, `Recall`, `F1`, `PR-AUC` |
| **Multi-Class Category** (3+ classes) | Logistic (multinomial), Random Forest, Gradient Boosting, Naive Bayes | `Macro-F1`, `Log-Loss` |
| **No Labels / Unlabeled** | K-Means, DBSCAN, Isolation Forest | `Silhouette Score`, Domain Review |
| **Text / Recommendations** | TF-IDF + Cosine Similarity, Naive Bayes, Logistic Regression | `Top-K Precision`, `F1` |

### Axis 2: Dataset Size (`N` rows) & Feature Count (`P` columns)
- **Small (`< 1,000` rows):** Prefer high-bias, low-variance models (`Linear`, `Ridge/Lasso`, `Logistic`, shallow `DecisionTree`, `Naive Bayes`). Complex boosting easily memorizes noise.
- **Medium (`1,000 – 100,000` rows):** All families work! `RandomForest`, `GradientBoosting` / `XGBoost`, `Logistic`/`Ridge`, `SVM` (up to ~30k rows).
- **Large (`> 100,000` rows):** `HistGradientBoostingClassifier`, `SGDClassifier`, `MiniBatchKMeans`, `LightGBM`/`XGBoost`. Avoid RBF `SVC` and `KNN` (too slow!).
- **High-Dimensional / Correlated (`P` large, e.g., text or many one-hot columns):** `Ridge`/`Lasso`, `LogisticRegression`, `LinearSVC`, `MultinomialNB`. Avoid `KNN` (Curse of Dimensionality!).

### Axis 3: Data Quirks & Preprocessing Needs
- **Imbalanced Classes (`< 20%` positives):** Never trust raw Accuracy! Use `class_weight="balanced"` (Logistic, RF, SVM, Tree) and optimize `Recall`, `F1`, or `PR-AUC`.
- **Non-Linear / Curved Patterns:** Tree ensembles (`RandomForest`, `GradientBoosting`) or `SVC(kernel="rbf")`.
- **Scaling Required?** `StandardScaler` is **mandatory** for `Ridge`, `Lasso`, `Logistic`, `KNN`, `SVM`, `K-Means` — and **optional** for Trees/Forests/Boosting.

### Axis 4: Business Constraint
- **Must explain *why* to HR, doctors, or regulators:** `LinearRegression`, `Ridge/Lasso`, `LogisticRegression`, shallow `DecisionTree`.
- **Need maximum accuracy on messy tabular data:** `GradientBoosting` / `HistGradientBoosting` / `XGBoost` / `RandomForest`.

---

## Part 2: How to Apply Multiple Models to the Same Dataset Fairly

Never test models one-by-one on a sloppy single split where preprocessing leaks test statistics into training. Use **`scikit-learn`'s `ColumnTransformer` + `Pipeline` + `cross_validate` Arena**:

```python
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# 1. Leak-proof preprocessing inside Pipeline
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

# 2. Fair 5-Fold Cross-Validation across diverse model families
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", clf)])
    res = cross_validate(pipe, X, y, cv=cv, scoring=["accuracy", "precision", "recall", "f1"])
```

### Real Benchmark Results (`hr_attrition.csv` — 1,470 Employees, 5-Fold CV)
Running [model_benchmark_framework.py](file:///home/antigravity/ml-video-project/model_benchmark_framework.py) on the exact same dataset reveals why benchmarking beats guessing:

| Model | Accuracy | Precision | Recall | F1 | Engineering Takeaway |
|---|---|---|---|---|---|
| **Logistic Regression** | **88.0%** | **72.4%** | 42.2% | **53.2%** | Best overall F1 & precision on linear HR signals |
| **SVM (RBF Balanced)** | 82.9% | 47.6% | 59.9% | 53.0% | Strong balanced non-linear margin |
| **Balanced Logistic** | 75.2% | 36.3% | **70.9%** | 48.0% | **Best Recall** — catches 71% of resignations! |
| **Random Forest** | 85.9% | 61.5% | 38.8% | 47.3% | Solid, needs threshold tuning for rare class |
| **Decision Tree (d=5)** | 75.0% | 35.7% | 59.5% | 43.8% | Interpretable rules, lower precision |
| **Gradient Boosting** | 86.1% | 67.0% | 28.7% | 39.9% | Default threshold misses minority class without weighting |
| **KNN (K=7)** | 84.5% | 63.0% | **8.4%** | **14.7%** | Collapses due to Curse of Dimensionality (30+ encoded cols) |
| **Dummy (Baseline)** | 83.9% | 0.0% | **0.0%** | **0.0%** | Proves the Accuracy Trap! |

### Shortcut Libraries (AutoML / Rapid Benchmarking)
Once you understand the manual `Pipeline` harness above, you can also explore:
- **`LazyPredict`:** Runs 30+ scikit-learn models in 3 lines for quick screening (always double-check for leakage & proper CV!).
- **`PyCaret`:** Full low-code experiment tracking (`compare_models()`).
- **`FLAML` / `AutoGluon`:** Production-grade AutoML that tunes LightGBM, XGBoost, CatBoost, and neural nets within a time budget.

---

## Part 3: How to Learn & Master This Skill (4-Stage Roadmap)

1. **Stage 1 — Data Profiling First:** Before modeling, always inspect `df.shape`, `df.isna().sum()`, target distribution (`y.value_counts(normalize=True)`), and correlations. Ask: *Is it linear, curved, imbalanced, or wide?*
2. **Stage 2 — Always Build a Baseline:** Run `DummyClassifier`/`DummyRegressor` + `LogisticRegression`/`LinearRegression`. This gives you a floor score in 5 seconds.
3. **Stage 3 — Run the Multi-Model Arena:** Put 5–7 diverse model families (`Linear`, `Tree`, `Bagging`, `Boosting`, `SVM`, `KNN`) inside the **same `Pipeline` + `StratifiedKFold`** harness and compare on the business metric (`Recall` vs `F1` vs `MAE`).
4. **Stage 4 — Error Analysis & Iteration:** Don't just blindly grid-search! Inspect the **Confusion Matrix**, **Residual Plots** (where is the model wrong?), and **Feature Importances**. Fixing data leakage or engineering 1 domain feature beats hours of hyperparameter tuning.
