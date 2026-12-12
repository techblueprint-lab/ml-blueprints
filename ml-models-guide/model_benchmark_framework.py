"""
TechBlueprint Multi-Model Benchmark Framework
Applies multiple ML model families fairly to the SAME dataset using
Pipeline + ColumnTransformer + StratifiedKFold cross-validation (zero leakage).
"""

import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

DATA_PATH = Path("/home/antigravity/techblueprint-lab/ml-blueprints/day-027-employee-attrition-logistic-regression/data/hr_attrition.csv")
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Attrition"])
y = (df["Attrition"] == "Yes").astype(int)

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

# Preprocessing inside Pipeline -> zero data leakage across CV folds!
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

models = {
    "Dummy (Baseline)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Balanced Logistic": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Decision Tree (d=5)": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, random_state=42),
    "KNN (K=7)": KNeighborsClassifier(n_neighbors=7),
    "SVM (RBF Balanced)": SVC(kernel="rbf", class_weight="balanced", random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", clf)])
    res = cross_validate(pipe, X, y, cv=cv, scoring=["accuracy", "precision", "recall", "f1"])
    rows.append({
        "Model": name,
        "Accuracy": round(res["test_accuracy"].mean() * 100, 1),
        "Precision": round(res["test_precision"].mean() * 100, 1),
        "Recall": round(res["test_recall"].mean() * 100, 1),
        "F1": round(res["test_f1"].mean() * 100, 1),
    })

out = pd.DataFrame(rows).sort_values("F1", ascending=False)
print(out.to_string(index=False))
