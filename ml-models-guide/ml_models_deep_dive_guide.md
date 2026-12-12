# Complete Machine Learning Models Deep-Dive Guide (`@techblueprint-lab`)

This guide accompanies the **ML Models Deep-Dive** video. It gives you a thorough, engineering-level breakdown of every core Machine Learning model: **how it learns step-by-step**, **the math/intuition**, **key hyperparameters**, **when & where to use it**, **when NOT to use it**, and **production `scikit-learn` code**.

---

## 1. Linear Regression (Ordinary Least Squares)
- **Category:** Supervised · Regression (Predicts a continuous number)
- **How It Works Step-by-Step:**
  1. Assigns a weight $w_i$ to each numeric input $x_i$ and a baseline intercept $b$: $\hat{y} = b + w_1 x_1 + \dots + w_n x_n$.
  2. Measures the vertical distance (residual) between each prediction $\hat{y}$ and actual $y$.
  3. Solves for the exact weights that minimize **Mean Squared Error (MSE)**: $\frac{1}{N}\sum (y - \hat{y})^2$.
- **Key Hyperparameters:** `fit_intercept=True` (rarely needs tuning).
- **When & Where to Use:** Linear numeric trends (e.g., medical costs vs age/BMI, sales vs ad spend); fast baseline; when stakeholders need exact per-unit dollar/score weights.
- **When NOT to Use:** Curved/U-shaped relationships (e.g., HVAC energy vs temperature), strong outliers, or strongly correlated features (multicollinearity).
- **Code:**
  ```python
  from sklearn.linear_model import LinearRegression
  model = LinearRegression().fit(X_train, y_train)
  ```

---

## 2. Ridge (L2) & Lasso (L1) Regression
- **Category:** Supervised · Regularized Regression
- **How It Works Step-by-Step:**
  1. Starts with Linear Regression, then adds a penalty to the loss function so weights cannot grow wildly to fit noise.
  2. **Ridge (L2):** Loss $= \text{MSE} + \alpha \sum w_i^2$. Smoothly shrinks all weights toward zero so correlated features share credit.
  3. **Lasso (L1):** Loss $= \text{MSE} + \alpha \sum |w_i|$. Forces weak or redundant feature weights to **exact zero**, performing automatic feature selection.
- **Key Hyperparameters:** `alpha` (higher = stronger shrinkage; tune with `RidgeCV` / `LassoCV`).
- **CRITICAL Rule:** Always wrap in `Pipeline([StandardScaler(), Ridge()])` — otherwise features with larger units (e.g., square feet vs bedrooms) get penalized unfairly.
- **When & Where to Use:** House prices (`SqFt`, `Rooms`, `Baths`), financial factor models, high-dimensional datasets with correlated inputs.
- **When NOT to Use:** Unscaled features or strongly non-linear curves.

---

## 3. Logistic Regression
- **Category:** Supervised · Classification (Outputs `0–100%` probability)
- **How It Works Step-by-Step:**
  1. Computes a linear score $z = w \cdot x + b$.
  2. Passes $z$ through the **Sigmoid function**: $P(y=1) = \frac{1}{1 + e^{-z}}$, squashing any number into `(0, 1)`.
  3. Trains via Log-Loss (Binary Cross-Entropy). Adding `class_weight="balanced"` multiplies the penalty on rare positive errors by $\frac{N}{2 \cdot N_{\text{pos}}}$.
- **Key Hyperparameters:** `C` (inverse regularization strength; smaller `C` = stronger regularization), `class_weight="balanced"`, `max_iter=1000`.
- **When & Where to Use:** Binary risk scoring (Employee Attrition, Fraud, Heart Disease, Credit Default) when you need calibrated probabilities (`predict_proba`) and explainable coefficients.
- **When NOT to Use:** Complex curved/checkerboard boundaries without feature engineering.

---

## 4. Decision Tree (CART)
- **Category:** Supervised · Rule-Based (Classification & Regression)
- **How It Works Step-by-Step:**
  1. Tests every feature and split threshold to find the single cut that creates the purest child groups (minimizing **Gini Impurity** $1 - \sum p_k^2$ or **Entropy**).
  2. Repeats recursively until hitting `max_depth` or `min_samples_leaf`.
  3. Predicts by routing a new sample down the if/else flowchart to a leaf.
- **Key Hyperparameters:** `max_depth` (controls complexity), `min_samples_leaf` (prevents tiny overfitted leaves), `class_weight="balanced"`.
- **When & Where to Use:** Human-readable business rules, mixed numeric + categorical data, zero feature scaling needed.
- **When NOT to Use:** Unconstrained deep trees memorize noise and fail on unseen data — use Random Forest or Gradient Boosting in production.

---

## 5. Random Forest
- **Category:** Supervised · Ensemble (Bagging)
- **How It Works Step-by-Step:**
  1. Creates `n_estimators` (e.g., 200) bootstrap samples (random subsets with replacement) from the training rows.
  2. At every split inside each tree, considers only a random subset of features (`max_features="sqrt"`), forcing trees to be diverse.
  3. Averages all trees' probabilities/values — individual tree noise cancels out.
- **Key Hyperparameters:** `n_estimators` (100–500), `max_depth`, `min_samples_leaf`, `class_weight="balanced"`.
- **When & Where to Use:** Default strong baseline for messy tabular CSVs, non-linear interactions, mixed scales (no `StandardScaler` needed).
- **When NOT to Use:** Extrapolating outside training min/max (trees predict flat constants beyond seen range), or ultra-low-memory microcontrollers.

---

## 6. Gradient Boosting (`GradientBoosting` / `HistGradientBoosting` / `XGBoost`)
- **Category:** Supervised · Ensemble (Sequential Boosting)
- **How It Works Step-by-Step:**
  1. Starts with a constant baseline prediction (mean or log-odds).
  2. Computes **residual errors** ($r = y - \hat{y}$) on the training set.
  3. Fits a shallow tree (`max_depth=3`) to predict those residuals, then updates predictions: $F_m(x) = F_{m-1}(x) + \text{lr} \cdot \text{Tree}_m(x)$.
  4. Repeats 100–500 times so each tree fixes what prior trees missed.
- **Key Hyperparameters:** `learning_rate` (0.03–0.1), `n_estimators` (100–500), `max_depth` (2–5), `subsample` (<1.0 adds stochastic regularization).
- **When & Where to Use:** Maximum accuracy on structured tabular data (`1k–500k` rows), curved relationships (e.g., U-shaped HVAC energy vs temperature), churn, pricing, and risk.
- **When NOT to Use:** Very tiny/noisy datasets (`<300` rows) where sequential trees overfit, or raw images/audio/long text.

---

## 7. K-Nearest Neighbors (KNN)
- **Category:** Supervised · Instance-Based (Lazy Learner)
- **How It Works Step-by-Step:**
  1. Stores the entire training set at `fit()` (zero training math).
  2. At `predict()`, computes Euclidean distance $d(p, q) = \sqrt{\sum (p_i - q_i)^2}$ to all training points.
  3. Takes a majority vote (or mean) of the `K` closest neighbors.
- **Key Hyperparameters:** `n_neighbors` (`K`, usually odd like 5, 7, 11), `weights="distance"` (closer neighbors vote stronger).
- **When & Where to Use:** Small datasets (`<20k` rows), low feature count, irregular local clusters, always with `StandardScaler()`.
- **When NOT to Use:** Large datasets (slow inference) or 100+ features (Curse of Dimensionality makes all points equidistant).

---

## 8. Support Vector Machine (SVM)
- **Category:** Supervised · Maximum Margin Classifier/Regressor
- **How It Works Step-by-Step:**
  1. Finds the decision boundary with the **widest possible margin** separating classes.
  2. Only the closest edge points (**Support Vectors**) determine the boundary.
  3. With `kernel="rbf"`, implicitly maps points into higher dimensions so curved boundaries become linearly separable.
- **Key Hyperparameters:** `C` (margin strictness vs misclassification tolerance), `gamma` (RBF curve tightness), `class_weight="balanced"`.
- **When & Where to Use:** Wide datasets (many features, fewer rows, e.g., bioinformatics/text), crisp margins, always scaled with `StandardScaler()`.
- **When NOT to Use:** Large datasets (`>50k` rows) — RBF kernel training time scales quadratically/cubically.

---

## 9. Naive Bayes (`MultinomialNB` / `GaussianNB`)
- **Category:** Supervised · Probabilistic Classifier
- **How It Works Step-by-Step:**
  1. Applies Bayes' Theorem: $P(y|X) \propto P(y) \prod P(x_i | y)$.
  2. Assumes every feature is conditionally independent given the class ("naive" assumption), allowing instant counting instead of iterative optimization.
- **Key Hyperparameters:** `alpha` (Laplace smoothing, default `1.0`, prevents zero-probability crashes on unseen words).
- **When & Where to Use:** High-dimensional text classification (spam, news tagging, sentiment) and ultra-fast baselines.
- **When NOT to Use:** When calibrated probabilities are critical or strong feature interactions matter.

---

## 10. TF-IDF + Cosine Similarity
- **Category:** NLP / Information Retrieval · Vector Space Model
- **How It Works Step-by-Step:**
  1. **TF-IDF** weights each word higher if it appears frequently in one document (`TF`) and rarely across all documents (`IDF`).
  2. **Cosine Similarity** computes $\cos(\theta) = \frac{A \cdot B}{\|A\|\|B\|}$, measuring angle alignment (`0.0` to `1.0`) regardless of document length.
- **When & Where to Use:** Content-based movie/product recommenders, FAQ/ticket search, spam feature extraction.
- **When NOT to Use:** Deep semantic reasoning (synonyms, sarcasm, multi-hop context — use Transformer embeddings).

---

## 11. K-Means Clustering
- **Category:** Unsupervised · Centroid Clustering
- **How It Works Step-by-Step:**
  1. Initializes `K` centroids (`k-means++`).
  2. Assigns every point to its nearest centroid by Euclidean distance.
  3. Moves each centroid to the mean of its assigned points; repeats until convergence.
  4. Pick `K` using the **Elbow Method** (inertia curve) + **Silhouette Score**.
- **When & Where to Use:** Unlabeled customer segmentation, IoT operating modes — **always scale features first**.
- **When NOT to Use:** Non-spherical crescent/ring clusters (use DBSCAN/HDBSCAN) or heavy outliers.

---

## 12. Isolation Forest
- **Category:** Unsupervised · Anomaly Detection
- **How It Works Step-by-Step:**
  1. Builds random trees by choosing a random feature and a random split value between min and max.
  2. Normal points sit in dense clusters and require many splits to isolate; anomalies sit alone and are isolated in **2–3 splits** near the root.
  3. Shorter average path length = higher anomaly score (`-1` = anomaly, `1` = normal).
- **Key Hyperparameters:** `contamination` (expected fraction of anomalies, e.g., `0.02` or `"auto"`).
- **When & Where to Use:** Unlabeled outlier detection (server spikes, sensor faults, rare fraud `<5%`).
- **When NOT to Use:** When you already have plenty of labeled anomaly examples (use Supervised models instead).
