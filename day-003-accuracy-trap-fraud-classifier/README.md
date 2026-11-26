# Day 003 — Why 98.5% ML Accuracy Can Be Completely Useless (Fraud Classifier)

One of the most common real-world Machine Learning mistakes is trusting **Accuracy** on an imbalanced dataset (like credit card fraud, spam, churn, or rare medical screening).

## What This Project Proves
On `10,000` transactions where only **1.5% (`150`) are fraud**:
- A lazy dummy model that predicts **"Legitimate"** for every single transaction scores **98.5% Accuracy** — while catching **0 out of 37** real frauds (**0% Recall**)!
- Adding `class_weight="balanced"` to a **Random Forest Classifier** and evaluating **Confusion Matrix, Precision, Recall, and F1-Score** jumps real fraud detection from **0% → 75.7% Recall (`28/37` caught)** with **65.1% Precision** and **70.0% F1-Score**.

## Results Comparison (2,500 Stratified Test Transactions)

| Metric | Naive "Always Legit" Model | Balanced Random Forest |
| :--- | :---: | :---: |
| **Accuracy** | 98.5% *(Misleading!)* | **99.0%** |
| **Fraud Recall** | **0.0%** (`0/37` caught ❌) | **75.7%** (`28/37` caught ✅) |
| **Precision** | 0.0% | **65.1%** |
| **F1-Score** | 0.0% | **70.0%** |
| **Confusion Matrix (`TN / FP / FN / TP`)** | `2463 / 0 / 37 / 0` | `2448 / 15 / 9 / 28` |

## Run Locally

```bash
pip install -r requirements.txt
python main.py
```
