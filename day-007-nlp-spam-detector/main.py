"""
NLP Spam & Phishing Detector with TF-IDF + Logistic Regression
TechBlueprint (@techblueprint-lab)

Dataset: Real UCI SMS Spam Collection (5,572 messages: ham vs. spam).
Key lessons:
  1. Computers can't read raw text — TF-IDF turns words & 2-word phrases into weighted numbers.
  2. Logistic Regression learns clear per-word spam weights (e.g., "free", "claim", "txt").
  3. In spam filtering, Precision matters most: blocking a real job offer or bank OTP
     is far worse than letting one spam text through!
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "sms.tsv"
METRICS_PATH = BASE_DIR / "metrics.json"


def main():
    df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "text"])
    df["target"] = (df["label"] == "spam").astype(int)

    n_total = len(df)
    n_spam = int(df["target"].sum())
    n_ham = n_total - n_spam
    print(f"Loaded {n_total} real SMS messages ({n_ham} legit ham, {n_spam} spam = {n_spam / n_total * 100:.1f}%)")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["target"], test_size=0.20, stratify=df["target"], random_state=42
    )

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_train_vec, y_train)

    probs = clf.predict_proba(X_test_vec)[:, 1]

    # Compare default 0.50 threshold vs. high-precision 0.65 threshold
    results = {}
    for name, th in [("default_50", 0.50), ("safe_65", 0.65)]:
        preds = (probs >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        results[name] = {
            "threshold": th,
            "precision": round(float(precision_score(y_test, preds)) * 100, 1),
            "recall": round(float(recall_score(y_test, preds)) * 100, 1),
            "f1": round(float(f1_score(y_test, preds)) * 100, 1),
            "false_positives": int(fp),
            "true_positives": int(tp),
            "false_negatives": int(fn),
            "true_negatives": int(tn),
        }

    print("\n--- Threshold Comparison (Test Set: 1,115 messages) ---")
    for k, r in results.items():
        print(
            f"  [{k:10s}] Precision={r['precision']:5.1f}% | Recall={r['recall']:5.1f}% "
            f"| F1={r['f1']:5.1f}% | False Positives (blocked legit)={r['false_positives']}"
        )

    # Top learned spam & safe words
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = clf.coef_[0]
    top_spam_idx = np.argsort(coefs)[-6:][::-1]
    top_ham_idx = np.argsort(coefs)[:6]

    top_spam = [{"word": str(feature_names[i]), "weight": round(float(coefs[i]), 2)} for i in top_spam_idx]
    top_ham = [{"word": str(feature_names[i]), "weight": round(float(coefs[i]), 2)} for i in top_ham_idx]

    print("\nTop Spam Trigger Words:", [(w["word"], w["weight"]) for w in top_spam])
    print("Top Safe Legit Words:", [(w["word"], w["weight"]) for w in top_ham])

    # Live sanity-check examples
    samples = [
        "URGENT! You won a FREE $500 gift card. Reply CLAIM now!",
        "Hey, are we still meeting at 6pm for coffee?",
    ]
    sample_probs = clf.predict_proba(vectorizer.transform(samples))[:, 1]
    sample_out = [
        {"text": s, "spam_prob": round(float(p) * 100, 1), "label": "SPAM" if p >= 0.65 else "SAFE"}
        for s, p in zip(samples, sample_probs)
    ]
    print("\nLive Predictions:", sample_out)

    METRICS_PATH.write_text(
        json.dumps(
            {
                "n_total": n_total,
                "n_ham": n_ham,
                "n_spam": n_spam,
                "spam_pct": round(n_spam / n_total * 100, 1),
                "vocab_size": int(len(feature_names)),
                "results": results,
                "top_spam_words": top_spam,
                "top_ham_words": top_ham,
                "samples": sample_out,
            },
            indent=2,
        )
    )
    print(f"\nSaved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
