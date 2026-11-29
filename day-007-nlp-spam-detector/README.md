# NLP Spam Detector with TF-IDF + Logistic Regression

Machine Learning models only understand **numbers**, not raw English sentences. So how does a spam filter read a text message in milliseconds?

This project trains an **NLP Spam & Phishing Detector** on **5,572 real SMS messages** using **TF-IDF (`TfidfVectorizer`) + Logistic Regression** — and shows the #1 real-world rule of spam filtering.

## What You'll Learn

1. **TF-IDF turns words into weighted numbers:** Common words like `"the"` get low weight, while rare spam signals like `"claim"`, `"won"`, or `"txt"` get high weight.
2. **Transparent word weights:** Unlike black-box models, Logistic Regression lets you inspect the exact words pushing a message toward **Spam** or **Safe**.
3. **Precision protects real messages:** Blocking a real bank OTP or job interview email (a False Positive) is much worse than letting one spam text slip through. Raising the decision threshold from `0.50` to `0.65` cuts false alarms dramatically while keeping strong spam detection.

## Quick Start

```bash
git clone https://github.com/techblueprint-lab/ml-blueprints.git
cd ml-blueprints/day-007-nlp-spam-detector
pip install -r requirements.txt
python main.py
```

- **Dataset:** `data/sms.tsv` (`5,572` real SMS messages)
- **Model:** `TfidfVectorizer(ngram_range=(1, 2))` + `LogisticRegression(class_weight="balanced")`

---

💻 Follow **`@techblueprint-lab`** for daily practical ML, Arduino & Raspberry Pi builds.
