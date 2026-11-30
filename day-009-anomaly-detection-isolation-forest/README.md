# Server Anomaly Detection with Isolation Forest (Zero Labels Needed)

Static alert rules like `"alert if CPU > 85%"` fail in production — because **database deadlocks** and **hung APIs** often look like **low CPU (`12%`) + massive latency (`450 ms`)**!

This project trains an **Unsupervised Isolation Forest** (`scikit-learn`) on `1,000` server telemetry readings (`cpu_pct` & `latency_ms`) with **zero labels** to catch both CPU saturation spikes and stealth DB deadlocks automatically.

## How Isolation Forest Works

1. **Randomly slice the data:** Isolation Forest builds random decision trees that pick a feature (`CPU` or `Latency`) and a random split value.
2. **Anomalies are easy to isolate:** Weird outliers sit far away from normal traffic, so they get isolated in just **2–3 splits** (short path length). Normal points buried in the middle need **10+ splits**.
3. **Catches 2D contextual bugs:** Static `CPU > 82%` misses every DB deadlock (`48.6%` Recall), while Isolation Forest catches **100% of real incidents** with **zero training labels**.

## Quick Start

```bash
git clone https://github.com/techblueprint-lab/ml-blueprints.git
cd ml-blueprints/day-009-anomaly-detection-isolation-forest
pip install -r requirements.txt
python main.py
```

---

💻 Follow **`@techblueprint-lab`** for daily practical ML, Arduino & Raspberry Pi builds.
