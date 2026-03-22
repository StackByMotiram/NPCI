# InsightGuard — AI-Powered Insider Threat Detection
### NPCI Hackathon PS3 · Team FitCoders
### Powered by CERT r4.2 Insider Threat Dataset

---

## Quick Start

### Option A — With Real CERT Dataset (Kaggle)
```bash
# 1. Download from:
#    https://www.kaggle.com/datasets/nitishabharathi/cert-insider-threat
# 2. Extract files into cert_data/
mkdir cert_data
# copy logon.csv device.csv http.csv email.csv file.csv
#       psychometric.csv LDAP/ answers.tar.bz2
#  into cert_data/

pip install -r requirements.txt
python main.py          # run full pipeline
streamlit run dashboard.py
```

### Option B — Demo Mode (no download needed)
```bash
pip install -r requirements.txt
python main.py --demo   # generates synthetic CERT-schema data & runs
streamlit run dashboard.py
```

---

## Project Structure
```
npci_threat/
├── data_pipeline.py      # CERT data loader + feature engineering
├── detection_engine.py   # Isolation Forest + RF + GBM ensemble
├── dashboard.py          # Streamlit 7-page dashboard
├── main.py               # One-command runner (+ --demo mode)
├── requirements.txt
│
├── cert_data/            ← PUT CERT CSV FILES HERE
│   ├── logon.csv
│   ├── device.csv
│   ├── http.csv
│   ├── email.csv
│   ├── file.csv
│   ├── psychometric.csv
│   ├── LDAP/
│   └── answers.tar.bz2
│
├── data/                 ← auto-generated processed data
│   ├── features.csv
│   ├── activity_logs.csv
│   └── inference_results.csv
│
└── models/               ← auto-generated trained models
    ├── ensemble_detector.pkl
    └── metrics.json
```

---

## CERT r4.2 Dataset Schema

| File | Columns | Purpose |
|------|---------|---------|
| `logon.csv` | id, date, user, pc, activity | Logon/logoff events |
| `device.csv` | id, date, user, pc, file_tree, activity | USB connect/disconnect |
| `http.csv` | id, date, user, pc, url, bytes | Web browsing |
| `email.csv` | id, date, user, pc, to, from, size, attachments | Email activity |
| `file.csv` | id, date, user, pc, filename, activity | File operations |
| `psychometric.csv` | user_id, O, C, E, A, N | Big-Five personality |
| `LDAP/*.csv` | user_id, department, role, ... | Employee info |
| `answers.tar.bz2` | user, scenario, ... | Ground-truth insider labels |

---

## Engineered Features (30+)

**Logon features:** total events, after-hours logins, unique PCs used

**USB/Device features:** total USB events, after-hours USB, unique devices

**HTTP features:** total browsing, after-hours browsing, job-site visits
(LinkedIn, Monster, Glassdoor…), upload-site visits (Wikileaks, Dropbox, Mega…),
unique URLs, total bytes transferred

**Email features:** total emails, after-hours emails, emails with attachments,
total attachment size, unique recipients

**File features:** total operations, after-hours file ops, copy/delete/zip/exe/write counts

**Psychometric features:** Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism

**Derived ratios:** after-hours ratio per source, upload-site ratio, job-site ratio

**Composite risk score:** weighted heuristic combining all above

---

## Detection Models

| Model | Weight | Strength |
|-------|--------|---------|
| Isolation Forest | 25% | Unsupervised — catches zero-day behavioral anomalies |
| Random Forest (balanced) | 45% | Interpretable supervised classification |
| Gradient Boosting | 30% | High-precision sequential ensemble |

**Risk Levels:** NORMAL → LOW (0.20) → MEDIUM (0.40) → HIGH (0.65) → CRITICAL (0.82)

---

## Dashboard Pages

| Page | Content |
|------|---------|
| 📊 Overview | KPI cards, risk bar chart, risk score histogram, dept heatmap |
| 🚨 Live Alerts | Filterable real-time alert feed with anonymized user IDs + signal tags |
| 👤 User Drill-Down | Behavioral radar, daily activity timeline, hourly pattern chart |
| 📈 Behavioral Trends | Normal vs insider event comparisons, hourly heatmap, risk scatter |
| 🗂️ CERT Data Explorer | Browse feature matrix, unified log, column stats |
| 🔬 Model Performance | Confusion matrix, feature importances, full classification report |
| ⚙️ System Controls | Run pipeline/train/infer buttons, upload raw log, privacy info |

---

## Evaluation Criteria Coverage

| NPCI Criteria | Implementation |
|---|---|
| Precision / Recall / F1 / AUC | ✅ `models/metrics.json` |
| Dashboard clarity & interactivity | ✅ 7-page Streamlit app |
| Log parsing & data pipeline | ✅ All 5 CERT file types |
| Unsupervised anomaly detection | ✅ Isolation Forest |
| Supervised classification | ✅ Random Forest + GBM |
| Feature engineering | ✅ 30+ behavioral features |
| Anonymization | ✅ SHA-256 pseudonymization |
| Scalability | ✅ Pandas + sklearn; Kafka-ready pipeline design |
