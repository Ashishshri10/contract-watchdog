# 🔍 Federal Contract Watchdog

An AI-powered anomaly detector for U.S. federal contract spending. It flags
contracts that are priced far outside the norm compared to similar contracts
— unusually expensive relative to peers, or concentrated heavily on one
vendor — using unsupervised machine learning (Isolation Forest), and
displays them in an interactive Streamlit dashboard.

**Data source:** real contract award records pulled from
[USAspending.gov](https://www.usaspending.gov), the official U.S. government
spending-transparency site (2014 DATA Act).

---

## What's in this repo

```
contract-watchdog/
├── data/
│   ├── full_contracts.csv       ← raw data pulled from USAspending.gov
│   ├── features.csv             ← after cleaning + feature engineering
│   └── scored_contracts.csv     ← after model scoring (used by the app)
├── clean_and_engineer.py        ← Step 1: cleaning & feature engineering
├── train_model.py                ← Step 2: trains the Isolation Forest
├── app.py                        ← Step 3: the Streamlit dashboard
├── model.joblib                  ← saved trained model
├── requirements.txt
└── README.md
```

The repo already includes the generated files (`features.csv`,
`scored_contracts.csv`, `model.joblib`), so **you can run the app
immediately without re-running the pipeline.** Instructions to regenerate
everything from scratch are included below too, if you want to modify the
features or add more data.

---

## Quick Start (VS Code / Mac / Terminal)

### 1. Clone and open

```bash
git clone <your-repo-url>
cd contract-watchdog
code .
```

### 2. Open a terminal inside VS Code (`` Ctrl+` `` or `` Cmd+` ``) and set up the environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> If `python3` isn't found, install it from [python.org/downloads](https://www.python.org/downloads/) or via `brew install python3`.

### 3. Run the app

```bash
streamlit run app.py
```

It will automatically open in your browser at `http://localhost:8501`.
That's it — the dashboard is live with real, pre-scored contract data.

---

## Regenerating the pipeline from scratch (optional)

If you want to pull fresh data, add more agencies, or tweak the features:

```bash
# 1. Replace/update data/full_contracts.csv with your own export
#    (see the data extraction notes below)

# 2. Clean the data and engineer features
python3 clean_and_engineer.py

# 3. Train the model and score all contracts
python3 train_model.py

# 4. Run the app
streamlit run app.py
```

Each script prints what it did, so you'll see row counts, dropped rows, and
(for the model step) the top 10 most anomalous contracts it found — worth a
quick sanity check before you trust the results.

---

## How it works

1. **Peer grouping** — contracts are grouped by agency + NAICS industry
   code, so a $5K office-supplies contract is never compared directly to a
   $5M construction contract.
2. **Feature engineering** — for each contract: price relative to its peer
   group's median, the vendor's share of that agency's total spend, and
   contract duration.
3. **Isolation Forest** (`scikit-learn`) — an unsupervised model that learns
   what "normal" looks like without needing any labeled fraud/not-fraud
   data, and flags contracts that are easiest to statistically isolate from
   the rest.
4. **Streamlit dashboard** — pick an agency, browse flagged contracts on a
   scatter chart, and click into any one to see a plain-language breakdown
   of why it was flagged.

A flag is a starting point for human review, not proof of wrongdoing.

---

## Data source & extraction

Raw data was pulled from the free, public
[USAspending.gov API](https://api.usaspending.gov/docs/endpoints)
(`spending_by_award` endpoint) — no API key required. Filtered by awarding
agency, contract award types, and date range, with fields including award
amount, recipient, NAICS/PSC codes, and contract dates.

---

## Tech stack

- **pandas** — data cleaning & feature engineering
- **scikit-learn** — Isolation Forest anomaly detection
- **Streamlit** — interactive dashboard
- **Plotly** — charts
- **joblib** — model persistence

## Deploying (free)

Push this repo to GitHub, then deploy at
[share.streamlit.io](https://share.streamlit.io) — connect your repo, point
it at `app.py`, and it gives you a public URL in a couple of minutes.
