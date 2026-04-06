# get_reviews

Review ingestion pipeline for AI startups. This module reads startup metadata from CSV, fetches reviews from multiple platforms, and stores everything in SQLite.

## Run From Repo Root

All commands below assume your current directory is:

`get_ai_startup_reviews/`

## What Is Here

- `config.py`: shared config (CSV path, DB path, limits, language, platform names)
- `common_db.py`: schema init + upsert helpers
- `init_startups.py`: seeds/updates startup rows from CSV
- `fetch_googleplay.py`: Google Play reviews
- `fetch_ios.py`: App Store reviews
- `fetch_g2.py`: G2 reviews (via Apify)
- `fetch_trustpilot.py`: Trustpilot reviews
- `helper/`: utility scripts (CSV merge + cluster update)

Sentiment models were moved to the top-level `sentiment/` folder:

- `sentiment/ml_models/`: classical ML sentiment scripts
- `sentiment/dl_models/`: deep learning sentiment scripts

## Prerequisites

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you use G2 fetching, set:

```bash
export APIFY_API_TOKEN=your_token_here
```

## Input Data

Main CSV path is set in `get_reviews/config.py`:

- `CSV_PATH = "data/startups_updated.csv"`

Expected columns:

`name,website,country,cluster,google_play_store,ios_store,g2,trustpilot`

## Typical Workflow

1. Initialize startups in DB:

```bash
python get_reviews/init_startups.py
```

2. Run one or more fetchers:

```bash
python get_reviews/fetch_googleplay.py
python get_reviews/fetch_ios.py
python get_reviews/fetch_g2.py
python get_reviews/fetch_trustpilot.py
```

3. Data is stored in:

- `db/reviews.sqlite`

## Optional Utility Scripts

```bash
python get_reviews/helper/merge_csv.py
python get_reviews/helper/update_clusters.py
```

## Sentiment Model Scripts

Examples:

```bash
python sentiment/ml_models/svm_classifier.py
python sentiment/ml_models/xgb_optuna.py
python sentiment/dl_models/distilbert_model.py
```

Model scripts default to:

- DB: `../../db/reviews.sqlite` (relative to their script folders)
- output dirs under each model folder (for example `sentiment/ml_models/models/`)
