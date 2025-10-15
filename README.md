# Reviews Collection

This repo fetches reviews from **Google Play**, **Apple App Store**, **G2**, and **Trustpilot**, then stores them in a single SQLite DB.
It keeps existing fetching methods, but tidies the project by moving all DB helpers into **`src/common_db.py`** and using a single **CSV** as input.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Put your startups into data/startups.csv (see header below)
# Then run any (or all) of the fetchers:
python src/fetch_googleplay.py
python src/fetch_ios.py
python src/fetch_g2.py
python src/fetch_trustpilot.py
```

### CSV format

Header:

```
name,website,country,cluster,google_play_store,ios_store,g2,trustpilot
```

Example row:

```
Zipline,https://www.zipline.com,United States,4,com.flyzipline.orderingapp,6472111511,,
```

- Leave a platform column blank to skip it for that startup.
- Each fetcher reads **the same CSV** and only processes its own column.

### Fetchers

- fetch_googleplay.py: uses google-play-scraper to fetch recent Google Play reviews by package name.
- fetch_ios.py: uses Apple iTunes RSS (JSON) endpoint to fetch recent App Store reviews by app ID.
- fetch_g2.py: uses the Apify API (apify-client) to fetch G2 reviews by product slug.
- fetch_trustpilot.py: scrapes Trustpilot Next.js **NEXT_DATA** JSON to fetch company reviews by domain slug.

### Defaults

- Language: `en`
- Country preference (when applicable): **CA** first, fallback to **US**
- Limit: **2 reviews per platform per startup** (bump by editing `config.py`)
- English-only: enabled by default via ENGLISH_ONLY=True (config.py)
- Set ENABLE_LANGDETECT=True to use probabilistic language detection (requires langdetect)

### Others

- All DB functions consolidated in `src/common_db.py`
- All 4 fetchers are **CSV-driven** and idempotent (no duplicate reviews on rerun)
- Schema auto-creates on first run (`db/reviews.sqlite`)

---

# ML Models Sentiment Analysis Results

There are **33.2k reviews** in total:

- 11k negative
- 2k neutral
- 20k positive

I split the dataset **80/20** and ensure an equal number of reviews from each sentiment category.

---

## Model Performance

| No  | ML Model            | Accuracy  | Accuracy (Without Neutral) |
| --- | ------------------- | --------- | -------------------------- |
| 1   | SVM                 | **0.914** | 0.854                      |
| 2   | Naïve Bayes         | 0.893     | 0.801                      |
| 3   | Random Forest       | 0.902     | 0.831                      |
| 4   | Logistic Regression | 0.908     | **0.855**                  |
| 5   | XGBoost             | 0.903     | 0.835                      |

---

## Notes

I tried SVM + Optuna but the result is lower maybe because it overfit the validation data or changed the TF-IDF features too much.
