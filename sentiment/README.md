# sentiment

Sentiment training scripts, separated from review ingestion.

## Structure

- `ml_models/`: classical ML models (SVM, RF, NB, LR, XGBoost, Optuna variants)
- `dl_models/`: deep learning models (DistilBERT, RoBERTa, BiLSTM+Attention)

Each subfolder keeps its own `helper.py` used by those scripts.

## Run From Repo Root

Examples:

```bash
python sentiment/ml_models/svm_classifier.py
python sentiment/ml_models/xgb_optuna.py
python sentiment/dl_models/distilbert_model.py
```

Defaults:

- DB path default in scripts: `../../db/reviews.sqlite`
- model outputs under each subfolder `models/` directory

