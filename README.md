# Sentiment, Topic, and Emotion Analysis of AI Startup Reviews

This repo aims to analyze startup user feedback end-to-end. It collects reviews from multiple public platforms into a shared SQLite database. It then turns raw review text into structured insights through sentiment, topic, and emotion analysis workflows.

## Overview

Monorepo for four workflows:

- `get_reviews/`: collect and store startup app/product reviews.
- `sentiment/`: train sentiment models on collected reviews.
- `topic_modelling/`: run BERTopic pipeline and cluster analysis.
- `emotion_va/`: build valence/arousal labels and emotion projections.

## Module Docs

Each module has its own README with full details:

- `get_reviews/README.md`
- `sentiment/README.md`
- `topic_modelling/README.md`
- `emotion_va/README.md`

## Prerequisites

- Python 3.10+ recommended
- Run all commands from repo root
- Create and activate a virtual environment
- Install dependencies from `requirements.txt`
- Add any required API keys/env vars as documented in each module README

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run Order (High-Level)

1. Set up environment and install dependencies.
2. Run `get_reviews/` to build/update the shared reviews database (`db/reviews.sqlite`).
3. Run downstream workflows (in any order, once DB exists):
   - `sentiment/`
   - `topic_modelling/`
   - `emotion_va/`
